use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub use ab_glyph::FontArc;
use ab_glyph::{Font, FontVec, PxScale, ScaleFont, point};
use ffprofile::PixelRect;
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::calibration::NormalizedRect;

/// 暗底面板文字提取的默认水平字块合并最大间距倍率（相对行高 `line_h`），
/// 保持状态/Buff/经验条等既有调用方行为完全不变。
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

/// 进程共享 CJK 字体加载状态（用于日志告警与 UI 明确提示，杜绝字体缺失时静默失效）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CjkFontStatus {
    pub available: bool,
    /// 成功加载时的字体来源描述（文件路径或系统字体族名）
    pub source: Option<String>,
    /// 字体缺失时的中文提示信息（可用时为 `None`）
    pub warning: Option<String>,
}

/// CJK 字体缺失时的标准中文提示文案。
pub const MISSING_CJK_FONT_WARNING_CN: &str = "未找到可用中文字体，制作窗口 Buff 名称、状态文字模板与配方标题识别将降级；请安装中文字体（如 PingFang SC / Noto Sans SC / HarmonyOS Sans SC）或通过环境变量 ICEXIV_CRAFT_HELPER_FONT 指定字体路径";

/// 供 `text_match`、`buff_reader` 与 `condition` 校验 CJK 字体覆盖度的代表性汉字集合。
const REQUIRED_CJK_PROBE_CHARS: &[char] = &['结', '实', '改', '革', '崇', '敬', '内', '静'];

/// 优先选择的 CJK 无衬线字体族（兼容 Linux / NixOS / Windows / macOS 含 AssetsV2）。
const PREFERRED_CJK_FAMILIES: &[&str] = &[
    "HarmonyOS Sans SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "Microsoft YaHei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti SC",
    "STHeiti",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "Noto Sans CJK SC",
    "PingFang TC",
    "PingFang HK",
    "Songti SC",
];

struct SharedCjkFontCache {
    font: Option<FontArc>,
    status: CjkFontStatus,
}

static SHARED_CJK_FONT: OnceLock<SharedCjkFontCache> = OnceLock::new();

fn shared_cjk_font_cache() -> &'static SharedCjkFontCache {
    SHARED_CJK_FONT.get_or_init(load_cjk_font_with_status)
}

/// 获取进程内单次加载缓存的通用 CJK 无衬线字体（优先复用仓库/运行目录旁 `assets/HarmonyOS_Sans_SC_Regular.ttf`，
/// 其次探测环境变量、系统字体路径、macOS `AssetsV2` 及 `fontdb` 系统字体库；无可用中文字体时打 `WARN` 日志并返回 `None`）。
pub fn shared_cjk_font() -> Option<&'static FontArc> {
    shared_cjk_font_cache().font.as_ref()
}

/// 返回进程内共享 CJK 字体的加载状态（含来源或缺失告警文案），供 UI 与诊断面板展示。
pub fn cjk_font_status() -> &'static CjkFontStatus {
    &shared_cjk_font_cache().status
}

/// 进程内是否已成功加载可用 CJK 字体。
pub fn is_cjk_font_available() -> bool {
    shared_cjk_font_cache().status.available
}

/// 校验给定字体是否包含制作窗口 Buff / 状态识别所需的基础简体中文字形。
pub fn has_required_cjk_glyphs(font: &FontArc) -> bool {
    REQUIRED_CJK_PROBE_CHARS
        .iter()
        .all(|&ch| font.glyph_id(ch).0 != 0)
}

/// 从字体字节流及 `.ttc` 面索引加载并校验 CJK 字体。
pub fn load_cjk_font_from_bytes(bytes: Vec<u8>, face_index: u32) -> Option<FontArc> {
    let font_vec = FontVec::try_from_vec_and_index(bytes, face_index).ok()?;
    let font = FontArc::from(font_vec);
    has_required_cjk_glyphs(&font).then_some(font)
}

/// 在给定 `AssetsV2` 根目录（macOS 15/26/27 默认为 `/System/Library/AssetsV2`）下扫描
/// `com_apple_MobileAsset_Font*` 目录中的可用 CJK 字体文件，按优先级排序（PingFang 优先）。
pub fn discover_macos_assets_v2_fonts(assets_v2_root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(assets_v2_root) else {
        return Vec::new();
    };
    let mut found: Vec<(u8, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("com_apple_MobileAsset_Font") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_cjk_fonts_bounded(&path, 4, &mut found);
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().map(|(_, p)| p).collect()
}

fn collect_cjk_fonts_bounded(dir: &Path, depth_left: usize, out: &mut Vec<(u8, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if depth_left > 0 {
                collect_cjk_fonts_bounded(&path, depth_left - 1, out);
            }
            continue;
        }
        if !ft.is_file() {
            continue;
        }
        let lower_name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if !(lower_name.ends_with(".ttc")
            || lower_name.ends_with(".ttf")
            || lower_name.ends_with(".otf"))
        {
            continue;
        }
        let priority = if lower_name.contains("pingfang") {
            0
        } else if lower_name.contains("stheiti")
            || lower_name.contains("heiti")
            || lower_name.contains("hiragino")
        {
            1
        } else if lower_name.contains("notosanscjk")
            || lower_name.contains("notosanssc")
            || lower_name.contains("sourcehansans")
            || lower_name.contains("songti")
        {
            2
        } else {
            continue;
        };
        out.push((priority, path));
    }
}

fn score_fontdb_face(face: &fontdb::FaceInfo) -> i32 {
    let path_str = match &face.source {
        fontdb::Source::File(p) => p.to_string_lossy().to_ascii_lowercase(),
        _ => String::new(),
    };
    let mut score = 0i32;
    if face.weight == fontdb::Weight::NORMAL {
        score += 100;
    } else if face.weight == fontdb::Weight::MEDIUM {
        score += 65;
    } else if face.weight.0 >= 300 && face.weight.0 <= 500 {
        score += 30;
    }
    if path_str.ends_with(".ttf") {
        score += 30;
    }
    if path_str.contains("regular") {
        score += 25;
    }
    if path_str.contains("-vf") || path_str.contains("variable") {
        score -= 50;
    }
    if path_str.contains("thin")
        || path_str.contains("light")
        || path_str.contains("black")
        || path_str.contains("bold")
    {
        score -= 40;
    }
    score
}

fn pick_best_face_from_bytes(bytes: &[u8]) -> Option<FontArc> {
    // 优先通过 fontdb 精确挑选 .ttc 内的 Regular / SC 面索引（例如 PingFang.ttc 中的 PingFang SC Regular）
    let mut db = fontdb::Database::new();
    db.load_font_data(bytes.to_vec());
    if let Some((font, _)) = pick_cjk_font_from_db(&db) {
        return Some(font);
    }
    // 兜底直接尝试 index 0..8
    for idx in 0..8u32 {
        if let Some(font) = load_cjk_font_from_bytes(bytes.to_vec(), idx) {
            return Some(font);
        }
    }
    None
}

fn pick_cjk_font_from_db(db: &fontdb::Database) -> Option<(FontArc, String)> {
    // 1. 先按首选 CJK 字体族顺序查找 Regular / Medium 正常字形
    for &family in PREFERRED_CJK_FAMILIES {
        let mut matching: Vec<(i32, fontdb::ID)> = db
            .faces()
            .filter(|face| {
                face.style == fontdb::Style::Normal
                    && face
                        .families
                        .iter()
                        .any(|(f, _)| f.eq_ignore_ascii_case(family))
            })
            .map(|face| (score_fontdb_face(face), face.id))
            .collect();
        matching.sort_by_key(|b| std::cmp::Reverse(b.0));
        for (_, id) in matching {
            if let Some(font) = db.with_face_data(id, |data, face_index| {
                load_cjk_font_from_bytes(data.to_vec(), face_index)
            })? {
                let source = db
                    .face(id)
                    .map(|f| match &f.source {
                        fontdb::Source::File(p) => format!("{family} ({})", p.display()),
                        _ => family.to_string(),
                    })
                    .unwrap_or_else(|| family.to_string());
                return Some((font, source));
            }
        }
    }

    // 2. 宽容兜底：遍历系统内所有 Normal 风格字体，接受首个具备必需中文字形的字体
    let mut fallback_faces: Vec<(i32, fontdb::ID)> = db
        .faces()
        .filter(|face| face.style == fontdb::Style::Normal)
        .map(|face| (score_fontdb_face(face), face.id))
        .collect();
    fallback_faces.sort_by_key(|b| std::cmp::Reverse(b.0));
    for (_, id) in fallback_faces {
        if let Some(font) = db
            .with_face_data(id, |data, face_index| {
                load_cjk_font_from_bytes(data.to_vec(), face_index)
            })
            .flatten()
        {
            let source = db
                .face(id)
                .map(|f| {
                    let fam = f
                        .families
                        .first()
                        .map(|(name, _)| name.as_str())
                        .unwrap_or("system-cjk");
                    match &f.source {
                        fontdb::Source::File(p) => format!("{fam} ({})", p.display()),
                        _ => fam.to_string(),
                    }
                })
                .unwrap_or_else(|| "system-cjk".to_string());
            return Some((font, source));
        }
    }

    None
}

fn load_cjk_font_with_status() -> SharedCjkFontCache {
    let mut candidates: Vec<PathBuf> = Vec::new();

    // 0. 显式环境变量指定字体（与 UI `theme.rs` 保持一致）
    for key in ["ICEXIV_CRAFT_HELPER_FONT", "ICEXIV_APP_FONT"] {
        if let Some(p) = std::env::var_os(key).filter(|v| !v.is_empty()) {
            candidates.push(PathBuf::from(p));
        }
    }

    // 1. 优先复用仓库自带 / 运行目录旁的 HarmonyOS Sans SC
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(4) {
            candidates.push(ancestor.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(ws_root) = manifest_dir.parent().and_then(|p| p.parent()) {
        candidates.push(ws_root.join("assets/HarmonyOS_Sans_SC_Regular.ttf"));
    }

    // 2. 本机用户与系统常见 CJK 无衬线字体（Linux / NixOS / Windows / macOS）
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        candidates.push(h.join(".local/share/fonts/HarmonyOS_Sans_SC_Regular.ttf"));
        candidates.push(h.join(".local/share/fonts/NotoSansCJKsc-Regular.otf"));
        candidates.push(h.join(".local/share/fonts/SourceHanSansSC-Regular.otf"));
        candidates.push(h.join("Library/Fonts/HarmonyOS_Sans_SC_Regular.ttf"));
        candidates.push(h.join("Library/Fonts/NotoSansSC-Regular.ttf"));
        candidates.push(h.join("Library/Fonts/PingFang.ttc"));
    }
    if let Ok(user) = std::env::var("USER") {
        let p = PathBuf::from(format!(
            "/etc/profiles/per-user/{user}/share/fonts/truetype"
        ));
        candidates.push(p.join("HarmonyOS_Sans_SC_Regular.ttf"));
        candidates.push(p.join("HarmonyOS_Sans_SC_Medium.ttf"));
    }
    if let Some(sys_root) = std::env::var_os("SystemRoot")
        .or_else(|| std::env::var_os("WINDIR"))
        .map(PathBuf::from)
        .or_else(|| cfg!(target_os = "windows").then(|| PathBuf::from(r"C:\Windows")))
    {
        let fonts_dir = sys_root.join("Fonts");
        candidates.push(fonts_dir.join("msyh.ttc"));
        candidates.push(fonts_dir.join("simhei.ttf"));
    }
    for sys_path in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/PingFang.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ] {
        candidates.push(PathBuf::from(sys_path));
    }

    // 2.5 macOS 15/26/27 MobileAsset 字体目录（`/System/Library/AssetsV2/com_apple_MobileAsset_Font*`）
    candidates.extend(discover_macos_assets_v2_fonts(Path::new(
        "/System/Library/AssetsV2",
    )));

    for path in candidates {
        if !path.is_file() {
            continue;
        }
        if let Ok(bytes) = std::fs::read(&path) {
            let is_ttc = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("ttc"));
            let loaded = if is_ttc {
                pick_best_face_from_bytes(&bytes)
            } else {
                load_cjk_font_from_bytes(bytes, 0)
            };
            if let Some(font) = loaded {
                let source = path.display().to_string();
                tracing::info!(font_source = %source, "loaded shared CJK font for vision text matching");
                return SharedCjkFontCache {
                    font: Some(font),
                    status: CjkFontStatus {
                        available: true,
                        source: Some(source),
                        warning: None,
                    },
                };
            }
        }
    }

    // 3. 系统字体库完整回退探测（Linux fontconfig / Windows Fonts / macOS System + AssetsV2）
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    if let Some((font, source)) = pick_cjk_font_from_db(&db) {
        tracing::info!(
            font_source = %source,
            "loaded shared CJK font via system fontdb fallback"
        );
        return SharedCjkFontCache {
            font: Some(font),
            status: CjkFontStatus {
                available: true,
                source: Some(source),
                warning: None,
            },
        };
    }

    tracing::warn!("{}", MISSING_CJK_FONT_WARNING_CN);
    SharedCjkFontCache {
        font: None,
        status: CjkFontStatus {
            available: false,
            source: None,
            warning: Some(MISSING_CJK_FONT_WARNING_CN.to_string()),
        },
    }
}

type TightGlyphBitmap = (Vec<f32>, usize, usize, Vec<(f32, f32)>);

/// 将给定文本用 `font` 光栅化为紧致裁剪后的灰度覆盖图（值域 `[0.0, 1.0]`），
/// 返回 `(pixels, width, height, char_x_spans_in_tight_crop)`。
fn rasterize_tight_glyph_bitmap(font: &FontArc, label: &str) -> Option<TightGlyphBitmap> {
    let px_size = 36.0f32;
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let baseline = scaled.ascent().ceil() + 4.0;
    let letter_spacing = px_size * 0.04;

    let mut glyphs = Vec::new();
    let mut raw_char_bounds: Vec<(f32, f32)> = Vec::with_capacity(label.chars().count());
    let mut pen_x = 4.0f32;
    for ch in label.chars() {
        let start_x = pen_x;
        let gid = font.glyph_id(ch);
        if gid.0 == 0 {
            if ch.is_whitespace() {
                pen_x += px_size * 0.30 + letter_spacing;
                raw_char_bounds.push((start_x, pen_x));
                continue;
            }
            return None;
        }
        let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
        let advance = scaled.h_advance(gid);
        pen_x += advance + letter_spacing;
        if let Some(outlined) = font.outline_glyph(g) {
            let bounds = outlined.px_bounds();
            raw_char_bounds.push((bounds.min.x, bounds.max.x));
            glyphs.push(outlined);
        } else {
            raw_char_bounds.push((start_x, start_x + advance));
        }
    }
    if glyphs.is_empty() {
        return None;
    }

    let canvas_w = (pen_x.ceil() as usize + 8).max(16);
    let canvas_h = ((baseline - scaled.descent()).ceil() as usize + 8).max(16);
    let mut buf = vec![0.0f32; canvas_w * canvas_h];

    for outlined in glyphs {
        let bounds = outlined.px_bounds();
        let ox = bounds.min.x.floor() as i32;
        let oy = bounds.min.y.floor() as i32;
        outlined.draw(|gx, gy, cov| {
            let px = ox + gx as i32;
            let py = oy + gy as i32;
            if px >= 0 && py >= 0 && (px as usize) < canvas_w && (py as usize) < canvas_h {
                let idx = py as usize * canvas_w + px as usize;
                buf[idx] = buf[idx].max(cov);
            }
        });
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

    let char_spans: Vec<(f32, f32)> = raw_char_bounds
        .into_iter()
        .map(|(bx0, bx1)| {
            let rel0 = (bx0 - min_x as f32).clamp(0.0, cw as f32);
            let rel1 = (bx1 - min_x as f32).clamp(rel0, cw as f32);
            (rel0, rel1)
        })
        .collect();

    Some((tight, cw, ch, char_spans))
}

/// 将给定文本光栅化为紧致包围盒，双线性重采样至 `(target_w, target_h)`，
/// 并执行零均值单位 L2 范数归一化，可直接传入 [`best_shift_zncc`]。
pub fn rasterize_text_template(
    font: &FontArc,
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

/// 从暗底面板 ROI 提取出的紧致前景文字灰度裁剪图（值域 `[0.0, 1.0]`）。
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

/// 从暗底面板 ROI 提取单行亮色（白/金/红/青/绿）前景文字的紧致归一化灰度图，
/// 可直接送入 [`ClosedVocabMatcher::match_crop`] 或 [`resample_bilinear`] + [`best_shift_zncc`]。
pub fn extract_dark_panel_text_crop(roi: &RgbaImage) -> Option<TextForegroundCrop> {
    extract_dark_panel_text_crop_with_gap(roi, DEFAULT_TEXT_INTER_GAP_RATIO)
}

/// 同 [`extract_dark_panel_text_crop`]，允许自定义水平字块合并最大间距倍率 `max_inter_gap_ratio`
/// （以主行高 `line_h` 为单位，例如配方标题传 [`RECIPE_TITLE_INTER_GAP_RATIO`] = `1.8` 以桥接全角/ASCII 空格，
/// 同时拒绝右侧远端角标）。
pub fn extract_dark_panel_text_crop_with_gap(
    roi: &RgbaImage,
    max_inter_gap_ratio: f32,
) -> Option<TextForegroundCrop> {
    let (w, h) = roi.dimensions();
    if w < 8 || h < 6 {
        return None;
    }
    let w_usize = w as usize;
    let h_usize = h as usize;
    let len = w_usize * h_usize;

    // 1. 分通道 25% 分位数估计面板背景色（兼容中性深灰及深蓝/青灰等带色暗底面板）
    let mut rs = Vec::with_capacity(len);
    let mut gs = Vec::with_capacity(len);
    let mut bs = Vec::with_capacity(len);
    for px in roi.pixels() {
        rs.push(px[0]);
        gs.push(px[1]);
        bs.push(px[2]);
    }
    let q25 = len / 4;
    let (_, bg_r_ref, _) = rs.select_nth_unstable(q25);
    let (_, bg_g_ref, _) = gs.select_nth_unstable(q25);
    let (_, bg_b_ref, _) = bs.select_nth_unstable(q25);
    let bg_r = f32::from(*bg_r_ref);
    let bg_g = f32::from(*bg_g_ref);
    let bg_b = f32::from(*bg_b_ref);
    let bg_lum = 0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b;

    // 2. 前景对比度图（同时覆盖高亮白字与高饱和彩色字）
    let mut sig = vec![0.0f32; len];
    let mut peak_sig = 0.0f32;
    for y in 0..h_usize {
        for x in 0..w_usize {
            let px = roi.get_pixel(x as u32, y as u32);
            let r = f32::from(px[0]);
            let g = f32::from(px[1]);
            let b = f32::from(px[2]);
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let lum_diff = (lum - bg_lum).max(0.0);
            let ch_diff = (r - bg_r).max(g - bg_g).max(b - bg_b).max(0.0);
            let val = lum_diff.max(ch_diff);
            sig[y * w_usize + x] = val;
            if val > peak_sig {
                peak_sig = val;
            }
        }
    }
    if peak_sig < 42.0 {
        return None;
    }

    // 3. 主水平文字带
    let thr = (peak_sig * 0.34).max(36.0);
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
    pub fn rasterize(font: &FontArc, label: impl Into<String>, target_h: usize) -> Option<Self> {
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
        font: &FontArc,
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
    /// 使用进程共享 CJK 字体（[`shared_cjk_font`]）和默认模板高度 `16px` 构建封闭词表匹配器。
    pub fn from_labels<S: AsRef<str>>(labels: &[S]) -> Option<Self> {
        let font = shared_cjk_font()?;
        Self::from_labels_with_font(font, labels, 16)
    }

    /// 使用显式指定的 `font` 与模板高度 `target_h` 构建封闭词表匹配器。
    pub fn from_labels_with_font<S: AsRef<str>>(
        font: &FontArc,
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

    /// 直接从暗底面板 ROI 图像提取前景文字并执行封闭词表 ZNCC 匹配。
    pub fn match_dark_panel_roi(&self, roi: &RgbaImage) -> Option<TextMatchResult> {
        let crop = extract_dark_panel_text_crop(roi)?;
        self.match_crop(&crop)
    }

    /// 直接从暗底面板 ROI 图像（使用指定 `max_inter_gap_ratio`）提取前景文字并执行 2-Pass Hybrid Diff-Span 匹配。
    pub fn match_dark_panel_roi_hybrid(
        &self,
        roi: &RgbaImage,
        max_inter_gap_ratio: f32,
    ) -> Option<TextMatchResult> {
        let crop = extract_dark_panel_text_crop_with_gap(roi, max_inter_gap_ratio)?;
        self.match_crop_hybrid(&crop)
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

static RECIPE_TITLE_MATCHER_CACHE: OnceLock<Mutex<VecDeque<RecipeTitleMatcherCacheEntry>>> =
    OnceLock::new();

fn cached_recipe_title_matcher(candidate_names: &[String]) -> Option<Arc<ClosedVocabMatcher>> {
    if candidate_names.len() <= 1 || shared_cjk_font().is_none() {
        return None;
    }
    let cache = RECIPE_TITLE_MATCHER_CACHE
        .get_or_init(|| Mutex::new(VecDeque::with_capacity(RECIPE_TITLE_MATCHER_CACHE_CAPACITY)));
    if let Ok(mut guard) = cache.lock()
        && let Some(pos) = guard
            .iter()
            .position(|(k, _)| k.as_slice() == candidate_names)
        && let Some(entry) = guard.remove(pos)
    {
        let matcher = Arc::clone(&entry.1);
        guard.push_front(entry);
        return Some(matcher);
    }

    let built = ClosedVocabMatcher::from_labels(candidate_names)?;
    // 严格要求封闭词表中全部候选名均可光栅化，防止缺字导致只剩部分候选（甚至单候选 second=None）而误锁错配方
    if built.templates().len() != candidate_names.len() {
        return None;
    }
    let built = Arc::new(built);
    if let Ok(mut guard) = cache.lock() {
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
    let crop = extract_dark_panel_text_crop_with_gap(&sub, RECIPE_TITLE_INTER_GAP_RATIO)?;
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
    if candidate_names.len() <= 1 || shared_cjk_font().is_none() {
        return None;
    }
    let crop = extract_recipe_title_crop(frame, synthesis_window_rect, recipe_title_roi)?;
    match_recipe_title_candidates(&crop, candidate_names)
}

#[cfg(test)]
mod tests {
    use ab_glyph::{Font, PxScale, ScaleFont, point};
    use image::{Rgba, RgbaImage};

    use super::*;

    fn render_label_on_panel(
        font: &FontArc,
        label: &str,
        px_size: f32,
        bg: Rgba<u8>,
        fg: Rgba<u8>,
    ) -> RgbaImage {
        let scale = PxScale::from(px_size);
        let scaled = font.as_scaled(scale);
        let baseline = scaled.ascent().ceil() + 8.0;
        let letter_spacing = px_size * 0.04;

        let mut pen_x = 10.0f32;
        let mut glyphs = Vec::new();
        for ch in label.chars() {
            let gid = font.glyph_id(ch);
            let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
            pen_x += scaled.h_advance(gid) + letter_spacing;
            if let Some(outlined) = font.outline_glyph(g) {
                glyphs.push(outlined);
            }
        }
        let w = (pen_x.ceil() as u32 + 12).max(24);
        let h = ((baseline - scaled.descent()).ceil() as u32 + 10).max(20);
        let mut img = RgbaImage::from_pixel(w, h, bg);
        for outlined in glyphs {
            let bounds = outlined.px_bounds();
            let ox = bounds.min.x.floor() as i32;
            let oy = bounds.min.y.floor() as i32;
            outlined.draw(|gx, gy, cov| {
                let x = ox + gx as i32;
                let y = oy + gy as i32;
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    let px = img.get_pixel_mut(x as u32, y as u32);
                    let a = cov.clamp(0.0, 1.0);
                    for c in 0..3 {
                        let blended = f32::from(px[c]) * (1.0 - a) + f32::from(fg[c]) * a;
                        px[c] = blended.round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        }
        img
    }

    #[test]
    fn zncc_exact_shifted_and_mismatched_templates() {
        let Some(font) = shared_cjk_font() else {
            return;
        };
        let t_a =
            rasterize_text_template(font, "星际合金加工", 96, 16).expect("rasterize template A");
        let t_b =
            rasterize_text_template(font, "精密零件组装", 96, 16).expect("rasterize template B");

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
        let Some(font) = shared_cjk_font() else {
            return;
        };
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
            let roi = render_label_on_panel(font, vocab[expected_idx], px_size, bg, fg);
            let res = matcher
                .match_dark_panel_roi(&roi)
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
        assert!(matcher.match_dark_panel_roi(&blank).is_none());
    }

    #[test]
    fn recipe_title_cropper_bridges_fullwidth_space_and_rejects_far_right_step_badge() {
        let Some(font) = shared_cjk_font() else {
            return;
        };
        let bg = Rgba([48, 48, 50, 255]);
        let fg = Rgba([238, 225, 197, 255]);

        // 1. 全角空格 `\u{3000}` 桥接测试：默认 0.95*line_h 会截断，而 1.8*line_h 完整保留全串
        let spaced_title = "管弦乐琴乐谱：高贝扎四天王之战\u{3000}～禁断的记忆～";
        let roi = render_label_on_panel(font, spaced_title, 20.0, bg, fg);
        let default_crop = extract_dark_panel_text_crop(&roi).expect("default crop");
        let bridged_crop =
            extract_dark_panel_text_crop_with_gap(&roi, RECIPE_TITLE_INTER_GAP_RATIO)
                .expect("bridged crop");
        assert!(
            bridged_crop.width > default_crop.width + 60,
            "1.8*line_h must bridge full-width space (bridged_w={} vs default_w={})",
            bridged_crop.width,
            default_crop.width
        );

        // 2. 右侧远端「工次」/ `#54` 角标（间距 > 4 * line_h）必须被拒绝，不污染标题裁剪宽度
        let title_img = render_label_on_panel(font, "损毁的水道部件", 20.0, bg, fg);
        let badge_img = render_label_on_panel(font, "#54", 18.0, bg, Rgba([248, 220, 120, 255]));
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

        let clean_ref =
            extract_dark_panel_text_crop_with_gap(&title_img, RECIPE_TITLE_INTER_GAP_RATIO)
                .expect("clean title crop");
        let cropped =
            extract_dark_panel_text_crop_with_gap(&combined, RECIPE_TITLE_INTER_GAP_RATIO)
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
        let Some(font) = shared_cjk_font() else {
            return;
        };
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
            for px_size in [14.0f32, 21.0f32] {
                for (expected_idx, &label) in triple.iter().enumerate() {
                    let roi = render_label_on_panel(font, label, px_size, bg, fg);
                    let crop =
                        extract_dark_panel_text_crop_with_gap(&roi, RECIPE_TITLE_INTER_GAP_RATIO)
                            .expect("extract crop");
                    let res = matcher
                        .match_crop_hybrid(&crop)
                        .unwrap_or_else(|| panic!("hybrid match failed for {label} @ {px_size}px"));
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
        let valid_roi = render_label_on_panel(font, "宇宙探索用的名匠药", 20.0, bg, fg);
        let valid_crop =
            extract_dark_panel_text_crop_with_gap(&valid_roi, RECIPE_TITLE_INTER_GAP_RATIO)
                .expect("extract valid crop");
        let incomplete_cands = vec![
            "宇宙探索用的名匠药".to_string(),
            "缺失字形\u{E000}配方".to_string(),
        ];
        assert!(
            match_recipe_title_candidates(&valid_crop, &incomplete_cands).is_none(),
            "incomplete closed vocab with unrasterizable glyph must safely return None"
        );
    }

    #[test]
    fn discover_macos_assets_v2_fonts_finds_and_prioritizes_pingfang_in_tempdir() {
        // Strictly isolated inside a temporary directory (never touches host user directories).
        let dir = tempfile::tempdir().expect("create isolated tempdir");
        let root = dir.path();

        let other_asset = root.join("com_apple_MobileAsset_Font7/aaa111/AssetData");
        let pingfang_asset = root.join("com_apple_MobileAsset_Font8/bbb222/AssetData");
        let ignored_dir = root.join("com_apple_MobileAsset_Other/ccc333/AssetData");
        std::fs::create_dir_all(&other_asset).unwrap();
        std::fs::create_dir_all(&pingfang_asset).unwrap();
        std::fs::create_dir_all(&ignored_dir).unwrap();

        let songti = other_asset.join("Songti.ttc");
        let heiti = other_asset.join("STHeiti Medium.ttc");
        let pingfang = pingfang_asset.join("PingFang.ttc");
        let non_cjk = pingfang_asset.join("Helvetica.ttc");
        let ignored = ignored_dir.join("PingFang.ttc");

        for p in [&songti, &heiti, &pingfang, &non_cjk, &ignored] {
            std::fs::write(p, b"dummy").unwrap();
        }

        let discovered = discover_macos_assets_v2_fonts(root);
        assert_eq!(discovered, vec![pingfang, heiti, songti]);
    }

    #[test]
    fn cjk_font_status_reports_consistent_availability_and_warning_contract() {
        let status = cjk_font_status();
        assert_eq!(status.available, is_cjk_font_available());
        assert_eq!(status.available, shared_cjk_font().is_some());
        if status.available {
            assert!(status.source.is_some());
            assert!(status.warning.is_none());
            assert!(has_required_cjk_glyphs(shared_cjk_font().unwrap()));
        } else {
            assert!(status.source.is_none());
            assert_eq!(status.warning.as_deref(), Some(MISSING_CJK_FONT_WARNING_CN));
        }
    }
}
