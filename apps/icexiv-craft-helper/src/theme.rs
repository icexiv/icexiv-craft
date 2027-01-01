use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use ab_glyph::{Font as _, FontRef};
use craft_sim::CraftCondition;
use eframe::egui;
use flate2::read::GzDecoder;

use crate::config::{ThemeMode, UI_FONT_SYSTEM_DEFAULT};

pub const RADIUS_CARD: u8 = 9;
pub const RADIUS_CONTROL: u8 = 6;
pub const RADIUS_PILL: u8 = 5;

/// Precision-instrument color tokens meeting WCAG AA (>= 4.5:1) contrast in both themes.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub dark: bool,
    pub bg: egui::Color32,
    pub sidebar_bg: egui::Color32,
    pub surface: egui::Color32,
    pub surface_alt: egui::Color32,
    pub surface_hover: egui::Color32,
    pub border: egui::Color32,
    pub border_strong: egui::Color32,
    pub text: egui::Color32,
    pub text_secondary: egui::Color32,
    pub text_muted: egui::Color32,
    pub accent: egui::Color32,
    pub accent_solid: egui::Color32,
    pub accent_soft: egui::Color32,
    pub accent_text: egui::Color32,
    pub progress: egui::Color32,
    pub progress_soft: egui::Color32,
    pub quality: egui::Color32,
    pub quality_soft: egui::Color32,
    pub winrate: egui::Color32,
    pub winrate_soft: egui::Color32,
    pub danger: egui::Color32,
    pub danger_soft: egui::Color32,
    pub warning_bg: egui::Color32,
    pub warning_border: egui::Color32,
    pub warning_text: egui::Color32,
    pub warning_solid: egui::Color32,
    pub keycap_bg: egui::Color32,
    pub keycap_border: egui::Color32,
    pub keycap_text: egui::Color32,
    pub disabled_bg: egui::Color32,
    pub disabled_text: egui::Color32,
    pub track_bg: egui::Color32,
    pub chart_bg: egui::Color32,
    pub chart_grid: egui::Color32,
    pub chart_winrate: egui::Color32,
    pub chart_durability: egui::Color32,
    pub chart_cp: egui::Color32,
}

impl Palette {
    pub const LIGHT: Self = Self {
        dark: false,
        bg: egui::Color32::from_rgb(0xF5, 0xF7, 0xFB),
        sidebar_bg: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        surface: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        surface_alt: egui::Color32::from_rgb(0xF1, 0xF5, 0xFA),
        surface_hover: egui::Color32::from_rgb(0xE6, 0xEC, 0xF5),
        border: egui::Color32::from_rgb(0xDC, 0xE2, 0xEC),
        border_strong: egui::Color32::from_rgb(0xB8, 0xC4, 0xD6),
        text: egui::Color32::from_rgb(0x11, 0x18, 0x27),
        text_secondary: egui::Color32::from_rgb(0x37, 0x41, 0x51),
        text_muted: egui::Color32::from_rgb(0x4B, 0x55, 0x63),
        accent: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        accent_solid: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        accent_soft: egui::Color32::from_rgb(0xEB, 0xF2, 0xFF),
        accent_text: egui::Color32::from_rgb(0x1E, 0x40, 0xAF),
        progress: egui::Color32::from_rgb(0x11, 0x76, 0x40),
        progress_soft: egui::Color32::from_rgb(0xE8, 0xFA, 0xEE),
        quality: egui::Color32::from_rgb(0x74, 0x34, 0xCE),
        quality_soft: egui::Color32::from_rgb(0xF3, 0xEE, 0xFF),
        winrate: egui::Color32::from_rgb(0x9A, 0x5C, 0x06),
        winrate_soft: egui::Color32::from_rgb(0xFF, 0xFB, 0xEB),
        danger: egui::Color32::from_rgb(0xB9, 0x1C, 0x1C),
        danger_soft: egui::Color32::from_rgb(0xFD, 0xEC, 0xEC),
        warning_bg: egui::Color32::from_rgb(0xFE, 0xF3, 0xC7),
        warning_border: egui::Color32::from_rgb(0xD9, 0x77, 0x06),
        warning_text: egui::Color32::from_rgb(0x9A, 0x34, 0x12),
        warning_solid: egui::Color32::from_rgb(0xC2, 0x41, 0x0C),
        keycap_bg: egui::Color32::from_rgb(0x11, 0x18, 0x27),
        keycap_border: egui::Color32::from_rgb(0x1F, 0x29, 0x37),
        keycap_text: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        disabled_bg: egui::Color32::from_rgb(0xF3, 0xF4, 0xF6),
        disabled_text: egui::Color32::from_rgb(0x52, 0x5A, 0x66),
        track_bg: egui::Color32::from_rgb(0xE5, 0xEA, 0xF2),
        chart_bg: egui::Color32::from_rgb(0xFA, 0xFB, 0xFD),
        chart_grid: egui::Color32::from_rgba_premultiplied(0xCB, 0xD5, 0xE1, 0xB8),
        chart_winrate: egui::Color32::from_rgb(0x9A, 0x5C, 0x06),
        chart_durability: egui::Color32::from_rgb(0x0E, 0x74, 0x90),
        chart_cp: egui::Color32::from_rgb(0x43, 0x38, 0xCA),
    };

    pub const DARK: Self = Self {
        dark: true,
        bg: egui::Color32::from_rgb(0x0D, 0x11, 0x17),
        sidebar_bg: egui::Color32::from_rgb(0x12, 0x17, 0x1F),
        surface: egui::Color32::from_rgb(0x16, 0x1B, 0x22),
        surface_alt: egui::Color32::from_rgb(0x1E, 0x25, 0x30),
        surface_hover: egui::Color32::from_rgb(0x28, 0x31, 0x40),
        border: egui::Color32::from_rgb(0x2B, 0x34, 0x42),
        border_strong: egui::Color32::from_rgb(0x3D, 0x4A, 0x5E),
        text: egui::Color32::from_rgb(0xE6, 0xED, 0xF3),
        text_secondary: egui::Color32::from_rgb(0xB8, 0xC4, 0xD2),
        text_muted: egui::Color32::from_rgb(0x9A, 0xA4, 0xB2),
        accent: egui::Color32::from_rgb(0x60, 0xA5, 0xFA),
        accent_solid: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        accent_soft: egui::Color32::from_rgb(0x17, 0x28, 0x44),
        accent_text: egui::Color32::from_rgb(0x93, 0xC5, 0xFD),
        progress: egui::Color32::from_rgb(0x4A, 0xDA, 0x80),
        progress_soft: egui::Color32::from_rgb(0x13, 0x2D, 0x20),
        quality: egui::Color32::from_rgb(0xC0, 0x8A, 0xFC),
        quality_soft: egui::Color32::from_rgb(0x24, 0x1B, 0x3F),
        winrate: egui::Color32::from_rgb(0xF4, 0xBA, 0x44),
        winrate_soft: egui::Color32::from_rgb(0x33, 0x24, 0x0E),
        danger: egui::Color32::from_rgb(0xFC, 0xA5, 0xA5),
        danger_soft: egui::Color32::from_rgb(0x38, 0x18, 0x1A),
        warning_bg: egui::Color32::from_rgb(0x45, 0x1A, 0x03),
        warning_border: egui::Color32::from_rgb(0xF5, 0x9E, 0x0B),
        warning_text: egui::Color32::from_rgb(0xFD, 0xE6, 0x8A),
        warning_solid: egui::Color32::from_rgb(0xC2, 0x41, 0x0C),
        keycap_bg: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        keycap_border: egui::Color32::from_rgb(0x60, 0xA5, 0xFA),
        keycap_text: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        disabled_bg: egui::Color32::from_rgb(0x1A, 0x20, 0x29),
        disabled_text: egui::Color32::from_rgb(0x8E, 0x98, 0xA6),
        track_bg: egui::Color32::from_rgb(0x26, 0x2E, 0x3B),
        chart_bg: egui::Color32::from_rgb(0x11, 0x16, 0x1D),
        chart_grid: egui::Color32::from_rgba_premultiplied(0x3B, 0x46, 0x57, 0x90),
        chart_winrate: egui::Color32::from_rgb(0xF4, 0xBA, 0x44),
        chart_durability: egui::Color32::from_rgb(0x38, 0xBD, 0xF8),
        chart_cp: egui::Color32::from_rgb(0x81, 0x8C, 0xF8),
    };

    pub fn for_dark(dark: bool) -> Self {
        if dark { Self::DARK } else { Self::LIGHT }
    }
}

pub const BOLD_FONT_FAMILY: &str = "bold";
pub const BOLD_MONO_FONT_FAMILY: &str = "bold_mono";

pub fn bold_family() -> egui::FontFamily {
    egui::FontFamily::Name(Arc::from(BOLD_FONT_FAMILY))
}

pub fn bold_mono_family() -> egui::FontFamily {
    egui::FontFamily::Name(Arc::from(BOLD_MONO_FONT_FAMILY))
}

pub fn bold_font_id(size: f32) -> egui::FontId {
    egui::FontId::new(size, bold_family())
}

pub fn bold_mono_font_id(size: f32) -> egui::FontId {
    egui::FontId::new(size, bold_mono_family())
}

/// Real Bold/Medium proportional `RichText` (backed by system Bold/Medium font family).
pub fn bold_text(text: impl Into<String>, size: f32, color: egui::Color32) -> egui::RichText {
    egui::RichText::new(text)
        .font(bold_font_id(size))
        .color(color)
}

/// Real Bold/Medium monospace `RichText` (backed by system Bold/Medium mono + CJK fallback).
pub fn bold_mono_text(text: impl Into<String>, size: f32, color: egui::Color32) -> egui::RichText {
    egui::RichText::new(text)
        .font(bold_mono_font_id(size))
        .color(color)
}

pub const EMBEDDED_DEFAULT_FONT_NAME: &str = "Sarasa UI SC";
pub const EMBEDDED_DEFAULT_FONT_LICENSE: &str = "SIL OFL 1.1";

const EMBEDDED_SARASA_REGULAR_GZ: &[u8] =
    include_bytes!("../assets/fonts/SarasaUiSC-Regular-sub.ttf.gz");
const EMBEDDED_SARASA_SEMIBOLD_GZ: &[u8] =
    include_bytes!("../assets/fonts/SarasaUiSC-SemiBold-sub.ttf.gz");

/// Semantic resolution of `AppConfig.ui_font_family` while preserving backward-compatible serde.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiFontChoice<'a> {
    /// Built-in embedded subsetted `Sarasa UI SC` (Regular + SemiBold) with system CJK fallback.
    EmbeddedDefault,
    /// Follow host OS discovered default CJK font chain (`"__system__"`).
    SystemDefault,
    /// Explicit installed system font family name.
    SystemFamily(&'a str),
}

impl<'a> UiFontChoice<'a> {
    pub fn from_config(raw: Option<&'a str>) -> Self {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => Self::EmbeddedDefault,
            Some(s) if s.eq_ignore_ascii_case(UI_FONT_SYSTEM_DEFAULT) => Self::SystemDefault,
            Some(s) => Self::SystemFamily(s),
        }
    }
}

static EMBEDDED_SARASA_FACES: OnceLock<ResolvedCjkFaces> = OnceLock::new();
static FONT_CATALOG: OnceLock<SystemFontCatalog> = OnceLock::new();

#[derive(Clone)]
struct LoadedFontFace {
    bytes: Arc<[u8]>,
    face_index: u32,
}

impl LoadedFontFace {
    fn same_face(&self, other: &Self) -> bool {
        self.face_index == other.face_index && Arc::ptr_eq(&self.bytes, &other.bytes)
    }
}

#[derive(Clone, Default)]
struct ResolvedCjkFaces {
    regular: Option<LoadedFontFace>,
    bold: Option<LoadedFontFace>,
}

fn decompress_embedded_ttf(gz: &[u8]) -> Option<LoadedFontFace> {
    let mut decoder = GzDecoder::new(gz);
    let mut raw = Vec::with_capacity(1_200_000);
    if let Err(err) = decoder.read_to_end(&mut raw) {
        tracing::error!(error = %err, "failed to decompress embedded Sarasa UI SC font");
        return None;
    }
    if let Err(err) = FontRef::try_from_slice_and_index(&raw, 0) {
        tracing::error!(error = %err, "embedded Sarasa UI SC font failed ab_glyph parse");
        return None;
    }
    Some(LoadedFontFace {
        bytes: Arc::<[u8]>::from(raw),
        face_index: 0,
    })
}

fn embedded_sarasa_faces() -> &'static ResolvedCjkFaces {
    EMBEDDED_SARASA_FACES.get_or_init(|| ResolvedCjkFaces {
        regular: decompress_embedded_ttf(EMBEDDED_SARASA_REGULAR_GZ),
        bold: decompress_embedded_ttf(EMBEDDED_SARASA_SEMIBOLD_GZ),
    })
}

#[cfg(test)]
pub struct EmbeddedSarasaFonts {
    pub regular: Option<Arc<[u8]>>,
    pub semibold: Option<Arc<[u8]>>,
}

/// Decompressed bytes of the embedded `Sarasa UI SC` `(Regular, SemiBold)` subset TTFs
/// (cached once via `OnceLock`).
#[cfg(test)]
pub fn embedded_sarasa_font_bytes() -> EmbeddedSarasaFonts {
    let faces = embedded_sarasa_faces();
    EmbeddedSarasaFonts {
        regular: faces.regular.as_ref().map(|f| Arc::clone(&f.bytes)),
        semibold: faces.bold.as_ref().map(|f| Arc::clone(&f.bytes)),
    }
}

struct SystemFontCatalog {
    db: fontdb::Database,
    explicit_override: Option<ResolvedCjkFaces>,
    default_cjk_family: Option<String>,
    default_cjk: ResolvedCjkFaces,
    mono: Option<LoadedFontFace>,
    mono_bold: Option<LoadedFontFace>,
    family_cache: Mutex<HashMap<String, Option<ResolvedCjkFaces>>>,
    available_cjk_families: OnceLock<Vec<String>>,
}

/// Ordered CJK UI font fallback & recommendation chain.
/// Static single-face CJK sans-serif fonts come ahead of variable OTF-TTC fonts.
const CJK_CANDIDATES: &[&str] = &[
    "HarmonyOS Sans SC",
    "Sarasa UI SC",
    "Sarasa Gothic SC",
    "MiSans",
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

const MONO_CANDIDATES: &[&str] = &[
    "JetBrains Mono",
    "Cascadia Mono",
    "SF Mono",
    "Noto Sans Mono",
    "DejaVu Sans Mono",
];

/// Minimum file size in bytes to consider a font file a candidate for CJK glyph coverage
/// (quickly skips tiny Latin/symbol/icon fonts without reading them from disk).
const MIN_CJK_FONT_FILE_BYTES: u64 = 180_000;

fn find_clean_regular(db: &fontdb::Database, family: &str) -> Option<fontdb::ID> {
    let mut matching: Vec<(i32, fontdb::ID)> = db
        .faces()
        .filter(|face| {
            face.families
                .iter()
                .any(|(f, _)| f.eq_ignore_ascii_case(family))
        })
        .filter(|face| face.style == fontdb::Style::Normal)
        .map(|face| {
            let path_str = match &face.source {
                fontdb::Source::File(p) => p.to_string_lossy().to_ascii_lowercase(),
                _ => String::new(),
            };
            let mut score = 0;
            if face.weight == fontdb::Weight::NORMAL {
                score += 100;
            } else if face.weight == fontdb::Weight::MEDIUM {
                score += 60;
            }
            if path_str.ends_with(".ttf") {
                score += 40;
            }
            if path_str.contains("regular") {
                score += 30;
            }
            if path_str.contains("-vf") || path_str.contains("variable") {
                score -= 80;
            }
            if path_str.contains("thin")
                || path_str.contains("light")
                || path_str.contains("black")
                || path_str.contains("bold")
            {
                score -= 60;
            }
            (score, face.id)
        })
        .collect();
    matching.sort_by_key(|b| std::cmp::Reverse(b.0));
    matching.first().map(|(_, id)| *id)
}

fn bold_face_score(weight: fontdb::Weight, path_lower: &str) -> i32 {
    let mut score = 0;
    if weight == fontdb::Weight::SEMIBOLD {
        score += 110;
    } else if weight == fontdb::Weight::MEDIUM {
        score += 95;
    } else if weight == fontdb::Weight::BOLD {
        score += 75;
    }
    if path_lower.ends_with(".ttf") || path_lower.ends_with(".ttc") {
        score += 35;
    }
    if path_lower.contains("semibold") || path_lower.contains("medium") {
        score += 25;
    } else if path_lower.contains("bold") || path_lower.contains("msyhbd") {
        score += 15;
    }
    if path_lower.contains("-vf")
        || path_lower.contains("variable")
        || path_lower.contains("[wght]")
    {
        score -= 90;
    }
    if path_lower.contains("thin")
        || path_lower.contains("light")
        || path_lower.contains("black")
        || path_lower.contains("heavy")
        || path_lower.contains("extrabold")
    {
        score -= 80;
    }
    score
}

/// Select genuine SemiBold / Medium / Bold face (500..=750), preferring SemiBold (600) and
/// Medium (500) over heavy Bold (700) for cleaner CJK strokes, while avoiding variable & Black/Light faces.
fn find_clean_bold(db: &fontdb::Database, family: &str) -> Option<fontdb::ID> {
    let mut matching: Vec<(i32, fontdb::ID)> = db
        .faces()
        .filter(|face| {
            face.families
                .iter()
                .any(|(f, _)| f.eq_ignore_ascii_case(family))
        })
        .filter(|face| {
            face.style == fontdb::Style::Normal
                && face.weight.0 >= fontdb::Weight::MEDIUM.0
                && face.weight.0 <= 750
        })
        .map(|face| {
            let path_str = match &face.source {
                fontdb::Source::File(p) => p.to_string_lossy().to_ascii_lowercase(),
                _ => String::new(),
            };
            (bold_face_score(face.weight, &path_str), face.id)
        })
        .collect();
    matching.sort_by_key(|b| std::cmp::Reverse(b.0));
    matching.first().map(|(_, id)| *id)
}

fn load_face_from_db(db: &fontdb::Database, id: fontdb::ID) -> Option<LoadedFontFace> {
    db.with_face_data(id, |d, face_index| LoadedFontFace {
        bytes: Arc::<[u8]>::from(d),
        face_index,
    })
}

fn face_supports_cjk_sample(bytes: &[u8], face_index: u32) -> bool {
    let Ok(font) = FontRef::try_from_slice_and_index(bytes, face_index) else {
        return false;
    };
    // Require representative simplified Chinese characters (`中`, `掌`) to exclude pure Latin,
    // emoji, icon, and symbol fonts from the UI font picker.
    font.glyph_id('中').0 != 0 && font.glyph_id('掌').0 != 0
}

fn font_catalog() -> &'static SystemFontCatalog {
    FONT_CATALOG.get_or_init(|| {
        let explicit_bytes = std::env::var_os("ICEXIV_CRAFT_HELPER_FONT")
            .or_else(|| std::env::var_os("ICEXIV_APP_FONT"))
            .and_then(|p| std::fs::read(p).ok());
        let explicit_bold_bytes = std::env::var_os("ICEXIV_CRAFT_HELPER_BOLD_FONT")
            .or_else(|| std::env::var_os("ICEXIV_APP_BOLD_FONT"))
            .and_then(|p| std::fs::read(p).ok());

        let mut db = fontdb::Database::new();
        let explicit_override = if let Some(bytes) = explicit_bytes {
            let mut explicit_db = fontdb::Database::new();
            explicit_db.load_font_data(bytes);
            if let Some(bold_bytes) = explicit_bold_bytes {
                explicit_db.load_font_data(bold_bytes);
            }
            let cjk_match = CJK_CANDIDATES
                .iter()
                .find_map(|&name| find_clean_regular(&explicit_db, name).map(|id| (Some(name), id)))
                .or_else(|| explicit_db.faces().next().map(|f| (None, f.id)));
            let cjk_family = cjk_match.and_then(|(name, _)| name);
            let cjk_id = cjk_match.map(|(_, id)| id);
            let regular = cjk_id.and_then(|id| load_face_from_db(&explicit_db, id));
            let bold_id = cjk_family
                .and_then(|name| find_clean_bold(&explicit_db, name))
                .or_else(|| {
                    CJK_CANDIDATES
                        .iter()
                        .find_map(|name| find_clean_bold(&explicit_db, name))
                })
                .or_else(|| {
                    explicit_db
                        .faces()
                        .find(|f| f.weight.0 >= fontdb::Weight::MEDIUM.0)
                        .map(|f| f.id)
                })
                .filter(|id| Some(*id) != cjk_id);
            let bold = bold_id.and_then(|id| load_face_from_db(&explicit_db, id));
            // Also load system fonts into `db` so Settings font enumeration still works cleanly.
            db.load_system_fonts();
            Some(ResolvedCjkFaces { regular, bold })
        } else {
            db.load_system_fonts();
            None
        };

        let default_match = CJK_CANDIDATES
            .iter()
            .find_map(|&name| find_clean_regular(&db, name).map(|id| (name, id)));
        let default_cjk_family = default_match.map(|(name, _)| name.to_string());
        let default_cjk_id = default_match.map(|(_, id)| id);
        let default_regular = default_cjk_id.and_then(|id| load_face_from_db(&db, id));
        let default_bold_id = default_match
            .and_then(|(name, _)| find_clean_bold(&db, name))
            .or_else(|| {
                CJK_CANDIDATES
                    .iter()
                    .find_map(|name| find_clean_bold(&db, name))
            })
            .filter(|id| Some(*id) != default_cjk_id);
        let default_bold = default_bold_id.and_then(|id| load_face_from_db(&db, id));

        let mono_match = MONO_CANDIDATES
            .iter()
            .find_map(|&name| find_clean_regular(&db, name).map(|id| (name, id)));
        let mono_id = mono_match.map(|(_, id)| id);
        let mono = mono_id.and_then(|id| load_face_from_db(&db, id));
        let mono_bold_id = mono_match
            .and_then(|(name, _)| find_clean_bold(&db, name))
            .or_else(|| {
                MONO_CANDIDATES
                    .iter()
                    .find_map(|name| find_clean_bold(&db, name))
            })
            .filter(|id| Some(*id) != mono_id);
        let mono_bold = mono_bold_id.and_then(|id| load_face_from_db(&db, id));

        SystemFontCatalog {
            db,
            explicit_override,
            default_cjk_family,
            default_cjk: ResolvedCjkFaces {
                regular: default_regular,
                bold: default_bold,
            },
            mono,
            mono_bold,
            family_cache: Mutex::new(HashMap::new()),
            available_cjk_families: OnceLock::new(),
        }
    })
}

/// Resolve `(primary, fallback)` CJK font faces for `preferred_family`:
/// - `None` (default): embedded `Sarasa UI SC` (Regular + SemiBold) -> discovered system CJK fallback
/// - `Some("__system__")`: discovered system CJK -> embedded `Sarasa UI SC` fallback
/// - `Some("<family>")`: installed system `<family>` -> discovered system CJK fallback
///   (if `<family>` is not installed, gracefully falls back to embedded `Sarasa UI SC` -> system CJK)
fn resolve_cjk_face_stack(preferred_family: Option<&str>) -> (ResolvedCjkFaces, ResolvedCjkFaces) {
    let catalog = font_catalog();
    // Explicit env override always takes precedence when configured.
    if let Some(ref ov) = catalog.explicit_override {
        let fb = if catalog.default_cjk.regular.is_some() {
            catalog.default_cjk.clone()
        } else {
            embedded_sarasa_faces().clone()
        };
        return (ov.clone(), fb);
    }

    match UiFontChoice::from_config(preferred_family) {
        UiFontChoice::EmbeddedDefault => {
            let embedded = embedded_sarasa_faces();
            if embedded.regular.is_some() {
                (embedded.clone(), catalog.default_cjk.clone())
            } else {
                (catalog.default_cjk.clone(), ResolvedCjkFaces::default())
            }
        }
        UiFontChoice::SystemDefault => {
            let embedded = embedded_sarasa_faces();
            if catalog.default_cjk.regular.is_some() {
                (catalog.default_cjk.clone(), embedded.clone())
            } else {
                (embedded.clone(), ResolvedCjkFaces::default())
            }
        }
        UiFontChoice::SystemFamily(family) => {
            let cache_key = family.to_ascii_lowercase();
            let cached_opt = catalog
                .family_cache
                .lock()
                .ok()
                .and_then(|guard| guard.get(&cache_key).cloned());
            let resolved = match cached_opt {
                Some(hit) => hit,
                None => {
                    let found = find_clean_regular(&catalog.db, family).and_then(|reg_id| {
                        let regular = load_face_from_db(&catalog.db, reg_id)?;
                        let bold = find_clean_bold(&catalog.db, family)
                            .filter(|&id| id != reg_id)
                            .and_then(|id| load_face_from_db(&catalog.db, id));
                        Some(ResolvedCjkFaces {
                            regular: Some(regular),
                            bold,
                        })
                    });
                    if let Ok(mut guard) = catalog.family_cache.lock() {
                        guard.insert(cache_key, found.clone());
                    }
                    found
                }
            };
            if let Some(selected) = resolved {
                let fb = if catalog.default_cjk.regular.is_some() {
                    catalog.default_cjk.clone()
                } else {
                    embedded_sarasa_faces().clone()
                };
                (selected, fb)
            } else {
                // Uninstalled family safely falls back to built-in default + system CJK fallback.
                let embedded = embedded_sarasa_faces();
                if embedded.regular.is_some() {
                    (embedded.clone(), catalog.default_cjk.clone())
                } else {
                    (catalog.default_cjk.clone(), ResolvedCjkFaces::default())
                }
            }
        }
    }
}

/// Name of the system CJK font family chosen automatically when the user selects
/// `跟随系统默认` (`"__system__"`), or used as the rare-glyph fallback behind embedded `Sarasa UI SC`.
pub fn default_cjk_font_family() -> Option<&'static str> {
    font_catalog().default_cjk_family.as_deref()
}

/// Return cached, deduplicated system font families that support Simplified Chinese glyphs
/// (`中`, `掌`), sorted with recommended CJK UI families first and remaining families alphabetically.
pub fn available_system_font_families() -> &'static [String] {
    let catalog = font_catalog();
    catalog.available_cjk_families.get_or_init(|| {
        // 1. Collect one representative clean Normal-style face per unique family name.
        let mut unique_families: BTreeMap<String, String> = BTreeMap::new();
        for face in catalog.db.faces() {
            if face.style != fontdb::Style::Normal {
                continue;
            }
            for (fam, _) in &face.families {
                let trimmed = fam.trim();
                if trimmed.is_empty() || trimmed.starts_with('.') || trimmed.starts_with('@') {
                    continue;
                }
                let lower = trimmed.to_ascii_lowercase();
                if lower.contains("emoji")
                    || lower.contains("symbol")
                    || lower.contains("wingdings")
                    || lower.contains("webdings")
                    || lower.contains("dingbat")
                    || lower.contains("math")
                    || lower.contains("nerd font")
                {
                    continue;
                }
                // Skip weight-suffixed sub-family aliases (e.g. "HarmonyOS Sans SC Thin/Light/Black")
                // when the base family exists or when it's explicitly a Thin/Light/Black sub-face.
                if lower.ends_with(" thin")
                    || lower.ends_with(" light")
                    || lower.ends_with(" extralight")
                    || lower.ends_with(" ultralight")
                    || lower.ends_with(" black")
                    || lower.ends_with(" heavy")
                    || lower.ends_with(" extrabold")
                    || lower.ends_with(" semibold")
                    || lower.ends_with(" bold")
                    || lower.ends_with(" medium")
                {
                    continue;
                }
                unique_families
                    .entry(lower)
                    .or_insert_with(|| trimmed.to_string());
            }
        }

        // 2. Group candidate family checks by backing file path so each large font file is read
        //    at most once into a temporary buffer and immediately released.
        let mut file_groups: HashMap<PathBuf, Vec<(String, u32)>> = HashMap::new();
        let mut in_memory_checks: Vec<(String, fontdb::ID)> = Vec::new();
        for display_name in unique_families.values() {
            let Some(id) = find_clean_regular(&catalog.db, display_name) else {
                continue;
            };
            let Some(face) = catalog.db.face(id) else {
                continue;
            };
            match &face.source {
                fontdb::Source::File(path) => {
                    let Ok(meta) = std::fs::metadata(path) else {
                        continue;
                    };
                    if meta.len() < MIN_CJK_FONT_FILE_BYTES {
                        continue;
                    }
                    file_groups
                        .entry(path.clone())
                        .or_default()
                        .push((display_name.clone(), face.index));
                }
                fontdb::Source::Binary(_) | fontdb::Source::SharedFile(_, _) => {
                    in_memory_checks.push((display_name.clone(), id));
                }
            }
        }

        let mut supported: Vec<String> = Vec::new();
        for (path, entries) in file_groups {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            for (display_name, face_index) in entries {
                if face_supports_cjk_sample(&bytes, face_index) {
                    supported.push(display_name);
                }
            }
        }
        for (display_name, id) in in_memory_checks {
            let ok = catalog
                .db
                .with_face_data(id, face_supports_cjk_sample)
                .unwrap_or(false);
            if ok {
                supported.push(display_name);
            }
        }

        // 3. Sort: recommended CJK UI families first in priority order, then alphabetically.
        let priority_rank = |name: &str| -> usize {
            CJK_CANDIDATES
                .iter()
                .position(|&cand| cand.eq_ignore_ascii_case(name))
                .unwrap_or(usize::MAX)
        };
        supported.sort_by(|a, b| {
            priority_rank(a)
                .cmp(&priority_rank(b))
                .then_with(|| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()))
        });
        supported.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
        supported
    })
}

#[allow(dead_code)]
pub fn overlay_cjk_font_bytes() -> Option<Arc<[u8]>> {
    resolve_cjk_face_stack(None)
        .0
        .regular
        .map(|face| Arc::clone(&face.bytes))
}

/// Return primary + fallback Regular/Bold font faces for `preferred_family`
/// (`None` = built-in embedded `Sarasa UI SC` with system CJK fallback,
/// `Some("__system__")` = system default, `Some("<family>")` = installed system font),
/// preserving `.ttc` `face_index`.
pub fn overlay_font_set_for(preferred_family: Option<&str>) -> overlay::OverlayFontSet {
    let (primary, fallback) = resolve_cjk_face_stack(preferred_family);
    let fallback_regular = fallback
        .regular
        .filter(|fb| {
            primary
                .regular
                .as_ref()
                .is_none_or(|prim| !prim.same_face(fb))
        })
        .map(|f| overlay::OverlayFontFace::new(Arc::clone(&f.bytes), f.face_index));
    let fallback_bold = fallback
        .bold
        .filter(|fb| primary.bold.as_ref().is_none_or(|prim| !prim.same_face(fb)))
        .map(|f| overlay::OverlayFontFace::new(Arc::clone(&f.bytes), f.face_index));
    overlay::OverlayFontSet {
        regular: primary
            .regular
            .map(|f| overlay::OverlayFontFace::new(Arc::clone(&f.bytes), f.face_index)),
        bold: primary
            .bold
            .map(|f| overlay::OverlayFontFace::new(Arc::clone(&f.bytes), f.face_index)),
        fallback_regular,
        fallback_bold,
    }
}

/// Return Regular + SemiBold font faces + system fallback for the built-in default font choice.
#[allow(dead_code)]
pub fn overlay_font_set() -> overlay::OverlayFontSet {
    overlay_font_set_for(None)
}

/// Construct an [`overlay::OverlayRenderer`] using the resolved primary + fallback CJK fonts
/// for `preferred_family` (`None` = built-in embedded `Sarasa UI SC` + system fallback).
pub fn build_overlay_renderer_for(preferred_family: Option<&str>) -> overlay::OverlayRenderer {
    let font_set = overlay_font_set_for(preferred_family);
    if font_set.regular.is_some() || font_set.fallback_regular.is_some() {
        overlay::OverlayRenderer::with_font_set(&font_set)
    } else {
        overlay::OverlayRenderer::new_with_system_fonts()
    }
}

/// Construct an [`overlay::OverlayRenderer`] using the built-in default font set.
pub fn build_overlay_renderer() -> overlay::OverlayRenderer {
    build_overlay_renderer_for(None)
}

pub const EGUI_FONT_KEY_CJK_PRIMARY: &str = "icexiv_cjk";
pub const EGUI_FONT_KEY_CJK_FALLBACK: &str = "icexiv_cjk_fallback";
pub const EGUI_FONT_KEY_CJK_BOLD_PRIMARY: &str = "icexiv_cjk_bold";
pub const EGUI_FONT_KEY_CJK_BOLD_FALLBACK: &str = "icexiv_cjk_bold_fallback";

/// Build `egui::FontDefinitions` for `preferred_family` (`None` = built-in embedded `Sarasa UI SC`
/// followed immediately by the discovered system CJK fallback so rare characters never tofu).
pub fn build_font_definitions(preferred_family: Option<&str>) -> egui::FontDefinitions {
    let catalog = font_catalog();
    let (primary, fallback) = resolve_cjk_face_stack(preferred_family);
    let mut fonts = egui::FontDefinitions::default();

    let distinct_fb_regular = fallback.regular.as_ref().filter(|fb| {
        primary
            .regular
            .as_ref()
            .is_none_or(|prim| !prim.same_face(fb))
    });
    let distinct_fb_bold = fallback
        .bold
        .as_ref()
        .filter(|fb| primary.bold.as_ref().is_none_or(|prim| !prim.same_face(fb)));

    if let Some(ref cjk) = primary.regular {
        let mut data = egui::FontData::from_owned(cjk.bytes.to_vec());
        data.index = cjk.face_index;
        fonts
            .font_data
            .insert(EGUI_FONT_KEY_CJK_PRIMARY.to_string(), Arc::new(data));
        if let Some(prop) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
            prop.insert(0, EGUI_FONT_KEY_CJK_PRIMARY.to_string());
        }
        if let Some(mono) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
            mono.push(EGUI_FONT_KEY_CJK_PRIMARY.to_string());
        }
    }

    if let Some(fb) = distinct_fb_regular {
        let mut data = egui::FontData::from_owned(fb.bytes.to_vec());
        data.index = fb.face_index;
        fonts
            .font_data
            .insert(EGUI_FONT_KEY_CJK_FALLBACK.to_string(), Arc::new(data));
        if let Some(prop) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
            let insert_pos = usize::from(primary.regular.is_some());
            prop.insert(insert_pos, EGUI_FONT_KEY_CJK_FALLBACK.to_string());
        }
        if let Some(mono) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
            mono.push(EGUI_FONT_KEY_CJK_FALLBACK.to_string());
        }
    }

    if let Some(ref mono_face) = catalog.mono {
        let mut data = egui::FontData::from_owned(mono_face.bytes.to_vec());
        data.index = mono_face.face_index;
        fonts
            .font_data
            .insert("icexiv_mono".to_string(), Arc::new(data));
        if let Some(mono) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
            mono.insert(0, "icexiv_mono".to_string());
        }
    }

    // Register real SemiBold/Medium/Bold proportional family (`FontFamily::Name("bold")`),
    // placing the fallback bold face directly after primary bold, then falling through to
    // Proportional (primary regular -> fallback regular -> egui defaults).
    let mut bold_chain = fonts
        .families
        .get(&egui::FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();
    if let Some(ref cjk_bold) = primary.bold {
        let mut data = egui::FontData::from_owned(cjk_bold.bytes.to_vec());
        data.index = cjk_bold.face_index;
        fonts
            .font_data
            .insert(EGUI_FONT_KEY_CJK_BOLD_PRIMARY.to_string(), Arc::new(data));
        bold_chain.insert(0, EGUI_FONT_KEY_CJK_BOLD_PRIMARY.to_string());
        if let Some(fb_bold) = distinct_fb_bold {
            let mut fb_data = egui::FontData::from_owned(fb_bold.bytes.to_vec());
            fb_data.index = fb_bold.face_index;
            fonts.font_data.insert(
                EGUI_FONT_KEY_CJK_BOLD_FALLBACK.to_string(),
                Arc::new(fb_data),
            );
            bold_chain.insert(1, EGUI_FONT_KEY_CJK_BOLD_FALLBACK.to_string());
        }
    }
    fonts.families.insert(bold_family(), bold_chain);

    // Register real SemiBold/Medium/Bold monospace family (`FontFamily::Name("bold_mono")`).
    let mut bold_mono_chain = fonts
        .families
        .get(&egui::FontFamily::Monospace)
        .cloned()
        .unwrap_or_default();
    if primary.bold.is_some() {
        let insert_pos = bold_mono_chain
            .iter()
            .position(|n| n == EGUI_FONT_KEY_CJK_PRIMARY)
            .unwrap_or(bold_mono_chain.len());
        bold_mono_chain.insert(insert_pos, EGUI_FONT_KEY_CJK_BOLD_PRIMARY.to_string());
        if distinct_fb_bold.is_some() {
            bold_mono_chain.insert(insert_pos + 1, EGUI_FONT_KEY_CJK_BOLD_FALLBACK.to_string());
        }
    }
    if let Some(ref mono_bold) = catalog.mono_bold {
        let mut data = egui::FontData::from_owned(mono_bold.bytes.to_vec());
        data.index = mono_bold.face_index;
        fonts
            .font_data
            .insert("icexiv_mono_bold".to_string(), Arc::new(data));
        bold_mono_chain.insert(0, "icexiv_mono_bold".to_string());
    }
    fonts.families.insert(bold_mono_family(), bold_mono_chain);

    fonts
}

/// Install crisp CJK + monospace fonts (embedded `Sarasa UI SC` Regular + SemiBold by default,
/// or system/selected font) into `egui::Context` with immediate rare-glyph system CJK fallback,
/// preserving `.ttc` `face_index` and triggering a repaint for hot-reload.
pub fn apply_fonts(ctx: &egui::Context, preferred_family: Option<&str>) {
    ctx.set_fonts(build_font_definitions(preferred_family));
    ctx.request_repaint();
}

/// Install default system CJK + monospace fonts into `egui::Context`.
#[allow(dead_code)]
pub fn setup_fonts(ctx: &egui::Context) {
    apply_fonts(ctx, None);
}

/// Install both Light and Dark precision-instrument styles into `egui::Context`.
pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) {
    ctx.options_mut(|opts| {
        opts.fallback_theme = egui::Theme::Light;
    });
    ctx.set_style_of(egui::Theme::Light, build_style(false));
    ctx.set_style_of(egui::Theme::Dark, build_style(true));

    let pref = match mode {
        ThemeMode::Light => egui::ThemePreference::Light,
        ThemeMode::Dark => egui::ThemePreference::Dark,
        ThemeMode::System => {
            if let Ok(env_val) = std::env::var("ICEXIV_CRAFT_HELPER_SYSTEM_DARK") {
                if env_val == "1" || env_val.eq_ignore_ascii_case("true") {
                    egui::ThemePreference::Dark
                } else {
                    egui::ThemePreference::Light
                }
            } else {
                egui::ThemePreference::System
            }
        }
    };
    ctx.set_theme(pref);
}

fn build_style(dark: bool) -> egui::Style {
    let p = Palette::for_dark(dark);
    let mut style = egui::Style {
        visuals: build_visuals(p),
        ..Default::default()
    };
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.indent = 14.0;
    style.spacing.interact_size = egui::vec2(38.0, 24.0);
    style.spacing.window_margin = egui::Margin::same(12);
    style.spacing.slider_width = 140.0;
    style
}

fn build_visuals(p: Palette) -> egui::Visuals {
    let mut v = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };

    let ctrl_r = egui::CornerRadius::same(RADIUS_CONTROL);
    let card_r = egui::CornerRadius::same(RADIUS_CARD);

    v.override_text_color = Some(p.text);
    v.panel_fill = p.bg;
    v.window_fill = p.surface;
    v.faint_bg_color = p.surface_alt;
    v.extreme_bg_color = p.surface;
    v.code_bg_color = p.surface_alt;
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.winrate;
    v.error_fg_color = p.danger;
    v.window_corner_radius = card_r;
    v.window_stroke = egui::Stroke::new(1.0_f32, p.border);
    v.menu_corner_radius = ctrl_r;

    v.selection.bg_fill = p.accent_soft;
    v.selection.stroke = egui::Stroke::new(1.0_f32, p.accent);

    v.widgets.noninteractive.bg_fill = p.surface;
    v.widgets.noninteractive.weak_bg_fill = p.surface_alt;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, p.border);
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, p.text_secondary);
    v.widgets.noninteractive.corner_radius = ctrl_r;

    v.widgets.inactive.bg_fill = p.surface_alt;
    v.widgets.inactive.weak_bg_fill = p.surface_alt;
    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, p.border);
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, p.text);
    v.widgets.inactive.corner_radius = ctrl_r;

    v.widgets.hovered.bg_fill = p.surface_hover;
    v.widgets.hovered.weak_bg_fill = p.surface_hover;
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, p.border_strong);
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, p.text);
    v.widgets.hovered.corner_radius = ctrl_r;
    v.widgets.hovered.expansion = 0.0;

    v.widgets.active.bg_fill = p.accent_soft;
    v.widgets.active.weak_bg_fill = p.accent_soft;
    v.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, p.accent);
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, p.accent_text);
    v.widgets.active.corner_radius = ctrl_r;
    v.widgets.active.expansion = 0.0;

    v
}

pub fn condition_label_cn(cond: CraftCondition) -> &'static str {
    cond.name_cn()
}

pub fn condition_effect_cn(cond: CraftCondition) -> &'static str {
    match cond {
        CraftCondition::Normal => "通常状态。",
        CraftCondition::Good => "品质上升量是通常状态的1.5倍（卓越/宇宙肝武主手为1.75倍）。",
        CraftCondition::Excellent => "品质上升量是通常状态的4倍。",
        CraftCondition::Poor => "品质上升量是通常状态的一半。",
        CraftCondition::Centered => "技能成功率提高25%。",
        CraftCondition::Sturdy => "耐久消耗减半。",
        CraftCondition::Pliant => "技能的制作力消耗减半。",
        CraftCondition::Primed => "技能效果多持续2次作业时间。",
        CraftCondition::Malleable => "作业的进展推动量是通常状态的1.5倍。",
        CraftCondition::GoodOmen => "下个工次必定出现高品质状态。",
        CraftCondition::Robust => "耐久消耗减半，下个工次必定出现结实状态。",
    }
}

pub fn condition_colors(cond: CraftCondition, dark: bool) -> (egui::Color32, egui::Color32) {
    // Returns (background, foreground) meeting WCAG AA >= 4.5:1
    match cond {
        CraftCondition::Normal => {
            if dark {
                (
                    egui::Color32::from_rgb(0x23, 0x2B, 0x36),
                    egui::Color32::from_rgb(0xE6, 0xED, 0xF3),
                )
            } else {
                (
                    egui::Color32::from_rgb(0xEC, 0xF0, 0xF5),
                    egui::Color32::from_rgb(0x1F, 0x29, 0x37),
                )
            }
        }
        CraftCondition::Good => (
            egui::Color32::from_rgb(0xB9, 0x1C, 0x1C),
            egui::Color32::WHITE,
        ),
        CraftCondition::Excellent => (
            egui::Color32::from_rgb(0x7E, 0x22, 0xCE),
            egui::Color32::WHITE,
        ),
        CraftCondition::Poor => (
            egui::Color32::from_rgb(0x37, 0x41, 0x51),
            egui::Color32::WHITE,
        ),
        CraftCondition::Centered => (
            egui::Color32::from_rgb(0x9A, 0x4E, 0x05),
            egui::Color32::WHITE,
        ),
        CraftCondition::Sturdy => (
            egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
            egui::Color32::WHITE,
        ),
        CraftCondition::Pliant => (
            egui::Color32::from_rgb(0x04, 0x78, 0x57),
            egui::Color32::WHITE,
        ),
        CraftCondition::Malleable => (
            egui::Color32::from_rgb(0x0F, 0x76, 0x6E),
            egui::Color32::WHITE,
        ),
        CraftCondition::Primed => (
            egui::Color32::from_rgb(0x6D, 0x28, 0xD9),
            egui::Color32::WHITE,
        ),
        CraftCondition::GoodOmen => (
            egui::Color32::from_rgb(0xB8, 0x40, 0x06),
            egui::Color32::WHITE,
        ),
        CraftCondition::Robust => (
            egui::Color32::from_rgb(0x03, 0x69, 0xA1),
            egui::Color32::WHITE,
        ),
    }
}

pub fn condition_dot_color(cond: CraftCondition) -> egui::Color32 {
    match cond {
        CraftCondition::Normal => egui::Color32::from_rgb(0x94, 0xA3, 0xB8),
        CraftCondition::Good => egui::Color32::from_rgb(0xEF, 0x44, 0x44),
        CraftCondition::Excellent => egui::Color32::from_rgb(0xC0, 0x26, 0xD3),
        CraftCondition::Poor => egui::Color32::from_rgb(0x47, 0x55, 0x69),
        CraftCondition::Centered => egui::Color32::from_rgb(0xF5, 0x9E, 0x0B),
        CraftCondition::Sturdy => egui::Color32::from_rgb(0x3B, 0x82, 0xF6),
        CraftCondition::Pliant => egui::Color32::from_rgb(0x10, 0xB9, 0x81),
        CraftCondition::Malleable => egui::Color32::from_rgb(0x14, 0xB8, 0xA6),
        CraftCondition::Primed => egui::Color32::from_rgb(0x8B, 0x5C, 0xF6),
        CraftCondition::GoodOmen => egui::Color32::from_rgb(0xF9, 0x73, 0x16),
        CraftCondition::Robust => egui::Color32::from_rgb(0x0E, 0xA5, 0xE9),
    }
}

// --- Reusable Styled Primitives (Zero-Jitter & Anti-Vertical-Collapse) ---

pub fn card_frame(p: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.surface)
        .stroke(egui::Stroke::new(1.0_f32, p.border))
        .corner_radius(egui::CornerRadius::same(RADIUS_CARD))
        .inner_margin(egui::Margin::symmetric(14, 11))
}

pub fn alt_frame(p: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.surface_alt)
        .stroke(egui::Stroke::new(1.0_f32, p.border))
        .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(10, 7))
}

pub fn accent_frame(p: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.accent_soft)
        .stroke(egui::Stroke::new(1.0_f32, p.accent))
        .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(12, 9))
}

pub fn danger_frame(p: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.danger_soft)
        .stroke(egui::Stroke::new(1.0_f32, p.danger))
        .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(12, 8))
}

pub fn disabled_frame(p: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.disabled_bg)
        .stroke(egui::Stroke::new(1.0_f32, p.border))
        .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(12, 9))
}

/// Atomic single-line pill badge (exact measured width, never collapses vertically in wrapped rows).
pub fn pill_badge(
    ui: &mut egui::Ui,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
) -> egui::Response {
    let font_id = egui::FontId::proportional(12.0);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font_id, fg));
    let pad_x = 8.0;
    let pad_y = 3.0;
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(20.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(RADIUS_PILL), bg);
        let pos = egui::pos2(rect.min.x + pad_x, rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(pos, galley, fg);
    }
    resp
}

/// Atomic clickable color-dot legend toggle chip (used for chart auxiliary curves: 耐久%, CP%).
pub fn legend_toggle_chip(
    ui: &mut egui::Ui,
    label: &str,
    dot_color: egui::Color32,
    active: bool,
    p: Palette,
) -> egui::Response {
    let font_id = egui::FontId::proportional(12.0);
    let fg = if active { p.text } else { p.text_muted };
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, fg));
    let pad_x = 7.5;
    let pad_y = 3.0;
    let dot_d = 7.0;
    let gap = 5.0;
    let desired = egui::vec2(
        (pad_x * 2.0 + dot_d + gap + galley.size().x).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(22.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let (bg, border, dot_col) = if active {
            (
                dot_color.gamma_multiply(if p.dark { 0.22 } else { 0.14 }),
                dot_color.gamma_multiply(0.75),
                dot_color,
            )
        } else if resp.hovered() {
            (
                p.surface_hover,
                p.border_strong,
                dot_color.gamma_multiply(0.65),
            )
        } else {
            (p.surface, p.border, p.border_strong)
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_PILL),
            bg,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );
        let center = egui::pos2(rect.min.x + pad_x + dot_d * 0.5, rect.center().y);
        if active {
            ui.painter().circle_filled(center, 3.3, dot_col);
        } else {
            ui.painter()
                .circle_stroke(center, 3.0, egui::Stroke::new(1.4_f32, dot_col));
        }
        let pos = egui::pos2(
            rect.min.x + pad_x + dot_d + gap,
            rect.center().y - galley.size().y * 0.5,
        );
        ui.painter().galley(pos, galley, fg);
    }
    resp
}

/// Modern minimalist flat slider (4px rounded track, filled active segment, 14px circular thumb).
/// Supports `dimmed = true` for Auto-managed sliders that switch to manual when dragged.
#[allow(clippy::too_many_arguments)]
pub fn flat_slider(
    ui: &mut egui::Ui,
    id_salt: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f32,
    width: f32,
    dimmed: bool,
    p: Palette,
) -> egui::Response {
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(f32::EPSILON);
    let height = 22.0_f32;
    let thumb_r = 6.5_f32;
    let track_h = 4.0_f32;

    let (rect, mut resp) = ui.allocate_exact_size(
        egui::vec2(width.max(48.0), height),
        egui::Sense::click_and_drag(),
    );
    let _ = ui.make_persistent_id(("flat_slider", id_salt));
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let usable_left = rect.min.x + thumb_r + 1.0;
    let usable_right = rect.max.x - thumb_r - 1.0;
    let usable_w = (usable_right - usable_left).max(1.0);

    if (resp.dragged() || resp.clicked())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let t = ((pos.x - usable_left) / usable_w).clamp(0.0, 1.0);
        let mut next = min_v + t * span;
        if step > 0.0 {
            next = ((next - min_v) / step).round() * step + min_v;
        }
        next = next.clamp(min_v, max_v);
        if (next - *value).abs() > 1e-5 {
            *value = next;
            resp.mark_changed();
        }
    }

    if ui.is_rect_visible(rect) {
        let frac = ((*value - min_v) / span).clamp(0.0, 1.0);
        let center_y = rect.center().y;
        let track_rect = egui::Rect::from_min_max(
            egui::pos2(usable_left, center_y - track_h * 0.5),
            egui::pos2(usable_right, center_y + track_h * 0.5),
        );
        let track_bg = if p.dark {
            egui::Color32::from_rgb(0x2E, 0x38, 0x48)
        } else {
            egui::Color32::from_rgb(0xD5, 0xDD, 0xEA)
        };
        ui.painter()
            .rect_filled(track_rect, egui::CornerRadius::same(2), track_bg);

        let thumb_x = usable_left + usable_w * frac;
        let fill_col = if dimmed {
            p.border_strong
        } else {
            p.accent_solid
        };
        if thumb_x > usable_left + 0.5 {
            let filled_rect =
                egui::Rect::from_min_max(track_rect.min, egui::pos2(thumb_x, track_rect.max.y));
            ui.painter()
                .rect_filled(filled_rect, egui::CornerRadius::same(2), fill_col);
        }

        let thumb_center = egui::pos2(thumb_x, center_y);
        if resp.hovered() || resp.dragged() {
            ui.painter()
                .circle_filled(thumb_center, thumb_r + 3.0, fill_col.gamma_multiply(0.18));
        }
        if !p.dark {
            ui.painter().circle_filled(
                egui::pos2(thumb_center.x, thumb_center.y + 0.8),
                thumb_r + 0.4,
                egui::Color32::from_black_alpha(30),
            );
        }
        let thumb_fill = if p.dark {
            egui::Color32::from_rgb(0xF1, 0xF5, 0xF9)
        } else {
            egui::Color32::WHITE
        };
        let thumb_stroke = if dimmed {
            egui::Stroke::new(1.5_f32, p.border_strong)
        } else {
            egui::Stroke::new(1.6_f32, fill_col)
        };
        ui.painter()
            .circle(thumb_center, thumb_r, thumb_fill, thumb_stroke);
    }

    resp
}

/// Center balanced midpoint (`u = 0.50`, matching `DEFAULT_STEP_COST_U`).
pub const STRATEGY_CENTER_U: f32 = 0.5;
/// Magnetic detent half-width around center (`±4.5%`, i.e. `[0.455, 0.545]` snaps to `0.50`).
pub const STRATEGY_DETENT_HALF_WIDTH: f32 = 0.045;
/// Thumb circle radius for the custom painted strategy slider.
pub const STRATEGY_SLIDER_THUMB_R: f32 = 6.0;
/// Horizontal thumb margin on each side of the strategy slider track.
pub const STRATEGY_SLIDER_PAD_X: f32 = STRATEGY_SLIDER_THUMB_R + 1.5;
/// Width of the crisp vector endpoint icons (shield / lightning bolt).
pub const STRATEGY_ICON_SIZE: f32 = 13.0;

/// Semantic colors for the center-out strategy slider and its endpoint vector icons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrategySemanticColors {
    /// Active center-out track fill endpoint & thumb ring accent.
    pub accent: egui::Color32,
    /// Center-out track fill origin color near the 50% midpoint.
    pub fill_center: egui::Color32,
    /// 50% center balanced tick color.
    pub center_tick: egui::Color32,
    /// Shield icon tint beside `求稳`.
    pub safe_icon: egui::Color32,
    /// Lightning bolt icon tint beside `省步`.
    pub fast_icon: egui::Color32,
    /// True when `u` sits within the neutral balanced center band.
    pub is_balanced: bool,
}

/// Snap raw slider position `raw_u ∈ [0.0, 1.0]` to the exact 50% balanced midpoint
/// whenever within `±4.5%` (`[0.455, 0.545]`), while allowing smooth 1% dragging outside
/// the detent without sticking.
pub fn apply_strategy_center_detent(raw_u: f32) -> f32 {
    if !raw_u.is_finite() {
        return STRATEGY_CENTER_U;
    }
    let clamped = raw_u.clamp(0.0, 1.0);
    if (clamped - STRATEGY_CENTER_U).abs() <= STRATEGY_DETENT_HALF_WIDTH + 1e-6 {
        STRATEGY_CENTER_U
    } else {
        ((clamped * 100.0).round() / 100.0).clamp(0.0, 1.0)
    }
}

/// Compute center-out semantic colors for the strategy slider:
/// - Left of center (`u < 0.47`): smooth emerald green fill, ring & shield tint.
/// - At center (`0.47..=0.53`): crisp neutral brand blue ring & highlighted center tick.
/// - Right of center (`u > 0.53`): smooth warm amber -> orange -> coral red fill, ring & bolt tint.
/// - In `auto_mode`, colors are tastefully muted/desaturated while keeping hue & dot clearly legible.
pub fn strategy_semantic_colors(u: f32, auto_mode: bool, p: Palette) -> StrategySemanticColors {
    const BALANCED_HALF_BAND: f32 = 0.03;
    let u = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        STRATEGY_CENTER_U
    };

    let (
        blue,
        safe_mild,
        safe_max,
        fast_amber,
        fast_orange,
        fast_coral,
        auto_neutral,
        icon_idle,
        tick_idle,
    ) = if p.dark {
        (
            egui::Color32::from_rgb(0x60, 0xA5, 0xFA),
            egui::Color32::from_rgb(0x34, 0xD3, 0x99),
            egui::Color32::from_rgb(0x22, 0xC5, 0x5E),
            egui::Color32::from_rgb(0xFB, 0xBF, 0x24),
            egui::Color32::from_rgb(0xFB, 0x92, 0x3C),
            egui::Color32::from_rgb(0xF8, 0x71, 0x71),
            egui::Color32::from_rgb(0x64, 0x74, 0x8B),
            egui::Color32::from_rgb(0x8B, 0x97, 0xA8),
            egui::Color32::from_rgb(0x70, 0x80, 0x98),
        )
    } else {
        (
            egui::Color32::from_rgb(0x25, 0x63, 0xEB),
            egui::Color32::from_rgb(0x10, 0xB9, 0x81),
            egui::Color32::from_rgb(0x05, 0x96, 0x69),
            egui::Color32::from_rgb(0xE0, 0x8A, 0x08),
            egui::Color32::from_rgb(0xEA, 0x58, 0x0C),
            egui::Color32::from_rgb(0xDC, 0x26, 0x26),
            egui::Color32::from_rgb(0x88, 0x96, 0xAA),
            egui::Color32::from_rgb(0x64, 0x74, 0x8B),
            egui::Color32::from_rgb(0x8B, 0x99, 0xAF),
        )
    };

    let apply_auto_mute = |c: egui::Color32| {
        if auto_mode {
            lerp_color(c, auto_neutral, 0.44)
        } else {
            c
        }
    };

    if (u - STRATEGY_CENTER_U).abs() <= BALANCED_HALF_BAND {
        let accent = apply_auto_mute(blue);
        StrategySemanticColors {
            accent,
            fill_center: accent,
            center_tick: accent,
            safe_icon: icon_idle,
            fast_icon: icon_idle,
            is_balanced: true,
        }
    } else if u < STRATEGY_CENTER_U {
        let span = STRATEGY_CENTER_U - BALANCED_HALF_BAND;
        let t = ((STRATEGY_CENTER_U - BALANCED_HALF_BAND - u) / span).clamp(0.0, 1.0);
        let vivid = lerp_color(safe_mild, safe_max, t);
        let icon_mix = (0.48 + 0.52 * t) * if auto_mode { 0.62 } else { 1.0 };
        StrategySemanticColors {
            accent: apply_auto_mute(vivid),
            fill_center: apply_auto_mute(safe_mild),
            center_tick: tick_idle,
            safe_icon: lerp_color(icon_idle, vivid, icon_mix),
            fast_icon: icon_idle,
            is_balanced: false,
        }
    } else {
        let span = STRATEGY_CENTER_U - BALANCED_HALF_BAND;
        let t = ((u - (STRATEGY_CENTER_U + BALANCED_HALF_BAND)) / span).clamp(0.0, 1.0);
        let vivid = if t <= 0.5 {
            lerp_color(fast_amber, fast_orange, t * 2.0)
        } else {
            lerp_color(fast_orange, fast_coral, (t - 0.5) * 2.0)
        };
        let icon_mix = (0.48 + 0.52 * t) * if auto_mode { 0.62 } else { 1.0 };
        StrategySemanticColors {
            accent: apply_auto_mute(vivid),
            fill_center: apply_auto_mute(fast_amber),
            center_tick: tick_idle,
            safe_icon: icon_idle,
            fast_icon: lerp_color(icon_idle, vivid, icon_mix),
            is_balanced: false,
        }
    }
}

/// Crisp vector shield icon painted via `egui::Painter` beside `求稳` (zero emoji/font dependency).
pub fn draw_strategy_shield_icon(
    ui: &mut egui::Ui,
    color: egui::Color32,
    dark: bool,
    tooltip: &str,
) -> egui::Response {
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(STRATEGY_ICON_SIZE, 16.0), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let c = rect.center();
        // Strictly convex 6-point modern shield silhouette (~9px wide x 10.6px tall)
        let pts = vec![
            egui::pos2(c.x, c.y - 5.3),
            egui::pos2(c.x + 4.4, c.y - 3.7),
            egui::pos2(c.x + 4.0, c.y + 0.7),
            egui::pos2(c.x, c.y + 5.3),
            egui::pos2(c.x - 4.0, c.y + 0.7),
            egui::pos2(c.x - 4.4, c.y - 3.7),
        ];
        let soft_fill = color.gamma_multiply(if dark { 0.22 } else { 0.14 });
        ui.painter().add(egui::Shape::convex_polygon(
            pts,
            soft_fill,
            egui::Stroke::new(1.35_f32, color),
        ));
        // Subtle crisp inner checkmark conveying stability/reliability
        ui.painter().add(egui::Shape::line(
            vec![
                egui::pos2(c.x - 1.9, c.y + 0.2),
                egui::pos2(c.x - 0.3, c.y + 1.8),
                egui::pos2(c.x + 2.1, c.y - 1.3),
            ],
            egui::Stroke::new(1.25_f32, color),
        ));
    }
    resp.on_hover_text(tooltip)
}

/// Crisp vector lightning bolt icon painted via `egui::Painter` beside `省步` (zero emoji/font dependency).
pub fn draw_strategy_bolt_icon(
    ui: &mut egui::Ui,
    color: egui::Color32,
    tooltip: &str,
) -> egui::Response {
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(STRATEGY_ICON_SIZE, 16.0), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let c = rect.center();
        // Two overlapping convex shards form a razor-sharp symmetric bolt with zero concave artifact
        let upper = vec![
            egui::pos2(c.x + 1.1, c.y - 5.5),
            egui::pos2(c.x - 3.9, c.y + 0.5),
            egui::pos2(c.x + 0.6, c.y + 0.5),
        ];
        let lower = vec![
            egui::pos2(c.x - 0.6, c.y - 0.5),
            egui::pos2(c.x + 3.9, c.y - 0.5),
            egui::pos2(c.x - 1.1, c.y + 5.5),
        ];
        ui.painter().add(egui::Shape::convex_polygon(
            upper,
            color,
            egui::Stroke::NONE,
        ));
        ui.painter().add(egui::Shape::convex_polygon(
            lower,
            color,
            egui::Stroke::NONE,
        ));
    }
    resp.on_hover_text(tooltip)
}

/// Custom painted precision strategy slider with 5 subtle tick marks (prominent 50% center tick),
/// ±4.5% center magnetic detent, and center-out semantic coloring (emerald safe / blue balanced /
/// amber-to-coral fast; muted in Auto mode while preserving interactive Auto->Manual drag switching).
pub fn strategy_slider(
    ui: &mut egui::Ui,
    id_salt: &str,
    value: &mut f32,
    track_width: f32,
    auto_mode: bool,
    p: Palette,
) -> egui::Response {
    let height = 24.0_f32;
    let thumb_r = STRATEGY_SLIDER_THUMB_R;
    let track_h = 4.0_f32;
    let total_w = track_width.max(48.0) + STRATEGY_SLIDER_PAD_X * 2.0;

    let (rect, mut resp) =
        ui.allocate_exact_size(egui::vec2(total_w, height), egui::Sense::click_and_drag());
    let _ = ui.make_persistent_id(("strategy_slider", id_salt));
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let usable_left = rect.min.x + STRATEGY_SLIDER_PAD_X;
    let usable_right = rect.max.x - STRATEGY_SLIDER_PAD_X;
    let usable_w = (usable_right - usable_left).max(1.0);

    if (resp.dragged() || resp.clicked())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let raw_u = ((pos.x - usable_left) / usable_w).clamp(0.0, 1.0);
        let next = apply_strategy_center_detent(raw_u);
        if (next - *value).abs() > 1e-5 || (auto_mode && (resp.clicked() || resp.drag_started())) {
            *value = next;
            resp.mark_changed();
        }
    }

    if ui.is_rect_visible(rect) {
        let frac = value.clamp(0.0, 1.0);
        let colors = strategy_semantic_colors(frac, auto_mode, p);
        let center_y = rect.center().y;
        let center_x = usable_left + usable_w * STRATEGY_CENTER_U;
        let thumb_x = usable_left + usable_w * frac;
        let painter = ui.painter();

        // 1. Base track
        let track_rect = egui::Rect::from_min_max(
            egui::pos2(usable_left, center_y - track_h * 0.5),
            egui::pos2(usable_right, center_y + track_h * 0.5),
        );
        let track_bg = if p.dark {
            egui::Color32::from_rgb(0x2B, 0x35, 0x44)
        } else {
            egui::Color32::from_rgb(0xD8, 0xE0, 0xEC)
        };
        painter.rect_filled(track_rect, egui::CornerRadius::same(2), track_bg);

        // 2. Subtle minor tick marks at 0%, 25%, 75%, 100%
        let minor_tick_col = if p.dark {
            egui::Color32::from_rgb(0x4B, 0x59, 0x6E)
        } else {
            egui::Color32::from_rgb(0xB4, 0xC0, 0xD2)
        };
        for tick_f in [0.0_f32, 0.25, 0.75, 1.0] {
            let tx = usable_left + usable_w * tick_f;
            painter.line_segment(
                [
                    egui::pos2(tx, center_y - 4.0),
                    egui::pos2(tx, center_y + 4.0),
                ],
                egui::Stroke::new(1.1_f32, minor_tick_col),
            );
        }

        // 3. Center-out semantic fill (from 50% midpoint to thumb)
        let fill_span = (thumb_x - center_x).abs();
        if fill_span > 1.0 {
            let min_x = thumb_x.min(center_x);
            let max_x = thumb_x.max(center_x);
            let going_right = thumb_x > center_x;
            let segments = 8usize;
            let seg_w = (max_x - min_x) / segments as f32;
            for idx in 0..segments {
                let t = (idx as f32 + 0.5) / segments as f32;
                let col = if going_right {
                    lerp_color(colors.fill_center, colors.accent, t)
                } else {
                    lerp_color(colors.accent, colors.fill_center, t)
                };
                let sx0 = min_x + idx as f32 * seg_w;
                let sx1 = if idx + 1 == segments {
                    max_x
                } else {
                    sx0 + seg_w + 0.35
                };
                let seg_rect = egui::Rect::from_min_max(
                    egui::pos2(sx0, track_rect.min.y),
                    egui::pos2(sx1, track_rect.max.y),
                );
                let rounding = if idx == 0 && idx + 1 == segments {
                    egui::CornerRadius::same(2)
                } else if idx == 0 {
                    egui::CornerRadius {
                        nw: 2,
                        sw: 2,
                        ne: 0,
                        se: 0,
                    }
                } else if idx + 1 == segments {
                    egui::CornerRadius {
                        nw: 0,
                        sw: 0,
                        ne: 2,
                        se: 2,
                    }
                } else {
                    egui::CornerRadius::ZERO
                };
                painter.rect_filled(seg_rect, rounding, col);
            }
        }

        // 4. Prominent 50% center balanced tick (drawn cleanly over track so midpoint is unmistakable)
        let center_tick_rect =
            egui::Rect::from_center_size(egui::pos2(center_x, center_y), egui::vec2(1.8, 14.0));
        painter.rect_filled(
            center_tick_rect,
            egui::CornerRadius::same(1),
            colors.center_tick,
        );

        // 5. Tactile circular thumb with semantic ring accent
        let thumb_center = egui::pos2(thumb_x, center_y);
        if resp.hovered() || resp.dragged() {
            painter.circle_filled(
                thumb_center,
                thumb_r + 3.5,
                colors.accent.gamma_multiply(0.20),
            );
        }
        if !p.dark {
            painter.circle_filled(
                egui::pos2(thumb_center.x, thumb_center.y + 0.8),
                thumb_r + 0.4,
                egui::Color32::from_black_alpha(28),
            );
        }
        let thumb_fill = if auto_mode {
            if p.dark {
                egui::Color32::from_rgb(0x25, 0x2E, 0x3D)
            } else {
                egui::Color32::from_rgb(0xF1, 0xF5, 0xFA)
            }
        } else if p.dark {
            egui::Color32::from_rgb(0xF1, 0xF5, 0xF9)
        } else {
            egui::Color32::WHITE
        };
        let ring_width = if auto_mode { 1.6_f32 } else { 1.9_f32 };
        painter.circle(
            thumb_center,
            thumb_r,
            thumb_fill,
            egui::Stroke::new(ring_width, colors.accent),
        );
        if colors.is_balanced || auto_mode {
            painter.circle_filled(thumb_center, 2.1, colors.accent);
        }
    }

    resp
}

/// High-contrast square checkbox (3px corner radius, strong visible border, vector checkmark).
#[allow(dead_code)]
pub fn custom_checkbox(
    ui: &mut egui::Ui,
    checked: &mut bool,
    label: &str,
    p: Palette,
) -> egui::Response {
    custom_checkbox_ex(ui, label, checked, label, true, p)
}

/// High-contrast square checkbox with explicit `enabled` state (strictly non-interactive and
/// muted when disabled, with zero layout shift between enabled/disabled).
pub fn custom_checkbox_ex(
    ui: &mut egui::Ui,
    id_salt: &str,
    checked: &mut bool,
    label: &str,
    enabled: bool,
    p: Palette,
) -> egui::Response {
    let box_sz = 14.5_f32;
    let gap = if label.is_empty() { 0.0 } else { 6.0 };
    let font_id = egui::FontId::proportional(12.0);
    let disabled_fg = if p.dark {
        egui::Color32::from_rgb(0x63, 0x6E, 0x7E)
    } else {
        egui::Color32::from_rgb(0x9C, 0xA3, 0xAF)
    };
    let disabled_border = if p.dark {
        egui::Color32::from_rgb(0x2E, 0x36, 0x45)
    } else {
        egui::Color32::from_rgb(0xD1, 0xD5, 0xDB)
    };
    let text_col = if !enabled {
        disabled_fg
    } else if *checked {
        p.text
    } else {
        p.text_secondary
    };
    let galley = (!label.is_empty())
        .then(|| ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, text_col)));
    let label_w = galley.as_ref().map_or(0.0, |g| g.size().x.ceil());
    let total_w = box_sz + gap + label_w;
    let total_h = galley
        .as_ref()
        .map_or(box_sz, |g| g.size().y.ceil())
        .max(22.0);

    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(total_w, total_h), sense);
    let _ = ui.make_persistent_id(("custom_checkbox_ex", id_salt));
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if enabled && resp.clicked() {
        *checked = !*checked;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let box_rect = egui::Rect::from_min_size(
            egui::pos2(rect.min.x, (rect.center().y - box_sz * 0.5).round()),
            egui::vec2(box_sz, box_sz),
        );
        let (fill, stroke) = if !enabled {
            (p.disabled_bg, egui::Stroke::new(1.2_f32, disabled_border))
        } else if *checked {
            (p.accent_solid, egui::Stroke::NONE)
        } else if resp.hovered() {
            (p.surface_hover, egui::Stroke::new(1.4_f32, p.accent))
        } else {
            (p.surface, egui::Stroke::new(1.4_f32, p.border_strong))
        };
        ui.painter().rect(
            box_rect,
            egui::CornerRadius::same(3),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );
        if *checked {
            let check_col = if enabled {
                egui::Color32::WHITE
            } else {
                disabled_fg
            };
            let p0 = egui::pos2(box_rect.min.x + 3.2, box_rect.center().y + 0.3);
            let p1 = egui::pos2(box_rect.min.x + 6.0, box_rect.max.y - 3.4);
            let p2 = egui::pos2(box_rect.max.x - 3.0, box_rect.min.y + 3.8);
            ui.painter().add(egui::Shape::line(
                vec![p0, p1, p2],
                egui::Stroke::new(1.8_f32, check_col),
            ));
        }
        if let Some(g) = galley {
            ui.painter().galley(
                egui::pos2(
                    box_rect.max.x + gap,
                    (rect.center().y - g.size().y * 0.5).round(),
                ),
                g,
                text_col,
            );
        }
    }
    resp
}

/// Atomic single-line dot + text status badge.
pub fn dot_badge(
    ui: &mut egui::Ui,
    text: &str,
    dot_color: egui::Color32,
    fg: egui::Color32,
    bg: egui::Color32,
) -> egui::Response {
    let font_id = egui::FontId::proportional(12.0);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font_id, fg));
    let pad_x = 8.0;
    let pad_y = 3.0;
    let dot_d = 7.0;
    let gap = 5.0;
    let desired = egui::vec2(
        (pad_x * 2.0 + dot_d + gap + galley.size().x).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(22.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(RADIUS_PILL), bg);
        let center = egui::pos2(rect.min.x + pad_x + dot_d * 0.5, rect.center().y);
        ui.painter().circle_filled(center, 3.3, dot_color);
        let pos = egui::pos2(
            rect.min.x + pad_x + dot_d + gap,
            rect.center().y - galley.size().y * 0.5,
        );
        ui.painter().galley(pos, galley, fg);
    }
    resp
}

/// Atomic single-line monospace keycap badge.
pub fn keycap_badge(ui: &mut egui::Ui, text: &str, p: Palette, prominent: bool) -> egui::Response {
    let (bg, border, fg, font_size, pad_x, pad_y) = if prominent {
        (p.keycap_bg, p.keycap_border, p.keycap_text, 13.5, 9.0, 4.0)
    } else {
        (p.surface, p.border_strong, p.text_secondary, 12.0, 6.0, 2.5)
    };
    let font_id = if prominent {
        bold_mono_font_id(font_size)
    } else {
        egui::FontId::monospace(font_size)
    };
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font_id, fg));
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(20.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_PILL),
            bg,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );
        let pos = egui::pos2(rect.min.x + pad_x, rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(pos, galley, fg);
    }
    resp
}

/// Atomic high-contrast amber/orange-red pill indicating a recommended skill is missing from hotbars.
pub fn missing_hotbar_badge(ui: &mut egui::Ui, p: Palette, prominent: bool) -> egui::Response {
    let (bg, border, fg, font_size, pad_x, pad_y) = if prominent {
        (
            p.warning_solid,
            p.warning_border,
            egui::Color32::WHITE,
            12.5,
            8.0,
            3.5,
        )
    } else {
        (
            p.warning_bg,
            p.warning_border,
            p.warning_text,
            11.5,
            6.0,
            2.5,
        )
    };
    let font_id = if prominent {
        bold_font_id(font_size)
    } else {
        egui::FontId::proportional(font_size)
    };
    let galley = ui.fonts_mut(|f| f.layout_no_wrap("未在快捷栏".to_string(), font_id, fg));
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(20.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_PILL),
            bg,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );
        let pos = egui::pos2(rect.min.x + pad_x, rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(pos, galley, fg);
    }
    resp
}

/// Atomic 2-option segmented toggle (exact width, never wraps internally).
/// Uses restrained soft-accent selected styling so solid blue stays reserved for primary actions.
pub fn segmented_toggle_2(
    ui: &mut egui::Ui,
    id_salt: &str,
    left_label: &str,
    right_label: &str,
    left_selected: bool,
    height: f32,
    p: Palette,
) -> (egui::Response, egui::Response) {
    segmented_toggle_2_ex(
        ui,
        id_salt,
        left_label,
        right_label,
        left_selected,
        height,
        false,
        p,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn segmented_toggle_2_ex(
    ui: &mut egui::Ui,
    id_salt: &str,
    left_label: &str,
    right_label: &str,
    left_selected: bool,
    height: f32,
    dimmed: bool,
    p: Palette,
) -> (egui::Response, egui::Response) {
    let font_id = egui::FontId::proportional(12.0);
    let measure = |label: &str| -> f32 {
        ui.fonts_mut(|f| {
            f.layout_no_wrap(label.to_string(), font_id.clone(), p.text)
                .size()
                .x
        })
    };
    let seg_pad_x = 10.0;
    let gap = 2.0;
    let outer_pad = 2.0;
    let left_w = (measure(left_label) + seg_pad_x * 2.0).ceil().max(42.0);
    let right_w = (measure(right_label) + seg_pad_x * 2.0).ceil().max(42.0);
    let total_w = outer_pad * 2.0 + left_w + gap + right_w;
    let inner_h = (height - outer_pad * 2.0).max(20.0);

    let (outer_rect, _) = ui.allocate_exact_size(egui::vec2(total_w, height), egui::Sense::hover());
    if ui.is_rect_visible(outer_rect) {
        ui.painter().rect(
            outer_rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            if dimmed { p.disabled_bg } else { p.surface_alt },
            egui::Stroke::new(1.0_f32, p.border),
            egui::StrokeKind::Inside,
        );
    }

    let left_rect = egui::Rect::from_min_size(
        egui::pos2(outer_rect.min.x + outer_pad, outer_rect.min.y + outer_pad),
        egui::vec2(left_w, inner_h),
    );
    let right_rect = egui::Rect::from_min_size(
        egui::pos2(left_rect.max.x + gap, outer_rect.min.y + outer_pad),
        egui::vec2(right_w, inner_h),
    );

    let paint_seg = |ui: &mut egui::Ui, rect: egui::Rect, label: &str, active: bool, part: &str| {
        let id = ui.make_persistent_id(("seg2", id_salt, part));
        let resp = ui.interact(rect, id, egui::Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if ui.is_rect_visible(rect) {
            let (fill, stroke, text_col) = if active {
                if dimmed {
                    (
                        p.surface,
                        egui::Stroke::new(1.0_f32, p.border_strong.gamma_multiply(0.7)),
                        p.disabled_text,
                    )
                } else {
                    (
                        p.accent_soft,
                        egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.55)),
                        p.accent_text,
                    )
                }
            } else if resp.hovered() {
                (p.surface_hover, egui::Stroke::NONE, p.text)
            } else {
                (
                    egui::Color32::TRANSPARENT,
                    egui::Stroke::NONE,
                    if dimmed {
                        p.disabled_text
                    } else {
                        p.text_muted
                    },
                )
            };
            ui.painter().rect(
                rect,
                egui::CornerRadius::same(RADIUS_PILL),
                fill,
                stroke,
                egui::StrokeKind::Inside,
            );
            let galley =
                ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id.clone(), text_col));
            let pos = egui::pos2(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(pos, galley, text_col);
        }
        resp
    };

    let l = paint_seg(ui, left_rect, left_label, left_selected, "l");
    let r = paint_seg(ui, right_rect, right_label, !left_selected, "r");
    (l, r)
}

/// Atomic 3-option segmented toggle (for Light / Dark / System).
pub fn segmented_toggle_3(
    ui: &mut egui::Ui,
    id_salt: &str,
    labels: [&str; 3],
    active_idx: usize,
    height: f32,
    p: Palette,
) -> Option<usize> {
    let font_id = egui::FontId::proportional(12.0);
    let seg_pad_x = 11.0;
    let gap = 2.0;
    let outer_pad = 2.0;
    let widths: [f32; 3] = labels.map(|lbl| {
        let w = ui.fonts_mut(|f| {
            f.layout_no_wrap(lbl.to_string(), font_id.clone(), p.text)
                .size()
                .x
        });
        (w + seg_pad_x * 2.0).ceil().max(48.0)
    });
    let total_w = outer_pad * 2.0 + widths[0] + widths[1] + widths[2] + gap * 2.0;
    let inner_h = (height - outer_pad * 2.0).max(20.0);

    let (outer_rect, _) = ui.allocate_exact_size(egui::vec2(total_w, height), egui::Sense::hover());
    if ui.is_rect_visible(outer_rect) {
        ui.painter().rect(
            outer_rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            p.surface_alt,
            egui::Stroke::new(1.0_f32, p.border),
            egui::StrokeKind::Inside,
        );
    }

    let mut clicked = None;
    let mut x = outer_rect.min.x + outer_pad;
    for (idx, (lbl, &w)) in labels.iter().zip(widths.iter()).enumerate() {
        let rect = egui::Rect::from_min_size(
            egui::pos2(x, outer_rect.min.y + outer_pad),
            egui::vec2(w, inner_h),
        );
        x += w + gap;
        let id = ui.make_persistent_id(("seg3", id_salt, idx));
        let resp = ui.interact(rect, id, egui::Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            clicked = Some(idx);
        }
        if ui.is_rect_visible(rect) {
            let active = idx == active_idx;
            let (fill, stroke, text_col) = if active {
                (
                    p.accent_soft,
                    egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.55)),
                    p.accent_text,
                )
            } else if resp.hovered() {
                (p.surface_hover, egui::Stroke::NONE, p.text)
            } else {
                (egui::Color32::TRANSPARENT, egui::Stroke::NONE, p.text_muted)
            };
            ui.painter().rect(
                rect,
                egui::CornerRadius::same(RADIUS_PILL),
                fill,
                stroke,
                egui::StrokeKind::Inside,
            );
            let galley =
                ui.fonts_mut(|f| f.layout_no_wrap((*lbl).to_string(), font_id.clone(), text_col));
            let pos = egui::pos2(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(pos, galley, text_col);
        }
    }
    clicked
}

/// Crisp restrained notification red for 6px update indicator dots across light & dark themes.
pub const fn update_dot_color(p: Palette) -> egui::Color32 {
    if p.dark {
        egui::Color32::from_rgb(0xF8, 0x51, 0x49)
    } else {
        egui::Color32::from_rgb(0xDC, 0x26, 0x26)
    }
}

/// Paint a crisp 6px update red dot (r = 3px) with a 1px surface halo ring (r = 4px)
/// without allocating any layout space (strictly zero layout shift).
pub fn paint_update_red_dot(
    painter: &egui::Painter,
    center: egui::Pos2,
    halo_color: egui::Color32,
    p: Palette,
) {
    let c = egui::pos2(center.x.round(), center.y.round());
    painter.circle_filled(c, 4.0, halo_color);
    painter.circle_filled(c, 3.0, update_dot_color(p));
}

/// Atomic 4-option segmented toggle (for retention days / capacity cap in Settings).
pub fn segmented_toggle_4(
    ui: &mut egui::Ui,
    id_salt: &str,
    labels: [&str; 4],
    active_idx: usize,
    height: f32,
    p: Palette,
) -> Option<usize> {
    segmented_toggle_4_with_dots(
        ui, id_salt, labels, active_idx, [false; 4], [None; 4], height, p,
    )
}

/// Atomic N-option segmented toggle with optional top-right 6px update red dots & per-tab tooltips
/// (zero layout shift: identical dimensions whether dots are shown or hidden).
#[allow(clippy::too_many_arguments)]
pub fn segmented_toggle_with_dots<const N: usize>(
    ui: &mut egui::Ui,
    id_salt: &str,
    labels: [&str; N],
    active_idx: usize,
    dots: [bool; N],
    tooltips: [Option<&str>; N],
    height: f32,
    p: Palette,
) -> Option<usize> {
    let font_id = egui::FontId::proportional(12.0);
    let seg_pad_x = 10.0;
    let gap = 2.0;
    let outer_pad = 2.0;
    let widths: [f32; N] = labels.map(|lbl| {
        let w = ui.fonts_mut(|f| {
            f.layout_no_wrap(lbl.to_string(), font_id.clone(), p.text)
                .size()
                .x
        });
        (w + seg_pad_x * 2.0).ceil().max(48.0)
    });
    let total_w = outer_pad * 2.0 + widths.iter().sum::<f32>() + gap * (N.saturating_sub(1) as f32);
    let inner_h = (height - outer_pad * 2.0).max(20.0);

    let (outer_rect, _) = ui.allocate_exact_size(egui::vec2(total_w, height), egui::Sense::hover());
    if ui.is_rect_visible(outer_rect) {
        ui.painter().rect(
            outer_rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            p.surface_alt,
            egui::Stroke::new(1.0_f32, p.border),
            egui::StrokeKind::Inside,
        );
    }

    let mut clicked = None;
    let mut x = outer_rect.min.x + outer_pad;
    for (idx, (lbl, &w)) in labels.iter().zip(widths.iter()).enumerate() {
        let rect = egui::Rect::from_min_size(
            egui::pos2(x, outer_rect.min.y + outer_pad),
            egui::vec2(w, inner_h),
        );
        x += w + gap;
        let id = ui.make_persistent_id(("seg_n", N, id_salt, idx));
        let mut resp = ui.interact(rect, id, egui::Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if let Some(tip) = tooltips[idx] {
            resp = resp.on_hover_text(tip);
        }
        if resp.clicked() {
            clicked = Some(idx);
        }
        if ui.is_rect_visible(rect) {
            let active = idx == active_idx;
            let (fill, halo, stroke, text_col) = if active {
                (
                    p.accent_soft,
                    p.accent_soft,
                    egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.55)),
                    p.accent_text,
                )
            } else if resp.hovered() {
                (p.surface_hover, p.surface_hover, egui::Stroke::NONE, p.text)
            } else {
                (
                    egui::Color32::TRANSPARENT,
                    p.surface_alt,
                    egui::Stroke::NONE,
                    p.text_muted,
                )
            };
            ui.painter().rect(
                rect,
                egui::CornerRadius::same(RADIUS_PILL),
                fill,
                stroke,
                egui::StrokeKind::Inside,
            );
            let galley =
                ui.fonts_mut(|f| f.layout_no_wrap((*lbl).to_string(), font_id.clone(), text_col));
            let pos = egui::pos2(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(pos, galley, text_col);
            if dots[idx] {
                paint_update_red_dot(
                    ui.painter(),
                    egui::pos2(rect.max.x - 4.0, rect.min.y + 4.0),
                    halo,
                    p,
                );
            }
        }
    }
    clicked
}

/// Atomic 4-option segmented toggle with optional top-right 6px update red dots & per-tab tooltips.
#[allow(clippy::too_many_arguments)]
pub fn segmented_toggle_4_with_dots(
    ui: &mut egui::Ui,
    id_salt: &str,
    labels: [&str; 4],
    active_idx: usize,
    dots: [bool; 4],
    tooltips: [Option<&str>; 4],
    height: f32,
    p: Palette,
) -> Option<usize> {
    segmented_toggle_with_dots(ui, id_salt, labels, active_idx, dots, tooltips, height, p)
}

/// Atomic 5-option segmented toggle with optional top-right 6px update red dots & per-tab tooltips.
#[allow(clippy::too_many_arguments)]
pub fn segmented_toggle_5_with_dots(
    ui: &mut egui::Ui,
    id_salt: &str,
    labels: [&str; 5],
    active_idx: usize,
    dots: [bool; 5],
    tooltips: [Option<&str>; 5],
    height: f32,
    p: Palette,
) -> Option<usize> {
    segmented_toggle_with_dots(ui, id_salt, labels, active_idx, dots, tooltips, height, p)
}

/// Fixed-width compact numeric stepper `[-] N [+]` (`min..=max`, zero horizontal jitter
/// across 1-digit and 2-digit values).
///
/// - When `enabled == false`, the entire control renders greyed out and non-interactive.
/// - When `enabled == true`, `-` disables at `min` and `+` disables at `max`.
#[allow(clippy::too_many_arguments)]
pub fn compact_u8_stepper(
    ui: &mut egui::Ui,
    id_salt: &str,
    value: u8,
    min: u8,
    max: u8,
    enabled: bool,
    tooltip: &str,
    p: Palette,
) -> Option<u8> {
    const BTN_W: f32 = 22.0;
    const VAL_W: f32 = 26.0;
    const HEIGHT: f32 = 22.0;
    const TOTAL_W: f32 = BTN_W + VAL_W + BTN_W;

    let (outer_rect, outer_resp) =
        ui.allocate_exact_size(egui::vec2(TOTAL_W, HEIGHT), egui::Sense::hover());

    let dec_rect = egui::Rect::from_min_size(outer_rect.min, egui::vec2(BTN_W, HEIGHT));
    let val_rect = egui::Rect::from_min_size(
        egui::pos2(dec_rect.max.x, outer_rect.min.y),
        egui::vec2(VAL_W, HEIGHT),
    );
    let inc_rect = egui::Rect::from_min_size(
        egui::pos2(val_rect.max.x, outer_rect.min.y),
        egui::vec2(BTN_W, HEIGHT),
    );

    let dec_enabled = enabled && value > min;
    let inc_enabled = enabled && value < max;

    let dec_id = ui.make_persistent_id(("u8_stepper", id_salt, "dec"));
    let inc_id = ui.make_persistent_id(("u8_stepper", id_salt, "inc"));
    let dec_resp = ui.interact(
        dec_rect,
        dec_id,
        if dec_enabled {
            egui::Sense::click()
        } else {
            egui::Sense::hover()
        },
    );
    let inc_resp = ui.interact(
        inc_rect,
        inc_id,
        if inc_enabled {
            egui::Sense::click()
        } else {
            egui::Sense::hover()
        },
    );

    if (dec_enabled && dec_resp.hovered()) || (inc_enabled && inc_resp.hovered()) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let mut next = None;
    if dec_enabled && dec_resp.clicked() {
        next = Some(value.saturating_sub(1).max(min));
    } else if inc_enabled && inc_resp.clicked() {
        next = Some(value.saturating_add(1).min(max));
    }

    if ui.is_rect_visible(outer_rect) {
        let disabled_fg = if p.dark {
            egui::Color32::from_rgb(0x5A, 0x64, 0x75)
        } else {
            egui::Color32::from_rgb(0x9C, 0xA3, 0xAF)
        };
        let boundary_disabled_fg = if p.dark {
            egui::Color32::from_rgb(0x4A, 0x54, 0x64)
        } else {
            egui::Color32::from_rgb(0xB8, 0xC0, 0xCC)
        };
        let (outer_fill, outer_border, div_col) = if enabled {
            (
                if p.dark { p.surface_alt } else { p.surface },
                p.border_strong,
                p.border,
            )
        } else {
            (
                p.disabled_bg,
                if p.dark {
                    egui::Color32::from_rgb(0x2A, 0x32, 0x3F)
                } else {
                    egui::Color32::from_rgb(0xD8, 0xDE, 0xE7)
                },
                if p.dark {
                    egui::Color32::from_rgb(0x26, 0x2E, 0x3B)
                } else {
                    egui::Color32::from_rgb(0xE2, 0xE7, 0xEF)
                },
            )
        };

        // Base rounded pill container
        ui.painter().rect_filled(
            outer_rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            outer_fill,
        );

        // Hover highlights strictly inside left/right button regions
        if dec_enabled && dec_resp.hovered() {
            let r = dec_rect.shrink2(egui::vec2(1.0, 1.0));
            ui.painter().rect_filled(
                r,
                egui::CornerRadius {
                    nw: RADIUS_CONTROL.saturating_sub(1),
                    sw: RADIUS_CONTROL.saturating_sub(1),
                    ne: 0,
                    se: 0,
                },
                p.surface_hover,
            );
        }
        if inc_enabled && inc_resp.hovered() {
            let r = inc_rect.shrink2(egui::vec2(1.0, 1.0));
            ui.painter().rect_filled(
                r,
                egui::CornerRadius {
                    nw: 0,
                    sw: 0,
                    ne: RADIUS_CONTROL.saturating_sub(1),
                    se: RADIUS_CONTROL.saturating_sub(1),
                },
                p.surface_hover,
            );
        }

        // Crisp 1px internal dividers
        let y_range = (outer_rect.min.y + 3.0)..=(outer_rect.max.y - 3.0);
        ui.painter().vline(
            dec_rect.max.x,
            y_range.clone(),
            egui::Stroke::new(1.0_f32, div_col),
        );
        ui.painter()
            .vline(inc_rect.min.x, y_range, egui::Stroke::new(1.0_f32, div_col));

        // Outer border drawn cleanly on top
        ui.painter().rect_stroke(
            outer_rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            egui::Stroke::new(1.0_f32, outer_border),
            egui::StrokeKind::Inside,
        );

        // Vector `-` glyph (pixel-centered)
        let dec_col = if !enabled {
            disabled_fg
        } else if !dec_enabled {
            boundary_disabled_fg
        } else if dec_resp.hovered() {
            p.text
        } else {
            p.text_secondary
        };
        let dcy = dec_rect.center().y.round() + 0.5;
        let dcx = dec_rect.center().x.round() + 0.5;
        ui.painter().line_segment(
            [egui::pos2(dcx - 3.5, dcy), egui::pos2(dcx + 3.5, dcy)],
            egui::Stroke::new(1.5_f32, dec_col),
        );

        // Vector `+` glyph (pixel-centered)
        let inc_col = if !enabled {
            disabled_fg
        } else if !inc_enabled {
            boundary_disabled_fg
        } else if inc_resp.hovered() {
            p.text
        } else {
            p.text_secondary
        };
        let icy = inc_rect.center().y.round() + 0.5;
        let icx = inc_rect.center().x.round() + 0.5;
        ui.painter().line_segment(
            [egui::pos2(icx - 3.5, icy), egui::pos2(icx + 3.5, icy)],
            egui::Stroke::new(1.5_f32, inc_col),
        );
        ui.painter().line_segment(
            [egui::pos2(icx, icy - 3.5), egui::pos2(icx, icy + 3.5)],
            egui::Stroke::new(1.5_f32, inc_col),
        );

        // Centered monospace numeric readout
        let val_col = if enabled { p.text } else { disabled_fg };
        let val_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(value.to_string(), egui::FontId::monospace(12.0), val_col)
        });
        ui.painter().galley(
            egui::pos2(
                val_rect.center().x - val_galley.size().x * 0.5,
                (val_rect.center().y - val_galley.size().y * 0.5).round(),
            ),
            val_galley,
            val_col,
        );
    }

    if !tooltip.is_empty() {
        outer_resp.on_hover_text(tooltip);
        dec_resp.on_hover_text(tooltip);
        inc_resp.on_hover_text(tooltip);
    }

    next
}

/// Atomic single-line primary button (solid accent fill, white text).
pub fn primary_button(ui: &mut egui::Ui, label: &str, p: Palette) -> egui::Response {
    atomic_button(
        ui,
        label,
        13.0,
        p.accent_solid,
        egui::Stroke::NONE,
        egui::Color32::WHITE,
        true,
        false,
        true,
    )
}

/// Atomic single-line secondary button (surface fill, crisp 1px border).
pub fn secondary_button(ui: &mut egui::Ui, label: &str, p: Palette) -> egui::Response {
    atomic_button(
        ui,
        label,
        12.5,
        p.surface,
        egui::Stroke::new(1.0_f32, p.border),
        p.text,
        true,
        false,
        false,
    )
}

/// Atomic single-line destructive outline button (restrained red outline & text).
pub fn danger_outline_button(ui: &mut egui::Ui, label: &str, p: Palette) -> egui::Response {
    atomic_button(
        ui,
        label,
        12.5,
        p.surface,
        egui::Stroke::new(1.0_f32, p.danger.gamma_multiply(0.65)),
        p.danger,
        true,
        false,
        false,
    )
}

/// Atomic single-line solid destructive confirmation button (high-contrast danger fill).
pub fn danger_button(ui: &mut egui::Ui, label: &str, p: Palette) -> egui::Response {
    let fill = if p.dark {
        egui::Color32::from_rgb(0xB9, 0x1C, 0x1C)
    } else {
        p.danger
    };
    atomic_button(
        ui,
        label,
        12.5,
        fill,
        egui::Stroke::NONE,
        egui::Color32::WHITE,
        true,
        false,
        true,
    )
}

/// Atomic single-line compact chip button (used for filters, model badge, etc.).
pub fn chip_button(
    ui: &mut egui::Ui,
    label: &str,
    bg: egui::Color32,
    border: egui::Color32,
    fg: egui::Color32,
    mono: bool,
) -> egui::Response {
    atomic_button(
        ui,
        label,
        12.0,
        bg,
        egui::Stroke::new(1.0_f32, border),
        fg,
        true,
        mono,
        false,
    )
}

/// Atomic disabled button (non-interactive, greyed out).
pub fn disabled_button(ui: &mut egui::Ui, label: &str, p: Palette) -> egui::Response {
    atomic_button(
        ui,
        label,
        12.5,
        p.disabled_bg,
        egui::Stroke::new(1.0_f32, p.border),
        p.disabled_text,
        false,
        false,
        false,
    )
}

/// Modern minimalist pill toggle switch with optional adjacent label (zero layout jitter).
pub fn toggle_switch(
    ui: &mut egui::Ui,
    id_salt: &str,
    checked: bool,
    label: &str,
    p: Palette,
) -> egui::Response {
    let track_w = 34.0_f32;
    let track_h = 19.0_f32;
    let gap = if label.is_empty() { 0.0 } else { 7.0 };
    let font_id = egui::FontId::proportional(12.0);
    let text_col = if checked { p.text } else { p.text_secondary };
    let galley = (!label.is_empty())
        .then(|| ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, text_col)));
    let label_w = galley.as_ref().map_or(0.0, |g| g.size().x.ceil());
    let total_w = track_w + gap + label_w;
    let total_h = galley
        .as_ref()
        .map_or(track_h, |g| g.size().y.ceil())
        .max(24.0);

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(total_w, total_h), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    if ui.is_rect_visible(rect) {
        let id = ui.make_persistent_id(("toggle_switch", id_salt));
        let t = ui.ctx().animate_bool_responsive(id, checked);

        let track_rect = egui::Rect::from_min_size(
            egui::pos2(rect.min.x, rect.center().y - track_h * 0.5),
            egui::vec2(track_w, track_h),
        );
        let on_fill = if p.dark {
            egui::Color32::from_rgb(0x25, 0x63, 0xEB)
        } else {
            p.accent_solid
        };
        let off_fill = if p.dark {
            if resp.hovered() {
                egui::Color32::from_rgb(0x43, 0x51, 0x68)
            } else {
                egui::Color32::from_rgb(0x31, 0x3D, 0x4F)
            }
        } else if resp.hovered() {
            egui::Color32::from_rgb(0xAE, 0xBB, 0xD0)
        } else {
            egui::Color32::from_rgb(0xC8, 0xD2, 0xE0)
        };
        let track_fill = lerp_color(off_fill, on_fill, t);
        let track_stroke = if checked {
            egui::Stroke::NONE
        } else {
            egui::Stroke::new(1.0_f32, p.border_strong.gamma_multiply(0.55))
        };

        ui.painter().rect(
            track_rect,
            egui::CornerRadius::same(10),
            track_fill,
            track_stroke,
            egui::StrokeKind::Inside,
        );

        let thumb_r = 6.5_f32;
        let thumb_min_x = track_rect.min.x + 3.0 + thumb_r;
        let thumb_max_x = track_rect.max.x - 3.0 - thumb_r;
        let thumb_x = egui::lerp(thumb_min_x..=thumb_max_x, t);
        let thumb_center = egui::pos2(thumb_x, track_rect.center().y);
        let thumb_fill = if checked || !p.dark {
            egui::Color32::WHITE
        } else {
            egui::Color32::from_rgb(0xE2, 0xE8, 0xF0)
        };
        if !p.dark {
            ui.painter().circle_filled(
                egui::pos2(thumb_center.x, thumb_center.y + 0.6),
                thumb_r + 0.3,
                egui::Color32::from_black_alpha(26),
            );
        }
        ui.painter()
            .circle_filled(thumb_center, thumb_r, thumb_fill);

        if let Some(g) = galley {
            let pos = egui::pos2(track_rect.max.x + gap, rect.center().y - g.size().y * 0.5);
            ui.painter().galley(pos, g, text_col);
        }
    }
    resp
}

#[inline]
fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |ca: u8, cb: u8| -> u8 {
        (f32::from(ca) + (f32::from(cb) - f32::from(ca)) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    egui::Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

/// Vector icon variants painted with `egui::Painter` (zero font-glyph dependency).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarIconKind {
    SettingsGear,
    Sun,
    Moon,
}

/// Compact square vector icon button painted at an explicit `rect` (pixel-exact alignment).
pub fn sidebar_icon_button_at(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    id_salt: &str,
    kind: SidebarIconKind,
    active: bool,
    tooltip: &str,
    p: Palette,
) -> egui::Response {
    let id = ui.make_persistent_id(("sidebar_icon_btn", id_salt));
    let resp = ui.interact(rect, id, egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    if ui.is_rect_visible(rect) {
        let (bg, effective_bg, stroke, fg) = if active {
            (
                p.accent_soft,
                p.accent_soft,
                egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.55)),
                p.accent_text,
            )
        } else if resp.hovered() {
            (
                p.surface_hover,
                p.surface_hover,
                egui::Stroke::new(1.0_f32, p.border),
                p.text,
            )
        } else {
            (
                egui::Color32::TRANSPARENT,
                p.sidebar_bg,
                egui::Stroke::NONE,
                p.text_secondary,
            )
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            bg,
            stroke,
            egui::StrokeKind::Inside,
        );

        let painter = ui.painter();
        let c = rect.center();
        match kind {
            SidebarIconKind::SettingsGear => {
                // Symmetric 8-tooth gear centered strictly on `c` (outer r = 6.5px)
                for i in 0..8 {
                    let angle = (i as f32) * std::f32::consts::FRAC_PI_4;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let p0 = egui::pos2(c.x + cos_a * 4.0, c.y + sin_a * 4.0);
                    let p1 = egui::pos2(c.x + cos_a * 6.5, c.y + sin_a * 6.5);
                    painter.line_segment([p0, p1], egui::Stroke::new(1.9_f32, fg));
                }
                painter.circle_filled(c, 4.8, fg);
                painter.circle_filled(c, 2.2, effective_bg);
            }
            SidebarIconKind::Sun => {
                // Distinct solid-core sun (r = 3.0px) with 8 clearly separated outer ray dots
                // (2.0px gap between core and rays), unmistakably different from hollow SettingsGear.
                painter.circle_filled(c, 3.0, fg);
                for i in 0..8 {
                    let angle = (i as f32) * std::f32::consts::FRAC_PI_4;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let p0 = egui::pos2(c.x + cos_a * 5.0, c.y + sin_a * 5.0);
                    let p1 = egui::pos2(c.x + cos_a * 6.5, c.y + sin_a * 6.5);
                    painter.line_segment([p0, p1], egui::Stroke::new(1.6_f32, fg));
                }
            }
            SidebarIconKind::Moon => {
                // Optically balanced crescent moon whose bounding midpoint & visual centroid
                // align strictly with `c.y` (matching Gear & Sun outer diameter ~12.4px).
                let outer = egui::pos2(c.x + 1.0, c.y - 0.35);
                let cutout = egui::pos2(outer.x + 3.1, outer.y - 0.9);
                painter.circle_filled(outer, 6.2, fg);
                painter.circle_filled(cutout, 5.1, effective_bg);
            }
        }
    }

    resp.on_hover_text(tooltip)
}

#[allow(clippy::too_many_arguments)]
fn atomic_button(
    ui: &mut egui::Ui,
    label: &str,
    font_size: f32,
    fill: egui::Color32,
    stroke: egui::Stroke,
    fg: egui::Color32,
    enabled: bool,
    mono: bool,
    bold: bool,
) -> egui::Response {
    let font_id = match (mono, bold) {
        (true, true) => bold_mono_font_id(font_size),
        (true, false) => egui::FontId::monospace(font_size),
        (false, true) => bold_font_id(font_size),
        (false, false) => egui::FontId::proportional(font_size),
    };
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, fg));
    let pad_x = 11.0;
    let pad_y = 5.0;
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(26.0),
    );
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(desired, sense);
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let actual_fill = if enabled && resp.hovered() {
            egui::Color32::from_rgb(
                fill.r().saturating_sub(10),
                fill.g().saturating_sub(10),
                fill.b().saturating_sub(8),
            )
        } else {
            fill
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            actual_fill,
            stroke,
            egui::StrokeKind::Inside,
        );
        let pos = egui::pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        );
        ui.painter().galley(pos, galley, fg);
    }
    resp
}

/// Crisp flat progress bar with left label, right monospace ratio, and optional target quality tick.
pub fn metric_progress_bar(
    ui: &mut egui::Ui,
    label: &str,
    value_text: &str,
    ratio: f32,
    target_ratio: Option<f32>,
    fill_color: egui::Color32,
    p: Palette,
) {
    let frac = ratio.clamp(0.0, 1.0);
    let avail_w = ui.available_width().max(80.0);
    let (header_rect, _) = ui.allocate_exact_size(egui::vec2(avail_w, 16.0), egui::Sense::hover());
    if ui.is_rect_visible(header_rect) {
        let l_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                label.to_string(),
                egui::FontId::proportional(12.0),
                p.text_muted,
            )
        });
        let r_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                value_text.to_string(),
                egui::FontId::monospace(12.0),
                p.text,
            )
        });
        let painter = ui.painter();
        painter.galley(
            egui::pos2(
                header_rect.min.x,
                header_rect.center().y - l_galley.size().y * 0.5,
            ),
            l_galley,
            p.text_muted,
        );
        painter.galley(
            egui::pos2(
                (header_rect.max.x - r_galley.size().x).max(header_rect.min.x + 36.0),
                header_rect.center().y - r_galley.size().y * 0.5,
            ),
            r_galley,
            p.text,
        );
    }

    ui.add_space(3.0);
    let bar_h = 8.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(avail_w, bar_h), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let radius = egui::CornerRadius::same(4);
        painter.rect_filled(rect, radius, p.track_bg);
        if frac > 0.001 {
            let fill_w = (rect.width() * frac).max(6.0).min(rect.width());
            let fill_rect = egui::Rect::from_min_size(rect.min, egui::vec2(fill_w, bar_h));
            painter.rect_filled(fill_rect, radius, fill_color);
        }
        if let Some(tr) = target_ratio.filter(|&r| r > 0.0 && r < 0.999) {
            let tx = rect.left() + rect.width() * tr.clamp(0.0, 1.0);
            painter.line_segment(
                [
                    egui::pos2(tx, rect.top() - 1.5),
                    egui::pos2(tx, rect.bottom() + 1.5),
                ],
                egui::Stroke::new(1.5_f32, p.winrate),
            );
        }
    }
}

/// Borderless inline KPI block (label above monospace value, minimalist flat style, zero nested boxes).
pub fn draw_kpi_block(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    value_color: egui::Color32,
    p: Palette,
) {
    let label_font = egui::FontId::proportional(11.5);
    let value_font = bold_mono_font_id(14.5);
    let label_galley =
        ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), label_font, p.text_muted));
    let value_galley =
        ui.fonts_mut(|f| f.layout_no_wrap(value.to_string(), value_font, value_color));
    let w = label_galley.size().x.max(value_galley.size().x).ceil();
    let gap = 2.0;
    let h = (label_galley.size().y + gap + value_galley.size().y).ceil();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let val_y = rect.min.y + label_galley.size().y + gap;
        ui.painter().galley(rect.min, label_galley, p.text_muted);
        ui.painter()
            .galley(egui::pos2(rect.min.x, val_y), value_galley, value_color);
    }
}

/// Clean collapsible drawer card (default collapsed summary row, click anywhere on header to toggle).
#[allow(dead_code)]
pub fn collapsible_drawer<R>(
    ui: &mut egui::Ui,
    id_salt: &str,
    title: &str,
    summary: &str,
    default_open: bool,
    p: Palette,
    add_body: impl FnOnce(&mut egui::Ui) -> R,
) {
    let id = ui.make_persistent_id(id_salt);
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        id,
        default_open,
    );

    card_frame(p)
        .inner_margin(egui::Margin::symmetric(13, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let header_resp = ui
                .horizontal(|ui| {
                    let (caret_rect, _) =
                        ui.allocate_exact_size(egui::vec2(10.0, 12.0), egui::Sense::hover());
                    if ui.is_rect_visible(caret_rect) {
                        let c = caret_rect.center();
                        let pts = if state.is_open() {
                            vec![
                                egui::pos2(c.x - 3.5, c.y - 2.0),
                                egui::pos2(c.x + 3.5, c.y - 2.0),
                                egui::pos2(c.x, c.y + 3.0),
                            ]
                        } else {
                            vec![
                                egui::pos2(c.x - 2.0, c.y - 3.5),
                                egui::pos2(c.x + 3.0, c.y),
                                egui::pos2(c.x - 2.0, c.y + 3.5),
                            ]
                        };
                        ui.painter().add(egui::Shape::convex_polygon(
                            pts,
                            p.text_muted,
                            egui::Stroke::NONE,
                        ));
                    }
                    ui.add(
                        egui::Label::new(bold_text(title, 13.5, p.text))
                            .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    if !summary.is_empty() {
                        ui.add_space(6.0);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(summary).size(12.0).color(p.text_muted),
                            )
                            .truncate(),
                        );
                    }
                    ui.allocate_space(egui::vec2(ui.available_width().max(0.0), 16.0));
                })
                .response
                .interact(egui::Sense::click());

            if header_resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            if header_resp.clicked() {
                state.toggle(ui);
            }

            state.show_body_unindented(ui, |ui| {
                ui.add_space(7.0);
                let sep = ui
                    .allocate_exact_size(
                        egui::vec2(ui.available_width(), 1.0),
                        egui::Sense::hover(),
                    )
                    .0;
                ui.painter().hline(
                    sep.x_range(),
                    sep.center().y,
                    egui::Stroke::new(1.0_f32, p.border),
                );
                ui.add_space(8.0);
                add_body(ui);
            });
        });
}

/// WCAG 2.1 contrast ratio (`1.0..=21.0`); AA normal text requires `>= 4.5`.
#[allow(dead_code)]
pub fn wcag_contrast_ratio(fg: egui::Color32, bg: egui::Color32) -> f32 {
    fn channel_lin(c: u8) -> f32 {
        let s = f32::from(c) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    fn rel_luminance(col: egui::Color32) -> f32 {
        0.2126 * channel_lin(col.r())
            + 0.7152 * channel_lin(col.g())
            + 0.0722 * channel_lin(col.b())
    }
    let l1 = rel_luminance(fg);
    let l2 = rel_luminance(bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_and_dark_palettes_meet_wcag_aa_contrast() {
        let all_conds = CraftCondition::ALL;

        for p in [Palette::LIGHT, Palette::DARK] {
            let tag = if p.dark { "dark" } else { "light" };
            for (name, fg, bg) in [
                ("text/surface", p.text, p.surface),
                ("text_secondary/surface", p.text_secondary, p.surface),
                ("text_muted/surface", p.text_muted, p.surface),
                ("text_muted/surface_alt", p.text_muted, p.surface_alt),
                ("white/accent_solid", egui::Color32::WHITE, p.accent_solid),
                ("accent_text/accent_soft", p.accent_text, p.accent_soft),
                ("progress/progress_soft", p.progress, p.progress_soft),
                ("progress/surface", p.progress, p.surface),
                ("quality/quality_soft", p.quality, p.quality_soft),
                ("quality/surface", p.quality, p.surface),
                ("winrate/winrate_soft", p.winrate, p.winrate_soft),
                ("winrate/surface", p.winrate, p.surface),
                ("danger/danger_soft", p.danger, p.danger_soft),
                ("warning_text/warning_bg", p.warning_text, p.warning_bg),
                ("white/warning_solid", egui::Color32::WHITE, p.warning_solid),
                ("keycap_text/keycap_bg", p.keycap_text, p.keycap_bg),
                ("disabled_text/disabled_bg", p.disabled_text, p.disabled_bg),
            ] {
                let ratio = wcag_contrast_ratio(fg, bg);
                assert!(
                    ratio >= 4.5,
                    "[{tag}] {name} contrast {ratio:.2} < 4.5 (fg={fg:?}, bg={bg:?})"
                );
            }
            for cond in all_conds {
                let (bg, fg) = condition_colors(cond, p.dark);
                let ratio = wcag_contrast_ratio(fg, bg);
                assert!(
                    ratio >= 4.5,
                    "[{tag}] condition {cond:?} contrast {ratio:.2} < 4.5"
                );
            }
        }
    }

    #[test]
    fn strategy_center_detent_snaps_within_band_and_exits_smoothly() {
        // Inside ±4.5% magnetic zone ([0.455, 0.545]) snaps cleanly to exact 0.50 balanced midpoint
        for inside in [0.455_f32, 0.46, 0.48, 0.50, 0.52, 0.54, 0.545] {
            assert!(
                (apply_strategy_center_detent(inside) - STRATEGY_CENTER_U).abs() < 1e-6,
                "expected {inside} inside ±4.5% detent to snap to 0.50"
            );
        }
        // Just outside the detent band exits smoothly without sticking
        assert!((apply_strategy_center_detent(0.454) - 0.45).abs() < 1e-6);
        assert!((apply_strategy_center_detent(0.546) - 0.55).abs() < 1e-6);
        assert!((apply_strategy_center_detent(0.20) - 0.20).abs() < 1e-6);
        assert!((apply_strategy_center_detent(0.84) - 0.84).abs() < 1e-6);
        // Endpoints & edge inputs clamp cleanly
        assert!((apply_strategy_center_detent(-0.2) - 0.0).abs() < 1e-6);
        assert!((apply_strategy_center_detent(0.0) - 0.0).abs() < 1e-6);
        assert!((apply_strategy_center_detent(1.0) - 1.0).abs() < 1e-6);
        assert!((apply_strategy_center_detent(1.5) - 1.0).abs() < 1e-6);
        assert!((apply_strategy_center_detent(f32::NAN) - STRATEGY_CENTER_U).abs() < 1e-6);
    }

    #[test]
    fn strategy_semantic_colors_cover_safe_green_balanced_blue_fast_red_and_auto_muting() {
        for p in [Palette::LIGHT, Palette::DARK] {
            let tag = if p.dark { "dark" } else { "light" };

            // Safe left (u = 0.10): emerald green dominant + tinted shield icon
            let safe = strategy_semantic_colors(0.10, false, p);
            assert!(!safe.is_balanced, "[{tag}] u=0.10 must not be balanced");
            assert!(
                safe.accent.g() > safe.accent.r() && safe.accent.g() > safe.accent.b(),
                "[{tag}] safe accent must be emerald green, got {:?}",
                safe.accent
            );
            assert!(
                safe.safe_icon.g() > safe.safe_icon.r(),
                "[{tag}] safe shield icon must tint green, got {:?}",
                safe.safe_icon
            );

            // Balanced center (u = 0.50): crisp brand blue dominant + highlighted center tick
            let balanced = strategy_semantic_colors(0.50, false, p);
            assert!(balanced.is_balanced, "[{tag}] u=0.50 must be balanced");
            assert!(
                balanced.accent.b() > balanced.accent.r()
                    && balanced.accent.b() > balanced.accent.g(),
                "[{tag}] balanced accent must be brand blue, got {:?}",
                balanced.accent
            );
            assert_eq!(balanced.center_tick, balanced.accent);

            // Fast mid-right (u = 0.72): warm amber-orange (R > G > B)
            let fast_mid = strategy_semantic_colors(0.72, false, p);
            assert!(!fast_mid.is_balanced);
            assert!(
                fast_mid.accent.r() > fast_mid.accent.g()
                    && fast_mid.accent.g() > fast_mid.accent.b(),
                "[{tag}] mid-fast accent must be warm amber-orange, got {:?}",
                fast_mid.accent
            );

            // Max fast right (u = 1.00): coral red (R strongly > G) + warm-tinted bolt icon
            let fast_max = strategy_semantic_colors(1.00, false, p);
            assert!(!fast_max.is_balanced);
            assert!(
                fast_max.accent.r() > fast_max.accent.g() + 50,
                "[{tag}] max-fast accent must reach coral red, got {:?}",
                fast_max.accent
            );
            assert!(
                fast_max.accent.g() < fast_mid.accent.g(),
                "[{tag}] fast ramp must warm from amber toward coral red as u rises"
            );
            assert!(
                fast_max.fast_icon.r() > fast_max.fast_icon.b(),
                "[{tag}] fast bolt icon must tint warm coral, got {:?}",
                fast_max.fast_icon
            );

            // Auto mode desaturates/mutes accent relative to vivid Manual mode while preserving hue
            let safe_auto = strategy_semantic_colors(0.10, true, p);
            let vivid_chroma = i32::from(safe.accent.g()) - i32::from(safe.accent.r());
            let auto_chroma = i32::from(safe_auto.accent.g()) - i32::from(safe_auto.accent.r());
            assert!(
                auto_chroma > 0 && auto_chroma < vivid_chroma,
                "[{tag}] auto mode must preserve emerald hue while desaturating (vivid={vivid_chroma}, auto={auto_chroma})"
            );
        }
    }

    #[test]
    fn embedded_sarasa_ui_sc_decompresses_and_covers_ui_and_ffxiv_terms() {
        let embedded = embedded_sarasa_font_bytes();
        let reg_bytes = embedded
            .regular
            .expect("embedded Sarasa UI SC Regular must decompress");
        let bold_bytes = embedded
            .semibold
            .expect("embedded Sarasa UI SC SemiBold must decompress");
        assert!(reg_bytes.len() > 500_000);
        assert!(bold_bytes.len() > 500_000);

        let reg_font = FontRef::try_from_slice_and_index(&reg_bytes, 0)
            .expect("embedded Regular must parse with ab_glyph");
        let bold_font = FontRef::try_from_slice_and_index(&bold_bytes, 0)
            .expect("embedded SemiBold must parse with ab_glyph");

        let required_samples = [
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            "·—…×↗✓•「」（）【】±°µσΔ",
            "比尔格的祝福 崇敬 掌握 精修 阔步 改革 坯料加工 仓促 坚信 闲静 观察",
            "宇宙稳手 材料奇迹 强韧 高品质 最高品质 低品质 结实 高效 安定 长持续",
            "内置默认（Sarasa UI SC）跟随系统默认 界面缩放 外观主题 悬浮浮层",
        ];
        for sample in required_samples {
            for ch in sample.chars().filter(|c| !c.is_whitespace()) {
                assert_ne!(
                    reg_font.glyph_id(ch).0,
                    0,
                    "embedded Sarasa UI SC Regular missing glyph for '{ch}' (U+{:04X})",
                    u32::from(ch)
                );
                assert_ne!(
                    bold_font.glyph_id(ch).0,
                    0,
                    "embedded Sarasa UI SC SemiBold missing glyph for '{ch}' (U+{:04X})",
                    u32::from(ch)
                );
            }
        }
    }

    #[test]
    fn embedded_default_fallback_chains_and_linear_light_visuals() {
        // Light mode visuals must use egui default AlphaFromCoverage::Linear.
        let light_vis = build_visuals(Palette::LIGHT);
        assert_eq!(
            light_vis.text_alpha_from_coverage,
            egui::epaint::AlphaFromCoverage::Linear
        );

        // UiFontChoice parsing preserves backward compatibility.
        assert_eq!(
            UiFontChoice::from_config(None),
            UiFontChoice::EmbeddedDefault
        );
        assert_eq!(
            UiFontChoice::from_config(Some("   ")),
            UiFontChoice::EmbeddedDefault
        );
        assert_eq!(
            UiFontChoice::from_config(Some(UI_FONT_SYSTEM_DEFAULT)),
            UiFontChoice::SystemDefault
        );
        assert_eq!(
            UiFontChoice::from_config(Some("  __SYSTEM__  ")),
            UiFontChoice::SystemDefault
        );
        assert_eq!(
            UiFontChoice::from_config(Some("Microsoft YaHei")),
            UiFontChoice::SystemFamily("Microsoft YaHei")
        );

        // egui FontDefinitions puts embedded Sarasa UI SC first, followed directly by system CJK fallback.
        let defs = build_font_definitions(None);
        let prop = defs
            .families
            .get(&egui::FontFamily::Proportional)
            .expect("Proportional family");
        assert_eq!(prop[0], EGUI_FONT_KEY_CJK_PRIMARY);
        let has_sys_default = default_cjk_font_family().is_some();
        if has_sys_default {
            assert_eq!(
                prop[1], EGUI_FONT_KEY_CJK_FALLBACK,
                "system CJK fallback must sit immediately after embedded Sarasa UI SC"
            );
        }

        let bold_chain = defs.families.get(&bold_family()).expect("bold family");
        assert_eq!(bold_chain[0], EGUI_FONT_KEY_CJK_BOLD_PRIMARY);
        if defs.font_data.contains_key(EGUI_FONT_KEY_CJK_BOLD_FALLBACK) {
            assert_eq!(bold_chain[1], EGUI_FONT_KEY_CJK_BOLD_FALLBACK);
        }

        // Overlay font set uses embedded Sarasa UI SC Regular + SemiBold as primary, with system fallback.
        let embedded = embedded_sarasa_font_bytes();
        let ov_default = overlay_font_set_for(None);
        let ov_reg = ov_default
            .regular
            .as_ref()
            .expect("overlay default regular");
        let ov_bold = ov_default.bold.as_ref().expect("overlay default bold");
        assert_eq!(ov_reg.bytes.len(), embedded.regular.as_ref().unwrap().len());
        assert_eq!(
            ov_bold.bytes.len(),
            embedded.semibold.as_ref().unwrap().len()
        );
        if has_sys_default {
            assert!(
                ov_default.fallback_regular.is_some(),
                "overlay default must attach system CJK fallback behind embedded Sarasa UI SC"
            );
        }

        // System default choice ("__system__") promotes system CJK to primary when present.
        let ov_sys = overlay_font_set_for(Some(UI_FONT_SYSTEM_DEFAULT));
        if has_sys_default {
            assert!(ov_sys.regular.is_some());
            assert!(
                ov_sys.fallback_regular.is_some(),
                "system default mode keeps embedded Sarasa UI SC as fallback"
            );
        }
    }

    #[test]
    fn find_clean_bold_prefers_semibold_and_medium_over_heavy_bold() {
        let semibold_score = bold_face_score(fontdb::Weight::SEMIBOLD, "notosanssc-semibold.ttf");
        let medium_score = bold_face_score(fontdb::Weight::MEDIUM, "notosanssc-medium.ttf");
        let bold_score = bold_face_score(fontdb::Weight::BOLD, "notosanssc-bold.ttf");
        let vf_score = bold_face_score(fontdb::Weight::SEMIBOLD, "notosanssc-vf.ttf");
        assert!(
            semibold_score > medium_score && medium_score > bold_score && bold_score > vf_score,
            "expected SemiBold ({semibold_score}) > Medium ({medium_score}) > Bold ({bold_score}) > VF ({vf_score})"
        );

        // Also verify fontdb selection directly with embedded Regular (400) + SemiBold (600).
        let embedded = embedded_sarasa_font_bytes();
        let mut db = fontdb::Database::new();
        db.load_font_data(embedded.regular.expect("reg").to_vec());
        db.load_font_data(embedded.semibold.expect("semibold").to_vec());

        let reg_id =
            find_clean_regular(&db, EMBEDDED_DEFAULT_FONT_NAME).expect("regular face found");
        let bold_id =
            find_clean_bold(&db, EMBEDDED_DEFAULT_FONT_NAME).expect("semibold face found");
        assert_ne!(reg_id, bold_id);
        let bold_face = db.face(bold_id).expect("bold face metadata");
        assert_eq!(bold_face.weight, fontdb::Weight::SEMIBOLD);
    }
}
