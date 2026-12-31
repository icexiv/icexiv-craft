use std::sync::{Arc, OnceLock};

use eframe::egui;

pub const RADIUS_CARD: u8 = 8;
pub const RADIUS_CONTROL: u8 = 5;
pub const RADIUS_PILL: u8 = 4;

/// Precision-instrument color palette (WCAG AA compliant in both Light and Dark themes).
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
    pub accent_soft: egui::Color32,
    pub accent_text: egui::Color32,
    pub compare: egui::Color32,
    pub compare_soft: egui::Color32,
    pub state_bright: egui::Color32,
    pub state_bright_soft: egui::Color32,
    pub state_disabled: egui::Color32,
    pub state_disabled_soft: egui::Color32,
    pub state_unknown: egui::Color32,
    pub state_unknown_soft: egui::Color32,
    pub state_gcd: egui::Color32,
    pub plot_bg: egui::Color32,
    pub plot_grid: egui::Color32,
    pub trace_mean_v: egui::Color32,
    pub trace_p90_v: egui::Color32,
    pub trace_p10_v: egui::Color32,
    pub trace_baseline_v: egui::Color32,
    pub trace_v_ratio: egui::Color32,
    pub trace_chroma_ratio: egui::Color32,
    pub trace_p90_v_ratio: egui::Color32,
    pub trace_p90_chroma_ratio: egui::Color32,
    pub trace_baseline_chroma: egui::Color32,
    pub trace_compare: egui::Color32,
    pub crosshair: egui::Color32,
    pub keycap_bg: egui::Color32,
    pub keycap_text: egui::Color32,
    pub rec_red: egui::Color32,
    pub event_line: egui::Color32,
}

impl Palette {
    pub const LIGHT: Self = Self {
        dark: false,
        bg: egui::Color32::from_rgb(0xF4, 0xF6, 0xFA),
        sidebar_bg: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        surface: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        surface_alt: egui::Color32::from_rgb(0xF1, 0xF5, 0xF9),
        surface_hover: egui::Color32::from_rgb(0xE6, 0xEC, 0xF5),
        border: egui::Color32::from_rgb(0xD8, 0xE0, 0xEC),
        border_strong: egui::Color32::from_rgb(0xB4, 0xC1, 0xD4),
        text: egui::Color32::from_rgb(0x11, 0x18, 0x27),
        text_secondary: egui::Color32::from_rgb(0x33, 0x41, 0x55),
        text_muted: egui::Color32::from_rgb(0x52, 0x60, 0x74),
        accent: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        accent_soft: egui::Color32::from_rgb(0xEB, 0xF2, 0xFF),
        accent_text: egui::Color32::from_rgb(0x1E, 0x40, 0xAF),
        compare: egui::Color32::from_rgb(0x7C, 0x3A, 0xED),
        compare_soft: egui::Color32::from_rgb(0xF3, 0xEE, 0xFF),
        state_bright: egui::Color32::from_rgb(0x15, 0x80, 0x3D),
        state_bright_soft: egui::Color32::from_rgb(0xE7, 0xF8, 0xEE),
        state_disabled: egui::Color32::from_rgb(0xB9, 0x1C, 0x1C),
        state_disabled_soft: egui::Color32::from_rgb(0xFD, 0xEC, 0xEC),
        state_unknown: egui::Color32::from_rgb(0xB4, 0x53, 0x09),
        state_unknown_soft: egui::Color32::from_rgb(0xFE, 0xF3, 0xC7),
        state_gcd: egui::Color32::from_rgb(0x47, 0x55, 0x69),
        plot_bg: egui::Color32::from_rgb(0xFA, 0xFB, 0xFE),
        plot_grid: egui::Color32::from_rgb(0xE2, 0xE8, 0xF0),
        trace_mean_v: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        trace_p90_v: egui::Color32::from_rgb(0x08, 0x91, 0xB2),
        trace_p10_v: egui::Color32::from_rgb(0xD9, 0x77, 0x06),
        trace_baseline_v: egui::Color32::from_rgb(0x4F, 0x46, 0xE5),
        trace_v_ratio: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        trace_chroma_ratio: egui::Color32::from_rgb(0x7C, 0x3A, 0xED),
        trace_p90_v_ratio: egui::Color32::from_rgb(0x05, 0x96, 0x69),
        trace_p90_chroma_ratio: egui::Color32::from_rgb(0xDB, 0x27, 0x77),
        trace_baseline_chroma: egui::Color32::from_rgb(0xB4, 0x53, 0x09),
        trace_compare: egui::Color32::from_rgb(0x64, 0x74, 0x8B),
        crosshair: egui::Color32::from_rgb(0x33, 0x41, 0x55),
        keycap_bg: egui::Color32::from_rgb(0x1E, 0x29, 0x3B),
        keycap_text: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        rec_red: egui::Color32::from_rgb(0xDC, 0x26, 0x26),
        event_line: egui::Color32::from_rgb(0x64, 0x74, 0x8B),
    };

    pub const DARK: Self = Self {
        dark: true,
        bg: egui::Color32::from_rgb(0x0D, 0x11, 0x17),
        sidebar_bg: egui::Color32::from_rgb(0x12, 0x17, 0x1F),
        surface: egui::Color32::from_rgb(0x16, 0x1B, 0x22),
        surface_alt: egui::Color32::from_rgb(0x1E, 0x25, 0x30),
        surface_hover: egui::Color32::from_rgb(0x28, 0x31, 0x40),
        border: egui::Color32::from_rgb(0x2B, 0x34, 0x42),
        border_strong: egui::Color32::from_rgb(0x3F, 0x4C, 0x61),
        text: egui::Color32::from_rgb(0xE6, 0xED, 0xF3),
        text_secondary: egui::Color32::from_rgb(0xB8, 0xC4, 0xD2),
        text_muted: egui::Color32::from_rgb(0x94, 0xA3, 0xB8),
        accent: egui::Color32::from_rgb(0x60, 0xA5, 0xFA),
        accent_soft: egui::Color32::from_rgb(0x17, 0x2A, 0x46),
        accent_text: egui::Color32::from_rgb(0x93, 0xC5, 0xFD),
        compare: egui::Color32::from_rgb(0xC0, 0x84, 0xFC),
        compare_soft: egui::Color32::from_rgb(0x26, 0x1C, 0x42),
        state_bright: egui::Color32::from_rgb(0x4A, 0xDE, 0x80),
        state_bright_soft: egui::Color32::from_rgb(0x13, 0x2E, 0x20),
        state_disabled: egui::Color32::from_rgb(0xF8, 0x71, 0x71),
        state_disabled_soft: egui::Color32::from_rgb(0x3A, 0x18, 0x1B),
        state_unknown: egui::Color32::from_rgb(0xFB, 0xBF, 0x24),
        state_unknown_soft: egui::Color32::from_rgb(0x36, 0x25, 0x0C),
        state_gcd: egui::Color32::from_rgb(0x94, 0xA3, 0xB8),
        plot_bg: egui::Color32::from_rgb(0x10, 0x15, 0x1C),
        plot_grid: egui::Color32::from_rgb(0x24, 0x2E, 0x3C),
        trace_mean_v: egui::Color32::from_rgb(0x60, 0xA5, 0xFA),
        trace_p90_v: egui::Color32::from_rgb(0x22, 0xD3, 0xEE),
        trace_p10_v: egui::Color32::from_rgb(0xFB, 0xBF, 0x24),
        trace_baseline_v: egui::Color32::from_rgb(0xA5, 0xB4, 0xFC),
        trace_v_ratio: egui::Color32::from_rgb(0x60, 0xA5, 0xFA),
        trace_chroma_ratio: egui::Color32::from_rgb(0xC0, 0x84, 0xFC),
        trace_p90_v_ratio: egui::Color32::from_rgb(0x34, 0xD3, 0x99),
        trace_p90_chroma_ratio: egui::Color32::from_rgb(0xF4, 0x72, 0xB6),
        trace_baseline_chroma: egui::Color32::from_rgb(0xF5, 0x9E, 0x0B),
        trace_compare: egui::Color32::from_rgb(0x94, 0xA3, 0xB8),
        crosshair: egui::Color32::from_rgb(0xCB, 0xD5, 0xE1),
        keycap_bg: egui::Color32::from_rgb(0x1D, 0x4E, 0xD8),
        keycap_text: egui::Color32::from_rgb(0xFF, 0xFF, 0xFF),
        rec_red: egui::Color32::from_rgb(0xF8, 0x71, 0x71),
        event_line: egui::Color32::from_rgb(0x94, 0xA3, 0xB8),
    };

    pub const fn for_dark(dark: bool) -> Self {
        if dark { Self::DARK } else { Self::LIGHT }
    }
}

struct LoadedFontFace {
    bytes: Arc<[u8]>,
    face_index: u32,
}

struct LoadedSystemFonts {
    cjk: Option<LoadedFontFace>,
    mono: Option<LoadedFontFace>,
}

static CACHED_FONTS: OnceLock<LoadedSystemFonts> = OnceLock::new();

fn loaded_system_fonts() -> &'static LoadedSystemFonts {
    CACHED_FONTS.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();

        let find_clean_regular = |family: &str| -> Option<fontdb::ID> {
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
        };

        let cjk_candidates = [
            "HarmonyOS Sans SC",
            "Noto Sans SC",
            "Source Han Sans SC",
            "Microsoft YaHei",
            "PingFang SC",
            "WenQuanYi Micro Hei",
            "WenQuanYi Zen Hei",
            "Noto Sans CJK SC",
        ];
        let cjk = cjk_candidates
            .iter()
            .find_map(|name| find_clean_regular(name))
            .and_then(|id| {
                db.with_face_data(id, |d, face_index| LoadedFontFace {
                    bytes: Arc::<[u8]>::from(d),
                    face_index,
                })
            });

        let mono_candidates = [
            "JetBrains Mono",
            "Cascadia Mono",
            "SF Mono",
            "Noto Sans Mono",
            "DejaVu Sans Mono",
        ];
        let mono = mono_candidates
            .iter()
            .find_map(|name| find_clean_regular(name))
            .and_then(|id| {
                db.with_face_data(id, |d, face_index| LoadedFontFace {
                    bytes: Arc::<[u8]>::from(d),
                    face_index,
                })
            });

        LoadedSystemFonts { cjk, mono }
    })
}

/// Install crisp system CJK + monospace fonts into `egui::Context`.
pub fn setup_fonts(ctx: &egui::Context) {
    let loaded = loaded_system_fonts();
    let mut fonts = egui::FontDefinitions::default();

    if let Some(ref cjk) = loaded.cjk {
        let mut data = egui::FontData::from_owned(cjk.bytes.to_vec());
        data.index = cjk.face_index;
        fonts
            .font_data
            .insert("lab_cjk".to_string(), Arc::new(data));
        if let Some(prop) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
            prop.insert(0, "lab_cjk".to_string());
        }
        if let Some(mono) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
            mono.push("lab_cjk".to_string());
        }
    }

    if let Some(ref mono_face) = loaded.mono {
        let mut data = egui::FontData::from_owned(mono_face.bytes.to_vec());
        data.index = mono_face.face_index;
        fonts
            .font_data
            .insert("lab_mono".to_string(), Arc::new(data));
        if let Some(mono) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
            mono.insert(0, "lab_mono".to_string());
        }
    }

    ctx.set_fonts(fonts);
}

/// Apply Light or Dark engineering-instrument theme styling to `egui::Context`.
pub fn apply_theme(ctx: &egui::Context, dark: bool) {
    ctx.set_style_of(egui::Theme::Light, build_style(false));
    ctx.set_style_of(egui::Theme::Dark, build_style(true));
    ctx.set_theme(if dark {
        egui::ThemePreference::Dark
    } else {
        egui::ThemePreference::Light
    });
}

fn build_style(dark: bool) -> egui::Style {
    let p = Palette::for_dark(dark);
    let mut style = egui::Style {
        visuals: build_visuals(p),
        ..Default::default()
    };
    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    style.spacing.interact_size = egui::vec2(32.0, 22.0);
    style.spacing.window_margin = egui::Margin::same(10);
    style.spacing.slider_width = 110.0;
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

pub fn card_frame(p: Palette) -> egui::Frame {
    egui::Frame::new()
        .fill(p.surface)
        .stroke(egui::Stroke::new(1.0_f32, p.border))
        .corner_radius(egui::CornerRadius::same(RADIUS_CARD))
        .inner_margin(egui::Margin::symmetric(12, 9))
}

pub fn pill_badge(
    ui: &mut egui::Ui,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
) -> egui::Response {
    let font_id = egui::FontId::proportional(11.0);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font_id, fg));
    let pad_x = 6.5;
    let pad_y = 2.0;
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(18.0),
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
