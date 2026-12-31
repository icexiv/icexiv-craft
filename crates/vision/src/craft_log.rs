//! Ordinary (`RecipeNote`) & Cosmic Exploration (`WKSRecipeNotebook`) craft log window detection.
//!
//! Designed as a zero-false-positive, fail-closed, local-ROI-only detector reusable by both
//! `icexiv-craft-helper` (positive craft-end signal) and future Cosmic Exploration inter-craft
//! synchronization:
//! - Projects exact window geometry from `ADDON.DAT` `default_entries` via
//!   [`AddonGeometryProjector`], falling back to authoritative CN 7.55 ULD defaults when an
//!   `ADDON.DAT` entry has not been persisted yet.
//! - Never performs full-screen scanning; probes only 5 small micro-offsets around the prior rect.
//! - Strictly fail-closed when no CJK font is available (`shared_cjk_font().is_none()`): never
//!   degrades to pure dark-panel color heuristics.
//! - Uses two independent strict landmarks (theme-agnostic across all 8 official FFXIV themes):
//!   - **Landmark A (Primary)**: Top-left title bar L1 `D4` horizontal divider line + polarity-
//!     invariant closed-set ZNCC (`>= 0.58`, margin `>= 0.10` over confusable window titles).
//!   - **Landmark B (Fallback, executed only when Landmark A misses)**: Bottom-right
//!     `"开始制作作业"` button (`>= 0.58`, polarity-invariant button text contrast supporting both
//!     warm-gold enabled and muted-grey disabled states) corroborated by either right-column
//!     `"可制作数量"` (`>= 0.54`) or (`RecipeNote` only) `"开始简易制作作业"` (`>= 0.56`).

use std::sync::Arc;

use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use icexiv_data::dat::{AddonAnchor, AddonData, FfxivCfg};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::primitives::{TextPolarity, detect_structural_line_1d};
use crate::text_match::{
    BitmapTextFont, FontGenCache, TextForegroundCrop, TextTemplate, best_shift_zncc,
    extract_panel_text_crop, resample_bilinear,
};

/// `RecipeNote` logical base dimensions (`ui/uld/recipenotebook.uld` `N1`).
pub const RECIPE_NOTE_BASE_WIDTH: f32 = 900.0;
pub const RECIPE_NOTE_BASE_HEIGHT: f32 = 650.0;
/// `RecipeNote` ULD default position (`TopLeft`, `(3.0%, 6.0%)`).
pub const RECIPE_NOTE_ULD_DEFAULT_X_PCT: f32 = 3.0;
pub const RECIPE_NOTE_ULD_DEFAULT_Y_PCT: f32 = 6.0;

/// `WKSRecipeNotebook` logical base dimensions (`ui/uld/wksrecipenotebook.uld` `N1`).
pub const WKS_RECIPE_NOTEBOOK_BASE_WIDTH: f32 = 738.0;
pub const WKS_RECIPE_NOTEBOOK_BASE_HEIGHT: f32 = 417.0;
/// `WKSRecipeNotebook` ULD default position (`Center`, `(50.0%, 50.0%)`).
pub const WKS_RECIPE_NOTEBOOK_ULD_DEFAULT_X_PCT: f32 = 50.0;
pub const WKS_RECIPE_NOTEBOOK_ULD_DEFAULT_Y_PCT: f32 = 50.0;

/// Logical title bar height shared by `RecipeNote` and `WKSRecipeNotebook`.
pub const CRAFT_LOG_TITLE_BAR_LOGICAL_HEIGHT: f32 = 32.0;
/// Minimum projected title bar height in pixels below which ZNCC detection is skipped.
pub const CRAFT_LOG_MIN_TITLE_BAR_HEIGHT_PX: f32 = 12.0;

/// Local micro-probe offsets (in 100% logical pixels, scaled by effective UI scale).
const LOCAL_PROBES: &[(f32, f32)] = &[(0.0, 0.0), (0.0, -4.0), (0.0, 4.0), (-4.0, 0.0), (4.0, 0.0)];

/// Local top horizontal divider span `[x0, x1]` in logical coordinates.
const DIVIDER_X_RANGE_LOGICAL: (f32, f32) = (12.0, 220.0);

/// Landmark A closed-set ZNCC acceptance thresholds.
pub const CRAFT_LOG_TITLE_MIN_ZNCC: f32 = 0.58;
pub const CRAFT_LOG_TITLE_MIN_MARGIN: f32 = 0.10;

/// Landmark B start button + corroboration ZNCC thresholds.
pub const CRAFT_LOG_START_BUTTON_MIN_ZNCC: f32 = 0.58;
pub const CRAFT_LOG_CRAFTABLE_LABEL_MIN_ZNCC: f32 = 0.54;
pub const CRAFT_LOG_QUICK_SYNTH_MIN_ZNCC: f32 = 0.56;

const TEMPLATE_HEIGHT_PX: usize = 16;
const NEGATIVE_TITLE_LABELS: &[&str] =
    &["制作作业", "角色", "雇员", "当前任务", "采集笔记", "兵装库"];
const START_BUTTON_LABEL: &str = "开始制作作业";
const CRAFTABLE_LABEL: &str = "可制作数量";
const QUICK_SYNTH_BUTTON_LABEL: &str = "开始简易制作作业";

/// Which craft log window was detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CraftLogWindowKind {
    RecipeNote,
    WKSRecipeNotebook,
}

impl CraftLogWindowKind {
    /// Exact `ADDON.DAT` entry name (without the `_a` hash suffix).
    pub const fn addon_name(self) -> &'static str {
        match self {
            Self::RecipeNote => "RecipeNote",
            Self::WKSRecipeNotebook => "WKSRecipeNotebook",
        }
    }

    /// 100% logical base size `(width, height)` from CN 7.55 SqPack `.uld`.
    pub const fn base_size(self) -> (f32, f32) {
        match self {
            Self::RecipeNote => (RECIPE_NOTE_BASE_WIDTH, RECIPE_NOTE_BASE_HEIGHT),
            Self::WKSRecipeNotebook => (
                WKS_RECIPE_NOTEBOOK_BASE_WIDTH,
                WKS_RECIPE_NOTEBOOK_BASE_HEIGHT,
            ),
        }
    }

    /// ULD default `(x_pct, y_pct, anchor)` when absent from `ADDON.DAT`.
    pub const fn uld_default_layout(self) -> (f32, f32, AddonAnchor) {
        match self {
            Self::RecipeNote => (
                RECIPE_NOTE_ULD_DEFAULT_X_PCT,
                RECIPE_NOTE_ULD_DEFAULT_Y_PCT,
                AddonAnchor::TopLeft,
            ),
            Self::WKSRecipeNotebook => (
                WKS_RECIPE_NOTEBOOK_ULD_DEFAULT_X_PCT,
                WKS_RECIPE_NOTEBOOK_ULD_DEFAULT_Y_PCT,
                AddonAnchor::Center,
            ),
        }
    }

    /// Expected Chinese title text in the top-left title bar (`CN3`).
    pub const fn title_label(self) -> &'static str {
        match self {
            Self::RecipeNote => "制作笔记",
            Self::WKSRecipeNotebook => "宇宙制作笔记",
        }
    }

    /// Logical title text ROI `(x, y, w, h)`.
    pub const fn title_roi_logical(self) -> (f32, f32, f32, f32) {
        match self {
            Self::RecipeNote => (10.0, 5.0, 110.0, 32.0),
            Self::WKSRecipeNotebook => crate::cosmic_windows::WKS_NB_TITLE_ROI,
        }
    }

    /// Allowed tight foreground aspect ratio `[min_ar, max_ar]` for the title bar text.
    pub const fn title_ar_range(self) -> (f32, f32) {
        match self {
            Self::RecipeNote => (2.6, 5.4),
            Self::WKSRecipeNotebook => (4.0, 7.6),
        }
    }

    /// Logical y-coordinates of top horizontal divider lines (`x = 12..220`).
    pub const fn divider_y_candidates_logical(self) -> &'static [f32] {
        match self {
            Self::RecipeNote => &[35.0, 76.0],
            Self::WKSRecipeNotebook => &[36.0],
        }
    }

    /// Logical ROI `(x, y, w, h)` of the primary `"开始制作作业"` button.
    pub const fn start_button_roi_logical(self) -> (f32, f32, f32, f32) {
        match self {
            Self::RecipeNote => (744.0, 600.0, 140.0, 32.0),
            Self::WKSRecipeNotebook => (574.0, 353.0, 140.0, 32.0),
        }
    }

    /// Logical ROI `(x, y, w, h)` of the right-column `"可制作数量"` label.
    ///
    /// Note: on live CN 7.55 `WKSRecipeNotebook`, the right-column detail container renders
    /// `"可制作数量"` at logical `y ≈ 144..155` (between the `y = 138` section divider and
    /// `y = 176` `"素材"` header), while ULD nominal is `y = 160`; spanning `y = 141..169`
    /// cleanly covers both without touching either neighbor.
    pub const fn craftable_label_roi_logical(self) -> (f32, f32, f32, f32) {
        match self {
            Self::RecipeNote => (524.0, 194.0, 92.0, 28.0),
            Self::WKSRecipeNotebook => (350.0, 141.0, 96.0, 28.0),
        }
    }

    /// Logical ROI `(x, y, w, h)` of the `"开始简易制作作业"` button (`RecipeNote` only).
    pub const fn quick_synth_button_roi_logical(self) -> Option<(f32, f32, f32, f32)> {
        match self {
            Self::RecipeNote => Some((602.0, 604.0, 140.0, 28.0)),
            Self::WKSRecipeNotebook => None,
        }
    }
}

/// Which independent landmark confirmed the craft log window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CraftLogLandmark {
    /// Primary top-left title bar (`"制作笔记"` / `"宇宙制作笔记"` + L1 `D4` horizontal divider).
    TitleBar,
    /// Backup `"开始制作作业"` button corroborated by `"可制作数量"` or `"开始简易制作作业"`.
    StartButtonCorroborated,
}

/// Source of the projected prior window rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CraftLogRectSource {
    /// Projected from persisted `ADDON.DAT` `default_entries`.
    AddonDat,
    /// Projected from CN 7.55 ULD default anchor/position because `ADDON.DAT` lacks the entry.
    UldDefault,
}

/// Positive craft log window detection output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CraftLogDetection {
    pub kind: CraftLogWindowKind,
    pub rect: PixelRect,
    pub landmark: CraftLogLandmark,
    pub score: f32,
    pub source: CraftLogRectSource,
    /// Negative-vocabulary separation margin (`target_zncc - best_negative_zncc`), for `WindowArbiter`.
    #[serde(default)]
    pub negative_margin: f32,
    /// Structural divider/landmark support score (`0.0..=1.0`), for `WindowArbiter`.
    #[serde(default)]
    pub structure_score: f32,
}

struct CraftLogTemplates {
    recipe_note_title: TextTemplate,
    wks_title: TextTemplate,
    negative_titles: Vec<TextTemplate>,
    start_button: TextTemplate,
    craftable_label: TextTemplate,
    quick_synth_button: TextTemplate,
}

impl CraftLogTemplates {
    fn build(font: &dyn BitmapTextFont) -> Option<Self> {
        let recipe_note_title = TextTemplate::rasterize(
            font,
            CraftLogWindowKind::RecipeNote.title_label(),
            TEMPLATE_HEIGHT_PX,
        )?;
        let wks_title = TextTemplate::rasterize(
            font,
            CraftLogWindowKind::WKSRecipeNotebook.title_label(),
            TEMPLATE_HEIGHT_PX,
        )?;
        let mut negative_titles = Vec::with_capacity(NEGATIVE_TITLE_LABELS.len());
        for &label in NEGATIVE_TITLE_LABELS {
            negative_titles.push(TextTemplate::rasterize(font, label, TEMPLATE_HEIGHT_PX)?);
        }
        let start_button = TextTemplate::rasterize(font, START_BUTTON_LABEL, TEMPLATE_HEIGHT_PX)?;
        let craftable_label = TextTemplate::rasterize(font, CRAFTABLE_LABEL, TEMPLATE_HEIGHT_PX)?;
        let quick_synth_button =
            TextTemplate::rasterize(font, QUICK_SYNTH_BUTTON_LABEL, TEMPLATE_HEIGHT_PX)?;

        Some(Self {
            recipe_note_title,
            wks_title,
            negative_titles,
            start_button,
            craftable_label,
            quick_synth_button,
        })
    }

    fn title_for(&self, kind: CraftLogWindowKind) -> &TextTemplate {
        match kind {
            CraftLogWindowKind::RecipeNote => &self.recipe_note_title,
            CraftLogWindowKind::WKSRecipeNotebook => &self.wks_title,
        }
    }

    fn opposite_title_for(&self, kind: CraftLogWindowKind) -> &TextTemplate {
        match kind {
            CraftLogWindowKind::RecipeNote => &self.wks_title,
            CraftLogWindowKind::WKSRecipeNotebook => &self.recipe_note_title,
        }
    }
}

static SHARED_CRAFT_LOG_TEMPLATES: FontGenCache<CraftLogTemplates> = FontGenCache::new();

fn shared_templates() -> Option<Arc<CraftLogTemplates>> {
    SHARED_CRAFT_LOG_TEMPLATES.get_or_build(CraftLogTemplates::build)
}

/// Reusable, local-ROI-only detector for `RecipeNote` and `WKSRecipeNotebook` (all 8 themes).
#[derive(Debug, Clone)]
pub struct CraftLogReader {
    addon: AddonData,
    cfg: FfxivCfg,
    calibration: GeometryCalibration,
    buffer_to_game_scale: f32,
    text_polarity: TextPolarity,
}

impl Default for CraftLogReader {
    fn default() -> Self {
        Self {
            addon: AddonData::default(),
            cfg: FfxivCfg::default(),
            calibration: GeometryCalibration::default(),
            buffer_to_game_scale: 1.0,
            text_polarity: TextPolarity::AutoBlind,
        }
    }
}

impl CraftLogReader {
    pub fn new(
        addon: AddonData,
        cfg: FfxivCfg,
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) -> Self {
        let text_polarity = TextPolarity::from_cfg_optional(&cfg);
        Self {
            addon,
            cfg,
            calibration,
            buffer_to_game_scale: sanitize_scale(buffer_to_game_scale),
            text_polarity,
        }
    }

    pub fn with_text_polarity(mut self, polarity: TextPolarity) -> Self {
        self.text_polarity = polarity;
        self
    }

    pub fn set_text_polarity(&mut self, polarity: TextPolarity) {
        self.text_polarity = polarity;
    }

    pub const fn text_polarity(&self) -> TextPolarity {
        self.text_polarity
    }

    pub fn from_profile_snapshot(
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) -> Self {
        Self::new(
            snapshot.addon.clone(),
            snapshot.cfg.clone(),
            calibration,
            buffer_to_game_scale,
        )
    }

    pub fn update_from_snapshot(
        &mut self,
        snapshot: &FfxivProfileSnapshot,
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) {
        self.addon = snapshot.addon.clone();
        self.cfg = snapshot.cfg.clone();
        self.calibration = calibration;
        self.buffer_to_game_scale = sanitize_scale(buffer_to_game_scale);
        self.text_polarity = TextPolarity::from_cfg_optional(&self.cfg);
    }

    pub fn update_addon_and_cfg(&mut self, addon: AddonData, cfg: FfxivCfg) {
        self.text_polarity = TextPolarity::from_cfg_optional(&cfg);
        self.addon = addon;
        self.cfg = cfg;
    }

    pub fn set_calibration(&mut self, calibration: GeometryCalibration) {
        self.calibration = calibration;
    }

    pub fn set_buffer_to_game_scale(&mut self, buffer_to_game_scale: f32) {
        self.buffer_to_game_scale = sanitize_scale(buffer_to_game_scale);
    }

    /// Project the expected pixel rectangle, geometry source (`AddonDat` or `UldDefault`),
    /// and effective UI pixel scale for `kind` inside a `(frame_w, frame_h)` frame.
    pub fn project_window_rect(
        &self,
        kind: CraftLogWindowKind,
        frame_w: u32,
        frame_h: u32,
    ) -> Option<(PixelRect, CraftLogRectSource, f32)> {
        if frame_w == 0 || frame_h == 0 {
            return None;
        }
        let projector = AddonGeometryProjector::new(
            &self.addon,
            &self.cfg,
            (frame_w, frame_h),
            self.calibration,
        )
        .with_buffer_to_game_scale(self.buffer_to_game_scale);

        let (base_w, base_h) = kind.base_size();
        let (raw_rect, source, eff_scale) =
            if let Some(entry) = self.addon.get_by_name(kind.addon_name()) {
                let entry_w = if entry.width > 0 {
                    f32::from(entry.width)
                } else {
                    base_w
                };
                let entry_h = if entry.height > 0 {
                    f32::from(entry.height)
                } else {
                    base_h
                };
                let rect = projector.project_rect_with_scale(
                    entry_w,
                    entry_h,
                    entry.x_pct,
                    entry.y_pct,
                    entry.anchor.offset_factors(),
                    entry.scale,
                    self.buffer_to_game_scale,
                );
                let scale = projector.effective_entry_scale(entry);
                (rect, CraftLogRectSource::AddonDat, scale)
            } else {
                let (x_pct, y_pct, anchor) = kind.uld_default_layout();
                let addon_scale = self.cfg.ui_base_scale_factor();
                let rect = projector.project_rect_with_scale(
                    base_w,
                    base_h,
                    x_pct,
                    y_pct,
                    anchor.offset_factors(),
                    addon_scale,
                    self.buffer_to_game_scale,
                );
                let scale = (addon_scale
                    * projector.effective_ui_high_scale()
                    * projector.buffer_to_game_scale()
                    * self.calibration.eff_scale)
                    .max(0.1);
                (rect, CraftLogRectSource::UldDefault, scale)
            };

        let clamped = clamp_window_rect_to_frame(raw_rect, frame_w, frame_h)?;
        Some((clamped, source, eff_scale))
    }

    /// Detect whether `kind` (`RecipeNote` or `WKSRecipeNotebook`) is currently open in `frame`.
    ///
    /// Strictly fail-closed: returns `None` immediately when native CJK font is unavailable
    /// or when the projected title bar height is `< 12px`.
    pub fn detect_kind(
        &self,
        frame: &RgbaImage,
        kind: CraftLogWindowKind,
    ) -> Option<CraftLogDetection> {
        let templates = shared_templates()?;
        self.detect_kind_with_templates(frame, kind, templates.as_ref())
    }

    /// Detect whether either `RecipeNote` or `WKSRecipeNotebook` is open (checked in order).
    pub fn detect_open(&self, frame: &RgbaImage) -> Option<CraftLogDetection> {
        if let Some(det) = self.detect_kind(frame, CraftLogWindowKind::RecipeNote) {
            return Some(det);
        }
        self.detect_kind(frame, CraftLogWindowKind::WKSRecipeNotebook)
    }

    /// Detect `kind` using an explicit optional font (returns `None` fail-closed when `font` is `None`).
    pub fn detect_kind_with_font(
        &self,
        frame: &RgbaImage,
        kind: CraftLogWindowKind,
        font: Option<&dyn BitmapTextFont>,
    ) -> Option<CraftLogDetection> {
        let font = font?;
        let templates = CraftLogTemplates::build(font)?;
        self.detect_kind_with_templates(frame, kind, &templates)
    }

    fn detect_kind_with_templates(
        &self,
        frame: &RgbaImage,
        kind: CraftLogWindowKind,
        templates: &CraftLogTemplates,
    ) -> Option<CraftLogDetection> {
        let (frame_w, frame_h) = frame.dimensions();
        let (prior_rect, source, eff_scale) = self.project_window_rect(kind, frame_w, frame_h)?;

        // Skip matching when projected title bar height < 12px to prevent tiny-font ZNCC noise.
        if CRAFT_LOG_TITLE_BAR_LOGICAL_HEIGHT * eff_scale < CRAFT_LOG_MIN_TITLE_BAR_HEIGHT_PX {
            return None;
        }

        // Landmark A (primary): try all 5 micro-probes first.
        for &(dx_l, dy_l) in LOCAL_PROBES {
            let ox = prior_rect.x + dx_l * eff_scale;
            let oy = prior_rect.y + dy_l * eff_scale;
            if let Some((score, neg_margin, struct_sc)) = verify_landmark_a(
                frame,
                kind,
                ox,
                oy,
                eff_scale,
                templates,
                self.text_polarity,
            ) {
                let shifted = PixelRect::new(ox, oy, prior_rect.width, prior_rect.height)
                    .clamp_to_frame(frame_w, frame_h);
                return Some(CraftLogDetection {
                    kind,
                    rect: shifted,
                    landmark: CraftLogLandmark::TitleBar,
                    score,
                    source,
                    negative_margin: neg_margin,
                    structure_score: struct_sc,
                });
            }
        }

        // Landmark B (backup): executed ONLY when Landmark A misses across all probes.
        for &(dx_l, dy_l) in LOCAL_PROBES {
            let ox = prior_rect.x + dx_l * eff_scale;
            let oy = prior_rect.y + dy_l * eff_scale;
            if let Some(score) = verify_landmark_b(
                frame,
                kind,
                ox,
                oy,
                eff_scale,
                templates,
                self.text_polarity,
            ) {
                let shifted = PixelRect::new(ox, oy, prior_rect.width, prior_rect.height)
                    .clamp_to_frame(frame_w, frame_h);
                return Some(CraftLogDetection {
                    kind,
                    rect: shifted,
                    landmark: CraftLogLandmark::StartButtonCorroborated,
                    score,
                    source,
                    negative_margin: (score - 0.35).clamp(0.0, 1.0),
                    structure_score: 0.75,
                });
            }
        }

        None
    }
}

fn sanitize_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// FFXIV viewport clamping: keeps a window flush inside the frame without shrinking it when
/// `width <= fw && height <= fh`, then clamps to `[0, fw] × [0, fh]`.
fn clamp_window_rect_to_frame(
    mut rect: PixelRect,
    frame_w: u32,
    frame_h: u32,
) -> Option<PixelRect> {
    if frame_w == 0 || frame_h == 0 || rect.width <= 0.0 || rect.height <= 0.0 {
        return None;
    }
    let fw = frame_w as f32;
    let fh = frame_h as f32;
    if rect.x < 0.0 {
        rect.x = 0.0;
    }
    if rect.y < 0.0 {
        rect.y = 0.0;
    }
    if rect.width <= fw && rect.x + rect.width > fw {
        rect.x = (fw - rect.width).max(0.0);
    }
    if rect.height <= fh && rect.y + rect.height > fh {
        rect.y = (fh - rect.height).max(0.0);
    }
    let clamped = rect.clamp_to_frame(frame_w, frame_h);
    (clamped.width >= 1.0 && clamped.height >= 1.0).then_some(clamped)
}

fn verify_landmark_a(
    frame: &RgbaImage,
    kind: CraftLogWindowKind,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    templates: &CraftLogTemplates,
    polarity: TextPolarity,
) -> Option<(f32, f32, f32)> {
    // 1. Polarity-invariant L1 D4 top horizontal structural divider check (all 8 themes).
    let struct_score = verify_top_horizontal_divider(frame, kind, origin_x, origin_y, eff_scale)?;

    // 2. Top-left title bar closed-set ZNCC with aspect ratio & negative-title margin gate
    //    using L1 2D local-median foreground extraction (`P6` / `P1b`).
    let roi = crop_logical_rect(
        frame,
        origin_x,
        origin_y,
        eff_scale,
        kind.title_roi_logical(),
    )?;
    let crop = extract_panel_text_crop(&roi, polarity)?;
    if crop.height < 6 {
        return None;
    }
    let (min_ar, max_ar) = kind.title_ar_range();
    let ar = crop.aspect_ratio();
    if ar < min_ar || ar > max_ar {
        return None;
    }

    let target_tmpl = templates.title_for(kind);
    let target_zncc = score_crop_against_template(&crop, target_tmpl);
    if target_zncc < CRAFT_LOG_TITLE_MIN_ZNCC {
        return None;
    }

    let mut best_neg = score_crop_against_template(&crop, templates.opposite_title_for(kind));
    for neg in &templates.negative_titles {
        let s = score_crop_against_template(&crop, neg);
        if s > best_neg {
            best_neg = s;
        }
    }
    let margin = target_zncc - best_neg;
    if margin < CRAFT_LOG_TITLE_MIN_MARGIN {
        return None;
    }

    Some((target_zncc, margin.clamp(0.0, 1.0), struct_score))
}

fn verify_landmark_b(
    frame: &RgbaImage,
    kind: CraftLogWindowKind,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    templates: &CraftLogTemplates,
    polarity: TextPolarity,
) -> Option<f32> {
    // 1. Primary button: `"开始制作作业"` (polarity-invariant button text extraction across all 8 themes).
    let btn_roi = crop_logical_rect(
        frame,
        origin_x,
        origin_y,
        eff_scale,
        kind.start_button_roi_logical(),
    )?;
    let btn_zncc = match_button_text(&btn_roi, &templates.start_button, 3.6, 7.8, polarity)?;
    if btn_zncc < CRAFT_LOG_START_BUTTON_MIN_ZNCC {
        return None;
    }

    // 2. Mandatory independent corroboration:
    //    (a) Right-column `"可制作数量"` label (`zncc >= 0.54`), OR
    //    (b) (`RecipeNote` only) `"开始简易制作作业"` button (`zncc >= 0.56`).
    let (cx, cy, cw, ch) = kind.craftable_label_roi_logical();
    let padded_craftable = (cx - 2.0, cy - 2.0, cw + 4.0, ch + 4.0);
    let craftable_corrob =
        crop_logical_rect(frame, origin_x, origin_y, eff_scale, padded_craftable)
            .and_then(|label_roi| extract_panel_text_crop(&label_roi, polarity))
            .filter(|crop| crop.height >= 6 && (2.8..=6.6).contains(&crop.aspect_ratio()))
            .map(|crop| score_crop_against_template(&crop, &templates.craftable_label))
            .filter(|&s| s >= CRAFT_LOG_CRAFTABLE_LABEL_MIN_ZNCC);

    let corrob_zncc = craftable_corrob.or_else(|| {
        kind.quick_synth_button_roi_logical()
            .and_then(|qs_logical| {
                crop_logical_rect(frame, origin_x, origin_y, eff_scale, qs_logical)
            })
            .and_then(|qs_roi| {
                match_button_text(&qs_roi, &templates.quick_synth_button, 4.8, 10.5, polarity)
            })
            .filter(|&s| s >= CRAFT_LOG_QUICK_SYNTH_MIN_ZNCC)
    })?;
    Some(btn_zncc.min(corrob_zncc))
}

fn verify_top_horizontal_divider(
    frame: &RgbaImage,
    kind: CraftLogWindowKind,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
) -> Option<f32> {
    let (fw, fh) = frame.dimensions();
    let x0 = (origin_x + DIVIDER_X_RANGE_LOGICAL.0 * eff_scale)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    let x1 = (origin_x + DIVIDER_X_RANGE_LOGICAL.1 * eff_scale)
        .round()
        .clamp(0.0, fw.saturating_sub(1) as f32) as u32;
    if x1 <= x0 + 24 {
        return None;
    }

    let half_k = (2.5 * eff_scale).round().clamp(2.0, 5.0) as usize;
    let mut best_score: Option<f32> = None;
    for &y_logical in kind.divider_y_candidates_logical() {
        let band_y0 = (origin_y + (y_logical - 2.5) * eff_scale)
            .floor()
            .clamp(0.0, fh.saturating_sub(1) as f32) as u32;
        let band_y1 = (origin_y + (y_logical + 4.5) * eff_scale)
            .ceil()
            .clamp(0.0, fh.saturating_sub(1) as f32) as u32;
        if let Some(line) =
            detect_structural_line_1d(frame, x0, x1, band_y0, band_y1, half_k, 10.0, 0.55)
        {
            let sc = ((line.peak_energy / 40.0).clamp(0.3, 1.0) * 0.45
                + line.coverage * 0.30
                + line.coherence * 0.25)
                .clamp(0.0, 1.0);
            best_score = Some(best_score.map_or(sc, |prev| prev.max(sc)));
        }
    }
    best_score
}

fn match_button_text(
    roi: &RgbaImage,
    template: &TextTemplate,
    min_ar: f32,
    max_ar: f32,
    polarity: TextPolarity,
) -> Option<f32> {
    let mut best: Option<f32> = None;

    if let Some(crop) = extract_button_text_crop(roi) {
        let ar = crop.aspect_ratio();
        if crop.height >= 6 && ar >= min_ar && ar <= max_ar {
            let score = score_crop_against_template(&crop, template);
            best = Some(score);
        }
    }

    if let Some(crop) = extract_panel_text_crop(roi, polarity) {
        let ar = crop.aspect_ratio();
        if crop.height >= 6 && ar >= min_ar && ar <= max_ar {
            let score = score_crop_against_template(&crop, template);
            best = Some(best.map_or(score, |prev| prev.max(score)));
        }
    }

    if polarity != TextPolarity::AutoBlind
        && let Some(crop) = extract_panel_text_crop(roi, TextPolarity::AutoBlind)
    {
        let ar = crop.aspect_ratio();
        if crop.height >= 6 && ar >= min_ar && ar <= max_ar {
            let score = score_crop_against_template(&crop, template);
            best = Some(best.map_or(score, |prev| prev.max(score)));
        }
    }

    best
}

/// Extract polarity-invariant foreground text inside an FFXIV button (`ButtonB` warm gold enabled OR
/// muted grey disabled across all 8 themes), excluding outer bevel/rounded corners and subtracting
/// per-row median background so strong vertical specular gradients (`ButtonB.tex` top-to-bottom
/// lum 251 -> 98) never leak into foreground text strokes.
fn extract_button_text_crop(roi: &RgbaImage) -> Option<TextForegroundCrop> {
    let (rw, rh) = roi.dimensions();
    if rw < 16 || rh < 8 {
        return None;
    }
    // Inset outer button bevel & rounded end-caps safely.
    let pad_x = ((rw as f32 * 0.065).round() as u32).clamp(2, 16);
    let pad_y = ((rh as f32 * 0.16).round() as u32).clamp(1, 8);
    if rw <= pad_x * 2 + 8 || rh <= pad_y * 2 + 5 {
        return None;
    }
    let inner = imageops::crop_imm(roi, pad_x, pad_y, rw - pad_x * 2, rh - pad_y * 2).to_image();
    let (w, h) = inner.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;
    let len = w_usize * h_usize;

    // Per-row median background removes pure-vertical button shading & specular bevel highlights.
    let mut sig = vec![0.0f32; len];
    let mut peak_sig = 0.0f32;
    let mut row_r = vec![0u8; w_usize];
    let mut row_g = vec![0u8; w_usize];
    let mut row_b = vec![0u8; w_usize];
    let mid = w_usize / 2;

    for y in 0..h_usize {
        for x in 0..w_usize {
            let px = inner.get_pixel(x as u32, y as u32);
            row_r[x] = px[0];
            row_g[x] = px[1];
            row_b[x] = px[2];
        }
        let (_, bg_r_ref, _) = row_r.select_nth_unstable(mid);
        let (_, bg_g_ref, _) = row_g.select_nth_unstable(mid);
        let (_, bg_b_ref, _) = row_b.select_nth_unstable(mid);
        let bg_r = f32::from(*bg_r_ref);
        let bg_g = f32::from(*bg_g_ref);
        let bg_b = f32::from(*bg_b_ref);
        let bg_lum = 0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b;

        for x in 0..w_usize {
            let px = inner.get_pixel(x as u32, y as u32);
            let r = f32::from(px[0]);
            let g = f32::from(px[1]);
            let b = f32::from(px[2]);
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let lum_diff = (lum - bg_lum).abs();
            let ch_diff = (r - bg_r).abs().max((g - bg_g).abs()).max((b - bg_b).abs());
            let val = lum_diff.max(ch_diff);
            sig[y * w_usize + x] = val;
            if val > peak_sig {
                peak_sig = val;
            }
        }
    }
    if peak_sig < 28.0 {
        return None;
    }

    let thr = (peak_sig * 0.40).max(24.0);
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

    // Dominant horizontal row band.
    let mut best_band: Option<(usize, usize, usize)> = None;
    let mut y = 0usize;
    while y < h_usize {
        if row_counts[y] >= 2 {
            let start = y;
            let mut sum = 0usize;
            while y < h_usize && row_counts[y] >= 2 {
                sum += row_counts[y];
                y += 1;
            }
            let end = y - 1;
            if end - start + 1 >= 5 && best_band.is_none_or(|(bs, _, _)| sum > bs) {
                best_band = Some((sum, start, end));
            }
        } else {
            y += 1;
        }
    }
    let (_, band_y0, band_y1) = best_band?;
    let line_h = (band_y1 - band_y0 + 1) as f32;

    let mut col_counts = vec![0usize; w_usize];
    for x in 0..w_usize {
        let mut cnt = 0usize;
        for row in band_y0..=band_y1 {
            if sig[row * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }

    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut x = 0usize;
    while x < w_usize {
        if col_counts[x] > 0 {
            let start = x;
            let mut sum = 0usize;
            while x < w_usize && col_counts[x] > 0 {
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

    let max_inter_gap = (line_h * 0.95).ceil() as usize;
    let mut best_cluster: Option<(usize, usize, usize)> = None;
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
    let (_, min_x, max_x) = best_cluster?;

    let mut min_y = band_y1;
    let mut max_y = band_y0;
    for row in band_y0..=band_y1 {
        for col in min_x..=max_x {
            if sig[row * w_usize + col] >= thr {
                min_y = min_y.min(row);
                max_y = max_y.max(row);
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

fn score_crop_against_template(crop: &TextForegroundCrop, tmpl: &TextTemplate) -> f32 {
    let obs_vec = resample_bilinear(
        &crop.pixels,
        crop.width,
        crop.height,
        tmpl.width,
        tmpl.height,
    );
    best_shift_zncc(&obs_vec, &tmpl.norm_pixels, tmpl.width, tmpl.height)
}

fn crop_logical_rect(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    logical: (f32, f32, f32, f32),
) -> Option<RgbaImage> {
    let (fw, fh) = frame.dimensions();
    let (lx, ly, lw, lh) = logical;
    let rect = PixelRect::new(
        origin_x + lx * eff_scale,
        origin_y + ly * eff_scale,
        lw * eff_scale,
        lh * eff_scale,
    )
    .clamp_to_frame(fw, fh);

    let x = rect.x.floor().max(0.0) as u32;
    let y = rect.y.floor().max(0.0) as u32;
    let w = rect.width.round().max(0.0) as u32;
    let h = rect.height.round().max(0.0) as u32;
    if w < 4 || h < 4 || x >= fw || y >= fh {
        return None;
    }
    let clamped_w = w.min(fw - x);
    let clamped_h = h.min(fh - y);
    if clamped_w < 4 || clamped_h < 4 {
        return None;
    }
    Some(imageops::crop_imm(frame, x, y, clamped_w, clamped_h).to_image())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_match::test_font::SyntheticBitmapFont;
    use crate::text_match::with_scoped_cjk_font;
    use icexiv_data::dat::addon_name_crc;
    use image::Rgba;

    fn make_addon_with_entries(
        entries: &[(&str, f32, f32, u16, u16, f32, AddonAnchor)],
    ) -> AddonData {
        let mut raw = vec![0u8; 0x70];
        raw[16..20].copy_from_slice(b"ADDN");
        raw[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for &(name, x_pct, y_pct, w, h, scale, anchor) in entries {
            let mut b = [0u8; 32];
            b[0..4].copy_from_slice(&addon_name_crc(name).to_le_bytes());
            b[4..8].copy_from_slice(&x_pct.to_le_bytes());
            b[8..12].copy_from_slice(&y_pct.to_le_bytes());
            b[12..16].copy_from_slice(&scale.to_le_bytes());
            b[16..20].copy_from_slice(&0u32.to_le_bytes());
            b[20..22].copy_from_slice(&w.to_le_bytes());
            b[22..24].copy_from_slice(&h.to_le_bytes());
            b[24] = anchor as u8;
            b[25] = 0;
            b[27] = 255;
            raw.extend_from_slice(&b);
        }
        raw.extend_from_slice(&16u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&4u16.to_le_bytes());
        AddonData::parse(&raw).expect("valid ADDON.DAT bytes")
    }

    fn fill_rect(img: &mut RgbaImage, x: i32, y: i32, w: i32, h: i32, color: Rgba<u8>) {
        let (fw, fh) = img.dimensions();
        for py in y.max(0)..(y + h).min(fh as i32) {
            for px in x.max(0)..(x + w).min(fw as i32) {
                img.put_pixel(px as u32, py as u32, color);
            }
        }
    }

    fn draw_text(
        img: &mut RgbaImage,
        font: &dyn BitmapTextFont,
        text: &str,
        x0: f32,
        y0: f32,
        px_size: f32,
        fg: Rgba<u8>,
    ) {
        let base_line_h = font.line_height().max(8) as f32;
        let scale = (px_size / base_line_h).clamp(0.35, 3.0);
        let (fw, fh) = img.dimensions();
        let mut pen_x = x0;
        let mut prev_ch: Option<char> = None;
        for ch in text.chars() {
            if ch.is_whitespace() {
                pen_x += px_size * 0.35;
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
            let ox = pen_x.round() as i32;
            let oy = (y0 + f32::from(bm.y_offset) * scale).round() as i32;
            for gy in 0..dh {
                let py = oy + gy as i32;
                if py < 0 || (py as u32) >= fh {
                    continue;
                }
                for gx in 0..dw {
                    let px = ox + gx as i32;
                    if px < 0 || (px as u32) >= fw {
                        continue;
                    }
                    let a = resized[gy * dw + gx].clamp(0.0, 1.0);
                    if a <= 0.01 {
                        continue;
                    }
                    let dst = *img.get_pixel(px as u32, py as u32);
                    let blend = |f: u8, b: u8| -> u8 {
                        (f32::from(f) * a + f32::from(b) * (1.0 - a))
                            .round()
                            .clamp(0.0, 255.0) as u8
                    };
                    img.put_pixel(
                        px as u32,
                        py as u32,
                        Rgba([
                            blend(fg[0], dst[0]),
                            blend(fg[1], dst[1]),
                            blend(fg[2], dst[2]),
                            255,
                        ]),
                    );
                }
            }
            pen_x += (bm.advance_x.max(1) as f32) * scale;
            prev_ch = Some(ch);
        }
    }

    fn draw_button_gradient(
        img: &mut RgbaImage,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        top_rgb: [u8; 3],
        bot_rgb: [u8; 3],
    ) {
        let (fw, fh) = img.dimensions();
        for dy in 0..h {
            let t = dy as f32 / (h - 1).max(1) as f32;
            let lerp = |a: u8, b: u8| -> u8 {
                (f32::from(a) * (1.0 - t) + f32::from(b) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            let color = Rgba([
                lerp(top_rgb[0], bot_rgb[0]),
                lerp(top_rgb[1], bot_rgb[1]),
                lerp(top_rgb[2], bot_rgb[2]),
                255,
            ]);
            let py = y + dy;
            if py < 0 || py >= fh as i32 {
                continue;
            }
            for dx in 0..w {
                let px = x + dx;
                if px >= 0 && px < fw as i32 {
                    img.put_pixel(px as u32, py as u32, color);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_synthetic_window(
        frame: &mut RgbaImage,
        font: &dyn BitmapTextFont,
        kind: CraftLogWindowKind,
        rect: PixelRect,
        eff_scale: f32,
        bg_color: Rgba<u8>,
        divider_color: Option<Rgba<u8>>,
        title_override: Option<&str>,
        include_start_button: bool,
        start_button_enabled_gold: bool,
        include_craftable_label: bool,
        include_quick_synth_button: bool,
    ) {
        let ox = rect.x.round() as i32;
        let oy = rect.y.round() as i32;
        let ww = rect.width.round() as i32;
        let wh = rect.height.round() as i32;
        fill_rect(frame, ox, oy, ww, wh, bg_color);

        if let Some(div_col) = divider_color {
            let div_y = match kind {
                CraftLogWindowKind::RecipeNote => 76.0,
                CraftLogWindowKind::WKSRecipeNotebook => 36.0,
            };
            let ly = oy + (div_y * eff_scale).round() as i32;
            let lx = ox + (10.0 * eff_scale).round() as i32;
            let lw = (220.0 * eff_scale).round() as i32;
            let lh = (2.0 * eff_scale).round().max(1.0) as i32;
            fill_rect(frame, lx, ly, lw, lh, div_col);
        }

        if let Some(title) = title_override {
            let (tx, ty, title_px) = match kind {
                CraftLogWindowKind::RecipeNote => (
                    rect.x + 14.0 * eff_scale,
                    rect.y + 9.0 * eff_scale,
                    19.0 * eff_scale,
                ),
                CraftLogWindowKind::WKSRecipeNotebook => (
                    rect.x + 12.5 * eff_scale,
                    rect.y + 12.5 * eff_scale,
                    15.0 * eff_scale,
                ),
            };
            let bg_lum = 0.299 * f32::from(bg_color[0])
                + 0.587 * f32::from(bg_color[1])
                + 0.114 * f32::from(bg_color[2]);
            let title_col = if bg_lum >= 140.0 {
                Rgba([38, 32, 26, 255])
            } else {
                Rgba([242, 238, 228, 255])
            };
            draw_text(frame, font, title, tx, ty, title_px, title_col);
        }

        if include_start_button {
            let (bx, by, bw, bh) = kind.start_button_roi_logical();
            let px = ox + (bx * eff_scale).round() as i32;
            let py = oy + (by * eff_scale).round() as i32;
            let pw = (bw * eff_scale).round() as i32;
            let ph = (bh * eff_scale).round() as i32;
            if start_button_enabled_gold {
                draw_button_gradient(frame, px, py, pw, ph, [152, 124, 72], [92, 70, 34]);
            } else {
                draw_button_gradient(frame, px, py, pw, ph, [68, 68, 68], [52, 52, 52]);
            }
            let text_col = if start_button_enabled_gold {
                Rgba([248, 244, 232, 255])
            } else {
                Rgba([148, 148, 148, 255])
            };
            draw_text(
                frame,
                font,
                START_BUTTON_LABEL,
                rect.x + (bx + 12.0) * eff_scale,
                rect.y + (by + 6.0) * eff_scale,
                17.0 * eff_scale,
                text_col,
            );
        }

        if include_craftable_label {
            let (cx, cy, _, _) = kind.craftable_label_roi_logical();
            draw_text(
                frame,
                font,
                CRAFTABLE_LABEL,
                rect.x + (cx + 2.0) * eff_scale,
                rect.y + (cy + 1.0) * eff_scale,
                15.0 * eff_scale,
                Rgba([220, 215, 200, 255]),
            );
        }

        let qs_roi = if include_quick_synth_button {
            kind.quick_synth_button_roi_logical()
        } else {
            None
        };
        if let Some((qx, qy, qw, qh)) = qs_roi {
            let px = ox + (qx * eff_scale).round() as i32;
            let py = oy + (qy * eff_scale).round() as i32;
            let pw = (qw * eff_scale).round() as i32;
            let ph = (qh * eff_scale).round() as i32;
            draw_button_gradient(frame, px, py, pw, ph, [72, 72, 72], [50, 50, 50]);
            draw_text(
                frame,
                font,
                QUICK_SYNTH_BUTTON_LABEL,
                rect.x + (qx + 8.0) * eff_scale,
                rect.y + (qy + 5.0) * eff_scale,
                15.0 * eff_scale,
                Rgba([235, 232, 224, 255]),
            );
        }
    }

    #[test]
    fn addon_crc_constants_match_cn_755_audit() {
        assert_eq!(addon_name_crc("RecipeNote"), 0xb63fe70d);
        assert_eq!(addon_name_crc("WKSRecipeNotebook"), 0x5ecafee2);
    }

    #[test]
    fn projection_uses_addon_dat_or_uld_default_and_clamps_to_frame() {
        let cfg = FfxivCfg::default(); // ui_base_scale = 1.0, ui_high_scale = 1.0

        // 1. Absent from ADDON.DAT -> ULD defaults
        let empty_reader = CraftLogReader::new(
            AddonData::default(),
            cfg.clone(),
            GeometryCalibration::default(),
            1.0,
        );
        let (rn_rect, rn_src, rn_scale) = empty_reader
            .project_window_rect(CraftLogWindowKind::RecipeNote, 1920, 1080)
            .expect("RecipeNote ULD default");
        assert_eq!(rn_src, CraftLogRectSource::UldDefault);
        assert!((rn_scale - 1.0).abs() < 1e-4);
        assert!((rn_rect.x - 1920.0 * 0.03).abs() < 0.5);
        assert!((rn_rect.y - 1080.0 * 0.06).abs() < 0.5);
        assert!((rn_rect.width - 900.0).abs() < 0.5);
        assert!((rn_rect.height - 650.0).abs() < 0.5);

        let (wks_rect, wks_src, wks_scale) = empty_reader
            .project_window_rect(CraftLogWindowKind::WKSRecipeNotebook, 1920, 1080)
            .expect("WKS ULD default");
        assert_eq!(wks_src, CraftLogRectSource::UldDefault);
        assert!((wks_scale - 1.0).abs() < 1e-4);
        assert!((wks_rect.x - (960.0 - 369.0)).abs() < 0.5);
        assert!((wks_rect.y - (540.0 - 208.5)).abs() < 0.5);
        assert!((wks_rect.width - 738.0).abs() < 0.5);
        assert!((wks_rect.height - 417.0).abs() < 0.5);

        // 2. Present in ADDON.DAT -> AddonDat source + viewport clamping at edge
        let addon = make_addon_with_entries(&[
            ("RecipeNote", 95.0, 95.0, 900, 650, 1.0, AddonAnchor::Center),
            (
                "WKSRecipeNotebook",
                34.35,
                36.80,
                738,
                417,
                1.0,
                AddonAnchor::Center,
            ),
        ]);
        let dat_reader = CraftLogReader::new(addon, cfg, GeometryCalibration::default(), 1.0);
        let (clamped_rn, src_rn, _) = dat_reader
            .project_window_rect(CraftLogWindowKind::RecipeNote, 1920, 1080)
            .expect("RecipeNote clamped");
        assert_eq!(src_rn, CraftLogRectSource::AddonDat);
        assert!((clamped_rn.x + clamped_rn.width - 1920.0).abs() < 0.5);
        assert!((clamped_rn.y + clamped_rn.height - 1080.0).abs() < 0.5);

        let (dat_wks, src_wks, _) = dat_reader
            .project_window_rect(CraftLogWindowKind::WKSRecipeNotebook, 1920, 1080)
            .expect("WKS dat");
        assert_eq!(src_wks, CraftLogRectSource::AddonDat);
        assert!((dat_wks.x - (1920.0 * 0.3435 - 369.0)).abs() < 0.5);
        assert!((dat_wks.y - (1080.0 * 0.3680 - 208.5)).abs() < 0.5);
    }

    #[test]
    fn skips_when_projected_title_bar_smaller_than_12px_and_fail_closed_without_font() {
        let cfg = FfxivCfg {
            ui_base_scale: 2, // 1.0
            ..FfxivCfg::default()
        };
        let addon = make_addon_with_entries(&[(
            "WKSRecipeNotebook",
            50.0,
            50.0,
            738,
            417,
            0.35, // 32 * 0.35 = 11.2px < 12px
            AddonAnchor::Center,
        )]);
        let tiny_reader =
            CraftLogReader::new(addon, cfg.clone(), GeometryCalibration::default(), 1.0);
        let frame = RgbaImage::from_pixel(1920, 1080, Rgba([20, 20, 20, 255]));
        assert!(
            tiny_reader
                .detect_kind(&frame, CraftLogWindowKind::WKSRecipeNotebook)
                .is_none(),
            "projected title bar < 12px must return None"
        );

        // Fail-closed test: even on a synthetic valid frame, `font = None` MUST return None.
        let normal_reader = CraftLogReader::new(
            AddonData::default(),
            cfg,
            GeometryCalibration::default(),
            1.0,
        );
        assert!(
            normal_reader
                .detect_kind_with_font(&frame, CraftLogWindowKind::RecipeNote, None)
                .is_none(),
            "missing CJK font must fail closed"
        );
    }

    #[test]
    fn landmark_a_hits_dark_classic_blue_and_light_theme_and_rejects_negatives() {
        let reader = CraftLogReader::default();

        // Strictly fail-closed when native CJK font is not loaded
        with_scoped_cjk_font(None, || {
            let frame = RgbaImage::from_pixel(1920, 1080, Rgba([40, 40, 40, 255]));
            assert!(reader.detect_open(&frame).is_none());
        });

        let font_arc: Arc<dyn BitmapTextFont> = Arc::new(SyntheticBitmapFont);
        with_scoped_cjk_font(Some(Arc::clone(&font_arc)), || {
            let font = font_arc.as_ref();

            // 1. RecipeNote dark theme -> Landmark A hit
            let (rn_rect, _, rn_scale) = reader
                .project_window_rect(CraftLogWindowKind::RecipeNote, 1920, 1080)
                .unwrap();
            let mut frame = RgbaImage::from_pixel(1920, 1080, Rgba([15, 18, 22, 255]));
            render_synthetic_window(
                &mut frame,
                font,
                CraftLogWindowKind::RecipeNote,
                rn_rect,
                rn_scale,
                Rgba([42, 42, 44, 255]),
                Some(Rgba([95, 90, 80, 255])),
                Some("制作笔记"),
                false,
                false,
                false,
                false,
            );
            let det = reader
                .detect_open(&frame)
                .expect("RecipeNote Landmark A should detect");
            assert_eq!(det.kind, CraftLogWindowKind::RecipeNote);
            assert_eq!(det.landmark, CraftLogLandmark::TitleBar);
            assert!(det.score >= CRAFT_LOG_TITLE_MIN_ZNCC);

            // 2. WKSRecipeNotebook Classic Blue theme -> Landmark A hit
            let (wks_rect, _, wks_scale) = reader
                .project_window_rect(CraftLogWindowKind::WKSRecipeNotebook, 1920, 1080)
                .unwrap();
            let mut blue_frame = RgbaImage::from_pixel(1920, 1080, Rgba([12, 16, 28, 255]));
            render_synthetic_window(
                &mut blue_frame,
                font,
                CraftLogWindowKind::WKSRecipeNotebook,
                wks_rect,
                wks_scale,
                Rgba([28, 52, 108, 255]),
                Some(Rgba([118, 138, 182, 255])),
                Some("宇宙制作笔记"),
                false,
                false,
                false,
                false,
            );
            let det_wks = reader
                .detect_open(&blue_frame)
                .expect("WKSRecipeNotebook Classic Blue Landmark A should detect");
            assert_eq!(det_wks.kind, CraftLogWindowKind::WKSRecipeNotebook);
            assert_eq!(det_wks.landmark, CraftLogLandmark::TitleBar);
            assert!(det_wks.score >= CRAFT_LOG_TITLE_MIN_ZNCC);

            // Also verify fail-closed with font = None even on a valid blue_frame!
            assert!(
                reader
                    .detect_kind_with_font(&blue_frame, CraftLogWindowKind::WKSRecipeNotebook, None)
                    .is_none()
            );

            // 3. Negative confusable window titles MUST ALL return None
            for &neg_title in NEGATIVE_TITLE_LABELS {
                let mut neg_frame = RgbaImage::from_pixel(1920, 1080, Rgba([15, 18, 22, 255]));
                render_synthetic_window(
                    &mut neg_frame,
                    font,
                    CraftLogWindowKind::RecipeNote,
                    rn_rect,
                    rn_scale,
                    Rgba([42, 42, 44, 255]),
                    Some(Rgba([95, 90, 80, 255])),
                    Some(neg_title),
                    false,
                    false,
                    false,
                    false,
                );
                assert!(
                    reader.detect_open(&neg_frame).is_none(),
                    "negative window title `{neg_title}` must be rejected"
                );
            }

            // 4. Blank dark panel (no text / no divider) -> None
            let mut blank_dark = RgbaImage::from_pixel(1920, 1080, Rgba([15, 18, 22, 255]));
            render_synthetic_window(
                &mut blank_dark,
                font,
                CraftLogWindowKind::RecipeNote,
                rn_rect,
                rn_scale,
                Rgba([42, 42, 44, 255]),
                None,
                None,
                false,
                false,
                false,
                false,
            );
            assert!(reader.detect_open(&blank_dark).is_none());

            // 5. Light theme panel (bright cream background + dark text) -> positive Hit,
            //    and negative title on Light theme -> rejected
            let mut light_frame = RgbaImage::from_pixel(1920, 1080, Rgba([220, 215, 200, 255]));
            render_synthetic_window(
                &mut light_frame,
                font,
                CraftLogWindowKind::RecipeNote,
                rn_rect,
                rn_scale,
                Rgba([232, 224, 206, 255]),
                Some(Rgba([160, 145, 120, 255])),
                Some("制作笔记"),
                false,
                false,
                false,
                false,
            );
            for pol in [TextPolarity::AutoBlind, TextPolarity::DarkOnLight] {
                let light_reader = CraftLogReader::default().with_text_polarity(pol);
                let det_light = light_reader
                    .detect_open(&light_frame)
                    .unwrap_or_else(|| panic!("Light theme Landmark A must hit under {pol:?}"));
                assert_eq!(det_light.kind, CraftLogWindowKind::RecipeNote);
                assert_eq!(det_light.landmark, CraftLogLandmark::TitleBar);
                assert!(det_light.score >= CRAFT_LOG_TITLE_MIN_ZNCC);
            }

            let mut light_neg = RgbaImage::from_pixel(1920, 1080, Rgba([220, 215, 200, 255]));
            render_synthetic_window(
                &mut light_neg,
                font,
                CraftLogWindowKind::RecipeNote,
                rn_rect,
                rn_scale,
                Rgba([232, 224, 206, 255]),
                Some(Rgba([160, 145, 120, 255])),
                Some("采集笔记"),
                false,
                false,
                false,
                false,
            );
            assert!(
                CraftLogReader::default()
                    .with_text_polarity(TextPolarity::DarkOnLight)
                    .detect_open(&light_neg)
                    .is_none(),
                "Light theme negative window title must be rejected"
            );
        });
    }

    #[test]
    fn landmark_b_hits_when_title_occluded_and_rejects_isolated_button() {
        let font_arc: Arc<dyn BitmapTextFont> = Arc::new(SyntheticBitmapFont);
        with_scoped_cjk_font(Some(Arc::clone(&font_arc)), || {
            let font = font_arc.as_ref();

            let reader = CraftLogReader::default();

            // 1. WKSRecipeNotebook with occluded top-left title bar, warm-gold button + "可制作数量" -> Hit
            let (wks_rect, _, wks_scale) = reader
                .project_window_rect(CraftLogWindowKind::WKSRecipeNotebook, 1920, 1080)
                .unwrap();
            let mut wks_frame = RgbaImage::from_pixel(1920, 1080, Rgba([15, 18, 22, 255]));
            render_synthetic_window(
                &mut wks_frame,
                font,
                CraftLogWindowKind::WKSRecipeNotebook,
                wks_rect,
                wks_scale,
                Rgba([42, 42, 44, 255]),
                None,
                None, // top-left occluded
                true,
                true, // warm-gold enabled button
                true, // "可制作数量" corroboration
                false,
            );
            let det_b1 = reader
                .detect_open(&wks_frame)
                .expect("Landmark B should hit with gold button + craftable label");
            assert_eq!(det_b1.kind, CraftLogWindowKind::WKSRecipeNotebook);
            assert_eq!(det_b1.landmark, CraftLogLandmark::StartButtonCorroborated);

            // 2. RecipeNote with occluded top-left title bar, disabled grey button + "开始简易制作作业" -> Hit
            let (rn_rect, _, rn_scale) = reader
                .project_window_rect(CraftLogWindowKind::RecipeNote, 1920, 1080)
                .unwrap();
            let mut rn_frame = RgbaImage::from_pixel(1920, 1080, Rgba([15, 18, 22, 255]));
            render_synthetic_window(
                &mut rn_frame,
                font,
                CraftLogWindowKind::RecipeNote,
                rn_rect,
                rn_scale,
                Rgba([42, 42, 44, 255]),
                None,
                None, // top-left occluded
                true,
                false, // disabled muted-grey button
                false, // no "可制作数量"
                true,  // "开始简易制作作业" corroboration
            );
            let det_b2 = reader
                .detect_open(&rn_frame)
                .expect("Landmark B should hit with disabled button + quick synth button");
            assert_eq!(det_b2.kind, CraftLogWindowKind::RecipeNote);
            assert_eq!(det_b2.landmark, CraftLogLandmark::StartButtonCorroborated);

            // 3. Isolated start button WITHOUT any corroboration -> MUST return None!
            let mut isolated_frame = RgbaImage::from_pixel(1920, 1080, Rgba([15, 18, 22, 255]));
            render_synthetic_window(
                &mut isolated_frame,
                font,
                CraftLogWindowKind::WKSRecipeNotebook,
                wks_rect,
                wks_scale,
                Rgba([42, 42, 44, 255]),
                None,
                None,
                true,
                true,
                false, // NO corroboration
                false,
            );
            assert!(
                reader.detect_open(&isolated_frame).is_none(),
                "isolated start button without corroboration must return None"
            );
        });
    }

    #[test]
    fn micro_probe_shift_and_title_bar_bottom_divider_detect_cleanly() {
        let font_arc: Arc<dyn BitmapTextFont> = Arc::new(SyntheticBitmapFont);
        with_scoped_cjk_font(Some(Arc::clone(&font_arc)), || {
            let font = font_arc.as_ref();

            let reader = CraftLogReader::default();
            let (rn_rect, _, rn_scale) = reader
                .project_window_rect(CraftLogWindowKind::RecipeNote, 1920, 1080)
                .unwrap();

            // Render RecipeNote shifted by (+4, 0) logical px and using title-bar bottom divider y=35
            let shifted_rect = PixelRect::new(
                rn_rect.x + 4.0 * rn_scale,
                rn_rect.y,
                rn_rect.width,
                rn_rect.height,
            );
            let mut frame = RgbaImage::from_pixel(1920, 1080, Rgba([15, 18, 22, 255]));
            render_synthetic_window(
                &mut frame,
                font,
                CraftLogWindowKind::RecipeNote,
                shifted_rect,
                rn_scale,
                Rgba([42, 42, 44, 255]),
                None, // draw y=35 divider manually instead of y=76
                Some("制作笔记"),
                false,
                false,
                false,
                false,
            );
            fill_rect(
                &mut frame,
                (shifted_rect.x + 10.0 * rn_scale).round() as i32,
                (shifted_rect.y + 35.0 * rn_scale).round() as i32,
                (220.0 * rn_scale).round() as i32,
                (2.0 * rn_scale).round().max(1.0) as i32,
                Rgba([86, 82, 74, 255]),
            );

            let det = reader
                .detect_open(&frame)
                .expect("micro-probe (+4, 0) with y=35 divider should detect RecipeNote");
            assert_eq!(det.kind, CraftLogWindowKind::RecipeNote);
            assert_eq!(det.landmark, CraftLogLandmark::TitleBar);
        });
    }

    #[test]
    fn dx11_button_b_specular_gradient_and_live_wks_craftable_offset_regression() {
        let font_arc: Arc<dyn BitmapTextFont> = Arc::new(SyntheticBitmapFont);
        with_scoped_cjk_font(Some(Arc::clone(&font_arc)), || {
            let font = font_arc.as_ref();

            // Reproduces live CN 7.55 DX11 WKSRecipeNotebook @ 1.5x (3366x1319) with occluded
            // top-left title bar (e.g. mission start banner), steep vertical ButtonB.tex specular
            // highlight (top rim lum ~251 -> bottom ~98), and "可制作数量" at live logical y=144..155.
            let cfg = FfxivCfg {
                ui_base_scale: 2, // 1.0
                ui_high_scale: 1, // 1.5
                ..FfxivCfg::default()
            };
            let addon = make_addon_with_entries(&[(
                "WKSRecipeNotebook",
                43.88,
                56.87,
                738,
                417,
                1.0,
                AddonAnchor::Center,
            )]);
            let reader = CraftLogReader::new(addon, cfg, GeometryCalibration::default(), 1.0);
            let (rect, src, eff_scale) = reader
                .project_window_rect(CraftLogWindowKind::WKSRecipeNotebook, 3366, 1319)
                .expect("projected WKS rect");
            assert_eq!(src, CraftLogRectSource::AddonDat);
            assert!((eff_scale - 1.5).abs() < 1e-4);

            let mut frame = RgbaImage::from_pixel(3366, 1319, Rgba([18, 22, 28, 255]));
            let ox = rect.x.round() as i32;
            let oy = rect.y.round() as i32;
            fill_rect(
                &mut frame,
                ox,
                oy,
                rect.width.round() as i32,
                rect.height.round() as i32,
                Rgba([48, 48, 48, 255]),
            );

            // Occlude top-left title bar with a bright blue banner (forcing Landmark B fallback)
            fill_rect(
                &mut frame,
                ox,
                oy,
                (260.0 * eff_scale).round() as i32,
                (60.0 * eff_scale).round() as i32,
                Rgba([70, 145, 220, 255]),
            );

            // Render section divider at y=138 and live "可制作数量" at y=144..155
            fill_rect(
                &mut frame,
                ox + (345.0 * eff_scale).round() as i32,
                oy + (138.0 * eff_scale).round() as i32,
                (110.0 * eff_scale).round() as i32,
                (2.0 * eff_scale).round() as i32,
                Rgba([62, 62, 62, 255]),
            );
            draw_text(
                &mut frame,
                font,
                CRAFTABLE_LABEL,
                rect.x + 356.0 * eff_scale,
                rect.y + 144.0 * eff_scale,
                13.5 * eff_scale,
                Rgba([162, 160, 158, 255]),
            );

            // Render steep DX11 ButtonB.tex warm-gold vertical specular gradient at (574, 357, 140x26)
            let bx = ox + (574.0 * eff_scale).round() as i32;
            let by = oy + (357.0 * eff_scale).round() as i32;
            let bw = (140.0 * eff_scale).round() as i32;
            let bh = (26.0 * eff_scale).round() as i32;
            // Bright top specular rim (~lum 251)
            fill_rect(
                &mut frame,
                bx,
                by,
                bw,
                (2.0 * eff_scale).round() as i32,
                Rgba([251, 251, 224, 255]),
            );
            draw_button_gradient(
                &mut frame,
                bx,
                by + (2.0 * eff_scale).round() as i32,
                bw,
                bh - (2.0 * eff_scale).round() as i32,
                [215, 182, 118],
                [105, 86, 48],
            );
            draw_text(
                &mut frame,
                font,
                START_BUTTON_LABEL,
                rect.x + 598.0 * eff_scale,
                rect.y + 363.0 * eff_scale,
                15.0 * eff_scale,
                Rgba([255, 255, 255, 255]),
            );

            let det = reader.detect_open(&frame).expect(
            "Landmark B must hit on DX11 ButtonB specular gradient + live y=144 craftable label",
        );
            assert_eq!(det.kind, CraftLogWindowKind::WKSRecipeNotebook);
            assert_eq!(det.landmark, CraftLogLandmark::StartButtonCorroborated);
            assert!(det.score >= CRAFT_LOG_CRAFTABLE_LABEL_MIN_ZNCC);

            // Negative regression: dark night-town scene with bright horizontal edges & nameplates -> None
            let mut town = RgbaImage::from_pixel(3366, 1319, Rgba([34, 38, 44, 255]));
            fill_rect(
                &mut town,
                ox + (10.0 * eff_scale).round() as i32,
                oy + (36.0 * eff_scale).round() as i32,
                (220.0 * eff_scale).round() as i32,
                3,
                Rgba([88, 92, 96, 255]),
            );
            draw_text(
                &mut town,
                font,
                "水晶都以太之光",
                rect.x + 14.0 * eff_scale,
                rect.y + 9.0 * eff_scale,
                19.0 * eff_scale,
                Rgba([220, 232, 245, 255]),
            );
            assert!(
                reader.detect_open(&town).is_none(),
                "dark night-town scene with nameplate must never false-positive"
            );
        });
    }
}
