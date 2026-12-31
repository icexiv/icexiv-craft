//! Cosmic Exploration out-of-craft window observers:
//! 1. [`WksMissionBoardReader`] — lightweight presence-only detector for `WKSMission`
//!    (`990 × 642`, `ADDON.DAT` CRC32 `0x968b3803`, default `Center (50%, 50%)`).
//!    Never reads mission list text; transitions `open (2f) -> closed (2f)` arm a fresh-mission
//!    window in [`craft_session::CosmicMissionMachine`].
//! 2. [`WksRecipeNotebookReader`] — opportunistic inter-craft / pre-craft inventory reader for
//!    `WKSRecipeNotebook` (`738 × 417`, `ADDON.DAT` CRC32 `0x5ecafee2`, default `Center (50%, 50%)`).
//!    Reuses opaque `DarkPanel` anchoring (title bar + `N51` horizontal divider + `N53` vertical
//!    split; never relies on tooltip-prone `N50` start button or `N6..N12` notes), strictly honors
//!    CN 7.55 `TL 105` (`N15` shifted `-20` logical px) and Expert `TL 108/109` (`N18/N19` shifted
//!    `+11` logical px while `N20..N36` remain fixed), ignores splash-banner-prone `N19/N28`, and
//!    reads `N22/N25/N30` (recipe cross-check), `N34` (`可制作数量`), `N36` (`持有数量` NQ + HQ/Collectable),
//!    and `N43` (`素材 1` req / owned NQ / owned HQ) with `N34 == floor((N12 + N15) / N4)` self-check.

use std::sync::Arc;

use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use icexiv_data::dat::{AddonAnchor, AddonData, FfxivCfg};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::craft_log::{
    CraftLogDetection, CraftLogLandmark, CraftLogReader, CraftLogRectSource, CraftLogWindowKind,
    WKS_RECIPE_NOTEBOOK_BASE_WIDTH,
};
use crate::digit_ocr::{DigitFontFamily, DigitReadMode, read_uint_with_family};
use crate::primitives::{
    PanelBgMode, TextPolarity, detect_structural_line_1d, extract_panel_text_foreground,
};
use crate::text_match::{
    BitmapTextFont, FontGenCache, TextForegroundCrop, TextTemplate, best_shift_zncc,
    extract_panel_text_crop, resample_bilinear,
};

/// `WKSMission` logical base dimensions (`ui/uld/wksmission.uld` `N1`, CRC32 `0x968b3803`).
pub const WKS_MISSION_BASE_WIDTH: f32 = 990.0;
pub const WKS_MISSION_BASE_HEIGHT: f32 = 642.0;
/// `WKSMission` ULD default position (`Center`, `(50.0%, 50.0%)`).
pub const WKS_MISSION_ULD_DEFAULT_X_PCT: f32 = 50.0;
pub const WKS_MISSION_ULD_DEFAULT_Y_PCT: f32 = 50.0;

/// Minimum projected title-bar height (px) below which `WKSMission` ZNCC is skipped.
pub const WKS_MISSION_MIN_TITLE_BAR_HEIGHT_PX: f32 = 12.0;
/// Minimum title ZNCC score for `WKSMission`.
pub const WKS_MISSION_TITLE_MIN_ZNCC: f32 = 0.54;
/// Minimum ZNCC margin over confusable non-mission window titles.
pub const WKS_MISSION_TITLE_MIN_MARGIN: f32 = 0.08;

/// Logical left header backdrop ROI `(x, y, w, h)` inside the semi-transparent blue-violet
/// `WKSMission` title bar (`y = 26..52`, strictly below the `y = 0..20.5` metallic frame &
/// gold top ruler and strictly above the `y = 54.4` decorative accent line).
pub const WKS_MISSION_HEADER_LEFT_ROI: (f32, f32, f32, f32) = (22.0, 26.0, 220.0, 26.0);
/// Logical right header backdrop ROI `(x, y, w, h)` on the right half of the `990`-wide window
/// (`x = 500..720`, well beyond `440`-wide `WKSMissionInfomation` and cleanly left of the
/// decorative slashes & close button at `x >= 740`).
pub const WKS_MISSION_HEADER_RIGHT_ROI: (f32, f32, f32, f32) = (500.0, 26.0, 220.0, 26.0);
/// Logical title text ROI `(x, y, w, h)` enclosing top-left `"探索任务"` (`x ≈ 27..82, y ≈ 32..46`)
/// without touching the dark outer frame (`y <= 20.5`) or lower decorative line (`y >= 54.4`).
pub const WKS_MISSION_TITLE_ROI: (f32, f32, f32, f32) = (22.0, 26.0, 160.0, 26.0);

/// Consecutive frames required to confirm `WKSMission` open / closed transitions.
pub const WKS_MISSION_BOARD_DEBOUNCE_FRAMES: u8 = 2;

const LOCAL_PROBES: &[(f32, f32)] = &[(0.0, 0.0), (0.0, -4.0), (0.0, 4.0), (-4.0, 0.0), (4.0, 0.0)];
/// Minimum / maximum median luminance accepted for the semi-transparent blue-violet Cosmic
/// header bar (`WKSWindow.tex`): covers shadowed floors (`L ≈ 90..110`), normal zones
/// (`L ≈ 115..155`), bright sunlit/snow floors (`L ≈ 160..195`), and synthetic dark test frames.
const MIN_COSMIC_HEADER_MEDIAN_LUM: f32 = 20.0;
const MAX_COSMIC_HEADER_MEDIAN_LUM: f32 = 205.0;
/// Maximum luminance IQR across a semi-transparent Cosmic header strip (absorbs 3D scene /
/// nameplate bleed-through while rejecting noisy high-contrast clutter).
const MAX_COSMIC_HEADER_IQR: f32 = 68.0;
/// Maximum median luminance difference between left and right header strips.
const MAX_COSMIC_HEADER_LR_LUM_DELTA: f32 = 85.0;
const TEMPLATE_HEIGHT_PX: usize = 16;

const WKS_MISSION_POSITIVE_TITLES: &[&str] = &["探索任务", "宇宙探索任务"];
const WKS_MISSION_NEGATIVE_TITLES: &[&str] = &[
    "宇宙制作笔记",
    "制作笔记",
    "制作作业",
    "当前任务",
    "角色",
    "采集笔记",
];

// ── WKSRecipeNotebook exact CN 7.55 runtime logical ROIs (after TL 105 -20px shift on N15) ──
//
// `N15` (right-pane recipe info container) sits at runtime `abs = (348, 40)` (shifted `-20` px
// from raw ULD `y = 60` via `TL 105`). On Expert recipes (`TL 108/109`), only `N18` (icon) and
// `N19` (recipe name) move `+11` px down; `N20..N36` stay fixed at the coordinates below.
// All ROIs are calibrated to `< 0.5` logical px against real CN 7.55 DX11 captures aligned to the
// exact `N53` (`x = 340`) / `N51` (`y = 36`) `WindowA_Line` structural cross.

/// `N51` horizontal title-bar structural divider (`y = 36`, `x = 10..728`).
pub const WKS_NB_N51_DIVIDER_Y_LOGICAL: f32 = 36.0;
/// `N53` vertical structural divider between left list and right pane (`x = 340`, `y = 36..387`).
pub const WKS_NB_N53_DIVIDER_X_LOGICAL: f32 = 340.0;
/// `Comp 1012 N3` title text `"宇宙制作笔记"` (measured ink `x = 12.4..94.8`, `y = 13.2..26.7`).
pub const WKS_NB_TITLE_ROI: (f32, f32, f32, f32) = (9.0, 8.0, 96.0, 23.0);
/// `N22` Difficulty / Max Progress (`Axis 12pt Right`, measured ink `x = 467..505`, `y = 99.7..110.1`).
pub const WKS_NB_N22_DIFFICULTY_ROI: (f32, f32, f32, f32) = (458.0, 97.5, 52.0, 15.0);
/// `N25` Durability (`Axis 12pt Right`, measured ink `x = 490..505`, `y = 116.0..126.1`).
pub const WKS_NB_N25_DURABILITY_ROI: (f32, f32, f32, f32) = (478.0, 114.0, 32.0, 14.5);
/// `N30` Max Quality (`Axis 12pt Right`, measured ink `x = 671..709`, `y = 116.0..125.9`, strictly
/// below the `N31` horizontal divider bright ridge at `y = 112.7`).
pub const WKS_NB_N30_MAX_QUALITY_ROI: (f32, f32, f32, f32) = (662.0, 114.0, 52.0, 14.5);
/// `N34` Craftable Count (`可制作数量`, `Axis 12pt Right`, measured ink `x = 498..505`, `y = 144.0..153.4`).
pub const WKS_NB_N34_CRAFTABLE_ROI: (f32, f32, f32, f32) = (478.0, 141.5, 32.0, 15.0);
/// `N36` Held Count Row 1 (NQ count, `Axis 12pt TopRight`, measured ink `x = 702..709`, `y = 144.0..154.1`).
pub const WKS_NB_N36_HELD_NQ_ROI: (f32, f32, f32, f32) = (672.0, 141.5, 42.0, 14.5);
/// `N36` Held Count Row 2 (optional `\ue03c` HQ / `\ue03d` Collectable count, measured ink
/// `x = 690..709`, `y = 156.6..168.8`, flush below Row 1 with zero overlap).
pub const WKS_NB_N36_HELD_HQ_ROI: (f32, f32, f32, f32) = (672.0, 156.0, 42.0, 15.5);
/// `N43 N4` Material 1 Required per Craft (`Miedinger 20pt TopRight`, measured ink `x = 376..384`
/// for `1`, `y = 207.3..221.5`; covers up to 2 digits while staying strictly left of `N5` at `x = 392`).
pub const WKS_NB_N43_MAT1_REQ_ROI: (f32, f32, f32, f32) = (354.0, 204.5, 36.0, 20.0);
/// `N43 N12` Material 1 Owned NQ (`Axis 12pt Center`, measured ink `x = 464..470`, `y = 230.0..239.5`,
/// strictly below `N43 N19` horizontal divider ridge at `y = 226.7`).
pub const WKS_NB_N43_MAT1_OWNED_NQ_ROI: (f32, f32, f32, f32) = (448.0, 227.5, 40.0, 14.5);
/// `N43 N15` Material 1 Owned HQ (`Axis 12pt Center`, measured ink `x = 512..519`, `y = 230.0..239.7`,
/// strictly below `N43 N19` horizontal divider ridge at `y = 226.7`).
pub const WKS_NB_N43_MAT1_OWNED_HQ_ROI: (f32, f32, f32, f32) = (496.0, 227.5, 40.0, 14.5);

/// Positive detection output for `WKSMission` (mission board).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WksMissionBoardDetection {
    pub rect: PixelRect,
    pub score: f32,
    pub margin: f32,
    pub source: CraftLogRectSource,
}

/// 2-frame debouncer for `WKSMission` open -> closed edge detection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WksMissionBoardDebouncer {
    confirmed_open: bool,
    open_streak: u8,
    closed_streak: u8,
}

impl WksMissionBoardDebouncer {
    pub fn reset(&mut self) {
        self.confirmed_open = false;
        self.open_streak = 0;
        self.closed_streak = 0;
    }

    pub fn is_confirmed_open(&self) -> bool {
        self.confirmed_open
    }

    /// Observe one frame's raw detection (`detected_open`).
    /// Returns `true` on the exact frame where a confirmed-open board transitions to confirmed-closed.
    pub fn observe(&mut self, detected_open: bool) -> bool {
        if detected_open {
            self.closed_streak = 0;
            self.open_streak = self.open_streak.saturating_add(1);
            if self.open_streak >= WKS_MISSION_BOARD_DEBOUNCE_FRAMES {
                self.confirmed_open = true;
            }
            false
        } else {
            self.open_streak = 0;
            if self.confirmed_open {
                self.closed_streak = self.closed_streak.saturating_add(1);
                if self.closed_streak >= WKS_MISSION_BOARD_DEBOUNCE_FRAMES {
                    self.confirmed_open = false;
                    self.closed_streak = 0;
                    return true;
                }
            } else {
                self.closed_streak = 0;
            }
            false
        }
    }
}

struct WksMissionTemplates {
    positives: Vec<TextTemplate>,
    negatives: Vec<TextTemplate>,
}

impl WksMissionTemplates {
    fn build(font: &dyn BitmapTextFont) -> Option<Self> {
        let mut positives = Vec::with_capacity(WKS_MISSION_POSITIVE_TITLES.len());
        for &lbl in WKS_MISSION_POSITIVE_TITLES {
            positives.push(TextTemplate::rasterize(font, lbl, TEMPLATE_HEIGHT_PX)?);
        }
        let mut negatives = Vec::with_capacity(WKS_MISSION_NEGATIVE_TITLES.len());
        for &lbl in WKS_MISSION_NEGATIVE_TITLES {
            negatives.push(TextTemplate::rasterize(font, lbl, TEMPLATE_HEIGHT_PX)?);
        }
        Some(Self {
            positives,
            negatives,
        })
    }
}

static SHARED_WKS_MISSION_TEMPLATES: FontGenCache<WksMissionTemplates> = FontGenCache::new();

fn shared_mission_templates() -> Option<Arc<WksMissionTemplates>> {
    SHARED_WKS_MISSION_TEMPLATES.get_or_build(WksMissionTemplates::build)
}

/// Lightweight presence-only detector for `WKSMission` (`990×642`, `0x968b3803`).
#[derive(Debug, Clone)]
pub struct WksMissionBoardReader {
    addon: AddonData,
    cfg: FfxivCfg,
    calibration: GeometryCalibration,
    buffer_to_game_scale: f32,
    text_polarity: TextPolarity,
}

impl Default for WksMissionBoardReader {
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

impl WksMissionBoardReader {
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

    /// Project the expected pixel rectangle, source, and effective scale for `WKSMission`.
    pub fn project_window_rect(
        &self,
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

        let (raw_rect, source, eff_scale) =
            if let Some(entry) = self.addon.get_by_name("WKSMission") {
                let entry_w = if entry.width > 0 {
                    f32::from(entry.width)
                } else {
                    WKS_MISSION_BASE_WIDTH
                };
                let entry_h = if entry.height > 0 {
                    f32::from(entry.height)
                } else {
                    WKS_MISSION_BASE_HEIGHT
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
                let addon_scale = self.cfg.ui_base_scale_factor();
                let rect = projector.project_rect_with_scale(
                    WKS_MISSION_BASE_WIDTH,
                    WKS_MISSION_BASE_HEIGHT,
                    WKS_MISSION_ULD_DEFAULT_X_PCT,
                    WKS_MISSION_ULD_DEFAULT_Y_PCT,
                    AddonAnchor::Center.offset_factors(),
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

        let clamped = clamp_window_rect(raw_rect, frame_w, frame_h)?;
        Some((clamped, source, eff_scale))
    }

    /// Detect whether `WKSMission` is currently open (lightweight presence check; never reads list text).
    pub fn detect_open(&self, frame: &RgbaImage) -> Option<WksMissionBoardDetection> {
        let templates = shared_mission_templates()?;
        self.detect_open_with_templates(frame, templates.as_ref())
    }

    /// Detect using an explicit optional font (strictly fail-closed when `font` is `None`).
    pub fn detect_open_with_font(
        &self,
        frame: &RgbaImage,
        font: Option<&dyn BitmapTextFont>,
    ) -> Option<WksMissionBoardDetection> {
        let font = font?;
        let templates = WksMissionTemplates::build(font)?;
        self.detect_open_with_templates(frame, &templates)
    }

    fn detect_open_with_templates(
        &self,
        frame: &RgbaImage,
        templates: &WksMissionTemplates,
    ) -> Option<WksMissionBoardDetection> {
        let (fw, fh) = frame.dimensions();
        let (prior_rect, source, eff_scale) = self.project_window_rect(fw, fh)?;
        if 32.0 * eff_scale < WKS_MISSION_MIN_TITLE_BAR_HEIGHT_PX {
            return None;
        }

        for &(dx_l, dy_l) in LOCAL_PROBES {
            let ox = prior_rect.x + dx_l * eff_scale;
            let oy = prior_rect.y + dy_l * eff_scale;
            if let Some((score, margin)) =
                verify_wks_mission_board(frame, ox, oy, eff_scale, templates, self.text_polarity)
            {
                let shifted = PixelRect::new(ox, oy, prior_rect.width, prior_rect.height)
                    .clamp_to_frame(fw, fh);
                return Some(WksMissionBoardDetection {
                    rect: shifted,
                    score,
                    margin,
                    source,
                });
            }
        }
        None
    }
}

fn score_wks_mission_title_with_polarity(
    roi: &RgbaImage,
    templates: &WksMissionTemplates,
    polarity: TextPolarity,
) -> Option<(f32, f32)> {
    let crop = extract_panel_text_crop(roi, polarity)?;
    if crop.height < 6 {
        return None;
    }
    let ar = crop.aspect_ratio();
    if !(2.4..=8.0).contains(&ar) {
        return None;
    }

    let mut best_pos = f32::NEG_INFINITY;
    for pos in &templates.positives {
        best_pos = best_pos.max(score_crop_against_template(&crop, pos));
    }
    if best_pos < WKS_MISSION_TITLE_MIN_ZNCC {
        return None;
    }

    let mut best_neg = f32::NEG_INFINITY;
    for neg in &templates.negatives {
        best_neg = best_neg.max(score_crop_against_template(&crop, neg));
    }
    let margin = best_pos - best_neg;
    if margin < WKS_MISSION_TITLE_MIN_MARGIN {
        return None;
    }

    Some((best_pos, margin))
}

fn verify_wks_mission_board(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    templates: &WksMissionTemplates,
    polarity: TextPolarity,
) -> Option<(f32, f32)> {
    // 1. Wide translucent Cosmic header uniformity check on both left & right header strips
    //    (strictly inside `y = 26..52` below the metallic frame/gold ruler and above the
    //    `y = 54` decorative line; separates `990×642` `WKSMission` from narrower `440×302`
    //    `WKSMissionInfomation` while tolerating translucent blue-violet 3D bleed-through).
    let left_med = verify_cosmic_header_strip(
        frame,
        origin_x,
        origin_y,
        eff_scale,
        WKS_MISSION_HEADER_LEFT_ROI,
    )?;
    let right_med = verify_cosmic_header_strip(
        frame,
        origin_x,
        origin_y,
        eff_scale,
        WKS_MISSION_HEADER_RIGHT_ROI,
    )?;
    if (left_med - right_med).abs() > MAX_COSMIC_HEADER_LR_LUM_DELTA {
        return None;
    }

    // 2. Top-left title bar closed-set ZNCC (`探索任务` / `宇宙探索任务`) with negative rejection.
    //    `WKSMission` uses dedicated Cosmic blue-violet `WKSWindow.tex` chrome whose title often
    //    stays bright white even under Light/ClearWhite/ClearPink (`DarkOnLight`) themes, so
    //    fall back to `TextPolarity::AutoBlind` if a configured hint polarity does not match.
    let roi = crop_logical_rect(frame, origin_x, origin_y, eff_scale, WKS_MISSION_TITLE_ROI)?;
    score_wks_mission_title_with_polarity(&roi, templates, polarity).or_else(|| {
        (polarity != TextPolarity::AutoBlind)
            .then(|| {
                score_wks_mission_title_with_polarity(&roi, templates, TextPolarity::AutoBlind)
            })
            .flatten()
    })
}

/// Opportunistic structured inventory snapshot read from `WKSRecipeNotebook`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WksRecipeNotebookReading {
    pub rect: PixelRect,
    pub eff_scale: f32,
    pub title_score: f32,
    pub n53_divider_verified: bool,
    /// `N22` Difficulty (`max_progress`).
    pub difficulty: u32,
    /// `N25` Durability (`max_durability`).
    pub durability: u16,
    /// `N30` Max Quality (`max_quality`).
    pub max_quality: u32,
    /// `N34` Craftable count (`可制作数量`).
    pub craftable_count: u16,
    /// `N36` row 1 NQ held count (`持有数量`).
    pub held_nq: u16,
    /// `N36` row 2 HQ / Collectable held count (`0` when row 2 is blank).
    pub held_hq_or_collectable: u16,
    /// `N43 N4` Material 1 required quantity per craft (optional).
    pub material_req_per_craft: Option<u16>,
    /// `N43 N12` Material 1 owned NQ quantity (optional).
    pub material_owned_nq: Option<u16>,
    /// `N43 N15` Material 1 owned HQ quantity (optional).
    pub material_owned_hq: Option<u16>,
    /// `true` iff `N43` (`N4`, `N12`) were read and satisfy `N34 == floor((N12 + N15) / N4)`.
    pub material_self_consistent: bool,
}

/// Opportunistic inventory calibration reader for `WKSRecipeNotebook` (`738 × 417`).
#[derive(Debug, Default, Clone, Copy)]
pub struct WksRecipeNotebookReader;

impl WksRecipeNotebookReader {
    /// Detect `WKSRecipeNotebook` via [`CraftLogReader`] (strictly anchored on title bar + `N51`
    /// divider, never on tooltip-prone `N50` start button!) and read its inventory fields.
    pub fn detect_and_read(
        craft_log_reader: &CraftLogReader,
        frame: &RgbaImage,
    ) -> Option<WksRecipeNotebookReading> {
        let det = craft_log_reader.detect_kind(frame, CraftLogWindowKind::WKSRecipeNotebook)?;
        // Never rely on `StartButtonCorroborated` (Landmark B uses `N50`, which tooltips can cover).
        if det.landmark != CraftLogLandmark::TitleBar {
            return None;
        }
        Self::read_from_detection_with_polarity(frame, &det, craft_log_reader.text_polarity())
    }

    /// Read `WKSRecipeNotebook` fields directly from an already-locked [`CraftLogDetection`]
    /// using `TextPolarity::AutoBlind` (all 8 themes).
    pub fn read_from_detection(
        frame: &RgbaImage,
        det: &CraftLogDetection,
    ) -> Option<WksRecipeNotebookReading> {
        Self::read_from_detection_with_polarity(frame, det, TextPolarity::AutoBlind)
    }

    /// Read `WKSRecipeNotebook` fields directly from an already-locked [`CraftLogDetection`]
    /// with an explicit L1 1-bit [`TextPolarity`] hint.
    pub fn read_from_detection_with_polarity(
        frame: &RgbaImage,
        det: &CraftLogDetection,
        polarity: TextPolarity,
    ) -> Option<WksRecipeNotebookReading> {
        if det.kind != CraftLogWindowKind::WKSRecipeNotebook {
            return None;
        }
        let eff_scale = (det.rect.width / WKS_RECIPE_NOTEBOOK_BASE_WIDTH).max(0.1);
        Self::read_at_origin_with_polarity(
            frame, det.rect, det.rect.x, det.rect.y, eff_scale, det.score, polarity,
        )
    }

    /// Read `WKSRecipeNotebook` fields given an explicit window origin and effective UI scale
    /// (defaults to `TextPolarity::AutoBlind` across all 8 themes).
    pub fn read_at_origin(
        frame: &RgbaImage,
        rect: PixelRect,
        origin_x: f32,
        origin_y: f32,
        eff_scale: f32,
        title_score: f32,
    ) -> Option<WksRecipeNotebookReading> {
        Self::read_at_origin_with_polarity(
            frame,
            rect,
            origin_x,
            origin_y,
            eff_scale,
            title_score,
            TextPolarity::AutoBlind,
        )
    }

    /// Read `WKSRecipeNotebook` fields given an explicit window origin, effective UI scale,
    /// and L1 1-bit [`TextPolarity`] hint.
    #[allow(clippy::too_many_arguments)]
    pub fn read_at_origin_with_polarity(
        frame: &RgbaImage,
        rect: PixelRect,
        origin_x: f32,
        origin_y: f32,
        eff_scale: f32,
        title_score: f32,
        polarity: TextPolarity,
    ) -> Option<WksRecipeNotebookReading> {
        if eff_scale < 0.45 {
            return None;
        }
        // Snap `(origin_x, origin_y)` onto the exact `WindowA_Line` `N53` (`x = 340`) and
        // `N51` (`y = 36`) structural divider cross (within ±6 logical px) so both OCR crops
        // and Debug Overlay boxes align to `< 0.5` logical px even when `ADDON.DAT` drifts by ±2..4px.
        let (snapped_x, snapped_y, n53_snapped) =
            snap_origin_to_n53_n51_dividers(frame, origin_x, origin_y, eff_scale);
        let (fw, fh) = frame.dimensions();
        let snapped_rect =
            PixelRect::new(snapped_x, snapped_y, rect.width, rect.height).clamp_to_frame(fw, fh);
        let n53_ok =
            n53_snapped || verify_n53_vertical_divider(frame, snapped_x, snapped_y, eff_scale);
        let origin_x = snapped_x;
        let origin_y = snapped_y;
        let rect = snapped_rect;

        // 1. Cross-check recipe fingerprint (`N22` difficulty, `N25` durability, `N30` max quality).
        //    These sit well below `N19/N28`, staying clean even during the post-accept blue splash!
        let difficulty = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N22_DIFFICULTY_ROI,
            DigitFontFamily::Regular,
            polarity,
        )?;
        let durability_u32 = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N25_DURABILITY_ROI,
            DigitFontFamily::Regular,
            polarity,
        )?;
        if difficulty == 0 || durability_u32 == 0 || durability_u32 > 120 {
            return None;
        }
        let max_quality = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N30_MAX_QUALITY_ROI,
            DigitFontFamily::Regular,
            polarity,
        )
        .unwrap_or(0);

        // 2. Read `N34` (`可制作数量`) and `N36` (`持有数量` row 1 NQ + optional row 2 HQ/Collectable).
        let craftable_u32 = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N34_CRAFTABLE_ROI,
            DigitFontFamily::Regular,
            polarity,
        )?;
        if craftable_u32 > 999 {
            return None;
        }
        let held_nq = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N36_HELD_NQ_ROI,
            DigitFontFamily::Regular,
            polarity,
        )
        .filter(|&v| v <= 999)
        .unwrap_or(0) as u16;
        let held_hq_or_collectable = read_n36_row2_hq_or_collectable(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N36_HELD_HQ_ROI,
            polarity,
        )
        .filter(|&v| v <= 999)
        .unwrap_or(0) as u16;

        // 3. Read `N43` (`素材 1`: `N4` req/craft, `N12` owned NQ, `N15` owned HQ) and run
        //    `N34 == floor((N12 + N15) / N4)` self-consistency check.
        let material_req_per_craft = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N43_MAT1_REQ_ROI,
            DigitFontFamily::Geometric,
            polarity,
        )
        .filter(|&v| (1..=99).contains(&v))
        .map(|v| v as u16);

        let material_owned_nq = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N43_MAT1_OWNED_NQ_ROI,
            DigitFontFamily::Regular,
            polarity,
        )
        .filter(|&v| v <= 999)
        .map(|v| v as u16);

        let material_owned_hq = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N43_MAT1_OWNED_HQ_ROI,
            DigitFontFamily::Regular,
            polarity,
        )
        .filter(|&v| v <= 999)
        .map(|v| v as u16);

        let material_self_consistent = match (material_req_per_craft, material_owned_nq) {
            (Some(req), Some(nq)) if req > 0 => {
                let total_owned = u32::from(nq) + u32::from(material_owned_hq.unwrap_or(0));
                total_owned / u32::from(req) == craftable_u32
            }
            _ => false,
        };

        Some(WksRecipeNotebookReading {
            rect,
            eff_scale,
            title_score,
            n53_divider_verified: n53_ok,
            difficulty,
            durability: durability_u32 as u16,
            max_quality,
            craftable_count: craftable_u32 as u16,
            held_nq,
            held_hq_or_collectable,
            material_req_per_craft,
            material_owned_nq,
            material_owned_hq,
            material_self_consistent,
        })
    }
}

fn read_roi_uint(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    logical_roi: (f32, f32, f32, f32),
    family: DigitFontFamily,
    polarity: TextPolarity,
) -> Option<u32> {
    let roi = crop_logical_rect(frame, origin_x, origin_y, eff_scale, logical_roi)?;
    read_uint_with_family(&roi, DigitReadMode::Panel(polarity), family)
        .filter(|r| r.confidence >= 0.45)
        .map(|r| r.value)
}

/// Read `N36` row 2 (`\ue03c<HQ>` or `\ue03d<Collectable>`): because the right-aligned text has a
/// leading special glyph icon (`\ue03c` HQ diamond or `\ue03d` collectable cube) right before the
/// digits, scan the right sub-strip (trimmed past the leading glyph gap) using polarity-invariant
/// L1 foreground extraction (`P6` / `P1b`) so Light/Classic/Clear themes work identically to Dark.
fn read_n36_row2_hq_or_collectable(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    logical_roi: (f32, f32, f32, f32),
    polarity: TextPolarity,
) -> Option<u32> {
    let roi = crop_logical_rect(frame, origin_x, origin_y, eff_scale, logical_roi)?;
    let (w, h) = roi.dimensions();
    if w < 8 || h < 6 {
        return None;
    }

    let fg = extract_panel_text_foreground(&roi, PanelBgMode::BlockColMedian1D, polarity)?;
    if fg.peak < 36.0 {
        return None;
    }
    let thr = (fg.peak * 0.34).max(26.0);
    let wu = fg.width;
    let hu = fg.height;

    let mut fg_px = 0usize;
    let mut col_fg = vec![false; wu];
    for y in 0..hu {
        let row_off = y * wu;
        for x in 0..wu {
            if fg.data[row_off + x] >= thr {
                fg_px += 1;
                col_fg[x] = true;
            }
        }
    }
    if fg_px < 4 {
        return None;
    }

    // Find connected horizontal spans of foreground columns.
    let mut spans: Vec<(u32, u32)> = Vec::new();
    let mut x = 0usize;
    while x < wu {
        if col_fg[x] {
            let start = x as u32;
            while x < wu && col_fg[x] {
                x += 1;
            }
            spans.push((start, x as u32));
        } else {
            x += 1;
        }
    }

    let digit_mode = DigitReadMode::Panel(polarity);
    // If there are >=2 spans and the leftmost span looks like the ~10-14px wide `\ue03c`/`\ue03d`
    // icon, crop strictly after the first span!
    if spans.len() >= 2 {
        let first_w = spans[0].1 - spans[0].0;
        let icon_min = (6.0 * eff_scale).round() as u32;
        let icon_max = (18.0 * eff_scale).round() as u32;
        if first_w >= icon_min && first_w <= icon_max {
            let digit_x0 = spans[1].0.saturating_sub(2);
            let digit_w = w.saturating_sub(digit_x0);
            if digit_w >= 4 {
                let sub = imageops::crop_imm(&roi, digit_x0, 0, digit_w, h).to_image();
                if let Some(res) = read_uint_with_family(&sub, digit_mode, DigitFontFamily::Regular)
                    && res.confidence >= 0.45
                {
                    return Some(res.value);
                }
            }
        }
    }

    read_uint_with_family(&roi, digit_mode, DigitFontFamily::Regular)
        .filter(|r| r.confidence >= 0.50)
        .map(|r| r.value)
}

/// Snap `(origin_x, origin_y)` onto the exact `WindowA_Line` groove-ridge pair of `N53`
/// (`x = 340.0` logical) and `N51` (`y = 36.0` logical) within `±6.0` logical px.
///
/// On real DX11 `WindowA` frames (`DarkPanel` / `ClassicBlue`), `WindowA_Line` renders a crisp
/// dark groove (`ΔL <= -12`) at exact `x = 340` / `y = 36` immediately followed `~1.3` logical px
/// right/below by a bright bevel ridge (`ΔL >= +14`). When a frame does not contain that bevel
/// pair (e.g. minimal synthetic test frames), the corresponding axis stays unchanged.
fn snap_origin_to_n53_n51_dividers(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
) -> (f32, f32, bool) {
    let (fw, fh) = frame.dimensions();
    if fw < 16 || fh < 16 {
        return (origin_x, origin_y, false);
    }

    let ridge_min = (0.8 * eff_scale).round().max(1.0) as usize;
    let ridge_max = (2.3 * eff_scale).round().max(ridge_min as f32 + 1.0) as usize;
    let search_half = 6.0 * eff_scale;

    // 1. Vertical divider `N53` (`x = 340.0`, clean span `y = 80..240`, clear of `N51`/`N52`).
    let mut snapped_x = origin_x;
    let mut n53_snapped = false;
    let vy0 = (origin_y + 80.0 * eff_scale).round().clamp(0.0, fh as f32) as u32;
    let vy1 = (origin_y + 240.0 * eff_scale).round().clamp(0.0, fh as f32) as u32;
    if vy1.saturating_sub(vy0) >= 24 {
        let nominal_x = origin_x + WKS_NB_N53_DIVIDER_X_LOGICAL * eff_scale;
        let bx0 = (nominal_x - search_half)
            .floor()
            .clamp(0.0, (fw - 1) as f32) as u32;
        let bx1 = (nominal_x + search_half + ridge_max as f32)
            .ceil()
            .clamp(0.0, (fw - 1) as f32) as u32;
        if bx1 > bx0 + ridge_min as u32 {
            let n_cols = (bx1 - bx0 + 1) as usize;
            let span_f = (vy1 - vy0) as f32;
            let mut col_means = Vec::with_capacity(n_cols);
            for x in bx0..=bx1 {
                let mut sum = 0.0f32;
                for y in vy0..vy1 {
                    let px = frame.get_pixel(x, y);
                    sum += pixel_lum(px[0], px[1], px[2]);
                }
                col_means.push(sum / span_f);
            }
            let mut sorted = col_means.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let bg_lum = sorted[sorted.len() / 2];

            let mut best: Option<(usize, f32)> = None;
            for i in 0..n_cols {
                let dark_drop = bg_lum - col_means[i];
                if dark_drop < 10.0 {
                    continue;
                }
                let mut best_ridge = 0.0f32;
                for d in ridge_min..=ridge_max {
                    if i + d < n_cols {
                        best_ridge = best_ridge.max(col_means[i + d] - bg_lum);
                    }
                }
                if best_ridge >= 12.0 {
                    let score = dark_drop + best_ridge;
                    if best.is_none_or(|(_, bs)| score > bs) {
                        best = Some((i, score));
                    }
                }
            }
            if let Some((best_i, _)) = best {
                let dark_x = (bx0 as usize + best_i) as f32;
                snapped_x = dark_x - WKS_NB_N53_DIVIDER_X_LOGICAL * eff_scale;
                n53_snapped = true;
            } else {
                // Theme-agnostic single-line fallback (Light/Clear themes thin dark/bright/colored divider)
                let mut col_rgb = Vec::with_capacity(n_cols);
                for x in bx0..=bx1 {
                    let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
                    for y in vy0..vy1 {
                        let px = frame.get_pixel(x, y);
                        sr += f32::from(px[0]);
                        sg += f32::from(px[1]);
                        sb += f32::from(px[2]);
                    }
                    col_rgb.push([sr / span_f, sg / span_f, sb / span_f]);
                }
                let mut rs: Vec<f32> = col_rgb.iter().map(|c| c[0]).collect();
                let mut gs: Vec<f32> = col_rgb.iter().map(|c| c[1]).collect();
                let mut bs: Vec<f32> = col_rgb.iter().map(|c| c[2]).collect();
                rs.sort_by(|a, b| a.total_cmp(b));
                gs.sort_by(|a, b| a.total_cmp(b));
                bs.sort_by(|a, b| a.total_cmp(b));
                let bg_rgb = [rs[rs.len() / 2], gs[gs.len() / 2], bs[bs.len() / 2]];

                let mut best_line: Option<(usize, f32)> = None;
                for (i, rgb) in col_rgb.iter().enumerate() {
                    let dev = (rgb[0] - bg_rgb[0])
                        .abs()
                        .max((rgb[1] - bg_rgb[1]).abs())
                        .max((rgb[2] - bg_rgb[2]).abs());
                    if dev >= 14.0 && best_line.is_none_or(|(_, bd)| dev > bd) {
                        best_line = Some((i, dev));
                    }
                }
                if let Some((best_i, _)) = best_line {
                    let line_x = (bx0 as usize + best_i) as f32;
                    snapped_x = line_x - WKS_NB_N53_DIVIDER_X_LOGICAL * eff_scale;
                    n53_snapped = true;
                }
            }
        }
    }

    // 2. Horizontal divider `N51` (`y = 36.0`, clean span `x = 120..330`, right of title & left of `N53`).
    let mut snapped_y = origin_y;
    let hx0 = (snapped_x + 120.0 * eff_scale)
        .round()
        .clamp(0.0, fw as f32) as u32;
    let hx1 = (snapped_x + 330.0 * eff_scale)
        .round()
        .clamp(0.0, fw as f32) as u32;
    if hx1.saturating_sub(hx0) >= 24 {
        let nominal_y = origin_y + WKS_NB_N51_DIVIDER_Y_LOGICAL * eff_scale;
        let by0 = (nominal_y - search_half)
            .floor()
            .clamp(0.0, (fh - 1) as f32) as u32;
        let by1 = (nominal_y + search_half + ridge_max as f32)
            .ceil()
            .clamp(0.0, (fh - 1) as f32) as u32;
        if by1 > by0 + ridge_min as u32 {
            let n_rows = (by1 - by0 + 1) as usize;
            let span_f = (hx1 - hx0) as f32;
            let mut row_means = Vec::with_capacity(n_rows);
            for y in by0..=by1 {
                let mut sum = 0.0f32;
                for x in hx0..hx1 {
                    let px = frame.get_pixel(x, y);
                    sum += pixel_lum(px[0], px[1], px[2]);
                }
                row_means.push(sum / span_f);
            }
            let mut sorted = row_means.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let bg_lum = sorted[sorted.len() / 2];

            let mut best: Option<(usize, f32)> = None;
            for i in 0..n_rows {
                let dark_drop = bg_lum - row_means[i];
                if dark_drop < 10.0 {
                    continue;
                }
                let mut best_ridge = 0.0f32;
                for d in ridge_min..=ridge_max {
                    if i + d < n_rows {
                        best_ridge = best_ridge.max(row_means[i + d] - bg_lum);
                    }
                }
                if best_ridge >= 12.0 {
                    let score = dark_drop + best_ridge;
                    if best.is_none_or(|(_, bs)| score > bs) {
                        best = Some((i, score));
                    }
                }
            }
            if let Some((best_i, _)) = best {
                let dark_y = (by0 as usize + best_i) as f32;
                snapped_y = dark_y - WKS_NB_N51_DIVIDER_Y_LOGICAL * eff_scale;
            } else {
                // Polarity-invariant L1 D4 fallback for single-line themes (Light/Clear/Classic)
                let half_k = (2.5 * eff_scale).round().clamp(2.0, 5.0) as usize;
                if let Some(line) =
                    detect_structural_line_1d(frame, hx0, hx1, by0, by1, half_k, 12.0, 0.55)
                {
                    snapped_y = line.y as f32 - WKS_NB_N51_DIVIDER_Y_LOGICAL * eff_scale;
                }
            }
        }
    }

    (snapped_x, snapped_y, n53_snapped)
}

fn verify_n53_vertical_divider(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
) -> bool {
    let (fw, fh) = frame.dimensions();
    let y0 = (origin_y + 46.0 * eff_scale).round().clamp(0.0, fh as f32) as u32;
    let y1 = (origin_y + 260.0 * eff_scale).round().clamp(0.0, fh as f32) as u32;
    let span = y1.saturating_sub(y0);
    if span < 32 || fw < 8 {
        return false;
    }

    let ref_x_f = (origin_x + (WKS_NB_N53_DIVIDER_X_LOGICAL + 6.0) * eff_scale).round();
    if ref_x_f < 0.0 || ref_x_f >= fw as f32 {
        return false;
    }
    let ref_x = ref_x_f as u32;

    let band_x0 = (origin_x + (WKS_NB_N53_DIVIDER_X_LOGICAL - 2.0) * eff_scale)
        .floor()
        .clamp(0.0, (fw - 1) as f32) as u32;
    let band_x1 = (origin_x + (WKS_NB_N53_DIVIDER_X_LOGICAL + 4.0) * eff_scale)
        .ceil()
        .clamp(0.0, (fw - 1) as f32) as u32;

    for x in band_x0..=band_x1 {
        if x == ref_x {
            continue;
        }
        let mut contrast_rows = 0usize;
        for y in y0..y1 {
            let px = frame.get_pixel(x, y);
            let rpx = frame.get_pixel(ref_x, y);
            let max_diff = px[0]
                .abs_diff(rpx[0])
                .max(px[1].abs_diff(rpx[1]))
                .max(px[2].abs_diff(rpx[2]));
            if max_diff >= 12 {
                contrast_rows += 1;
            }
        }
        if contrast_rows * 100 >= (span as usize) * 50 {
            return true;
        }
    }
    false
}

fn verify_cosmic_header_strip(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    logical_roi: (f32, f32, f32, f32),
) -> Option<f32> {
    let roi = crop_logical_rect(frame, origin_x, origin_y, eff_scale, logical_roi)?;
    let (w, h) = roi.dimensions();
    if w < 24 || h < 8 {
        return None;
    }
    let mut lums = Vec::with_capacity((w * h) as usize);
    for px in roi.pixels() {
        lums.push(pixel_lum(px[0], px[1], px[2]));
    }
    if lums.len() < 32 {
        return None;
    }
    lums.sort_by(|a, b| a.total_cmp(b));
    let n = lums.len();
    let median = lums[n / 2];
    let iqr = lums[(n * 3) / 4] - lums[n / 4];
    ((MIN_COSMIC_HEADER_MEDIAN_LUM..=MAX_COSMIC_HEADER_MEDIAN_LUM).contains(&median)
        && iqr <= MAX_COSMIC_HEADER_IQR)
        .then_some(median)
}

fn crop_logical_rect(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    logical_roi: (f32, f32, f32, f32),
) -> Option<RgbaImage> {
    let (fw, fh) = frame.dimensions();
    let x0 = (origin_x + logical_roi.0 * eff_scale).floor().max(0.0) as u32;
    let y0 = (origin_y + logical_roi.1 * eff_scale).floor().max(0.0) as u32;
    let x1 = (origin_x + (logical_roi.0 + logical_roi.2) * eff_scale)
        .ceil()
        .clamp(0.0, fw as f32) as u32;
    let y1 = (origin_y + (logical_roi.1 + logical_roi.3) * eff_scale)
        .ceil()
        .clamp(0.0, fh as f32) as u32;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return None;
    }
    Some(imageops::crop_imm(frame, x0, y0, x1 - x0, y1 - y0).to_image())
}

fn score_crop_against_template(crop: &TextForegroundCrop, tmpl: &TextTemplate) -> f32 {
    let resized = resample_bilinear(
        &crop.pixels,
        crop.width,
        crop.height,
        tmpl.width,
        tmpl.height,
    );
    best_shift_zncc(&resized, &tmpl.norm_pixels, tmpl.width, tmpl.height)
}

fn clamp_window_rect(mut rect: PixelRect, frame_w: u32, frame_h: u32) -> Option<PixelRect> {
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

fn sanitize_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

#[inline]
fn pixel_lum(r: u8, g: u8, b: u8) -> f32 {
    0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font_bank::{DigitFontFamily, offline_font_bank};

    #[test]
    fn wks_mission_board_debouncer_requires_two_open_and_two_closed_frames() {
        let mut deb = WksMissionBoardDebouncer::default();
        assert!(!deb.observe(true));
        assert!(!deb.is_confirmed_open());
        assert!(!deb.observe(true));
        assert!(deb.is_confirmed_open());
        // Single closed glitch does NOT fire close edge
        assert!(!deb.observe(false));
        assert!(deb.is_confirmed_open());
        assert!(!deb.observe(true));
        assert!(deb.is_confirmed_open());
        // Two consecutive closed frames fire close edge exactly once
        assert!(!deb.observe(false));
        assert!(deb.observe(false));
        assert!(!deb.is_confirmed_open());
        assert!(!deb.observe(false));
    }

    #[test]
    fn wks_mission_board_projection_falls_back_to_uld_center_default() {
        let reader = WksMissionBoardReader::default();
        let (rect, src, scale) = reader
            .project_window_rect(1920, 1080)
            .expect("projected rect");
        assert_eq!(src, CraftLogRectSource::UldDefault);
        assert!((scale - 1.0).abs() < 1e-3);
        assert!((rect.width - WKS_MISSION_BASE_WIDTH).abs() < 1.0);
        assert!((rect.height - WKS_MISSION_BASE_HEIGHT).abs() < 1.0);
        let (cx, cy) = rect.center();
        assert!((cx - 960.0).abs() < 1.0);
        assert!((cy - 540.0).abs() < 1.0);
    }

    #[derive(Debug, Clone, Copy, Default)]
    struct TestBitmapFont;

    impl TestBitmapFont {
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

    impl BitmapTextFont for TestBitmapFont {
        fn source_label(&self) -> &str {
            "cosmic-test-font"
        }

        fn line_height(&self) -> u32 {
            24
        }

        fn has_glyph(&self, ch: char) -> bool {
            !ch.is_control()
        }

        fn glyph_bitmap(&self, ch: char) -> Option<ffprofile::GlyphBitmap> {
            if ch.is_control() || ch.is_whitespace() {
                return None;
            }
            let w = if ch.is_ascii() { 12usize } else { 20usize };
            let h = 20usize;
            let mut buf = vec![0.0f32; w * h];
            let mut seed = Self::hash64(
                (ch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517c_c1b7_2722_0a95,
            );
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
            Some(ffprofile::GlyphBitmap {
                codepoint: ch,
                width: w,
                height: h,
                advance_x: (w as i32) + 1,
                y_offset: 1,
                alpha,
            })
        }
    }

    fn paint_cjk_title(
        img: &mut RgbaImage,
        font: &dyn BitmapTextFont,
        x0: f32,
        y0: f32,
        px_size: f32,
        text: &str,
        color: [u8; 3],
    ) {
        let base_line_h = font.line_height().max(8) as f32;
        let scale = (px_size / base_line_h).clamp(0.35, 3.0);
        let mut pen_x = x0;
        for ch in text.chars() {
            if ch.is_whitespace() {
                pen_x += px_size * 0.4;
                continue;
            }
            if let Some(bm) = font.glyph_bitmap(ch) {
                let dst_w = ((bm.width as f32) * scale).round().max(1.0) as usize;
                let dst_h = ((bm.height as f32) * scale).round().max(1.0) as usize;
                let src: Vec<f32> = bm.alpha.iter().map(|&a| f32::from(a) / 255.0).collect();
                let resampled = resample_bilinear(&src, bm.width, bm.height, dst_w, dst_h);
                let ox = pen_x.round() as i32;
                let oy = (y0 + f32::from(bm.y_offset) * scale).round() as i32;
                for gy in 0..dst_h {
                    for gx in 0..dst_w {
                        let cov = resampled[gy * dst_w + gx];
                        if cov <= 0.01 {
                            continue;
                        }
                        let px = ox + gx as i32;
                        let py = oy + gy as i32;
                        if px >= 0
                            && py >= 0
                            && (px as u32) < img.width()
                            && (py as u32) < img.height()
                        {
                            let dst = img.get_pixel_mut(px as u32, py as u32);
                            for c in 0..3 {
                                dst[c] = (f32::from(dst[c]) * (1.0 - cov)
                                    + f32::from(color[c]) * cov)
                                    .round()
                                    .clamp(0.0, 255.0)
                                    as u8;
                            }
                            dst[3] = 255;
                        }
                    }
                }
                pen_x += (bm.advance_x.max(1) as f32) * scale;
            }
        }
    }

    /// Build a synthetic `WKSMission` frame matching real DX11 `WKSWindowFrame` geometry:
    /// dark metallic outer border + bright gold top ruler (`y = 0..20.5`), translucent
    /// blue-violet Cosmic header (`y = 22..53`, alpha-blended over `world_bg`), crisp white
    /// title at `(28, 32)`, and decorative white accent line at `y = 54..58`.
    fn make_synthetic_wks_mission_frame(
        title: &str,
        panel_width: u32,
        world_bg: [u8; 3],
        font: &dyn BitmapTextFont,
    ) -> RgbaImage {
        let mut frame = RgbaImage::from_pixel(
            1920,
            1080,
            image::Rgba([world_bg[0], world_bg[1], world_bg[2], 255]),
        );
        // ULD default Center (50%, 50%) at 1.0x scale -> ox = 465, oy = 219
        let ox = ((1920.0 - WKS_MISSION_BASE_WIDTH) * 0.5).round() as u32;
        let oy = ((1080.0 - WKS_MISSION_BASE_HEIGHT) * 0.5).round() as u32;
        let pw = panel_width;
        let ph = WKS_MISSION_BASE_HEIGHT as u32;

        // 1. Metallic outer frame + gold top ruler (`y = 0..21`)
        for y in oy..(oy + ph).min(1080) {
            for x in ox..(ox + pw).min(1920) {
                let ly = y - oy;
                let lx = x - ox;
                if ly < 21 || ly >= ph - 12 || lx < 17 || lx >= pw.saturating_sub(17) {
                    let col = if (2..=11).contains(&ly) && lx >= 10 && lx + 10 < pw {
                        [225, 198, 152, 255] // gold top ruler trim
                    } else if ly == 20 || ly == 0 || lx == 0 || lx == 16 {
                        [18, 22, 24, 255] // crisp dark border line
                    } else {
                        [62, 64, 70, 255] // metallic frame body
                    };
                    frame.put_pixel(x, y, image::Rgba(col));
                } else {
                    // Semi-transparent blue-violet Cosmic interior (`alpha = 0.62` over `world_bg`)
                    let base = [82.0f32, 100.0, 178.0];
                    let alpha = 0.62f32;
                    let r = (base[0] * alpha + f32::from(world_bg[0]) * (1.0 - alpha))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let g = (base[1] * alpha + f32::from(world_bg[1]) * (1.0 - alpha))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let b = (base[2] * alpha + f32::from(world_bg[2]) * (1.0 - alpha))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    frame.put_pixel(x, y, image::Rgba([r, g, b, 255]));
                }
            }
        }

        // 2. Decorative white accent line at `y = 54..57`
        for y in (oy + 54)..(oy + 57).min(1080) {
            for x in (ox + 28)..(ox + pw.saturating_sub(28)).min(1920) {
                frame.put_pixel(x, y, image::Rgba([225, 232, 248, 255]));
            }
        }

        // 3. White title text at logical `(28, 31)`, ~15px height
        paint_cjk_title(
            &mut frame,
            font,
            (ox + 28) as f32,
            (oy + 31) as f32,
            16.0,
            title,
            [248, 250, 255],
        );
        frame
    }

    #[test]
    fn wks_mission_board_detects_translucent_blue_violet_panel_over_dark_and_bright_backgrounds() {
        let font = TestBitmapFont;
        let reader = WksMissionBoardReader::default();

        // Dark shadowed ground (L ≈ 68 -> blended header L ≈ 108)
        let dark_bg_frame = make_synthetic_wks_mission_frame(
            "探索任务",
            WKS_MISSION_BASE_WIDTH as u32,
            [68, 72, 48],
            &font,
        );
        let det_dark = reader
            .detect_open_with_font(&dark_bg_frame, Some(&font))
            .expect("must detect translucent WKSMission over shadowed background");
        assert!(det_dark.score >= 0.70, "score={}", det_dark.score);
        assert!(det_dark.margin >= 0.15, "margin={}", det_dark.margin);

        // Bright sunlit Cosmic base floor (L = 235 -> blended header L ≈ 158, well above old 110 cap!)
        let bright_bg_frame = make_synthetic_wks_mission_frame(
            "探索任务",
            WKS_MISSION_BASE_WIDTH as u32,
            [235, 238, 240],
            &font,
        );
        let det_bright = reader
            .detect_open_with_font(&bright_bg_frame, Some(&font))
            .expect("must detect translucent WKSMission over bright sunlit background");
        assert!(det_bright.score >= 0.70, "score={}", det_bright.score);
        assert!(det_bright.margin >= 0.15, "margin={}", det_bright.margin);

        // Even when FFXIV.cfg uses Light/ClearWhite/ClearPink (`DarkOnLight`), WKSMission's
        // dedicated white-on-blue-violet title still detects cleanly via AutoBlind fallback!
        let light_theme_reader =
            WksMissionBoardReader::default().with_text_polarity(TextPolarity::DarkOnLight);
        let det_light_cfg = light_theme_reader
            .detect_open_with_font(&dark_bg_frame, Some(&font))
            .expect("must detect WKSMission even when FFXIV.cfg polarity is DarkOnLight");
        assert!(det_light_cfg.score >= 0.70, "score={}", det_light_cfg.score);
    }

    #[test]
    fn wks_mission_board_rejects_confusable_cosmic_windows_and_blank_frames() {
        let font = TestBitmapFont;
        let reader = WksMissionBoardReader::default();

        // 1. Confusable title "当前任务" (`WKSMissionInfomation`) even on same blue-violet chrome
        let info_frame = make_synthetic_wks_mission_frame(
            "当前任务",
            WKS_MISSION_BASE_WIDTH as u32,
            [95, 100, 110],
            &font,
        );
        assert!(
            reader
                .detect_open_with_font(&info_frame, Some(&font))
                .is_none(),
            "must reject WKSMissionInfomation title 当前任务"
        );

        // 2. Confusable title "宇宙制作笔记" (`WKSRecipeNotebook`)
        let nb_frame = make_synthetic_wks_mission_frame(
            "宇宙制作笔记",
            WKS_MISSION_BASE_WIDTH as u32,
            [60, 62, 68],
            &font,
        );
        assert!(
            reader
                .detect_open_with_font(&nb_frame, Some(&font))
                .is_none(),
            "must reject WKSRecipeNotebook title 宇宙制作笔记"
        );

        // 3. Blank uniform frame
        let blank = RgbaImage::from_pixel(1920, 1080, image::Rgba([95, 110, 175, 255]));
        assert!(reader.detect_open_with_font(&blank, Some(&font)).is_none());
    }

    fn paint_offline_digits(
        img: &mut RgbaImage,
        x_right: i32,
        y_top: i32,
        text: &str,
        family: DigitFontFamily,
        color: [u8; 4],
    ) {
        let bank = offline_font_bank();
        let fam = match family {
            DigitFontFamily::Geometric => &bank.geometric,
            DigitFontFamily::Condensed => &bank.condensed,
            _ => &bank.regular,
        };
        let glyphs: Vec<_> = text
            .chars()
            .filter_map(|ch| fam.base_digits.iter().find(|g| g.ch == ch))
            .collect();
        let total_w: i32 = glyphs
            .iter()
            .map(|g| g.w as i32 + 2)
            .sum::<i32>()
            .saturating_sub(2);
        let mut cur_x = x_right - total_w;
        for g in glyphs {
            let h = g.raw.len() / g.w.max(1);
            for gy in 0..h {
                for gx in 0..g.w {
                    let v = g.raw[gy * g.w + gx];
                    if v > 0.25 {
                        let px = cur_x + gx as i32;
                        let py = y_top + gy as i32;
                        if px >= 0
                            && py >= 0
                            && (px as u32) < img.width()
                            && (py as u32) < img.height()
                        {
                            let dst = img.get_pixel_mut(px as u32, py as u32);
                            for c in 0..3 {
                                dst[c] = ((f32::from(dst[c]) * (1.0 - v)) + f32::from(color[c]) * v)
                                    .round()
                                    .clamp(0.0, 255.0)
                                    as u8;
                            }
                            dst[3] = 255;
                        }
                    }
                }
            }
            cur_x += g.w as i32 + 2;
        }
    }

    #[test]
    fn wks_recipe_notebook_reader_parses_tl105_rois_and_material_consistency() {
        // Render at 1.5x scale (1107x625.5 px window, matching real DX11 1.5x where offline
        // Regular/Geometric glyphs match exact native pixel proportions).
        let sc = 1.5f32;
        let mut frame = RgbaImage::from_pixel(1280, 720, image::Rgba([48, 48, 48, 255]));
        let ox = 60.0f32;
        let oy = 40.0f32;

        // Paint WindowA_Line groove + bright ridge for N53 (x = 340) and N51 (y = 36)
        let div_x = (ox + WKS_NB_N53_DIVIDER_X_LOGICAL * sc).round() as u32;
        for y in ((oy + 40.0 * sc) as u32)..((oy + 300.0 * sc) as u32) {
            frame.put_pixel(div_x, y, image::Rgba([22, 22, 22, 255]));
            frame.put_pixel(div_x + 2, y, image::Rgba([112, 112, 112, 255]));
        }
        let div_y = (oy + WKS_NB_N51_DIVIDER_Y_LOGICAL * sc).round() as u32;
        for x in ((ox + 20.0 * sc) as u32)..((ox + 700.0 * sc) as u32) {
            frame.put_pixel(x, div_y, image::Rgba([22, 22, 22, 255]));
            frame.put_pixel(x, div_y + 2, image::Rgba([112, 112, 112, 255]));
        }

        // Paint N31 bright divider ridge at y = 112.7 (must NOT bleed into N30 max_quality ROI)
        let n31_dark = (oy + 111.0 * sc).round() as u32;
        let n31_bright = (oy + 112.7 * sc).round() as u32;
        for x in ((ox + 622.0 * sc) as u32)..((ox + 714.0 * sc) as u32) {
            frame.put_pixel(x, n31_dark, image::Rgba([20, 20, 20, 255]));
            frame.put_pixel(x, n31_bright, image::Rgba([108, 108, 108, 255]));
        }
        // Paint N43 N19 bright divider ridge at y = 226.7 (must NOT bleed into N43 N12/N15 ROIs)
        let n19_dark = (oy + 225.0 * sc).round() as u32;
        let n19_bright = (oy + 226.7 * sc).round() as u32;
        for x in ((ox + 446.0 * sc) as u32)..((ox + 540.0 * sc) as u32) {
            frame.put_pixel(x, n19_dark, image::Rgba([22, 22, 22, 255]));
            frame.put_pixel(x, n19_bright, image::Rgba([108, 108, 108, 255]));
        }

        // Paint N22 difficulty = 12300, N25 durability = 60, N30 max_quality = 2500
        paint_offline_digits(
            &mut frame,
            (ox + 505.0 * sc).round() as i32,
            (oy + 100.0 * sc).round() as i32,
            "12300",
            DigitFontFamily::Regular,
            [238, 225, 197, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 505.0 * sc).round() as i32,
            (oy + 116.0 * sc).round() as i32,
            "60",
            DigitFontFamily::Regular,
            [238, 225, 197, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 709.0 * sc).round() as i32,
            (oy + 116.0 * sc).round() as i32,
            "2500",
            DigitFontFamily::Regular,
            [185, 185, 185, 255],
        );

        // Paint N34 craftable = 2, N36 held row1 NQ = 0, row2 HQ icon + "1"
        paint_offline_digits(
            &mut frame,
            (ox + 505.0 * sc).round() as i32,
            (oy + 144.0 * sc).round() as i32,
            "2",
            DigitFontFamily::Regular,
            [212, 212, 212, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 709.0 * sc).round() as i32,
            (oy + 144.0 * sc).round() as i32,
            "0",
            DigitFontFamily::Regular,
            [212, 212, 212, 255],
        );
        // Leading ~10 logical px collectable/HQ glyph at x=686..696, followed by digit "1" at right
        for py in ((oy + 158.0 * sc) as u32)..((oy + 168.0 * sc) as u32) {
            for px in ((ox + 684.0 * sc) as u32)..((ox + 694.0 * sc) as u32) {
                frame.put_pixel(px, py, image::Rgba([220, 220, 220, 255]));
            }
        }
        paint_offline_digits(
            &mut frame,
            (ox + 709.0 * sc).round() as i32,
            (oy + 158.0 * sc).round() as i32,
            "1",
            DigitFontFamily::Regular,
            [212, 212, 212, 255],
        );

        // Paint N43 material 1: N4 req = 1, N12 owned NQ = 2, N15 owned HQ = 0
        paint_offline_digits(
            &mut frame,
            (ox + 384.0 * sc).round() as i32,
            (oy + 207.5 * sc).round() as i32,
            "1",
            DigitFontFamily::Geometric,
            [211, 238, 233, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 471.0 * sc).round() as i32,
            (oy + 230.0 * sc).round() as i32,
            "2",
            DigitFontFamily::Regular,
            [170, 170, 170, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 519.0 * sc).round() as i32,
            (oy + 230.0 * sc).round() as i32,
            "0",
            DigitFontFamily::Regular,
            [170, 170, 170, 255],
        );

        // Feed a (-2.0, -2.0) logical drifted prior origin (matching ADDON.DAT drift in real DX11 captures)
        // and verify N53/N51 divider snap locks back to exact (ox, oy) and reads every field cleanly!
        let drifted_x = ox - 2.0 * sc;
        let drifted_y = oy - 2.0 * sc;
        let drifted_rect = PixelRect::new(
            drifted_x,
            drifted_y,
            WKS_RECIPE_NOTEBOOK_BASE_WIDTH * sc,
            417.0 * sc,
        );
        let reading = WksRecipeNotebookReader::read_at_origin(
            &frame,
            drifted_rect,
            drifted_x,
            drifted_y,
            sc,
            0.90,
        )
        .expect("synthetic WKSRecipeNotebook reading with divider snap");
        assert!(reading.n53_divider_verified);
        assert!(
            (reading.rect.x - ox).abs() <= 0.75 && (reading.rect.y - oy).abs() <= 0.75,
            "expected snapped origin ({ox}, {oy}), got ({}, {})",
            reading.rect.x,
            reading.rect.y
        );
        assert_eq!(reading.difficulty, 12300);
        assert_eq!(reading.durability, 60);
        assert_eq!(reading.max_quality, 2500);
        assert_eq!(reading.craftable_count, 2);
        assert_eq!(reading.held_nq, 0);
        assert_eq!(reading.held_hq_or_collectable, 1);
        assert_eq!(reading.material_req_per_craft, Some(1));
        assert_eq!(reading.material_owned_nq, Some(2));
        assert_eq!(reading.material_owned_hq, Some(0));
        assert!(reading.material_self_consistent);
    }

    #[test]
    fn wks_recipe_notebook_reader_supports_light_theme_inverted_polarity_and_thin_dividers() {
        // Light theme (T1 warm beige panel `[235, 229, 214]`, dark text `[38, 34, 30]`,
        // single thin dark N53/N51 structural dividers without bright bevel ridge).
        let sc = 1.5f32;
        let mut frame = RgbaImage::from_pixel(1280, 720, image::Rgba([235, 229, 214, 255]));
        let ox = 60.0f32;
        let oy = 40.0f32;

        // Paint thin dark N53 vertical & N51 horizontal dividers
        let div_x = (ox + WKS_NB_N53_DIVIDER_X_LOGICAL * sc).round() as u32;
        for y in ((oy + 40.0 * sc) as u32)..((oy + 300.0 * sc) as u32) {
            frame.put_pixel(div_x, y, image::Rgba([165, 156, 138, 255]));
        }
        let div_y = (oy + WKS_NB_N51_DIVIDER_Y_LOGICAL * sc).round() as u32;
        for x in ((ox + 20.0 * sc) as u32)..((ox + 700.0 * sc) as u32) {
            frame.put_pixel(x, div_y, image::Rgba([165, 156, 138, 255]));
        }

        let dark_ink = [38, 34, 30, 255];
        paint_offline_digits(
            &mut frame,
            (ox + 505.0 * sc).round() as i32,
            (oy + 100.0 * sc).round() as i32,
            "9800",
            DigitFontFamily::Regular,
            dark_ink,
        );
        paint_offline_digits(
            &mut frame,
            (ox + 505.0 * sc).round() as i32,
            (oy + 116.0 * sc).round() as i32,
            "55",
            DigitFontFamily::Regular,
            dark_ink,
        );
        paint_offline_digits(
            &mut frame,
            (ox + 709.0 * sc).round() as i32,
            (oy + 116.0 * sc).round() as i32,
            "4200",
            DigitFontFamily::Regular,
            dark_ink,
        );
        paint_offline_digits(
            &mut frame,
            (ox + 505.0 * sc).round() as i32,
            (oy + 144.0 * sc).round() as i32,
            "3",
            DigitFontFamily::Regular,
            dark_ink,
        );
        paint_offline_digits(
            &mut frame,
            (ox + 709.0 * sc).round() as i32,
            (oy + 144.0 * sc).round() as i32,
            "1",
            DigitFontFamily::Regular,
            dark_ink,
        );
        // Dark HQ/Collectable glyph + digit "2" on Light theme row 2
        for py in ((oy + 158.0 * sc) as u32)..((oy + 168.0 * sc) as u32) {
            for px in ((ox + 684.0 * sc) as u32)..((ox + 694.0 * sc) as u32) {
                frame.put_pixel(px, py, image::Rgba(dark_ink));
            }
        }
        paint_offline_digits(
            &mut frame,
            (ox + 709.0 * sc).round() as i32,
            (oy + 158.0 * sc).round() as i32,
            "2",
            DigitFontFamily::Regular,
            dark_ink,
        );
        paint_offline_digits(
            &mut frame,
            (ox + 384.0 * sc).round() as i32,
            (oy + 207.5 * sc).round() as i32,
            "1",
            DigitFontFamily::Geometric,
            dark_ink,
        );
        paint_offline_digits(
            &mut frame,
            (ox + 471.0 * sc).round() as i32,
            (oy + 230.0 * sc).round() as i32,
            "3",
            DigitFontFamily::Regular,
            dark_ink,
        );
        paint_offline_digits(
            &mut frame,
            (ox + 519.0 * sc).round() as i32,
            (oy + 230.0 * sc).round() as i32,
            "0",
            DigitFontFamily::Regular,
            dark_ink,
        );

        let drifted_x = ox + 2.0 * sc;
        let drifted_y = oy - 2.0 * sc;
        let drifted_rect = PixelRect::new(
            drifted_x,
            drifted_y,
            WKS_RECIPE_NOTEBOOK_BASE_WIDTH * sc,
            417.0 * sc,
        );
        for polarity in [TextPolarity::AutoBlind, TextPolarity::DarkOnLight] {
            let reading = WksRecipeNotebookReader::read_at_origin_with_polarity(
                &frame,
                drifted_rect,
                drifted_x,
                drifted_y,
                sc,
                0.88,
                polarity,
            )
            .expect("Light-theme WKSRecipeNotebook reading must succeed");
            assert!(reading.n53_divider_verified);
            assert!(
                (reading.rect.x - ox).abs() <= 1.0 && (reading.rect.y - oy).abs() <= 1.0,
                "polarity={polarity:?} expected snapped origin ({ox}, {oy}), got ({}, {})",
                reading.rect.x,
                reading.rect.y
            );
            assert_eq!(reading.difficulty, 9800);
            assert_eq!(reading.durability, 55);
            assert_eq!(reading.max_quality, 4200);
            assert_eq!(reading.craftable_count, 3);
            assert_eq!(reading.held_nq, 1);
            assert_eq!(reading.held_hq_or_collectable, 2);
            assert_eq!(reading.material_req_per_craft, Some(1));
            assert_eq!(reading.material_owned_nq, Some(3));
            assert_eq!(reading.material_owned_hq, Some(0));
            assert!(reading.material_self_consistent);
        }
    }

    #[test]
    fn wks_recipe_notebook_rois_are_strictly_disjoint_and_exclude_dividers() {
        let overlaps = |a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)| -> bool {
            let x_ov = a.0 < b.0 + b.2 && b.0 < a.0 + a.2;
            let y_ov = a.1 < b.1 + b.3 && b.1 < a.1 + a.3;
            x_ov && y_ov
        };
        let all = [
            ("title", WKS_NB_TITLE_ROI),
            ("n22_diff", WKS_NB_N22_DIFFICULTY_ROI),
            ("n25_dur", WKS_NB_N25_DURABILITY_ROI),
            ("n30_maxq", WKS_NB_N30_MAX_QUALITY_ROI),
            ("n34_craft", WKS_NB_N34_CRAFTABLE_ROI),
            ("n36_nq", WKS_NB_N36_HELD_NQ_ROI),
            ("n36_hq", WKS_NB_N36_HELD_HQ_ROI),
            ("n43_req", WKS_NB_N43_MAT1_REQ_ROI),
            ("n43_own_nq", WKS_NB_N43_MAT1_OWNED_NQ_ROI),
            ("n43_own_hq", WKS_NB_N43_MAT1_OWNED_HQ_ROI),
        ];
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert!(
                    !overlaps(all[i].1, all[j].1),
                    "WKSRecipeNotebook ROIs {} {:?} and {} {:?} overlap",
                    all[i].0,
                    all[i].1,
                    all[j].0,
                    all[j].1
                );
            }
        }
        // Title stays strictly above N51 (y = 36)
        assert!(WKS_NB_TITLE_ROI.1 + WKS_NB_TITLE_ROI.3 <= WKS_NB_N51_DIVIDER_Y_LOGICAL - 4.0);
        // N30 max_quality stays strictly below N31 bright ridge (y = 112.7)
        assert!(WKS_NB_N30_MAX_QUALITY_ROI.1 >= 113.5);
        // N43 N4 req stays strictly right of N53 (x = 340) and strictly left of N5 icon (x = 392)
        assert!(WKS_NB_N43_MAT1_REQ_ROI.0 >= WKS_NB_N53_DIVIDER_X_LOGICAL + 8.0);
        assert!(WKS_NB_N43_MAT1_REQ_ROI.0 + WKS_NB_N43_MAT1_REQ_ROI.2 <= 391.5);
        // N43 owned counts stay strictly below N43 N19 divider ridge (y = 226.7)
        assert!(WKS_NB_N43_MAT1_OWNED_NQ_ROI.1 >= 227.0);
        assert!(WKS_NB_N43_MAT1_OWNED_HQ_ROI.1 >= 227.0);
    }
}
