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

use std::sync::OnceLock;

use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use icexiv_data::dat::{AddonAnchor, AddonData, FfxivCfg};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::craft_log::{
    CraftLogDetection, CraftLogLandmark, CraftLogReader, CraftLogRectSource, CraftLogWindowKind,
    WKS_RECIPE_NOTEBOOK_BASE_WIDTH,
};
use crate::digit_ocr::{DigitFontFamily, DigitReadMode, read_uint_with_family};
use crate::text_match::{
    FontArc, TextForegroundCrop, TextTemplate, best_shift_zncc, extract_dark_panel_text_crop,
    resample_bilinear, shared_cjk_font,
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
// `N43` (`素材 1`) is outside `N15` and uses exact raw ULD coordinates (`y_m = 202`).

/// `N53` vertical structural divider between left list and right pane (`x = 340`, `y = 42..380`).
pub const WKS_NB_N53_DIVIDER_X_LOGICAL: f32 = 340.0;
/// `N22` Difficulty / Max Progress (`Axis 12pt Right`, runtime `abs = (442, 98, 64×16)`).
pub const WKS_NB_N22_DIFFICULTY_ROI: (f32, f32, f32, f32) = (438.0, 95.0, 72.0, 21.0);
/// `N25` Durability (`Axis 12pt Right`, runtime `abs = (442, 114, 64×16)`).
pub const WKS_NB_N25_DURABILITY_ROI: (f32, f32, f32, f32) = (438.0, 112.0, 72.0, 21.0);
/// `N30` Max Quality (`Axis 12pt Right`, runtime `abs = (634, 114, 76×16)`).
pub const WKS_NB_N30_MAX_QUALITY_ROI: (f32, f32, f32, f32) = (630.0, 112.0, 84.0, 21.0);
/// `N34` Craftable Count (`可制作数量`, `Axis 12pt Right`, runtime `abs = (434, 140, 72×20)`).
pub const WKS_NB_N34_CRAFTABLE_ROI: (f32, f32, f32, f32) = (432.0, 138.0, 78.0, 22.0);
/// `N36` Held Count Row 1 (NQ count, `Axis 12pt TopRight`, runtime `abs = (634, 142, 76×15)`).
pub const WKS_NB_N36_HELD_NQ_ROI: (f32, f32, f32, f32) = (632.0, 140.0, 80.0, 16.0);
/// `N36` Held Count Row 2 (optional `\ue03c` HQ / `\ue03d` Collectable count, `+14px` pitch).
pub const WKS_NB_N36_HELD_HQ_ROI: (f32, f32, f32, f32) = (632.0, 155.0, 80.0, 17.0);
/// `N43 N4` Material 1 Required per Craft (`Miedinger 20pt TopRight`, raw ULD `(346, 215, 44×24)`).
pub const WKS_NB_N43_MAT1_REQ_ROI: (f32, f32, f32, f32) = (344.0, 213.0, 48.0, 28.0);
/// `N43 N12` Material 1 Owned NQ (`Axis 12pt Center`, raw ULD `(447, 236, 42×21)`).
pub const WKS_NB_N43_MAT1_OWNED_NQ_ROI: (f32, f32, f32, f32) = (445.0, 234.0, 46.0, 23.0);
/// `N43 N15` Material 1 Owned HQ (`Axis 12pt Center`, raw ULD `(495, 236, 42×21)`).
pub const WKS_NB_N43_MAT1_OWNED_HQ_ROI: (f32, f32, f32, f32) = (493.0, 234.0, 46.0, 23.0);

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
    fn build(font: &FontArc) -> Option<Self> {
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

static SHARED_WKS_MISSION_TEMPLATES: OnceLock<Option<WksMissionTemplates>> = OnceLock::new();

fn shared_mission_templates() -> Option<&'static WksMissionTemplates> {
    SHARED_WKS_MISSION_TEMPLATES
        .get_or_init(|| {
            let font = shared_cjk_font()?;
            WksMissionTemplates::build(font)
        })
        .as_ref()
}

/// Lightweight presence-only detector for `WKSMission` (`990×642`, `0x968b3803`).
#[derive(Debug, Clone)]
pub struct WksMissionBoardReader {
    addon: AddonData,
    cfg: FfxivCfg,
    calibration: GeometryCalibration,
    buffer_to_game_scale: f32,
}

impl Default for WksMissionBoardReader {
    fn default() -> Self {
        Self {
            addon: AddonData::default(),
            cfg: FfxivCfg::default(),
            calibration: GeometryCalibration::default(),
            buffer_to_game_scale: 1.0,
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
        Self {
            addon,
            cfg,
            calibration,
            buffer_to_game_scale: sanitize_scale(buffer_to_game_scale),
        }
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
    }

    pub fn update_addon_and_cfg(&mut self, addon: AddonData, cfg: FfxivCfg) {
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
        self.detect_open_with_templates(frame, templates)
    }

    /// Detect using an explicit optional font (strictly fail-closed when `font` is `None`).
    pub fn detect_open_with_font(
        &self,
        frame: &RgbaImage,
        font: Option<&FontArc>,
    ) -> Option<WksMissionBoardDetection> {
        let font = font?;
        if shared_cjk_font().is_some_and(|shared| std::ptr::eq(font, shared)) {
            let templates = shared_mission_templates()?;
            return self.detect_open_with_templates(frame, templates);
        }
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
                verify_wks_mission_board(frame, ox, oy, eff_scale, templates)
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

fn verify_wks_mission_board(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    templates: &WksMissionTemplates,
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
    let roi = crop_logical_rect(frame, origin_x, origin_y, eff_scale, WKS_MISSION_TITLE_ROI)?;
    let crop = extract_dark_panel_text_crop(&roi)?;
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
        Self::read_from_detection(frame, &det)
    }

    /// Read `WKSRecipeNotebook` fields directly from an already-locked [`CraftLogDetection`].
    pub fn read_from_detection(
        frame: &RgbaImage,
        det: &CraftLogDetection,
    ) -> Option<WksRecipeNotebookReading> {
        if det.kind != CraftLogWindowKind::WKSRecipeNotebook {
            return None;
        }
        let eff_scale = (det.rect.width / WKS_RECIPE_NOTEBOOK_BASE_WIDTH).max(0.1);
        Self::read_at_origin(
            frame, det.rect, det.rect.x, det.rect.y, eff_scale, det.score,
        )
    }

    /// Read `WKSRecipeNotebook` fields given an explicit window origin and effective UI scale.
    pub fn read_at_origin(
        frame: &RgbaImage,
        rect: PixelRect,
        origin_x: f32,
        origin_y: f32,
        eff_scale: f32,
        title_score: f32,
    ) -> Option<WksRecipeNotebookReading> {
        if eff_scale < 0.45 {
            return None;
        }
        let n53_ok = verify_n53_vertical_divider(frame, origin_x, origin_y, eff_scale);

        // 1. Cross-check recipe fingerprint (`N22` difficulty, `N25` durability, `N30` max quality).
        //    These sit well below `N19/N28`, staying clean even during the post-accept blue splash!
        let difficulty = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N22_DIFFICULTY_ROI,
            DigitFontFamily::Regular,
        )?;
        let durability_u32 = read_roi_uint(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N25_DURABILITY_ROI,
            DigitFontFamily::Regular,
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
        )
        .filter(|&v| v <= 999)
        .unwrap_or(0) as u16;
        let held_hq_or_collectable = read_n36_row2_hq_or_collectable(
            frame,
            origin_x,
            origin_y,
            eff_scale,
            WKS_NB_N36_HELD_HQ_ROI,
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
) -> Option<u32> {
    let roi = crop_logical_rect(frame, origin_x, origin_y, eff_scale, logical_roi)?;
    read_uint_with_family(&roi, DigitReadMode::DarkPanel, family)
        .filter(|r| r.confidence >= 0.45)
        .map(|r| r.value)
}

/// Read `N36` row 2 (`\ue03c<HQ>` or `\ue03d<Collectable>`): because the right-aligned text has a
/// leading special glyph icon (`\ue03c` HQ diamond or `\ue03d` collectable cube) right before the
/// digits, scan the right sub-strip (trimmed past the leading glyph gap) when full-ROI OCR misses
/// or returns low confidence.
fn read_n36_row2_hq_or_collectable(
    frame: &RgbaImage,
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    logical_roi: (f32, f32, f32, f32),
) -> Option<u32> {
    let roi = crop_logical_rect(frame, origin_x, origin_y, eff_scale, logical_roi)?;
    let (w, h) = roi.dimensions();
    if w < 8 || h < 6 {
        return None;
    }

    // Check if row 2 actually has bright foreground text (otherwise non-HQ / non-collectable).
    let mut bright_px = 0usize;
    for px in roi.pixels() {
        if pixel_lum(px[0], px[1], px[2]) >= 105.0 {
            bright_px += 1;
        }
    }
    if bright_px < 4 {
        return None;
    }

    // First try trimming the left leading icon: find rightmost contiguous digit group separated
    // from the leading `\ue03c`/`\ue03d` symbol by a vertical gap or keep right 55% of active span.
    let mut col_bright = vec![false; w as usize];
    for x in 0..w {
        for y in 0..h {
            let px = roi.get_pixel(x, y);
            if pixel_lum(px[0], px[1], px[2]) >= 95.0 {
                col_bright[x as usize] = true;
                break;
            }
        }
    }
    // Find connected horizontal spans of bright columns.
    let mut spans: Vec<(u32, u32)> = Vec::new();
    let mut x = 0u32;
    while x < w {
        if col_bright[x as usize] {
            let start = x;
            while x < w && col_bright[x as usize] {
                x += 1;
            }
            spans.push((start, x));
        } else {
            x += 1;
        }
    }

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
                if let Some(res) =
                    read_uint_with_family(&sub, DigitReadMode::DarkPanel, DigitFontFamily::Regular)
                    && res.confidence >= 0.45
                {
                    return Some(res.value);
                }
            }
        }
    }

    read_uint_with_family(&roi, DigitReadMode::DarkPanel, DigitFontFamily::Regular)
        .filter(|r| r.confidence >= 0.50)
        .map(|r| r.value)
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
            let lum_diff =
                (pixel_lum(px[0], px[1], px[2]) - pixel_lum(rpx[0], rpx[1], rpx[2])).abs();
            if lum_diff >= 10.0 {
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

    fn paint_cjk_title(
        img: &mut RgbaImage,
        font: &FontArc,
        x0: f32,
        y0: f32,
        px_size: f32,
        text: &str,
        color: [u8; 3],
    ) {
        use ab_glyph::{Font, PxScale, ScaleFont, point};

        let scale = PxScale::from(px_size);
        let scaled = font.as_scaled(scale);
        let baseline = y0 + scaled.ascent();
        let mut pen_x = x0;
        for ch in text.chars() {
            let gid = font.glyph_id(ch);
            let g = gid.with_scale_and_position(scale, point(pen_x, baseline));
            if let Some(outlined) = font.outline_glyph(g) {
                let bounds = outlined.px_bounds();
                let ox = bounds.min.x.floor() as i32;
                let oy = bounds.min.y.floor() as i32;
                outlined.draw(|gx, gy, cov| {
                    let px = ox + gx as i32;
                    let py = oy + gy as i32;
                    if px >= 0 && py >= 0 && (px as u32) < img.width() && (py as u32) < img.height()
                    {
                        let dst = img.get_pixel_mut(px as u32, py as u32);
                        for c in 0..3 {
                            dst[c] = (f32::from(dst[c]) * (1.0 - cov) + f32::from(color[c]) * cov)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                        }
                        dst[3] = 255;
                    }
                });
            }
            pen_x += scaled.h_advance(gid) + px_size * 0.04;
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
        font: &FontArc,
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
        let Some(font) = shared_cjk_font() else {
            return;
        };
        let reader = WksMissionBoardReader::default();

        // Dark shadowed ground (L ≈ 68 -> blended header L ≈ 108)
        let dark_bg_frame = make_synthetic_wks_mission_frame(
            "探索任务",
            WKS_MISSION_BASE_WIDTH as u32,
            [68, 72, 48],
            font,
        );
        let det_dark = reader
            .detect_open_with_font(&dark_bg_frame, Some(font))
            .expect("must detect translucent WKSMission over shadowed background");
        assert!(det_dark.score >= 0.70, "score={}", det_dark.score);
        assert!(det_dark.margin >= 0.15, "margin={}", det_dark.margin);

        // Bright sunlit Cosmic base floor (L = 235 -> blended header L ≈ 158, well above old 110 cap!)
        let bright_bg_frame = make_synthetic_wks_mission_frame(
            "探索任务",
            WKS_MISSION_BASE_WIDTH as u32,
            [235, 238, 240],
            font,
        );
        let det_bright = reader
            .detect_open_with_font(&bright_bg_frame, Some(font))
            .expect("must detect translucent WKSMission over bright sunlit background");
        assert!(det_bright.score >= 0.70, "score={}", det_bright.score);
        assert!(det_bright.margin >= 0.15, "margin={}", det_bright.margin);
    }

    #[test]
    fn wks_mission_board_rejects_confusable_cosmic_windows_and_blank_frames() {
        let Some(font) = shared_cjk_font() else {
            return;
        };
        let reader = WksMissionBoardReader::default();

        // 1. Confusable title "当前任务" (`WKSMissionInfomation`) even on same blue-violet chrome
        let info_frame = make_synthetic_wks_mission_frame(
            "当前任务",
            WKS_MISSION_BASE_WIDTH as u32,
            [95, 100, 110],
            font,
        );
        assert!(
            reader
                .detect_open_with_font(&info_frame, Some(font))
                .is_none(),
            "must reject WKSMissionInfomation title 当前任务"
        );

        // 2. Confusable title "宇宙制作笔记" (`WKSRecipeNotebook`)
        let nb_frame = make_synthetic_wks_mission_frame(
            "宇宙制作笔记",
            WKS_MISSION_BASE_WIDTH as u32,
            [60, 62, 68],
            font,
        );
        assert!(
            reader
                .detect_open_with_font(&nb_frame, Some(font))
                .is_none(),
            "must reject WKSRecipeNotebook title 宇宙制作笔记"
        );

        // 3. Blank uniform frame
        let blank = RgbaImage::from_pixel(1920, 1080, image::Rgba([95, 110, 175, 255]));
        assert!(reader.detect_open_with_font(&blank, Some(font)).is_none());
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
        let mut frame = RgbaImage::from_pixel(900, 520, image::Rgba([48, 48, 48, 255]));
        let ox = 40.0f32;
        let oy = 30.0f32;

        // Paint N53 vertical divider at x = ox + 340
        let div_x = (ox + WKS_NB_N53_DIVIDER_X_LOGICAL) as u32;
        for y in (oy as u32 + 40)..(oy as u32 + 300) {
            frame.put_pixel(div_x, y, image::Rgba([115, 115, 115, 255]));
        }

        // Paint N22 difficulty = 9700, N25 durability = 70, N30 max_quality = 17300
        paint_offline_digits(
            &mut frame,
            (ox + 504.0) as i32,
            (oy + 98.0) as i32,
            "9700",
            DigitFontFamily::Regular,
            [238, 225, 197, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 504.0) as i32,
            (oy + 114.0) as i32,
            "70",
            DigitFontFamily::Regular,
            [238, 225, 197, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 706.0) as i32,
            (oy + 114.0) as i32,
            "17300",
            DigitFontFamily::Regular,
            [185, 185, 185, 255],
        );

        // Paint N34 craftable = 2, N36 held row1 NQ = 0, row2 HQ icon + "1"
        paint_offline_digits(
            &mut frame,
            (ox + 504.0) as i32,
            (oy + 141.0) as i32,
            "2",
            DigitFontFamily::Regular,
            [212, 212, 212, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 706.0) as i32,
            (oy + 141.0) as i32,
            "0",
            DigitFontFamily::Regular,
            [212, 212, 212, 255],
        );
        // Leading 10x10 collectable/HQ glyph at x=678..688, followed by digit "1" at right
        for py in (oy as u32 + 158)..(oy as u32 + 168) {
            for px in (ox as u32 + 676)..(ox as u32 + 686) {
                frame.put_pixel(px, py, image::Rgba([220, 220, 220, 255]));
            }
        }
        paint_offline_digits(
            &mut frame,
            (ox + 706.0) as i32,
            (oy + 156.0) as i32,
            "1",
            DigitFontFamily::Regular,
            [212, 212, 212, 255],
        );

        // Paint N43 material 1: N4 req = 1, N12 owned NQ = 2, N15 owned HQ = 0
        paint_offline_digits(
            &mut frame,
            (ox + 388.0) as i32,
            (oy + 216.0) as i32,
            "1",
            DigitFontFamily::Geometric,
            [211, 238, 233, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 480.0) as i32,
            (oy + 236.0) as i32,
            "2",
            DigitFontFamily::Regular,
            [170, 170, 170, 255],
        );
        paint_offline_digits(
            &mut frame,
            (ox + 528.0) as i32,
            (oy + 236.0) as i32,
            "0",
            DigitFontFamily::Regular,
            [170, 170, 170, 255],
        );

        let rect = PixelRect::new(ox, oy, WKS_RECIPE_NOTEBOOK_BASE_WIDTH, 417.0);
        let reading = WksRecipeNotebookReader::read_at_origin(&frame, rect, ox, oy, 1.0, 0.90)
            .expect("synthetic WKSRecipeNotebook reading");
        assert!(reading.n53_divider_verified);
        assert_eq!(reading.difficulty, 9700);
        assert_eq!(reading.durability, 70);
        assert_eq!(reading.max_quality, 17300);
        assert_eq!(reading.craftable_count, 2);
        assert_eq!(reading.held_nq, 0);
        assert_eq!(reading.held_hq_or_collectable, 1);
        assert_eq!(reading.material_req_per_craft, Some(1));
        assert_eq!(reading.material_owned_nq, Some(2));
        assert_eq!(reading.material_owned_hq, Some(0));
        assert!(reading.material_self_consistent);
    }
}
