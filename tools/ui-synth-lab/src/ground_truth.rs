//! Exact logical & pixel-space Ground Truth schemas emitted by `ui_synth_gen`
//! and consumed by `ui_synth_eval`.

use serde::{Deserialize, Serialize};

use crate::scenes::backgrounds::StressBackground;

/// Pixel-space axis-aligned rectangle inside the rendered frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RectPx {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl RectPx {
    pub fn from_logical(
        origin_x: f32,
        origin_y: f32,
        x_log: f32,
        y_log: f32,
        w_log: f32,
        h_log: f32,
        ui_scale: f32,
    ) -> Self {
        Self {
            x: origin_x + x_log * ui_scale,
            y: origin_y + y_log * ui_scale,
            w: w_log * ui_scale,
            h: h_log * ui_scale,
        }
    }
}

/// Synthesis window rendering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SynthesisMode {
    NormalHq,
    Collectable,
    TrialSynthesis,
}

impl SynthesisMode {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::NormalHq => "normal_hq",
            Self::Collectable => "collectable",
            Self::TrialSynthesis => "trial",
        }
    }
}

/// Ground truth for one active buff slot in the 3×3 buff grid (`N29..N37`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuffGroundTruth {
    pub slot_index: usize,
    pub name_cn: String,
    pub icon_id: u32,
    pub remaining: String,
    pub stacks: Option<u8>,
    pub roi_px: RectPx,
}

/// Complete pixel-space ROI map for a `Synthesis` window frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesisRoisPx {
    pub window: RectPx,
    pub header_item: RectPx,
    pub recipe_name: RectPx,
    pub divider_line: RectPx,
    pub step_label: RectPx,
    pub step_value: RectPx,
    pub durability_cur: RectPx,
    pub durability_max: RectPx,
    pub durability_blocks: RectPx,
    pub condition_orb: RectPx,
    pub condition_text: RectPx,
    pub progress_bar: RectPx,
    pub progress_cur: RectPx,
    pub progress_max: RectPx,
    pub quality_bar: RectPx,
    pub quality_cur: RectPx,
    pub quality_max: RectPx,
    pub hq_pill: RectPx,
    pub buff_panel: RectPx,
    pub button_efficiency: RectPx,
    pub button_abort: RectPx,
    pub chevron: RectPx,
}

/// Ground truth record for one synthesized `Synthesis` frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesisGroundTruth {
    pub sample_id: String,
    pub image_rel_path: String,
    pub theme_id: u8,
    pub theme_code: String,
    pub ui_scale: f32,
    pub mode: SynthesisMode,
    pub background: StressBackground,
    pub focused: bool,
    pub buff_expanded: bool,
    pub frame_width: u32,
    pub frame_height: u32,
    pub window_origin_px: (i32, i32),
    pub recipe_name: String,
    pub item_icon_id: u32,
    pub step: u16,
    pub durability: u32,
    pub durability_max: u32,
    pub progress: u32,
    pub progress_max: u32,
    pub quality: u32,
    pub quality_max: u32,
    pub hq_pct: u32,
    pub condition_index: u8,
    pub condition_name: String,
    pub condition_cn: String,
    pub condition_phase: f32,
    pub buffs: Vec<BuffGroundTruth>,
    pub rois_px: SynthesisRoisPx,
}

/// Which craft log notebook window was rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NotebookKind {
    WksRecipeNotebook,
    RecipeNoteBook,
}

impl NotebookKind {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::WksRecipeNotebook => "wks_notebook",
            Self::RecipeNoteBook => "recipe_notebook",
        }
    }

    pub const fn title_cn(self) -> &'static str {
        match self {
            Self::WksRecipeNotebook => "宇宙制作笔记",
            Self::RecipeNoteBook => "制作笔记",
        }
    }
}

/// Pixel-space ROI map for a craft log notebook frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotebookRoisPx {
    pub window: RectPx,
    pub title_text: RectPx,
    pub top_divider: RectPx,
    pub craftable_label: RectPx,
    pub start_button: RectPx,
    pub quick_synth_button: Option<RectPx>,
}

/// Ground truth record for one synthesized `WKSRecipeNotebook` / `RecipeNoteBook` frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotebookGroundTruth {
    pub sample_id: String,
    pub image_rel_path: String,
    pub kind: NotebookKind,
    pub theme_id: u8,
    pub theme_code: String,
    pub ui_scale: f32,
    pub background: StressBackground,
    pub frame_width: u32,
    pub frame_height: u32,
    pub window_origin_px: (i32, i32),
    pub title_text: String,
    pub recipe_name: String,
    pub difficulty: u32,
    pub durability: u32,
    #[serde(default)]
    pub max_quality: u32,
    pub craftable_count: u32,
    #[serde(default)]
    pub owned_nq: u32,
    #[serde(default)]
    pub owned_hq: u32,
    #[serde(default)]
    pub mat1_req: Option<u32>,
    #[serde(default)]
    pub mat1_owned_nq: Option<u32>,
    #[serde(default)]
    pub mat1_owned_hq: Option<u32>,
    /// Optional explicit Synthesis prior box origin `(x, y)` for adversarial overlap testing
    /// (e.g. placing WKSRecipeNotebook right-column `8/20`, `6/44` fractions dead-center in the Synthesis prior).
    #[serde(default)]
    pub adversarial_synth_prior_origin: Option<(i32, i32)>,
    pub rois_px: NotebookRoisPx,
}

/// Which tab page of the `Character` window (`736×622`) was rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CharacterPageKind {
    /// Positive: `CharacterStatus.uld` crafting job stats tab.
    StatusDoH,
    /// Negative: `CharacterProfile.uld` non-status profile tab (must have 0% FP).
    Profile,
    /// Negative: `CharacterClass.uld` class/job level tab (must have 0% FP).
    Classes,
}

impl CharacterPageKind {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::StatusDoH => "status_doh",
            Self::Profile => "neg_profile",
            Self::Classes => "neg_classes",
        }
    }
}

/// Pixel-space ROI map for a `Character` window frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterRoisPx {
    pub window: RectPx,
    pub top_divider: RectPx,
    pub cp_bar: RectPx,
    pub craftsmanship: RectPx,
    pub control: RectPx,
    pub job_level: RectPx,
    pub job_name: RectPx,
}

/// Ground truth record for one synthesized `Character` window frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterGroundTruth {
    pub sample_id: String,
    pub image_rel_path: String,
    pub page: CharacterPageKind,
    pub expected_open: bool,
    pub theme_id: u8,
    pub theme_code: String,
    pub ui_scale: f32,
    pub background: StressBackground,
    pub frame_width: u32,
    pub frame_height: u32,
    pub window_origin_px: (i32, i32),
    pub job_code: Option<String>,
    pub job_name_cn: Option<String>,
    pub level: Option<u8>,
    pub craftsmanship: Option<u16>,
    pub control: Option<u16>,
    pub max_cp: Option<u16>,
    pub rois_px: CharacterRoisPx,
}

/// Which `WKSMission` variant was rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WksMissionVariant {
    /// Positive: `990×642` `WKSMission` with `UIColor[1]` title text.
    PositiveUiColor1,
    /// Positive: `990×642` `WKSMission` with forced bright white title override.
    PositiveWhiteTitle,
    /// Negative: `440×302` narrow panel (`WKSMissionInfomation` dimensions) — must be 0% FP.
    NegativeNarrowInfo,
    /// Negative: `990×642` panel with confusable title (`当前任务` / `宇宙制作笔记`) — must be 0% FP.
    NegativeConfusableTitle,
}

impl WksMissionVariant {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::PositiveUiColor1 => "pos_uicolor1",
            Self::PositiveWhiteTitle => "pos_white",
            Self::NegativeNarrowInfo => "neg_narrow440",
            Self::NegativeConfusableTitle => "neg_title",
        }
    }
}

/// Ground truth record for one synthesized `WKSMission` frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WksMissionGroundTruth {
    pub sample_id: String,
    pub image_rel_path: String,
    pub variant: WksMissionVariant,
    pub expected_open: bool,
    pub theme_id: u8,
    pub theme_code: String,
    pub ui_scale: f32,
    pub background: StressBackground,
    pub frame_width: u32,
    pub frame_height: u32,
    pub window_origin_px: (i32, i32),
    pub title_text: String,
    pub window_rect_px: RectPx,
}

/// Top-level manifest generated by `ui_synth_gen` and loaded by `ui_synth_eval`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub version: String,
    pub game_version: String,
    pub synthesis_samples: Vec<SynthesisGroundTruth>,
    pub notebook_samples: Vec<NotebookGroundTruth>,
    #[serde(default)]
    pub character_samples: Vec<CharacterGroundTruth>,
    #[serde(default)]
    pub wks_mission_samples: Vec<WksMissionGroundTruth>,
}
