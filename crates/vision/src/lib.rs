#![forbid(unsafe_code)]

pub mod actions;
pub mod buff_reader;
pub mod calibration;
pub mod character_stats;
pub mod condition;
pub mod digit_ocr;
pub mod dispatch;
pub mod exp_bar;
pub mod gcd_detector;
pub mod observation;
pub mod reader;
pub mod text_match;

pub use actions::{
    action_binding_id, action_level_requirement, auxiliary_craft_action_name_cn,
    resolve_hotbar_action,
};
pub use buff_reader::{
    BUFF_GRID_COLS, BUFF_GRID_ROWS, BuffSlotLayout, CraftingBuffKind, ObservedBuffSlot,
    ObservedCraftingBuffs, SynthesisBuffReader, match_buff_name,
};
pub use calibration::{
    AnchorPrior, CharacterWindowRois, ExpBarRois, NormalizedRect, ParameterWidgetRois,
    SynthesisLayoutKind, SynthesisWindowRois, WindowCalibration,
};
pub use character_stats::{CharacterStatsReader, CharacterStatsReading};
pub use condition::{
    ALL_CONDITIONS, ConditionClassification, ConditionTextAnalysis, ConditionTextCandidate,
    ConditionTextHint, OrbClassification, OrbHsvStats, analyze_condition_text,
    analyze_condition_text_without_templates, classify_condition_joint, classify_condition_orb,
    fuse_condition_signals, orb_condition_likelihoods, parse_condition_text, rgb_to_hsv,
    verify_condition_with_text,
};
pub use digit_ocr::{
    ConnectedComponent, DigitReadMode, DigitReadResult, binarize_roi, extract_components,
    extract_components_min, read_digit_string, read_digit_string_with_delimiters, read_fraction,
    read_mmss, read_uint, select_dominant_line, split_wide_components,
};
pub use dispatch::{ActionDispatch, SkillDispatchTable};
pub use exp_bar::{ExpBarReader, ExpBarReading, read_exp_text_row};
pub use gcd_detector::{
    ALWAYS_AVAILABLE_GCD_ACTIONS, HotbarGcdConfig, HotbarGcdDetector, HotbarGcdReading,
    HotbarGcdSlot, measure_slot_inner_mean_v, unconditional_action_cp_cost,
};
pub use observation::{FrameObserver, SynthesisObservation, ValuePair, VisionError};
pub use reader::{FrameReadOutput, SynthesisFrameReader};
pub use text_match::{
    ClosedVocabMatcher, FontArc, TextForegroundCrop, TextMatchCandidate, TextMatchResult,
    TextTemplate, best_shift_zncc, best_shift_zncc_range, extract_dark_panel_text_crop,
    normalize_zero_mean_unit, rasterize_text_template, resample_bilinear, shared_cjk_font,
};
