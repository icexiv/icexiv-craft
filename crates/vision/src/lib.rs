#![forbid(unsafe_code)]

pub mod actions;
pub mod buff_reader;
pub mod calibration;
pub mod character_stats;
pub mod condition;
pub mod cosmic_windows;
pub mod craft_log;
pub mod digit_ocr;
pub mod dispatch;
pub mod exp_bar;
pub mod font_bank;
pub mod gcd_detector;
pub mod icon_availability;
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
    analyze_condition_text_without_templates, classify_condition_joint,
    classify_condition_joint_with_flag, classify_condition_orb, fuse_condition_signals,
    fuse_condition_signals_with_flag, observable_condition_mask, orb_condition_likelihoods,
    parse_condition_text, rgb_to_hsv, verify_condition_with_text,
};
pub use cosmic_windows::{
    WKS_MISSION_BASE_HEIGHT, WKS_MISSION_BASE_WIDTH, WKS_MISSION_BOARD_DEBOUNCE_FRAMES,
    WKS_MISSION_HEADER_LEFT_ROI, WKS_MISSION_HEADER_RIGHT_ROI, WKS_MISSION_MIN_TITLE_BAR_HEIGHT_PX,
    WKS_MISSION_TITLE_MIN_MARGIN, WKS_MISSION_TITLE_MIN_ZNCC, WKS_MISSION_TITLE_ROI,
    WKS_MISSION_ULD_DEFAULT_X_PCT, WKS_MISSION_ULD_DEFAULT_Y_PCT, WKS_NB_N22_DIFFICULTY_ROI,
    WKS_NB_N25_DURABILITY_ROI, WKS_NB_N30_MAX_QUALITY_ROI, WKS_NB_N34_CRAFTABLE_ROI,
    WKS_NB_N36_HELD_HQ_ROI, WKS_NB_N36_HELD_NQ_ROI, WKS_NB_N43_MAT1_OWNED_HQ_ROI,
    WKS_NB_N43_MAT1_OWNED_NQ_ROI, WKS_NB_N43_MAT1_REQ_ROI, WKS_NB_N51_DIVIDER_Y_LOGICAL,
    WKS_NB_N53_DIVIDER_X_LOGICAL, WKS_NB_TITLE_ROI, WksMissionBoardDebouncer,
    WksMissionBoardDetection, WksMissionBoardReader, WksRecipeNotebookReader,
    WksRecipeNotebookReading,
};
pub use craft_log::{
    CRAFT_LOG_CRAFTABLE_LABEL_MIN_ZNCC, CRAFT_LOG_MIN_TITLE_BAR_HEIGHT_PX,
    CRAFT_LOG_QUICK_SYNTH_MIN_ZNCC, CRAFT_LOG_START_BUTTON_MIN_ZNCC,
    CRAFT_LOG_TITLE_BAR_LOGICAL_HEIGHT, CRAFT_LOG_TITLE_MIN_MARGIN, CRAFT_LOG_TITLE_MIN_ZNCC,
    CraftLogDetection, CraftLogLandmark, CraftLogReader, CraftLogRectSource, CraftLogWindowKind,
    RECIPE_NOTE_BASE_HEIGHT, RECIPE_NOTE_BASE_WIDTH, RECIPE_NOTE_ULD_DEFAULT_X_PCT,
    RECIPE_NOTE_ULD_DEFAULT_Y_PCT, WKS_RECIPE_NOTEBOOK_BASE_HEIGHT, WKS_RECIPE_NOTEBOOK_BASE_WIDTH,
    WKS_RECIPE_NOTEBOOK_ULD_DEFAULT_X_PCT, WKS_RECIPE_NOTEBOOK_ULD_DEFAULT_Y_PCT,
};
pub use digit_ocr::{
    ConnectedComponent, DigitAltCandidate, DigitFontFamily, DigitReadDetailed, DigitReadMode,
    DigitReadResult, FractionReadResult, UintReadResult, binarize_roi, extract_components,
    extract_components_min, read_digit_string, read_digit_string_with_bank,
    read_digit_string_with_delimiters, read_digit_string_with_family, read_fraction,
    read_fraction_with_bank, read_fraction_with_family, read_mmss, read_uint,
    read_uint_italic_regular, read_uint_italic_regular_with_bank, read_uint_with_bank,
    read_uint_with_family, select_dominant_line, split_wide_components,
};
pub use dispatch::{
    ActionDispatch, DutyActionIconKind, DutySteadyHandObservation, DutySteadyHandObservationSource,
    SkillDispatchTable, classify_duty_action_left_slot_icon, detect_duty_action_charges,
    detect_duty_action_charges_for_candidates, detect_duty_action_layout_mode,
    detect_duty_steady_hand_charges, duty_action_1_shortcut,
};
pub use exp_bar::{ExpBarReader, ExpBarReading, read_exp_text_row};
pub use font_bank::{
    FontBank, FontBankError, NativeFontLoadSummary, active_font_bank, init_native_font_bank,
    is_native_font_bank_loaded, load_native_font_bank_from_dir, offline_font_bank,
};
pub use gcd_detector::{
    ALWAYS_AVAILABLE_GCD_ACTIONS, HotbarGcdConfig, HotbarGcdDetector, HotbarGcdReading,
    HotbarGcdSlot, measure_slot_inner_mean_v, unconditional_action_cp_cost,
};
pub use icon_availability::{
    BRIGHT_REFERENCE_GAIN_DARK_REJECT_MIN, BRIGHT_REFERENCE_GAIN_MAX, BRIGHT_REFERENCE_GAIN_MIN,
    DISABLED_HYSTERESIS_MAX_GAIN, HotbarSpecialistAvailabilityDetector, HotbarSpecialistReading,
    IconAvailabilityAssessment, IconAvailabilityConfig, IconAvailabilityState, IconLuminanceChroma,
    IconSampleRegion, IconSampleRegionKind, IconShippedReference, IconSignalSample,
    MAX_BASELINE_UPDATE_VEIL_ALPHA, MAX_SLOPE_DIVERGENCE_REL, MAX_VEIL_ALPHA,
    MIN_BASELINE_UPDATE_SHIPPED_GAIN, MIN_DV_FOR_RANGE_SLOPE, MIN_OPAQUE_ALPHA_FOR_COLD_START,
    SPECIALIST_AVAILABILITY_ACTIONS, SpecialistActionAvailability, SpecialistHotbarSlot,
    WHITE_VEIL_REF_V, classify_icon_against_baseline, classify_icon_cold_start, rects_overlap,
    sample_icon_luminance_chroma, sample_icon_signal, sample_region_within_frame,
    sanitize_bright_reference_gain, shipped_icon_reference, shipped_job_invariant_hotbar_bright_v,
    update_self_baseline_guarded,
};
pub use observation::{FrameObserver, SynthesisObservation, ValuePair, VisionError};
pub use reader::{
    DEFAULT_RELOCATE_COOLDOWN, FrameReadOutput, SynthesisFrameReader, count_lit_durability_blocks,
    measure_cp_bar_fill_ratio, reconcile_cp_with_bar, reconcile_durability_with_blocks,
};
pub use text_match::{
    ClosedVocabMatcher, DEFAULT_TEXT_INTER_GAP_RATIO, FontArc, RECIPE_TITLE_HIGH_CONF_MARGIN,
    RECIPE_TITLE_HIGH_CONF_SCORE, RECIPE_TITLE_INTER_GAP_RATIO, RECIPE_TITLE_MIN_CROP_HEIGHT,
    RECIPE_TITLE_MIN_MARGIN, RECIPE_TITLE_MIN_SCORE, TextForegroundCrop, TextMatchCandidate,
    TextMatchResult, TextTemplate, best_shift_zncc, best_shift_zncc_range,
    best_shift_zncc_range_with_max_shift, extract_dark_panel_text_crop,
    extract_dark_panel_text_crop_with_gap, extract_recipe_title_crop,
    match_recipe_title_candidates, match_recipe_title_in_frame, normalize_zero_mean_unit,
    rasterize_text_template, resample_bilinear, shared_cjk_font,
};
