#![forbid(unsafe_code)]

use std::sync::Arc;

use ffprofile::SqPackReader;

pub mod actions;
pub mod arbiter;
pub mod buff_reader;
pub mod calibration;
pub mod character_stats;
pub mod condition;
pub mod cosmic_windows;
pub mod craft_log;
pub mod digit_ocr;
pub mod dispatch;
pub mod font_bank;
pub mod gcd_detector;
pub mod icon_availability;
pub mod observation;
pub mod primitives;
pub mod reader;
pub mod text_match;

pub use actions::{
    action_binding_id, action_level_requirement, auxiliary_craft_action_name_cn,
    resolve_hotbar_action,
};
pub use arbiter::{
    ArbitratedWindowKind, WindowArbiter, WindowArbitrationDecision, WindowHypothesis,
    rect_overlap_iou,
};
pub use buff_reader::{
    BUFF_GRID_COLS, BUFF_GRID_ROWS, BuffSlotLayout, CraftingBuffKind, ObservedBuffSlot,
    ObservedCraftingBuffs, SynthesisBuffReader, init_native_buff_icon_templates, match_buff_name,
    match_buff_name_with_polarity,
};
pub use calibration::{
    AnchorPrior, CharacterWindowRois, NormalizedRect, ParameterWidgetRois, SynthesisLayoutKind,
    SynthesisWindowRois, WindowCalibration,
};
pub use character_stats::{
    CharacterStatsReader, CharacterStatsReading, read_character_job_name,
    read_character_job_name_with_polarity, read_character_level,
    read_character_level_with_polarity,
};
pub use condition::{
    ALL_CONDITIONS, ConditionClassification, ConditionTextAnalysis, ConditionTextCandidate,
    ConditionTextHint, OrbClassification, OrbHsvStats, analyze_condition_text,
    analyze_condition_text_with_polarity, analyze_condition_text_without_templates,
    classify_condition_joint, classify_condition_joint_with_flag,
    classify_condition_joint_with_flag_and_polarity, classify_condition_orb,
    fuse_condition_signals, fuse_condition_signals_with_flag, observable_condition_mask,
    orb_condition_likelihoods, parse_condition_text, rgb_to_hsv, verify_condition_with_text,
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
    detect_duty_steady_hand_charges, duty_action_1_shortcut, init_native_duty_icon_descriptors,
};
pub use font_bank::{
    FontBank, FontBankError, NativeFontLoadSummary, active_font_bank, init_native_font_bank,
    init_native_font_bank_from_reader, is_native_font_bank_loaded, load_native_font_bank_from_dir,
    load_native_font_bank_from_reader, offline_font_bank,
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
    WHITE_VEIL_REF_V, classify_icon_against_baseline, classify_icon_cold_start,
    init_native_icon_references, rects_overlap, sample_icon_luminance_chroma, sample_icon_signal,
    sample_region_within_frame, sanitize_bright_reference_gain, shipped_icon_reference,
    shipped_icon_reference_offline, shipped_job_invariant_hotbar_bright_v,
    shipped_job_invariant_hotbar_bright_v_offline, update_self_baseline_guarded,
};
pub use observation::{FrameObserver, SynthesisObservation, ValuePair, VisionError};
pub use primitives::{
    EmptyPanelMedianDiff, MaskedIconTemplate, PanelBgMode, PanelTextForeground, PreparedIconRoi,
    StructuralLine1D, StructuralLineVertical1D, TextPolarity, UnsignedGradTemplate,
    compute_scaled_rgb_sobel, detect_empty_panel_median_diff, detect_structural_line_1d,
    detect_structural_line_vertical_1d, extract_panel_text_foreground,
    init_native_ui_color_polarities, masked_icon_rgb_grad_zncc, score_unsigned_grad_vectors,
    trace_structural_line_x_span, unsigned_gradient_orientation_score,
};
pub use reader::{
    DEFAULT_RELOCATE_COOLDOWN, FrameReadOutput, SynthesisFrameReader, count_lit_durability_blocks,
    measure_cp_bar_fill_ratio, reconcile_cp_with_bar, reconcile_durability_with_blocks,
};
pub use text_match::{
    BitmapTextFont, CjkFontStatus, ClosedVocabMatcher, DEFAULT_TEXT_INTER_GAP_RATIO, FontGenCache,
    MISSING_CJK_FONT_WARNING_CN, NativeCjkFont, PREFERRED_CHN_FDT_PATHS,
    RECIPE_TITLE_HIGH_CONF_MARGIN, RECIPE_TITLE_HIGH_CONF_SCORE, RECIPE_TITLE_INTER_GAP_RATIO,
    RECIPE_TITLE_MIN_CROP_HEIGHT, RECIPE_TITLE_MIN_MARGIN, RECIPE_TITLE_MIN_SCORE,
    TextForegroundCrop, TextMatchCandidate, TextMatchResult, TextTemplate, active_cjk_font,
    active_cjk_font_with_gen, best_shift_zncc, best_shift_zncc_range,
    best_shift_zncc_range_with_max_shift, cjk_font_generation, cjk_font_status,
    extract_panel_text_crop, extract_panel_text_crop_with_gap, extract_recipe_title_crop,
    has_required_cjk_glyphs, init_native_cjk_font_from_reader, is_cjk_font_available,
    match_recipe_title_candidates, match_recipe_title_in_frame,
    match_recipe_title_in_frame_with_polarity, normalize_zero_mean_unit, rasterize_text_template,
    resample_bilinear, with_scoped_cjk_font,
};
#[allow(deprecated)]
pub use text_match::{extract_dark_panel_text_crop, extract_dark_panel_text_crop_with_gap};

/// 一次初始化本机 SqPack 原生视觉资产（数字字库 + ChnAXIS 中文字库 + 技能/任务技图标参考）的结果摘要。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAssetsLoadSummary {
    pub digit_font_bank: Option<NativeFontLoadSummary>,
    pub cjk_font: CjkFontStatus,
    pub specialist_icon_refs: usize,
    pub hotbar_bright_icon_refs: usize,
    pub duty_icon_descriptors: usize,
}

/// 统一从已打开的 [`SqPackReader`] 初始化全部原生视觉资产：
/// 1. 数字字库（`TrumpGothic` / `Meidinger` / `AXIS`）
/// 2. 中文位图字库（`ChnAXIS_180.fdt` / `ChnAXIS_360.fdt` + `font_chn_{n}.tex` 懒解码）
/// 3. 技能图标亮/暗参考统计量（`icon_availability` + `gcd_detector`）
/// 4. 任务技能图标 30 维描述符（宇宙稳手 `001953` + 奇迹之材 `061277`）
///
/// 各子项独立容错：任一资产在特殊客户端上缺失时记录告警日志，不阻断其余资产激活。
pub fn init_native_assets(reader: &Arc<SqPackReader>) -> NativeAssetsLoadSummary {
    let digit_font_bank = match init_native_font_bank_from_reader(reader) {
        Ok(summary) => {
            tracing::info!(
                condensed = summary.condensed_glyphs,
                geometric = summary.geometric_glyphs,
                regular = summary.regular_glyphs,
                "activated native FFXIV OCR digit font bank"
            );
            Some(summary)
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed to load native FFXIV OCR digit font bank; continuing with offline SDF prototypes"
            );
            None
        }
    };

    let cjk_font = match init_native_cjk_font_from_reader(reader) {
        Ok(status) => status,
        Err(_) => cjk_font_status(),
    };

    let (specialist_icon_refs, hotbar_bright_icon_refs) = init_native_icon_references(reader);
    let duty_icon_descriptors = init_native_duty_icon_descriptors(reader);
    let buff_icon_templates = init_native_buff_icon_templates(reader);
    let ui_color_polarities = init_native_ui_color_polarities(reader);

    tracing::info!(
        cjk_available = cjk_font.available,
        cjk_source = cjk_font.source.as_deref().unwrap_or("none"),
        specialist_icon_refs,
        hotbar_bright_icon_refs,
        duty_icon_descriptors,
        buff_icon_templates,
        ui_color_polarities,
        "finished vision native SqPack asset initialization"
    );

    NativeAssetsLoadSummary {
        digit_font_bank,
        cjk_font,
        specialist_icon_refs,
        hotbar_bright_icon_refs,
        duty_icon_descriptors,
    }
}

#[cfg(test)]
mod native_assets_tests {
    use super::*;
    use craft_sim::ExpertAction;
    use ffprofile::PixelRect;
    use image::RgbaImage;

    #[test]
    fn init_native_assets_real_sqpack_populates_fonts_and_matches_icon_refs_when_env_set() {
        let Some(dir) = std::env::var_os("ICEXIV_FFXIV_SQPACK_DIR")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
        else {
            return;
        };
        let reader = Arc::new(SqPackReader::open(&dir).expect("open real SqPack"));
        with_scoped_cjk_font(None, || {
            let summary = init_native_assets(&reader);

            let digit = summary
                .digit_font_bank
                .expect("digit font bank should activate");
            assert_eq!(digit.condensed_glyphs, 10);
            assert_eq!(digit.geometric_glyphs, 10);
            assert!(digit.regular_glyphs >= 10);
            assert!(is_native_font_bank_loaded());

            assert!(summary.cjk_font.available);
            assert_eq!(summary.cjk_font.source.as_deref(), Some("ChnAXIS_180.fdt"));
            assert_eq!(summary.specialist_icon_refs, 12);
            assert_eq!(summary.hotbar_bright_icon_refs, 11);
            assert_eq!(summary.duty_icon_descriptors, 2);

            // Verify dynamically computed icon stats closely match the shipped offline fallback constants
            for action in [
                ExpertAction::StellarSteadyHand,
                ExpertAction::MaterialMiracle,
                ExpertAction::CarefulObservation,
                ExpertAction::HeartAndSoul,
                ExpertAction::TrainedPerfection,
                ExpertAction::QuickInnovation,
            ] {
                for region_kind in [
                    IconSampleRegionKind::HotbarInner,
                    IconSampleRegionKind::DutyActionBody,
                ] {
                    let dyn_ref = shipped_icon_reference(action, region_kind).expect("dynamic ref");
                    let off_ref =
                        shipped_icon_reference_offline(action, region_kind).expect("offline ref");
                    assert!(
                        (dyn_ref.bright.mean_v - off_ref.bright.mean_v).abs() <= 0.015,
                        "bright mean_v mismatch for {action:?}/{region_kind:?}: dyn={} off={}",
                        dyn_ref.bright.mean_v,
                        off_ref.bright.mean_v
                    );
                    assert!(
                        (dyn_ref.disabled_50pct.mean_v - off_ref.disabled_50pct.mean_v).abs()
                            <= 0.015,
                        "disabled mean_v mismatch for {action:?}/{region_kind:?}"
                    );
                }
            }

            // Verify real decoded duty icons classify accurately with runtime descriptors
            for (icon_id, expected) in [
                (1953u32, DutyActionIconKind::StellarSteadyHand),
                (61277u32, DutyActionIconKind::MaterialMiracle),
            ] {
                let tex = reader.read_icon_rgba8(icon_id).expect("read duty icon");
                let img = RgbaImage::from_raw(tex.width, tex.height, tex.rgba).expect("rgba");
                let rect = PixelRect::new(0.0, 0.0, img.width() as f32, img.height() as f32);
                let (kind, conf) = classify_duty_action_left_slot_icon(&img, rect, false);
                assert_eq!(kind, expected, "duty icon {icon_id} misclassified");
                assert!(conf >= 0.69, "duty icon {icon_id} low conf: {conf}");
            }
        });
    }
}
