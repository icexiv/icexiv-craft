use craft_sim::{
    CraftCondition, DoHJob, ExpertAction, LowWinrateSeverity, evaluate_low_winrate_alert,
};
use ffprofile::{
    AddonGeometryProjector, DutyActionLayoutMode, FfxivProfileSnapshot, GeometryCalibration,
    HudElement, PixelRect,
};
use icexiv_data::dat::{HotbarGridLayout, Shortcut};
use overlay::{
    Color, CoordSpace, HudAnchor, HudSparkline, OverlayLayer, OverlayPrimitive, OverlayScene,
    SparklineSeries, StrokeStyle,
};
use vision::{
    ActionDispatch, AnchorPrior, CharacterStatsReading, CharacterWindowRois, CraftLogReader,
    CraftLogWindowKind, ParameterWidgetRois, SkillDispatchTable, SynthesisObservation,
    SynthesisWindowRois, ValuePair, WKS_MISSION_HEADER_RIGHT_ROI, WKS_MISSION_TITLE_ROI,
    WKS_NB_N22_DIFFICULTY_ROI, WKS_NB_N25_DURABILITY_ROI, WKS_NB_N30_MAX_QUALITY_ROI,
    WKS_NB_N34_CRAFTABLE_ROI, WKS_NB_N36_HELD_HQ_ROI, WKS_NB_N36_HELD_NQ_ROI,
    WKS_NB_N43_MAT1_REQ_ROI, WKS_NB_TITLE_ROI, WindowCalibration, WksMissionBoardReader,
    resolve_hotbar_action,
};

use crate::config::{HudDockSide, HudMode, ResolvedDockSide};
use crate::runtime::CosmicWindowsDebugSnapshot;

/// 业务图层常量（映射至通用 `overlay::OverlayLayer(u8)` 编号）
pub const LAYER_ADDON_LAYOUT: OverlayLayer = OverlayLayer::new(0);
pub const LAYER_VISION_ROIS: OverlayLayer = OverlayLayer::new(1);
pub const LAYER_CRAFT_HUD: OverlayLayer = OverlayLayer::new(2);
pub const LAYER_CUSTOM: OverlayLayer = OverlayLayer::new(3);
pub const LAYER_HOTBAR_HIGHLIGHT: OverlayLayer = OverlayLayer::new(4);
/// 关键识别框与实时读数（简洁模式与调试模式共享同一套轻量识别框：步数/进展/品质/耐久/状态/CP/特殊技/角色三围）
pub const LAYER_KEY_READINGS: OverlayLayer = OverlayLayer::new(5);

/// `FfxivProfileSnapshot` 语义别名
pub type DatSnapshot = FfxivProfileSnapshot;
/// `GeometryCalibration` 语义别名
pub type CalibrationOffset = GeometryCalibration;

/// 需要叠加显示的常驻 HUD 与可检测弹窗（`always_visible == true` 的常驻控件始终随调试图层绘制；
/// 弹窗类仅在视觉检测到实际打开时绘制，平时隐藏避免遮挡画面）
const TRACKED_CRAFT_WINDOWS: &[(&str, &str, Color, bool, bool)] = &[
    (
        "Synthesis",
        "制作作业 (Synthesis)",
        Color::GREEN,
        false,
        false,
    ),
    (
        "Character",
        "角色面板 (Character)",
        Color::AMBER,
        false,
        false,
    ),
    (
        "_ParameterWidget",
        "状态栏 (_ParameterWidget)",
        Color::rgb(176, 132, 255),
        false,
        true,
    ),
];

/// Debug Overlay 弹窗类窗口实时可见性门控（默认全关，避免未打开的弹窗大框常驻挡视线）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DebugOverlayWindowVisibility {
    pub synthesis_open: bool,
    pub character_panel_open: bool,
    pub action_contents_visible: bool,
    pub duty_action_layout_mode: DutyActionLayoutMode,
    /// 宇宙稳手实测剩余充能 `(remaining, max)`（用于在 `_ActionContents` 左格标签直接展示 `1/2` 或 `不可用(0/2)`）
    pub duty_steady_hand_charges: Option<(u8, u8)>,
}

/// 将 `ADDON.DAT` 中的制作/宇宙探索窗口、当前职业热键栏 12 格网格及快捷键标签构建为 `OverlayScene`
#[allow(dead_code)]
pub fn build_addon_layout_scene(
    snapshot: &DatSnapshot,
    job: DoHJob,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
) -> OverlayScene {
    build_addon_layout_scene_with_scale(snapshot, job, frame_size, calibration, 1.0)
}

/// 使用显式 `buffer_to_game_scale` 构建 `ADDON.DAT` 布局调试场景
pub fn build_addon_layout_scene_with_scale(
    snapshot: &DatSnapshot,
    job: DoHJob,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
) -> OverlayScene {
    build_addon_layout_scene_with_visibility(
        snapshot,
        job,
        frame_size,
        calibration,
        buffer_to_game_scale,
        None,
        (0.0, 0.0),
        DebugOverlayWindowVisibility::default(),
    )
}

/// 构建 `ADDON.DAT` 布局调试场景；当实时视觉已跟踪到拖动后的 `Synthesis` 窗口时，
/// 同步将制作作业绿框跟随到 `live_synthesis_rect`（不再死钉在未落盘的旧 `ADDON.DAT` 坐标上）。
#[allow(dead_code)]
pub fn build_addon_layout_scene_with_live_synthesis(
    snapshot: &DatSnapshot,
    job: DoHJob,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
    live_synthesis_rect: Option<PixelRect>,
    live_relocation_offset: (f32, f32),
) -> OverlayScene {
    build_addon_layout_scene_with_visibility(
        snapshot,
        job,
        frame_size,
        calibration,
        buffer_to_game_scale,
        live_synthesis_rect,
        live_relocation_offset,
        DebugOverlayWindowVisibility {
            synthesis_open: live_synthesis_rect.is_some(),
            character_panel_open: false,
            action_contents_visible: false,
            duty_action_layout_mode: DutyActionLayoutMode::Dual,
            duty_steady_hand_charges: None,
        },
    )
}

/// 构建 `ADDON.DAT` 布局调试场景，并严格按实时窗口打开状态过滤弹窗框：
/// - 常驻 HUD 控件（热键栏 `_ActionBar*`、状态栏 `_ParameterWidget`）保持绘制；
/// - `Synthesis` 仅在 `visibility.synthesis_open == true` 时绘制；
/// - `Character` 仅在 `visibility.character_panel_open == true` 时绘制；
/// - `RecipeNote` / `WKSRecipeNotebook` 等未检测打开的弹窗默认隐藏，绝不常驻遮挡屏幕中央。
#[allow(clippy::too_many_arguments)]
pub fn build_addon_layout_scene_with_visibility(
    snapshot: &DatSnapshot,
    job: DoHJob,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
    live_synthesis_rect: Option<PixelRect>,
    live_relocation_offset: (f32, f32),
    visibility: DebugOverlayWindowVisibility,
) -> OverlayScene {
    let mut scene = OverlayScene::new();
    let projector =
        AddonGeometryProjector::new(&snapshot.addon, &snapshot.cfg, frame_size, *calibration)
            .with_buffer_to_game_scale(buffer_to_game_scale);

    // 1. 常驻 HUD 控件（状态栏）+ 当前实际已打开的弹窗（制作作业 / 角色面板）
    for &(addon_name, label, color, dashed, always_visible) in TRACKED_CRAFT_WINDOWS {
        let should_draw = (always_visible && snapshot.is_addon_hud_visible(addon_name))
            || (addon_name == "Synthesis" && visibility.synthesis_open)
            || (addon_name == "Character" && visibility.character_panel_open);
        if !should_draw {
            continue;
        }
        let Some(entry) = snapshot.addon.get_by_name(addon_name) else {
            continue;
        };
        let is_live_followed = addon_name == "Synthesis" && live_synthesis_rect.is_some();
        let rect = if is_live_followed {
            live_synthesis_rect.expect("checked is_some")
        } else {
            projector.project_entry(entry)
        };
        let style = if dashed {
            StrokeStyle::Dashed {
                dash: 6.0,
                gap: 4.0,
            }
        } else {
            StrokeStyle::Solid
        };
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
                fill: Some(color.with_alpha(26)),
                stroke: Some((color.with_alpha(225), 2.0, style)),
                radius: 3.0,
            },
        );
        let eff_pct = projector.effective_entry_scale(entry) * 100.0;
        let offset_tag = if is_live_followed
            && (live_relocation_offset.0.abs() > 3.0 || live_relocation_offset.1.abs() > 3.0)
        {
            format!(
                " · 已跟随({:+.0},{:+.0})",
                live_relocation_offset.0, live_relocation_offset.1
            )
        } else {
            String::new()
        };
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: rect.x + 4.0,
                y: rect.y + 4.0,
                text: format!("{label}  {eff_pct:.0}%{offset_tag}"),
                text_color: color,
                bg_color: Color::LABEL_BG,
                font_size: 12.0,
                padding: (5.0, 2.5),
                radius: 3.0,
                border_color: None,
                bold: false,
            },
        );
    }

    // 1b. `_ActionContents` 任务指令调试框 + 按钮框（仅当当前配方含宇宙稳手充能或正在推荐宇宙稳手时绘制）
    if visibility.action_contents_visible
        && let Some(entry) = snapshot.addon.get_by_name("_ActionContents")
    {
        let widget_rect = projector.project_entry(entry);
        let eff_pct = projector.effective_entry_scale(entry) * 100.0;
        let mode_tag = match visibility.duty_action_layout_mode {
            DutyActionLayoutMode::Dual => "双槽",
            DutyActionLayoutMode::Single => "单槽",
        };
        let ac_color = Color::rgb(245, 200, 86);
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: widget_rect.x,
                y: widget_rect.y,
                width: widget_rect.width,
                height: widget_rect.height,
                fill: Some(ac_color.with_alpha(20)),
                stroke: Some((
                    ac_color.with_alpha(220),
                    2.0,
                    StrokeStyle::Dashed {
                        dash: 6.0,
                        gap: 4.0,
                    },
                )),
                radius: 3.0,
            },
        );
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: widget_rect.x + 4.0,
                y: widget_rect.y + widget_rect.height - 20.0,
                text: format!("任务指令 (_ActionContents · {mode_tag})  {eff_pct:.0}%"),
                text_color: ac_color,
                bg_color: Color::LABEL_BG,
                font_size: 11.0,
                padding: (4.5, 2.0),
                radius: 3.0,
                border_color: None,
                bold: false,
            },
        );

        let slot_count = match visibility.duty_action_layout_mode {
            DutyActionLayoutMode::Single => 1u8,
            DutyActionLayoutMode::Dual => 2u8,
        };
        for slot_idx in 0..slot_count {
            // 制作窗开启时，特殊1（slot 0）已由共享层 `LAYER_KEY_READINGS` 轻量绘制，避免调试模式重叠双画
            if slot_idx == 0 && visibility.synthesis_open {
                continue;
            }
            if let Some(slot_rect) =
                projector.project_duty_action_slot(visibility.duty_action_layout_mode, slot_idx)
            {
                let slot_zero = slot_idx == 0
                    && visibility
                        .duty_steady_hand_charges
                        .is_some_and(|(rem, max)| max > 0 && rem == 0);
                let slot_col = if slot_idx == 0 {
                    if slot_zero {
                        Color::rgb(176, 184, 196)
                    } else {
                        Color::AMBER
                    }
                } else {
                    Color::CYAN
                };
                scene.push(
                    LAYER_ADDON_LAYOUT,
                    OverlayPrimitive::Rect {
                        space: CoordSpace::WindowFramePixel,
                        x: slot_rect.x,
                        y: slot_rect.y,
                        width: slot_rect.width,
                        height: slot_rect.height,
                        fill: Some(slot_col.with_alpha(if slot_zero { 20 } else { 32 })),
                        stroke: Some((slot_col.with_alpha(230), 2.0, StrokeStyle::Solid)),
                        radius: 4.0,
                    },
                );
                let slot_label = if slot_idx == 0 {
                    let base = vision::duty_action_1_shortcut(&snapshot.keybind)
                        .map(|s| format!("特殊1 ({})", format_compact_shortcut(s)))
                        .unwrap_or_else(|| "特殊1".to_string());
                    match visibility.duty_steady_hand_charges {
                        Some((0, max)) if max > 0 => format!("{base} · 不可用(0/{max})"),
                        Some((rem, max)) if max > 0 => format!("{base} · {rem}/{max}"),
                        _ => base,
                    }
                } else {
                    snapshot
                        .keybind
                        .duty_action_2_shortcut()
                        .map(|s| format!("特殊2 ({})", format_compact_shortcut(s)))
                        .unwrap_or_else(|| "特殊2".to_string())
                };
                scene.push(
                    LAYER_ADDON_LAYOUT,
                    OverlayPrimitive::Label {
                        space: CoordSpace::WindowFramePixel,
                        x: slot_rect.x + 2.0,
                        y: slot_rect.y + slot_rect.height + 2.0,
                        text: slot_label,
                        text_color: slot_col,
                        bg_color: Color::LABEL_BG,
                        font_size: 10.5,
                        padding: (3.5, 1.5),
                        radius: 2.5,
                        border_color: None,
                        bold: false,
                    },
                );
            }
        }
    }

    // 2. 当前职业生效热键栏 12 格网格 + 快捷键/技能槽位高亮
    let effective_slots = snapshot
        .hotbar
        .effective_slots_for_job(job.class_job_id(), &snapshot.common);
    let dispatch_table = SkillDispatchTable::build_with_scale_and_duty_mode(
        job,
        snapshot,
        frame_size,
        *calibration,
        buffer_to_game_scale,
        visibility.duty_action_layout_mode,
    );

    for bar in 0..10u8 {
        let Some(entry) = snapshot.addon.action_bar(bar) else {
            continue;
        };

        let mut bar_has_craft_skill = false;
        let mut cell_labels = vec![String::new(); 12];
        let mut cell_highlights = Vec::new();

        for slot in 0..12u8 {
            let shortcut = snapshot.keybind.hotbar_shortcut(bar, slot);
            let slot_entry = effective_slots
                .iter()
                .find(|s| s.hotbar_id == bar && s.slot_id == slot);
            let craft_action =
                slot_entry.and_then(|s| resolve_hotbar_action(job, s.cmd_type, s.cmd_id));

            if let Some(action) = craft_action {
                bar_has_craft_skill = true;
                let hl_color = match dispatch_table.get(action) {
                    ActionDispatch::Keybind { .. } => Color::GREEN.with_alpha(64),
                    ActionDispatch::HotbarClick { .. } => Color::AMBER.with_alpha(78),
                    ActionDispatch::Missing => Color::CORAL.with_alpha(64),
                };
                cell_highlights.push((slot, hl_color));
            }

            if let Some(sc) = shortcut {
                cell_labels[usize::from(slot)] = format_compact_shortcut(sc);
            } else if craft_action.is_some() {
                cell_labels[usize::from(slot)] = format!("#{}", slot + 1);
            }
        }

        // 仅绘制 CONTROL0/1.DAT 权威判定可见或包含当前职业制作技能的热键栏
        if !snapshot.is_hotbar_visible(bar) && !bar_has_craft_skill {
            continue;
        }

        let bar_rect = projector.project_entry(entry);
        let layout = entry.hotbar_layout().unwrap_or(HotbarGridLayout::Grid1x12);
        let (rows, cols) = layout.dimensions();
        let grid_rect = AddonGeometryProjector::hotbar_grid_rect(bar_rect, layout);
        let shared = snapshot.common.is_hotbar_shared(bar);

        let bar_color = if bar_has_craft_skill {
            Color::CYAN
        } else {
            Color::rgb(126, 152, 186)
        };

        // 热键栏外框（淡色）+ 12 格精确网格
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: bar_rect.x,
                y: bar_rect.y,
                width: bar_rect.width,
                height: bar_rect.height,
                fill: None,
                stroke: Some((
                    bar_color.with_alpha(110),
                    1.0,
                    StrokeStyle::Dashed {
                        dash: 4.0,
                        gap: 3.0,
                    },
                )),
                radius: 2.0,
            },
        );
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Grid {
                space: CoordSpace::WindowFramePixel,
                x: grid_rect.x,
                y: grid_rect.y,
                width: grid_rect.width,
                height: grid_rect.height,
                rows,
                cols,
                stroke_color: bar_color.with_alpha(215),
                stroke_width: 1.4,
                fill: Some(bar_color.with_alpha(20)),
                cell_labels,
                cell_highlights,
            },
        );

        let shared_tag = if shared { " 共享" } else { "" };
        // 将 HB{n} 标签置于热键栏外框左上角内侧，避免紧凑垂直叠放热键栏时顶到上一排栏号造成错排误读
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: (bar_rect.x + 2.0).max(2.0),
                y: (bar_rect.y + 2.0).max(2.0),
                text: format!("HB{} {}{}", bar + 1, layout.label(), shared_tag),
                text_color: bar_color,
                bg_color: Color::LABEL_BG,
                font_size: 10.5,
                padding: (3.5, 1.5),
                radius: 2.5,
                border_color: None,
                bold: false,
            },
        );
    }

    scene
}

/// 关键识别框与实时读数构建输入（简洁模式与调试模式共用，零重复实现）
pub struct KeyReadingsInput<'a> {
    pub snapshot: Option<&'a DatSnapshot>,
    pub frame_size: (u32, u32),
    pub calibration: &'a CalibrationOffset,
    pub buffer_to_game_scale: f32,
    pub synthesis_calibration: Option<&'a WindowCalibration>,
    pub synthesis_rois: &'a SynthesisWindowRois,
    pub observation: Option<&'a SynthesisObservation>,
    pub cp_reading: Option<ValuePair>,
    pub action_contents_visible: bool,
    /// 当前 Top-1 / Top-2 推荐是否包含宇宙稳手/奇迹之材；非推荐态下 `特殊1` 读数采用克制中性弱化样式，
    /// 避免与推荐高亮金框混淆。
    pub duty_action_recommended: bool,
    pub duty_action_layout_mode: DutyActionLayoutMode,
    pub duty_steady_hand_charges: Option<(u8, u8)>,
    pub character_panel_open: bool,
    pub character_stats: Option<&'a CharacterStatsReading>,
}

/// 构建「关键识别框与实时读数」共享图层（`LAYER_KEY_READINGS`）：
/// - 简洁模式直接开启该图层，轻量叠加当前关键识别框与实时读数（细边框、克制半透明底、紧凑小字）；
/// - 调试模式完全复用同一套关键识别框，只在下方/外围额外叠加窗口外框、热键栏网格与辅助调试 ROI。
///
/// 包含内容：
/// 1. 制作窗口打开时：步数、进展、品质、耐久、状态/球色、`_ParameterWidget` CP 读数、可选 `_ActionContents` 宇宙稳手充能读数；
/// 2. 角色面板（`Character`）打开并识别到三围时：作业 / 加工 / CP 识别框与读数。
pub fn build_key_readings_scene(input: &KeyReadingsInput<'_>) -> OverlayScene {
    let mut scene = OverlayScene::new();
    let synthesis_open = input.observation.is_some_and(|o| o.window_open);

    // 1. 制作窗口关键识别读数（步数 / 进展 / 品质 / 耐久 / 状态）
    if synthesis_open && let Some(cal) = input.synthesis_calibration {
        let obs = input.observation;

        let step_label = obs
            .and_then(|o| o.step)
            .map(|s| format!("#{s}"))
            .unwrap_or_else(|| "步数 --".to_string());
        push_key_reading_box(
            &mut scene,
            cal.to_pixel_rect(input.synthesis_rois.step_count),
            &step_label,
            Color::AMBER,
        );

        let prog_label = obs
            .and_then(|o| o.progress)
            .map(|p| format!("进展 {}/{}", p.current, p.max))
            .unwrap_or_else(|| "进展 --".to_string());
        push_key_reading_box(
            &mut scene,
            cal.to_pixel_rect(input.synthesis_rois.progress),
            &prog_label,
            Color::GREEN,
        );

        let qual_label = obs
            .and_then(|o| o.quality)
            .map(|q| format!("品质 {}/{}", q.current, q.max))
            .unwrap_or_else(|| "品质 --".to_string());
        push_key_reading_box_below(
            &mut scene,
            cal.to_pixel_rect(input.synthesis_rois.quality),
            &qual_label,
            Color::VIOLET,
        );

        let dur_label = obs
            .and_then(|o| o.durability)
            .map(|d| format!("耐久 {}/{}", d.current, d.max))
            .unwrap_or_else(|| "耐久 --".to_string());
        push_key_reading_box(
            &mut scene,
            cal.to_pixel_rect(input.synthesis_rois.durability),
            &dur_label,
            Color::CYAN,
        );

        let (cond_label, cond_color) = match obs.and_then(|o| o.condition) {
            Some(cond) => (cond.name_cn().to_string(), condition_color(cond)),
            None => ("状态 --".to_string(), Color::WHITE),
        };
        push_key_reading_box(
            &mut scene,
            cal.to_pixel_rect(input.synthesis_rois.condition_text),
            &cond_label,
            cond_color,
        );
    }

    if let Some(snapshot) = input.snapshot {
        let projector = AddonGeometryProjector::new(
            &snapshot.addon,
            &snapshot.cfg,
            input.frame_size,
            *input.calibration,
        )
        .with_buffer_to_game_scale(input.buffer_to_game_scale);

        // 1b. 制作窗口打开时：`_ParameterWidget` CP 数字紧凑框与读数
        if synthesis_open
            && snapshot.is_hud_element_visible(HudElement::ParameterWidget)
            && let Some(entry) = snapshot.addon.get_by_name("_ParameterWidget")
        {
            let projected = projector.project_entry(entry);
            let cal = WindowCalibration::from_prior(AnchorPrior {
                projected_window: projected,
                base_width: f32::from(entry.width.max(1)),
                base_height: f32::from(entry.height.max(1)),
            });
            let rois = ParameterWidgetRois::default();
            let cp_label = input
                .cp_reading
                .map(|cp| format!("CP {}/{}", cp.current, cp.max))
                .unwrap_or_else(|| "CP --".to_string());
            push_key_reading_box_below(
                &mut scene,
                cal.to_pixel_rect(rois.cp_value),
                &cp_label,
                Color::rgb(206, 168, 255),
            );
        }

        // 1c. 制作窗口打开且含宇宙稳手充能/推荐时：紧凑绘制 `特殊1 · 1/2` 读数；
        //     仅在当前推荐包含任务特殊技时使用琥珀色强调，非推荐态使用克制中性灰蓝细框，避免与推荐金框混淆。
        if synthesis_open
            && input.action_contents_visible
            && let Some(slot_rect) =
                projector.project_duty_action_slot(input.duty_action_layout_mode, 0)
        {
            let slot_zero = input
                .duty_steady_hand_charges
                .is_some_and(|(rem, max)| max > 0 && rem == 0);
            let base = vision::duty_action_1_shortcut(&snapshot.keybind)
                .map(|s| format!("特殊1 ({})", format_compact_shortcut(s)))
                .unwrap_or_else(|| "特殊1".to_string());
            let slot_label = match input.duty_steady_hand_charges {
                Some((0, max)) if max > 0 => format!("{base} · 不可用(0/{max})"),
                Some((rem, max)) if max > 0 => format!("{base} · {rem}/{max}"),
                _ => base,
            };
            if slot_zero {
                push_key_reading_box_muted_below(
                    &mut scene,
                    slot_rect,
                    &slot_label,
                    Color::rgb(152, 160, 174),
                );
            } else if input.duty_action_recommended {
                push_key_reading_box_below(&mut scene, slot_rect, &slot_label, Color::AMBER);
            } else {
                push_key_reading_box_muted_below(
                    &mut scene,
                    slot_rect,
                    &slot_label,
                    Color::rgb(148, 163, 184),
                );
            }
        }

        // 2. 角色面板 (`Character`) 打开并识别到职业/等级/三围时：绘制紧凑框与实时读数
        if input.character_panel_open
            && let Some(stats) = input.character_stats
            && (stats.job.is_some()
                || stats.level.is_some()
                || stats.craftsmanship.is_some()
                || stats.control.is_some()
                || stats.max_cp.is_some())
            && let Some(entry) = snapshot.addon.get_by_name("Character")
        {
            let cal = character_window_calibration(&projector, entry, Some(stats));
            let rois = CharacterWindowRois::default();
            if let Some(lv) = stats.level {
                push_key_reading_box(
                    &mut scene,
                    cal.to_pixel_rect(rois.job_level),
                    &format!("Lv.{lv}"),
                    Color::AMBER,
                );
            }
            if let Some(job) = stats.job {
                push_key_reading_box_below(
                    &mut scene,
                    cal.to_pixel_rect(rois.job_name),
                    job.full_name_cn(),
                    Color::AMBER,
                );
            }
            if let Some(craft) = stats.craftsmanship {
                push_key_reading_box(
                    &mut scene,
                    cal.to_pixel_rect(rois.craftsmanship),
                    &format!("作业 {craft}"),
                    Color::GREEN,
                );
            }
            if let Some(ctrl) = stats.control {
                push_key_reading_box_below(
                    &mut scene,
                    cal.to_pixel_rect(rois.control),
                    &format!("加工 {ctrl}"),
                    Color::CYAN,
                );
            }
            if let Some(max_cp) = stats.max_cp {
                push_key_reading_box_below(
                    &mut scene,
                    cal.to_pixel_rect(rois.max_cp),
                    &format!("CP {max_cp}"),
                    Color::rgb(206, 168, 255),
                );
            }
        }
    }

    scene
}

fn character_window_calibration(
    projector: &AddonGeometryProjector<'_>,
    entry: &icexiv_data::dat::AddonConfigEntry,
    character_stats: Option<&CharacterStatsReading>,
) -> WindowCalibration {
    let mut projected = projector.project_entry(entry);
    if let Some(stats) = character_stats {
        projected.x += stats.relocation_offset.0;
        projected.y += stats.relocation_offset.1;
    }
    WindowCalibration::from_prior(AnchorPrior {
        projected_window: projected,
        base_width: f32::from(entry.width.max(1)),
        base_height: f32::from(entry.height.max(1)),
    })
}

/// 将 `WindowCalibration` 标定外框、顶部标定头与纯调试辅助子区域（锚点/HQ%/状态球）构建为 `LAYER_VISION_ROIS` 调试场景。
/// 关键识别框（步数/进展/品质/耐久/状态文字）由共享的 `build_key_readings_scene`（`LAYER_KEY_READINGS`）绘制，零重复。
pub fn build_vision_roi_scene(
    calibration: &WindowCalibration,
    rois: &SynthesisWindowRois,
    observation: Option<&SynthesisObservation>,
) -> OverlayScene {
    let mut scene = OverlayScene::new();
    let win = calibration.window_rect();

    // 1. 标定后的 Synthesis 窗口外框与左上锚点准星
    let border_col = match observation {
        Some(obs) if obs.is_broken() => Color::CORAL,
        Some(obs) if obs.window_open => Color::GREEN,
        _ => Color::AMBER,
    };

    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: win.x,
            y: win.y,
            width: win.width,
            height: win.height,
            fill: Some(border_col.with_alpha(18)),
            stroke: Some((border_col.with_alpha(235), 2.2, StrokeStyle::Solid)),
            radius: 3.0,
        },
    );
    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Crosshair {
            space: CoordSpace::WindowFramePixel,
            x: win.x,
            y: win.y,
            radius: 9.0,
            color: Color::AMBER,
            stroke_width: 1.8,
        },
    );

    let header_text = if let Some(obs) = observation {
        let cp_str = obs
            .cp
            .map(|c| format!(" | CP {}/{}", c.current, c.max))
            .unwrap_or_default();
        let state_str = if obs.window_open {
            "已识别"
        } else {
            "未开启"
        };
        let conf_pct_bucket = ((obs.confidence.clamp(0.0, 1.0) * 100.0) / 5.0).round() as u32 * 5;
        format!(
            "视觉标定 {state_str} · scale {:.2} · 置信度 {conf_pct_bucket}%{cp_str}",
            calibration.eff_scale,
        )
    } else {
        format!("视觉标定先验 · scale {:.2}", calibration.eff_scale)
    };

    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: win.x + 12.0,
            y: (win.y - 22.0).max(2.0),
            text: header_text,
            text_color: border_col,
            bg_color: Color::LABEL_BG,
            font_size: 12.0,
            padding: (6.0, 2.5),
            radius: 3.0,
            border_color: None,
            bold: false,
        },
    );

    // 2. 锚点按钮（作业中止）+ 中心十字准星
    let abort_rect = calibration.to_pixel_rect(rois.abort_button);
    let (acx, acy) = abort_rect.center();
    push_roi_box(
        &mut scene,
        abort_rect,
        "锚点: 作业中止",
        Color::AMBER,
        StrokeStyle::Dashed {
            dash: 5.0,
            gap: 3.0,
        },
    );
    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Crosshair {
            space: CoordSpace::WindowFramePixel,
            x: acx,
            y: acy,
            radius: 7.0,
            color: Color::AMBER,
            stroke_width: 1.5,
        },
    );

    // 3. 纯调试辅助子 ROI（HQ% 与独立状态球框 + 准星；关键数值框已由 `LAYER_KEY_READINGS` 共享绘制）
    push_roi_box(
        &mut scene,
        calibration.to_pixel_rect(rois.hq_rate),
        "ROI: HQ%",
        Color::rgb(110, 178, 250),
        StrokeStyle::Dashed {
            dash: 4.0,
            gap: 3.0,
        },
    );

    let cond_color = observation
        .and_then(|o| o.condition)
        .map(condition_color)
        .unwrap_or(Color::WHITE);
    let orb_rect = calibration.to_pixel_rect(rois.condition_orb);
    let (ocx, ocy) = orb_rect.center();
    push_roi_box_below(
        &mut scene,
        orb_rect,
        "状态球",
        cond_color,
        StrokeStyle::Solid,
    );
    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Crosshair {
            space: CoordSpace::WindowFramePixel,
            x: ocx,
            y: ocy,
            radius: 5.0,
            color: cond_color,
            stroke_width: 1.2,
        },
    );

    scene
}

/// 在 `LAYER_VISION_ROIS` 图层绘制辅助 OCR 窗口外框与纯调试 ROI：
/// - 状态栏 (`_ParameterWidget`) 外框 + `ROI: CP条`（制作窗关闭时补画 `CP数值` 调试 ROI；制作窗打开时由 `LAYER_KEY_READINGS` 共享绘制）
/// - 角色面板 (`Character`) 外框 + 状态页角标 + `ROI: CP条`（未识别到具体职业/等级/三围时补画调试占位框；已识别到读数时由 `LAYER_KEY_READINGS` 共享绘制）
#[allow(clippy::too_many_arguments)]
pub fn build_auxiliary_vision_roi_scene(
    snapshot: &DatSnapshot,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
    synthesis_open: bool,
    cp_reading: Option<ValuePair>,
    character_panel_open: bool,
    character_stats: Option<&CharacterStatsReading>,
) -> OverlayScene {
    let mut scene = OverlayScene::new();
    let projector =
        AddonGeometryProjector::new(&snapshot.addon, &snapshot.cfg, frame_size, *calibration)
            .with_buffer_to_game_scale(buffer_to_game_scale);

    // 1. 状态栏 (_ParameterWidget): 外框 + CP 进度条调试 ROI（非制作时补画 CP 数值 ROI）
    if let Some(entry) = snapshot.addon.get_by_name("_ParameterWidget") {
        let projected = projector.project_entry(entry);
        let cal = WindowCalibration::from_prior(AnchorPrior {
            projected_window: projected,
            base_width: f32::from(entry.width.max(1)),
            base_height: f32::from(entry.height.max(1)),
        });
        let rois = ParameterWidgetRois::default();
        let accent = Color::rgb(176, 132, 255);

        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: projected.x,
                y: projected.y,
                width: projected.width,
                height: projected.height,
                fill: Some(accent.with_alpha(14)),
                stroke: Some((
                    accent.with_alpha(220),
                    1.8,
                    StrokeStyle::Dashed {
                        dash: 5.0,
                        gap: 3.0,
                    },
                )),
                radius: 3.0,
            },
        );
        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: projected.x + 2.0,
                y: (projected.y - 20.0).max(2.0),
                text: format!("状态栏 (_ParameterWidget) · scale {:.2}", cal.eff_scale),
                text_color: accent,
                bg_color: Color::LABEL_BG,
                font_size: 11.5,
                padding: (4.5, 2.0),
                radius: 3.0,
                border_color: None,
                bold: false,
            },
        );

        push_roi_box(
            &mut scene,
            cal.to_pixel_rect(rois.cp_bar),
            "ROI: CP条",
            Color::VIOLET,
            StrokeStyle::Dashed {
                dash: 4.0,
                gap: 3.0,
            },
        );
        if !synthesis_open {
            let cp_label = cp_reading
                .map(|cp| format!("CP {}/{}", cp.current, cp.max))
                .unwrap_or_else(|| "ROI: CP数值".to_string());
            push_roi_box_below(
                &mut scene,
                cal.to_pixel_rect(rois.cp_value),
                &cp_label,
                Color::rgb(206, 168, 255),
                StrokeStyle::Solid,
            );
        }
    }

    // 2. 角色面板 (Character): 仅当视觉检测到角色状态页实际打开时绘制外框与纯调试 ROI
    if character_panel_open && let Some(entry) = snapshot.addon.get_by_name("Character") {
        let cal = character_window_calibration(&projector, entry, character_stats);
        let projected = cal.window_rect();
        let rois = CharacterWindowRois::default();

        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: projected.x,
                y: projected.y,
                width: projected.width,
                height: projected.height,
                fill: Some(Color::AMBER.with_alpha(12)),
                stroke: Some((
                    Color::AMBER.with_alpha(220),
                    1.8,
                    StrokeStyle::Dashed {
                        dash: 6.0,
                        gap: 4.0,
                    },
                )),
                radius: 3.0,
            },
        );
        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: projected.x + 2.0,
                y: (projected.y - 20.0).max(2.0),
                text: format!(
                    "角色面板 (Character) · 职业/等级/三围 OCR · scale {:.2}",
                    cal.eff_scale
                ),
                text_color: Color::AMBER,
                bg_color: Color::LABEL_BG,
                font_size: 11.5,
                padding: (4.5, 2.0),
                radius: 3.0,
                border_color: None,
                bold: false,
            },
        );

        push_roi_box(
            &mut scene,
            cal.to_pixel_rect(rois.stats_tab_indicator),
            "状态页角标",
            Color::AMBER,
            StrokeStyle::Dashed {
                dash: 3.0,
                gap: 2.0,
            },
        );
        push_roi_box(
            &mut scene,
            cal.to_pixel_rect(rois.cp_bar),
            "ROI: CP条",
            Color::VIOLET,
            StrokeStyle::Dashed {
                dash: 4.0,
                gap: 3.0,
            },
        );
        // 若三围读数已由 `LAYER_KEY_READINGS` 绘制则不再重复叠画，否则保留调试 ROI 占位框便于校准位置
        if character_stats.and_then(|s| s.max_cp).is_none() {
            push_roi_box_below(
                &mut scene,
                cal.to_pixel_rect(rois.max_cp),
                "ROI: 制作力",
                Color::rgb(206, 168, 255),
                StrokeStyle::Solid,
            );
        }
        if character_stats.and_then(|s| s.craftsmanship).is_none() {
            push_roi_box(
                &mut scene,
                cal.to_pixel_rect(rois.craftsmanship),
                "ROI: 作业精度",
                Color::GREEN,
                StrokeStyle::Solid,
            );
        }
        if character_stats.and_then(|s| s.level).is_none() {
            push_roi_box(
                &mut scene,
                cal.to_pixel_rect(rois.job_level),
                "ROI: 等级",
                Color::AMBER,
                StrokeStyle::Solid,
            );
        }
        if character_stats.and_then(|s| s.job).is_none() {
            push_roi_box_below(
                &mut scene,
                cal.to_pixel_rect(rois.job_name),
                "ROI: 职业",
                Color::AMBER,
                StrokeStyle::Solid,
            );
        }
        if character_stats.and_then(|s| s.control).is_none() {
            push_roi_box_below(
                &mut scene,
                cal.to_pixel_rect(rois.control),
                "ROI: 加工精度",
                Color::CYAN,
                StrokeStyle::Solid,
            );
        }
    }

    scene
}

#[inline]
fn cosmic_logical_sub_rect(
    origin_x: f32,
    origin_y: f32,
    eff_scale: f32,
    roi: (f32, f32, f32, f32),
) -> PixelRect {
    PixelRect::new(
        origin_x + roi.0 * eff_scale,
        origin_y + roi.1 * eff_scale,
        roi.2 * eff_scale,
        roi.3 * eff_scale,
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum CosmicDebugLabelPos {
    Above,
    Below,
    /// Place label horizontally to the left of the ROI box (`approx_w` estimated label width in px).
    Left {
        approx_w: f32,
    },
    /// Place label horizontally to the right of the ROI box.
    Right,
    /// Draw only the ROI rectangle (e.g. when paired with an adjacent stacked row sharing one label).
    None,
}

fn push_cosmic_debug_roi_box_positioned(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: Option<&str>,
    color: Color,
    style: StrokeStyle,
    pos: CosmicDebugLabelPos,
) {
    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            // Keep inner ROI transparent (fill: None) to avoid capture bleed even in GDI fallback.
            fill: None,
            stroke: Some((color.with_alpha(230), 1.5, style)),
            radius: 2.0,
        },
    );
    let Some(label_text) = label else {
        return;
    };
    let (label_x, label_y) = match pos {
        CosmicDebugLabelPos::Above => (rect.x, (rect.y - 16.5).max(2.0)),
        CosmicDebugLabelPos::Below => (rect.x, rect.y + rect.height + 2.0),
        CosmicDebugLabelPos::Left { approx_w } => {
            ((rect.x - approx_w - 5.0).max(2.0), (rect.y - 0.5).max(2.0))
        }
        CosmicDebugLabelPos::Right => (rect.x + rect.width + 6.0, (rect.y + 1.5).max(2.0)),
        CosmicDebugLabelPos::None => return,
    };
    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: label_x,
            y: label_y,
            text: label_text.to_string(),
            text_color: color,
            bg_color: Color::LABEL_BG,
            font_size: 10.5,
            padding: (3.5, 1.5),
            radius: 2.5,
            border_color: None,
            bold: false,
        },
    );
}

fn push_cosmic_debug_roi_box(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
    style: StrokeStyle,
    label_below: bool,
) {
    push_cosmic_debug_roi_box_positioned(
        scene,
        rect,
        Some(label),
        color,
        style,
        if label_below {
            CosmicDebugLabelPos::Below
        } else {
            CosmicDebugLabelPos::Above
        },
    );
}

/// 在调试浮层（`LAYER_VISION_ROIS`）上实时绘制宇宙探索 `WKSMission`（探索任务）与
/// `WKSRecipeNotebook`（宇宙制作笔记）的投影外框、标题/关键子 ROI 框和实时识别状态标签。
///
/// 仅在开启「悬浮浮层 → 调试」且 `experimental_cosmic_mission_mode == true`、非制作中调用；
/// 简洁模式绝不绘制这些调试框。
pub fn build_cosmic_windows_debug_scene(
    snapshot: Option<&DatSnapshot>,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
    debug_snap: Option<&CosmicWindowsDebugSnapshot>,
) -> OverlayScene {
    let mut scene = OverlayScene::new();

    // 1. `WKSMission`（探索任务）投影外框 + 标题/右栏子 ROI + 实时状态标签
    let mission_proj = debug_snap
        .and_then(|d| {
            d.mission_board_rect
                .map(|r| (r, d.mission_board_scale.max(0.1)))
        })
        .or_else(|| {
            snapshot.and_then(|snap| {
                WksMissionBoardReader::from_profile_snapshot(
                    snap,
                    *calibration,
                    buffer_to_game_scale,
                )
                .project_window_rect(frame_size.0, frame_size.1)
                .map(|(r, _, s)| (r, s))
            })
        });

    if let Some((rect, scale)) = mission_proj {
        let detection = debug_snap.and_then(|d| d.mission_board_detection);
        let confirmed_open = debug_snap.is_some_and(|d| d.mission_board_confirmed_open);
        let detected = detection.is_some();
        let (color, stroke_w, stroke_style) = if detected {
            (Color::GREEN, 2.0, StrokeStyle::Solid)
        } else {
            (
                Color::rgb(138, 174, 248),
                1.6,
                StrokeStyle::Dashed {
                    dash: 6.0,
                    gap: 4.0,
                },
            )
        };

        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
                fill: None,
                stroke: Some((color.with_alpha(225), stroke_w, stroke_style)),
                radius: 3.0,
            },
        );
        let status_label = match detection {
            Some((score, _margin)) if confirmed_open => {
                format!("探索任务 · 已识别 {score:.2} [已确认]")
            }
            Some((score, _margin)) => format!("探索任务 · 已识别 {score:.2}"),
            None => format!("探索任务 · 未命中 · scale {scale:.2}"),
        };
        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: rect.x + 4.0,
                y: (rect.y - 20.0).max(2.0),
                text: status_label,
                text_color: color,
                bg_color: Color::LABEL_BG,
                font_size: 11.5,
                padding: (5.0, 2.0),
                radius: 3.0,
                border_color: None,
                bold: false,
            },
        );

        let sub_style = if detected {
            StrokeStyle::Solid
        } else {
            StrokeStyle::Dashed {
                dash: 4.0,
                gap: 3.0,
            }
        };
        push_cosmic_debug_roi_box(
            &mut scene,
            cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_MISSION_TITLE_ROI),
            "标题: 探索任务",
            color,
            sub_style,
            true,
        );
        push_cosmic_debug_roi_box(
            &mut scene,
            cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_MISSION_HEADER_RIGHT_ROI),
            "右栏校验",
            color,
            StrokeStyle::Dashed {
                dash: 4.0,
                gap: 3.0,
            },
            true,
        );
    }

    // 2. `WKSRecipeNotebook`（宇宙制作笔记）投影外框 + 标题/关键子 ROI + 实时状态标签
    let notebook_proj = debug_snap
        .and_then(|d| d.notebook_rect.map(|r| (r, d.notebook_scale.max(0.1))))
        .or_else(|| {
            snapshot.and_then(|snap| {
                CraftLogReader::from_profile_snapshot(snap, *calibration, buffer_to_game_scale)
                    .project_window_rect(
                        CraftLogWindowKind::WKSRecipeNotebook,
                        frame_size.0,
                        frame_size.1,
                    )
                    .map(|(r, _, s)| (r, s))
            })
        });

    if let Some((rect, scale)) = notebook_proj {
        let nb_reading = debug_snap.and_then(|d| d.notebook_reading);
        let nb_tag = debug_snap.and_then(|d| d.notebook_resolution_tag.as_deref());
        let detected = nb_reading.is_some();
        let (color, stroke_w, stroke_style) = if detected {
            (Color::CYAN, 2.0, StrokeStyle::Solid)
        } else {
            (
                Color::rgb(176, 152, 240),
                1.6,
                StrokeStyle::Dashed {
                    dash: 6.0,
                    gap: 4.0,
                },
            )
        };

        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Rect {
                space: CoordSpace::WindowFramePixel,
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
                fill: None,
                stroke: Some((color.with_alpha(225), stroke_w, stroke_style)),
                radius: 3.0,
            },
        );
        let status_label = if let Some(nb) = nb_reading {
            let held = nb.held_nq.saturating_add(nb.held_hq_or_collectable);
            let tag_suffix = nb_tag.map(|t| format!(" · {t}")).unwrap_or_default();
            format!(
                "宇宙笔记 · 可做 {} / 持有 {}{tag_suffix}",
                nb.craftable_count, held
            )
        } else {
            format!("宇宙笔记 · 未命中 · scale {scale:.2}")
        };
        scene.push(
            LAYER_VISION_ROIS,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: rect.x + 4.0,
                y: (rect.y - 20.0).max(2.0),
                text: status_label,
                text_color: color,
                bg_color: Color::LABEL_BG,
                font_size: 11.5,
                padding: (5.0, 2.0),
                radius: 3.0,
                border_color: None,
                bold: false,
            },
        );

        let sub_style = if detected {
            StrokeStyle::Solid
        } else {
            StrokeStyle::Dashed {
                dash: 4.0,
                gap: 3.0,
            }
        };
        push_cosmic_debug_roi_box_positioned(
            &mut scene,
            cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_TITLE_ROI),
            Some("标题: 宇宙制作笔记"),
            color,
            sub_style,
            CosmicDebugLabelPos::Right,
        );
        if let Some(nb) = nb_reading {
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N22_DIFFICULTY_ROI),
                Some(&format!("进展 {}", nb.difficulty)),
                Color::GREEN,
                StrokeStyle::Solid,
                CosmicDebugLabelPos::Above,
            );
            let dur_lbl = format!("耐久 {}", nb.durability);
            let dur_w = 26.0 + (nb.durability.to_string().len() as f32) * 5.8;
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N25_DURABILITY_ROI),
                Some(&dur_lbl),
                Color::CYAN,
                StrokeStyle::Solid,
                CosmicDebugLabelPos::Left { approx_w: dur_w },
            );
            let qual_lbl = format!("品质 {}", nb.max_quality);
            let qual_w = 26.0 + (nb.max_quality.to_string().len() as f32) * 5.8;
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N30_MAX_QUALITY_ROI),
                Some(&qual_lbl),
                Color::VIOLET,
                StrokeStyle::Solid,
                CosmicDebugLabelPos::Left { approx_w: qual_w },
            );
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N34_CRAFTABLE_ROI),
                Some(&format!("可做 {}", nb.craftable_count)),
                Color::AMBER,
                StrokeStyle::Solid,
                CosmicDebugLabelPos::Below,
            );
            let held_col = Color::rgb(206, 168, 255);
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N36_HELD_NQ_ROI),
                None,
                held_col,
                StrokeStyle::Solid,
                CosmicDebugLabelPos::None,
            );
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N36_HELD_HQ_ROI),
                Some(&format!(
                    "持有 {}/{}",
                    nb.held_nq, nb.held_hq_or_collectable
                )),
                held_col,
                StrokeStyle::Dashed {
                    dash: 4.0,
                    gap: 2.5,
                },
                CosmicDebugLabelPos::Below,
            );
            let req_lbl = nb
                .material_req_per_craft
                .map(|r| format!("单耗 {r}"))
                .unwrap_or_else(|| "ROI: 单耗".to_string());
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N43_MAT1_REQ_ROI),
                Some(&req_lbl),
                color,
                StrokeStyle::Dashed {
                    dash: 4.0,
                    gap: 3.0,
                },
                CosmicDebugLabelPos::Below,
            );
        } else {
            push_cosmic_debug_roi_box_positioned(
                &mut scene,
                cosmic_logical_sub_rect(rect.x, rect.y, scale, WKS_NB_N34_CRAFTABLE_ROI),
                Some("ROI: 可制作数量"),
                color,
                StrokeStyle::Dashed {
                    dash: 4.0,
                    gap: 3.0,
                },
                CosmicDebugLabelPos::Below,
            );
        }
    }

    scene
}

/// 虚拟 HUD 画布与自动避让共用的 UI 障碍物元素类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualHudElementKind {
    Hotbar,
    ParameterWidget,
    DutyAction,
    Character,
}

/// 虚拟 HUD 画布与自动避让共用的投影矩形元数据
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualHudObstacle {
    pub label: String,
    pub kind: VirtualHudElementKind,
    pub rect: PixelRect,
}

/// 贴合制作窗时的自动避让滞回阈值（逻辑 px²）：对侧得分须比当前侧优出该值才翻转，消除边界帧抖动
pub const HUD_DOCK_HYSTERESIS_MARGIN: f32 = 450.0;
/// 浮层与屏幕边缘的最小安全边距（逻辑 px）
pub const HUD_VIEWPORT_MARGIN: f32 = 12.0;
/// 浮层与制作窗上/下边缘的停靠间距（逻辑 px）
pub const HUD_SYNTHESIS_GAP: f32 = 10.0;
/// 活跃横条 HUD 高度（逻辑 px）
pub const HUD_STRIP_HEIGHT: f32 = 78.0;
/// 待机极简胶囊高度（逻辑 px）
pub const HUD_IDLE_PILL_HEIGHT: f32 = 36.0;
/// 活跃横条 HUD 宽度限制区间（逻辑 px）
pub const HUD_STRIP_MIN_WIDTH: f32 = 380.0;
pub const HUD_STRIP_MAX_WIDTH: f32 = 520.0;

/// HUD 横条定位求解输入（纯几何数据，便于实时叠加、设置页虚拟画布与单测共用）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudPlacementInput<'a> {
    pub mode: HudMode,
    pub dock_side: HudDockSide,
    pub free_anchor: [f32; 2],
    pub viewport_size: (f32, f32),
    pub scale: f32,
    pub synthesis_rect: Option<PixelRect>,
    pub obstacles: &'a [PixelRect],
    pub last_resolved_side: Option<ResolvedDockSide>,
    pub is_idle_pill: bool,
}

/// HUD 横条定位求解结果
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudPlacementResult {
    pub rect: PixelRect,
    pub resolved_side: ResolvedDockSide,
    pub overlap_area: f32,
}

#[inline]
fn rect_intersection_area(a: PixelRect, b: PixelRect) -> f32 {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    if x1 > x0 && y1 > y0 {
        (x1 - x0) * (y1 - y0)
    } else {
        0.0
    }
}

/// 计算给定左上角坐标 `(x, y)` 在可用视口范围内的归一化锚点 `[0.0..=1.0, 0.0..=1.0]`
pub fn free_anchor_from_top_left(
    x: f32,
    y: f32,
    card_w: f32,
    card_h: f32,
    viewport_size: (f32, f32),
    scale: f32,
) -> [f32; 2] {
    let s = scale.clamp(0.5, 4.0);
    let margin = HUD_VIEWPORT_MARGIN * s;
    let vw = viewport_size.0.max(1.0);
    let vh = viewport_size.1.max(1.0);
    let usable_w = (vw - card_w - margin * 2.0).max(0.0);
    let usable_h = (vh - card_h - margin * 2.0).max(0.0);
    let ax = if usable_w > 1e-3 {
        ((x - margin) / usable_w).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let ay = if usable_h > 1e-3 {
        ((y - margin) / usable_h).clamp(0.0, 1.0)
    } else {
        0.5
    };
    [ax, ay]
}

/// 求解 HUD 横条（或待机胶囊）的最终位置与避让停靠方向：
/// - `DockSynthesis`：宽度对齐 `synthesis_rect.width`（夹在 `380..=520` 逻辑 px，超限时相对制作窗水平居中）；
///   在 `Auto` 模式下按「视口安全边界优先 → 与可见 UI 障碍物重叠面积最小 → 平局轻微偏上方」打分，并带滞回防抖；
/// - `FreePosition`：使用归一化锚点 `[0..=1, 0..=1]` 映射到可用视口 `(vw - w - 2*margin, vh - h - 2*margin)`，跨分辨率永不漂移。
pub fn resolve_hud_strip_placement(input: &HudPlacementInput<'_>) -> HudPlacementResult {
    let s = input.scale.clamp(0.5, 4.0);
    let vw = input.viewport_size.0.max(240.0 * s);
    let vh = input.viewport_size.1.max(120.0 * s);
    let margin = HUD_VIEWPORT_MARGIN * s;
    let gap = HUD_SYNTHESIS_GAP * s;

    let max_card_w = (vw - margin * 2.0).max(200.0 * s);
    let (card_w, card_h) = if input.is_idle_pill {
        let w = (320.0 * s).min(max_card_w);
        let h = (HUD_IDLE_PILL_HEIGHT * s).min((vh - margin * 2.0).max(24.0 * s));
        (w, h)
    } else {
        let raw_w = input.synthesis_rect.map(|r| r.width).unwrap_or(456.0 * s);
        let w = raw_w
            .clamp(HUD_STRIP_MIN_WIDTH * s, HUD_STRIP_MAX_WIDTH * s)
            .min(max_card_w);
        let h = (HUD_STRIP_HEIGHT * s).min((vh - margin * 2.0).max(52.0 * s));
        (w, h)
    };

    if input.mode == HudMode::FreePosition {
        let usable_w = (vw - card_w - margin * 2.0).max(0.0);
        let usable_h = (vh - card_h - margin * 2.0).max(0.0);
        let ax = if input.free_anchor[0].is_finite() {
            input.free_anchor[0].clamp(0.0, 1.0)
        } else {
            0.5
        };
        let ay = if input.free_anchor[1].is_finite() {
            input.free_anchor[1].clamp(0.0, 1.0)
        } else {
            0.14
        };
        let x = margin + ax * usable_w;
        let y = margin + ay * usable_h;
        let rect = PixelRect::new(x, y, card_w, card_h);
        let overlap_area = input
            .obstacles
            .iter()
            .map(|&obs| rect_intersection_area(rect, obs))
            .sum::<f32>()
            / (s * s);
        return HudPlacementResult {
            rect,
            resolved_side: input.last_resolved_side.unwrap_or(ResolvedDockSide::Top),
            overlap_area,
        };
    }

    // DockSynthesis (or fallback geometry preview for Hidden)
    let syn = input.synthesis_rect.unwrap_or_else(|| {
        let syn_w = (476.0 * s).min(max_card_w);
        let syn_h = (379.0 * s).min(vh * 0.50);
        PixelRect::new((vw - syn_w) * 0.5, (vh - syn_h) * 0.36, syn_w, syn_h)
    });
    let syn_cx = syn.x + syn.width * 0.5;
    let x = (syn_cx - card_w * 0.5).clamp(margin, (vw - card_w - margin).max(margin));

    let max_y = (vh - card_h - margin).max(margin);
    let eval_side = |side: ResolvedDockSide| -> (PixelRect, f32, f32) {
        let raw_y = match side {
            ResolvedDockSide::Top => syn.y - gap - card_h,
            ResolvedDockSide::Bottom => syn.y + syn.height + gap,
        };
        let overflow_top = (margin - raw_y).max(0.0);
        let overflow_bot = (raw_y + card_h - (vh - margin)).max(0.0);
        let overflow_logical = (overflow_top + overflow_bot) / s;
        let fits_viewport = overflow_logical <= 0.5;

        let clamped_y = raw_y.clamp(margin, max_y);
        let rect = PixelRect::new(x, clamped_y, card_w, card_h);
        let obs_overlap = input
            .obstacles
            .iter()
            .map(|&obs| rect_intersection_area(rect, obs))
            .sum::<f32>()
            / (s * s);
        let syn_overlap = rect_intersection_area(rect, syn) / (s * s);

        let bounds_penalty = if fits_viewport {
            0.0
        } else {
            1_000_000.0 + overflow_logical * 1_000.0
        };
        let side_bias = match side {
            ResolvedDockSide::Top => 0.0,
            ResolvedDockSide::Bottom => 120.0,
        };
        let score = bounds_penalty + obs_overlap + syn_overlap * 10.0 + side_bias;
        (rect, score, obs_overlap)
    };

    let (top_rect, top_score, top_overlap) = eval_side(ResolvedDockSide::Top);
    let (bot_rect, bot_score, bot_overlap) = eval_side(ResolvedDockSide::Bottom);

    let chosen_side = match input.dock_side {
        HudDockSide::Top => ResolvedDockSide::Top,
        HudDockSide::Bottom => ResolvedDockSide::Bottom,
        HudDockSide::Auto => match input.last_resolved_side {
            Some(ResolvedDockSide::Top) => {
                if bot_score + HUD_DOCK_HYSTERESIS_MARGIN < top_score {
                    ResolvedDockSide::Bottom
                } else {
                    ResolvedDockSide::Top
                }
            }
            Some(ResolvedDockSide::Bottom) => {
                if top_score + HUD_DOCK_HYSTERESIS_MARGIN < bot_score {
                    ResolvedDockSide::Top
                } else {
                    ResolvedDockSide::Bottom
                }
            }
            None => {
                if top_score <= bot_score {
                    ResolvedDockSide::Top
                } else {
                    ResolvedDockSide::Bottom
                }
            }
        },
    };

    match chosen_side {
        ResolvedDockSide::Top => HudPlacementResult {
            rect: top_rect,
            resolved_side: ResolvedDockSide::Top,
            overlap_area: top_overlap,
        },
        ResolvedDockSide::Bottom => HudPlacementResult {
            rect: bot_rect,
            resolved_side: ResolvedDockSide::Bottom,
            overlap_area: bot_overlap,
        },
    }
}

/// 从 `ADDON.DAT` 快照收集已知可见 UI 障碍物矩形（可见热键栏、状态栏、任务指令、已打开的角色面板）
pub fn collect_addon_hud_obstacles(
    snapshot: &DatSnapshot,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
    character_panel_open: bool,
    action_contents_visible: bool,
) -> Vec<PixelRect> {
    let (_, items, _) = collect_virtual_hud_elements(
        Some(snapshot),
        frame_size,
        calibration,
        buffer_to_game_scale,
        None,
        character_panel_open,
        action_contents_visible,
    );
    items.into_iter().map(|i| i.rect).collect()
}

/// 收集虚拟 HUD 画布与自动避让共用的 `Synthesis` 制作窗及可见障碍物列表。
/// 若 `snapshot` 为 `None`，生成一份干净的 FF14 经典默认 16:9 布局占位，便于未加载 `.DAT` 时在设置页预览与拖拽。
pub fn collect_virtual_hud_elements(
    snapshot: Option<&DatSnapshot>,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
    live_synthesis_rect: Option<PixelRect>,
    character_panel_open: bool,
    action_contents_visible: bool,
) -> (PixelRect, Vec<VirtualHudObstacle>, bool) {
    let vw = (frame_size.0.max(320)) as f32;
    let vh = (frame_size.1.max(200)) as f32;
    let s = buffer_to_game_scale.clamp(0.5, 4.0);

    if let Some(snap) = snapshot {
        let projector =
            AddonGeometryProjector::new(&snap.addon, &snap.cfg, frame_size, *calibration)
                .with_buffer_to_game_scale(buffer_to_game_scale);

        let synthesis_rect = live_synthesis_rect
            .or_else(|| projector.project_addon("Synthesis"))
            .unwrap_or_else(|| {
                let sw = (476.0 * s).min(vw * 0.45);
                let sh = (379.0 * s).min(vh * 0.50);
                PixelRect::new((vw - sw) * 0.5, vh * 0.24, sw, sh)
            });

        let mut obstacles = Vec::new();
        for bar in 0..10u8 {
            if snap.is_hotbar_visible(bar)
                && let Some(entry) = snap.addon.action_bar(bar)
            {
                obstacles.push(VirtualHudObstacle {
                    label: format!("HB{}", bar + 1),
                    kind: VirtualHudElementKind::Hotbar,
                    rect: projector.project_entry(entry),
                });
            }
        }
        if snap.is_hud_element_visible(HudElement::ParameterWidget)
            && let Some(entry) = snap.addon.get_by_name("_ParameterWidget")
        {
            obstacles.push(VirtualHudObstacle {
                label: "参数栏".to_string(),
                kind: VirtualHudElementKind::ParameterWidget,
                rect: projector.project_entry(entry),
            });
        }
        if action_contents_visible && let Some(entry) = snap.addon.get_by_name("_ActionContents") {
            obstacles.push(VirtualHudObstacle {
                label: "特殊技".to_string(),
                kind: VirtualHudElementKind::DutyAction,
                rect: projector.project_entry(entry),
            });
        }
        if character_panel_open && let Some(entry) = snap.addon.get_by_name("Character") {
            obstacles.push(VirtualHudObstacle {
                label: "角色面板".to_string(),
                kind: VirtualHudElementKind::Character,
                rect: projector.project_entry(entry),
            });
        }

        return (synthesis_rect, obstacles, true);
    }

    // 代表性默认布局（未加载 ADDON.DAT 时的清晰示例轮廓）
    let syn_w = (vw * 0.295).clamp(380.0 * s, 500.0 * s).min(vw * 0.48);
    let syn_h = (syn_w * (379.0 / 476.0)).min(vh * 0.44);
    let synthesis_rect = PixelRect::new((vw - syn_w) * 0.5, vh * 0.24, syn_w, syn_h);

    let hb_w = (vw * 0.34).min(vw - 40.0 * s);
    let hb_h = (vh * 0.056).max(34.0 * s);
    let hb_x = (vw - hb_w) * 0.5;
    let param_w = hb_w * 0.84;
    let param_h = (vh * 0.036).max(22.0 * s);

    let obstacles = vec![
        VirtualHudObstacle {
            label: "参数栏".to_string(),
            kind: VirtualHudElementKind::ParameterWidget,
            rect: PixelRect::new((vw - param_w) * 0.5, vh * 0.74, param_w, param_h),
        },
        VirtualHudObstacle {
            label: "HB1".to_string(),
            kind: VirtualHudElementKind::Hotbar,
            rect: PixelRect::new(hb_x, vh * 0.80, hb_w, hb_h),
        },
        VirtualHudObstacle {
            label: "HB2".to_string(),
            kind: VirtualHudElementKind::Hotbar,
            rect: PixelRect::new(hb_x, vh * 0.87, hb_w, hb_h),
        },
    ];
    (synthesis_rect, obstacles, false)
}

/// 构造高难实时助手 HUD 迷你走势图（胜率金带柔和面积填充 + 进展翠绿 + 品质亮紫）
pub fn build_craft_sparkline(
    progress_series: Vec<f32>,
    quality_series: Vec<f32>,
    winrate_series: Vec<f32>,
) -> Option<HudSparkline> {
    let steps = progress_series
        .len()
        .max(quality_series.len())
        .max(winrate_series.len());
    if steps == 0 {
        return None;
    }

    let latest_win = winrate_series
        .last()
        .copied()
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let summary = format!("{}步 · 胜率 {:.0}%", steps, latest_win * 100.0);

    // 胜率放首位先渲染底部柔和琥珀金面积填充，再叠画进展翠绿与品质亮紫折线
    let mut series = Vec::with_capacity(3);
    if !winrate_series.is_empty() {
        series.push(
            SparklineSeries::new("胜率", winrate_series, Color::AMBER)
                .with_stroke_width(2.0)
                .with_fill(Color::AMBER.with_alpha(40)),
        );
    }
    if !progress_series.is_empty() {
        series.push(
            SparklineSeries::new("进展", progress_series, Color::GREEN).with_stroke_width(1.6),
        );
    }
    if !quality_series.is_empty() {
        series.push(
            SparklineSeries::new("品质", quality_series, Color::VIOLET).with_stroke_width(1.6),
        );
    }

    Some(
        HudSparkline::new(series)
            .with_height(42.0)
            .with_summary(summary),
    )
}

/// 高难实时助手单条推荐动作的 HUD 展示结构
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertHudRecommendation {
    pub action: ExpertAction,
    pub name_cn: String,
    pub shortcut_label: Option<String>,
    pub hotbar_slot_rect: Option<PixelRect>,
    /// 当 `.DAT` 已加载且该推荐技能未放入当前职业任何快捷栏时为 true
    pub missing_from_hotbar: bool,
    pub expected_quality: u32,
    pub max_quality_prob: f32,
    pub completion_prob: f32,
    pub visits: u64,
    pub policy_prior: Option<f32>,
    pub delta_cp: i32,
    pub delta_durability: i32,
    pub strategy_tag: String,
}

/// 高难实时助手 HUD 完整快照（纯数据，便于实时抓帧与离线预览共用）
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertHudSnapshot {
    pub recipe_name: String,
    /// 配方识别来源标签（如 `自动识别 · rLvl 776 高难`、`自动识别 · 宇宙同步 Lv.100`）
    pub recipe_source_tag: Option<String>,
    /// 可选：游戏内「完成所需品质」门槛（如高难「损毁的水道部件」为 `Some(31500)`）
    pub target_quality: Option<u32>,
    /// 醒目异常提示条（如基础进展偏差 >5%、跨职业提示、手动预设上限与画面不符）
    pub warning_banner: Option<String>,
    /// 柔和状态提示条（如本炉实测满蓝低于档案 max_cp 或自动检测到主手 1.75× 被动，不触发红色警示边框）
    pub info_hint: Option<String>,
    /// 是否正处于施法/GCD 动画结算门控期（为 true 时立刻熄灭热键栏金框，绝不残留上一步高亮）
    pub is_casting_transition: bool,
    /// 是否正在等待新工次求解返回（为 true 时立刻熄灭热键栏金框，HUD 推荐行灰显等待提示）
    pub is_pending_solve: bool,
    /// 施法/GCD 结算期防撕裂门控状态提示（`Some(diag)` 时 HUD 顶部显示温和徽章）
    pub casting_transition_badge: Option<String>,
    pub job: DoHJob,
    /// 当前是否处于实时监控运行态（暂停监控时绝不硬编码显示「等待进入制作…」）
    pub monitoring: bool,
    pub is_crafting: bool,
    /// 是否已加载 FF14 角色配置目录（`.DAT` 快照）；未加载时浮窗明确提示用户前往设置页指定目录
    pub dat_loaded: bool,
    /// 保留在快照字段中以便诊断兼容；不再拼入 `HudCard` 状态行（延迟已在主窗口底部状态栏展示，避免每帧 1ms 抖动击穿 `OverlayScene` 脏检查）
    pub capture_latency_ms: Option<f32>,
    pub step: Option<u16>,
    pub durability: Option<ValuePair>,
    pub progress: Option<ValuePair>,
    pub quality: Option<ValuePair>,
    pub cp: Option<ValuePair>,
    pub condition: Option<CraftCondition>,
    pub buff_capsules: Vec<String>,
    pub recommendations: Vec<ExpertHudRecommendation>,
    pub simulations: u64,
    pub solve_elapsed_ms: u64,
    pub solve_elapsed_us: u64,
    pub engine_badge: Option<String>,
    /// 本次求解策略倾向简标（如 `自动·提速` / `自动·求稳` / `手动·省步`）
    pub stance_badge: Option<String>,
    /// 预计剩余推进步数（`ICXV v1` 价值头或确定性斩杀/终局树样本）
    pub expected_remaining_steps: Option<f32>,
    pub win_prob: Option<f32>,
    pub in_deterministic_kill_zone: bool,
    pub anchor: HudAnchor,
    /// 停靠边距 `(margin_x, margin_y)`
    pub margin: (f32, f32),
    /// 是否渲染实时决策 HUD 条（与热键栏高亮彻底解耦）
    pub show_hud_card: bool,
    /// 是否渲染推荐技能热键栏高亮框（`LAYER_HOTBAR_HIGHLIGHT`）
    pub show_hotbar_highlight: bool,
    /// 是否在热键栏高亮中额外渲染备选（Top-2）蓝色虚线框（默认开启）
    pub show_secondary_hotbar_highlight: bool,
    /// 非制作待机时是否自动隐藏 HUD 条
    pub hide_when_idle: bool,
    /// 兼容旧配置字段（横条式 HUD 本身已高度紧凑）
    pub compact_mode: bool,
    /// HUD 右侧迷你走势图独立开关（默认开启）
    pub show_sparkline: bool,
    /// 当前炉的迷你走势图数据（进展 / 品质 / 胜率）
    pub sparkline: Option<HudSparkline>,
    /// 放置模式（贴合制作窗 / 自由位置 / 隐藏卡片）
    pub hud_mode: HudMode,
    /// 贴合制作窗时的停靠方向（自动避让 / 固定上方 / 固定下方）
    pub hud_dock_side: HudDockSide,
    /// 自由位置归一化锚点 `[0.0..=1.0, 0.0..=1.0]`
    pub hud_free_anchor: [f32; 2],
    /// 目标抓帧画布尺寸 `(width, height)`
    pub viewport_size: (u32, u32),
    /// 抓帧缓冲区到游戏逻辑坐标的缩放倍率
    pub buffer_to_game_scale: f32,
    /// 当前可见或投影的 `Synthesis` 制作窗矩形（抓帧像素坐标）
    pub synthesis_rect: Option<PixelRect>,
    /// 已知可见 UI 障碍物矩形列表（抓帧像素坐标，用于自动避让）
    pub obstacle_rects: Vec<PixelRect>,
    /// 上一次解析出的停靠方向（用于自动避让滞回防抖）
    pub last_resolved_dock_side: Option<ResolvedDockSide>,
}

/// 将实时助手紧凑横条 HUD + Top-1 推荐技能热键栏格子联动高亮构建为解耦的双图层场景：
/// - `LAYER_HOTBAR_HIGHLIGHT`：热键栏金框与角标（单独开关，互不干扰）
/// - `LAYER_CRAFT_HUD`：紧凑横条式 HUD（贴合制作窗自动避让 / 自由位置 / 隐藏卡片；待机时隐藏或单行 36px 胶囊）
pub fn build_expert_copilot_scene(hud: &ExpertHudSnapshot) -> OverlayScene {
    build_expert_copilot_scene_with_placement(hud).0
}

/// 同 [`build_expert_copilot_scene`]，同时返回本次解析出的停靠方向以便运行时记忆滞回状态
pub fn build_expert_copilot_scene_with_placement(
    hud: &ExpertHudSnapshot,
) -> (OverlayScene, Option<ResolvedDockSide>) {
    let mut scene = OverlayScene::new();

    // 施法/GCD 动画结算门控期或新工次求解中：严格熄灭旧热键栏金框
    let suppress_hotbar_and_recs =
        hud.is_casting_transition || hud.is_pending_solve || hud.casting_transition_badge.is_some();

    // 1. 热键栏高亮图元（独立于 HUD 卡片开关与 Hidden 模式，放入 LAYER_HOTBAR_HIGHLIGHT）
    if hud.show_hotbar_highlight
        && !suppress_hotbar_and_recs
        && let Some(top1) = hud.recommendations.first()
    {
        let keycap_text = top1
            .shortcut_label
            .as_deref()
            .map(compact_keycap_from_label);

        if let Some(rect) = top1.hotbar_slot_rect {
            let break_risk = !hud.in_deterministic_kill_zone
                && (top1.completion_prob < 0.85 || hud.durability.is_some_and(|d| d.current <= 10));
            let hl_color = if break_risk {
                Color::CORAL
            } else if hud.in_deterministic_kill_zone {
                Color::GREEN
            } else {
                Color::rgb(248, 198, 76)
            };
            scene.push(
                LAYER_HOTBAR_HIGHLIGHT,
                OverlayPrimitive::Rect {
                    space: CoordSpace::WindowFramePixel,
                    x: rect.x - 3.5,
                    y: rect.y - 3.5,
                    width: rect.width + 7.0,
                    height: rect.height + 7.0,
                    fill: None,
                    stroke: Some((hl_color.with_alpha(248), 3.0, StrokeStyle::Solid)),
                    radius: 6.0,
                },
            );
            scene.push(
                LAYER_HOTBAR_HIGHLIGHT,
                OverlayPrimitive::Rect {
                    space: CoordSpace::WindowFramePixel,
                    x: rect.x - 1.0,
                    y: rect.y - 1.0,
                    width: rect.width + 2.0,
                    height: rect.height + 2.0,
                    fill: None,
                    stroke: Some((Color::rgba(255, 248, 224, 232), 1.3, StrokeStyle::Solid)),
                    radius: 4.0,
                },
            );
            let badge_text = match keycap_text.as_deref() {
                Some(kc) if !kc.is_empty() => format!("{}  [{}]", top1.name_cn, kc),
                _ => top1.name_cn.clone(),
            };
            let label_text_color = if break_risk {
                Color::rgb(255, 224, 224)
            } else if hud.in_deterministic_kill_zone {
                Color::rgb(218, 255, 228)
            } else {
                Color::rgb(255, 253, 245)
            };
            let label_clearance = (38.0 * hud.buffer_to_game_scale.clamp(1.0, 2.5)).max(44.0);
            let label_y = if rect.y >= label_clearance + 10.0 {
                rect.y - label_clearance
            } else {
                rect.y + rect.height + 8.0
            };
            scene.push(
                LAYER_HOTBAR_HIGHLIGHT,
                OverlayPrimitive::Label {
                    space: CoordSpace::WindowFramePixel,
                    x: (rect.x - 6.0).max(6.0),
                    y: label_y,
                    text: badge_text,
                    text_color: label_text_color,
                    bg_color: Color::rgba(11, 15, 23, 248),
                    font_size: 15.0,
                    padding: (9.5, 4.5),
                    radius: 5.0,
                    border_color: Some(hl_color.with_alpha(236)),
                    bold: true,
                },
            );
        }

        if hud.show_secondary_hotbar_highlight
            && let Some(top2) = hud.recommendations.get(1)
            && let Some(rect2) = top2.hotbar_slot_rect
        {
            let distinct = top1
                .hotbar_slot_rect
                .is_none_or(|r1| (r1.x - rect2.x).abs() > 4.0 || (r1.y - rect2.y).abs() > 4.0);
            if distinct {
                scene.push(
                    LAYER_HOTBAR_HIGHLIGHT,
                    OverlayPrimitive::Rect {
                        space: CoordSpace::WindowFramePixel,
                        x: rect2.x - 2.0,
                        y: rect2.y - 2.0,
                        width: rect2.width + 4.0,
                        height: rect2.height + 4.0,
                        fill: None,
                        stroke: Some((
                            Color::CYAN.with_alpha(150),
                            1.6,
                            StrokeStyle::Dashed {
                                dash: 4.0,
                                gap: 3.0,
                            },
                        )),
                        radius: 5.0,
                    },
                );
            }
        }
    }

    // 2. HUD 卡片关闭或设为 Hidden 模式时完全抑制 LAYER_CRAFT_HUD（保留热键栏高亮与关键读数）
    if !hud.show_hud_card || hud.hud_mode == HudMode::Hidden {
        return (scene, hud.last_resolved_dock_side);
    }

    let vp_size = (
        hud.viewport_size.0.max(320) as f32,
        hud.viewport_size.1.max(200) as f32,
    );
    let scale = hud.buffer_to_game_scale.clamp(0.5, 4.0);

    // 3. 非制作待机态：默认自动隐藏；关闭自动隐藏时仅渲染极简单行 36px 胶囊
    if !hud.is_crafting {
        if hud.hide_when_idle && hud.dat_loaded {
            return (scene, hud.last_resolved_dock_side);
        }
        let placement = resolve_hud_strip_placement(&HudPlacementInput {
            mode: hud.hud_mode,
            dock_side: hud.hud_dock_side,
            free_anchor: hud.hud_free_anchor,
            viewport_size: vp_size,
            scale,
            synthesis_rect: hud.synthesis_rect,
            obstacles: &hud.obstacle_rects,
            last_resolved_side: hud.last_resolved_dock_side,
            is_idle_pill: true,
        });
        let (title, hint, accent, border) = if !hud.dat_loaded {
            (
                "未配置 FF14 目录".to_string(),
                Some("请在设置中指定角色目录".to_string()),
                Color::AMBER,
                Color::AMBER.with_alpha(190),
            )
        } else if !hud.monitoring {
            (
                "监控已暂停".to_string(),
                Some(hud.job.name_cn().to_string()),
                Color::rgb(148, 162, 184),
                Color::rgba(148, 166, 198, 112),
            )
        } else {
            (
                format!("制作助手 · {}", hud.job.name_cn()),
                Some("等待进入制作".to_string()),
                Color::CYAN,
                Color::rgba(148, 166, 198, 128),
            )
        };
        scene.push(
            LAYER_CRAFT_HUD,
            OverlayPrimitive::HudStrip {
                space: CoordSpace::WindowFramePixel,
                x: placement.rect.x,
                y: placement.rect.y,
                width: placement.rect.width,
                height: placement.rect.height,
                bg_color: Color::rgba(11, 15, 23, 236),
                border_color: border,
                accent_color: accent,
                action_name: title,
                keycap: None,
                reason_tag: hint,
                metrics_line: String::new(),
                metrics_color: None,
                winrate_label: None,
                winrate_color: None,
                sparkline: None,
            },
        );
        return (scene, Some(placement.resolved_side));
    }

    // 4. 活跃制作态：仅展示高价值决策信息（推荐动作 + 键帽 + 短理由 + 紧凑预估 + 右半迷你走势图）
    //    绝不重复游戏制作窗已有内容（配方名 / 进展条 / 品质条 / 耐久 / CP / 状态球 / Buff / 抓帧延迟）
    let placement = resolve_hud_strip_placement(&HudPlacementInput {
        mode: hud.hud_mode,
        dock_side: hud.hud_dock_side,
        free_anchor: hud.hud_free_anchor,
        viewport_size: vp_size,
        scale,
        synthesis_rect: hud.synthesis_rect,
        obstacles: &hud.obstacle_rects,
        last_resolved_side: hud.last_resolved_dock_side,
        is_idle_pill: false,
    });

    let is_terminal_completed = hud
        .progress
        .is_some_and(|p| p.max > 0 && p.current >= p.max);
    let is_terminal_broken =
        !is_terminal_completed && hud.durability.is_some_and(|d| d.max > 0 && d.current == 0);

    let top1_missing = !suppress_hotbar_and_recs
        && hud
            .recommendations
            .first()
            .is_some_and(|r| r.missing_from_hotbar);
    let top1_break_risk = !suppress_hotbar_and_recs
        && !hud.in_deterministic_kill_zone
        && hud.recommendations.first().is_some_and(|r| {
            r.completion_prob < 0.85 || hud.durability.is_some_and(|d| d.current <= 10)
        });

    let low_winrate_alert = if !suppress_hotbar_and_recs {
        hud.recommendations.first().and_then(|top1| {
            let has_quality_goal = hud.quality.is_some_and(|q| q.max > 0);
            let step = hud.step.unwrap_or(1);
            let p_full = top1.max_quality_prob.max(hud.win_prob.unwrap_or(0.0));
            evaluate_low_winrate_alert(
                step,
                has_quality_goal,
                hud.in_deterministic_kill_zone,
                p_full,
                top1.completion_prob,
            )
        })
    } else {
        None
    };

    let steps_suffix = hud
        .expected_remaining_steps
        .filter(|s| s.is_finite() && *s >= 0.5)
        .map(|s| format!(" · 剩 {:.0} 步", s.round()))
        .unwrap_or_default();

    let (action_name, keycap, reason_tag, metrics_line, metrics_color, accent_color) =
        if suppress_hotbar_and_recs {
            let label = if hud.is_casting_transition || hud.casting_transition_badge.is_some() {
                "结算中…"
            } else {
                "求解中…"
            };
            (
                label.to_string(),
                None,
                Some("暂隐高亮".to_string()),
                "等待下一工次同步…".to_string(),
                Color::AMBER,
                Color::AMBER,
            )
        } else if let Some(top1) = hud.recommendations.first() {
            let keycap_text = if top1.missing_from_hotbar {
                Some("未在快捷栏".to_string())
            } else {
                top1.shortcut_label
                    .as_deref()
                    .map(compact_keycap_from_label)
            };
            let accent = if top1_break_risk
                || low_winrate_alert
                    .as_ref()
                    .is_some_and(|a| a.severity == LowWinrateSeverity::OpeningCritical)
            {
                Color::CORAL
            } else if top1.missing_from_hotbar || low_winrate_alert.is_some() {
                Color::AMBER
            } else if hud.in_deterministic_kill_zone {
                Color::GREEN
            } else {
                Color::rgb(248, 198, 76)
            };

            let tag = if top1_break_risk {
                Some("炸炉风险".to_string())
            } else if low_winrate_alert
                .as_ref()
                .is_some_and(|a| a.severity == LowWinrateSeverity::OpeningCritical)
            {
                Some("胜率偏低".to_string())
            } else if hud.in_deterministic_kill_zone {
                Some("稳斩".to_string())
            } else if !top1.strategy_tag.is_empty() {
                Some(top1.strategy_tag.clone())
            } else {
                None
            };

            let metrics = if hud.in_deterministic_kill_zone {
                if top1.expected_quality > 0 {
                    format!(
                        "稳斩满品 {} · 完工 100%{steps_suffix}",
                        top1.expected_quality
                    )
                } else {
                    format!("稳斩完工 100%{steps_suffix}")
                }
            } else if top1.max_quality_prob >= 0.01 {
                format!(
                    "满品 {:.0}% · 完工 {:.0}%{steps_suffix}",
                    top1.max_quality_prob * 100.0,
                    top1.completion_prob * 100.0,
                )
            } else if let Some(tq) = hud.target_quality.filter(|&t| t > 0) {
                format!(
                    "均品 {}/{tq} · 完工 {:.0}%{steps_suffix}",
                    top1.expected_quality,
                    top1.completion_prob * 100.0,
                )
            } else if top1.expected_quality > 0 {
                format!(
                    "均品 {} · 完工 {:.0}%{steps_suffix}",
                    top1.expected_quality,
                    top1.completion_prob * 100.0,
                )
            } else {
                format!("完工 {:.0}%{steps_suffix}", top1.completion_prob * 100.0)
            };

            let met_col = if top1_break_risk {
                Color::CORAL
            } else if hud.in_deterministic_kill_zone {
                Color::rgb(166, 236, 188)
            } else {
                Color::rgb(208, 218, 232)
            };

            (
                top1.name_cn.clone(),
                keycap_text,
                tag,
                metrics,
                met_col,
                accent,
            )
        } else if is_terminal_completed {
            let pure_completion = hud.quality.is_none_or(|q| q.max == 0);
            let reached_goal = hud.win_prob.map(|w| w >= 0.999).unwrap_or_else(|| {
                pure_completion
                    || hud.quality.is_some_and(|q| {
                        let goal = hud
                            .target_quality
                            .filter(|&t| t > 0)
                            .unwrap_or(q.max)
                            .min(q.max);
                        q.current >= goal
                    })
            });
            let win_pct = hud
                .win_prob
                .unwrap_or(if reached_goal { 1.0 } else { 0.0 })
                .clamp(0.0, 1.0)
                * 100.0;
            let tag = if pure_completion {
                "已完工"
            } else if reached_goal {
                "满品完工"
            } else if win_pct <= 0.01 {
                "未达门槛"
            } else {
                "已完工"
            };
            let hero_col = if reached_goal || pure_completion {
                Color::GREEN
            } else if win_pct > 0.01 {
                Color::AMBER
            } else {
                Color::CORAL
            };
            let metrics = format!("终局胜率 {win_pct:.0}%");
            (
                "制作完成".to_string(),
                None,
                Some(tag.to_string()),
                metrics,
                hero_col,
                hero_col,
            )
        } else if is_terminal_broken {
            (
                "制作失败".to_string(),
                None,
                Some("耐久归零".to_string()),
                "已炸炉 · 终局胜率 0%".to_string(),
                Color::CORAL,
                Color::CORAL,
            )
        } else {
            (
                "等待求解…".to_string(),
                None,
                None,
                "同步当前工次状态".to_string(),
                Color::rgb(176, 186, 202),
                Color::rgb(148, 166, 198),
            )
        };

    let current_win_prob = hud
        .win_prob
        .or_else(|| hud.recommendations.first().map(|r| r.max_quality_prob))
        .map(|w| w.clamp(0.0, 1.0));
    let winrate_label = current_win_prob.map(|w| format!("{:.0}%", w * 100.0));
    let winrate_color = current_win_prob.map(|w| {
        if is_terminal_broken || w < 0.35 {
            Color::CORAL
        } else if hud.in_deterministic_kill_zone || w >= 0.995 {
            Color::GREEN
        } else {
            Color::AMBER
        }
    });

    let effective_sparkline = if hud.show_sparkline {
        hud.sparkline.clone().or_else(|| {
            // 起手首步若尚无历史点，按当前即时状态补 1 点使右半趋势栏稳定成型
            current_win_prob.and_then(|w| {
                let p_ratio = hud
                    .progress
                    .filter(|p| p.max > 0)
                    .map(|p| (p.current as f32 / p.max as f32).clamp(0.0, 1.0))
                    .unwrap_or(0.0);
                let q_ratio = hud
                    .quality
                    .filter(|q| q.max > 0)
                    .map(|q| (q.current as f32 / q.max as f32).clamp(0.0, 1.0))
                    .unwrap_or(0.0);
                build_craft_sparkline(vec![p_ratio], vec![q_ratio], vec![w])
            })
        })
    } else {
        None
    };

    let border_col = if is_terminal_broken
        || top1_break_risk
        || hud.warning_banner.is_some()
        || low_winrate_alert
            .as_ref()
            .is_some_and(|a| a.severity == LowWinrateSeverity::OpeningCritical)
    {
        Color::CORAL.with_alpha(220)
    } else if top1_missing || low_winrate_alert.is_some() || !hud.dat_loaded {
        Color::AMBER.with_alpha(195)
    } else if suppress_hotbar_and_recs {
        Color::AMBER.with_alpha(160)
    } else if is_terminal_completed || hud.in_deterministic_kill_zone {
        Color::GREEN.with_alpha(178)
    } else {
        Color::rgba(148, 166, 198, 128)
    };

    scene.push(
        LAYER_CRAFT_HUD,
        OverlayPrimitive::HudStrip {
            space: CoordSpace::WindowFramePixel,
            x: placement.rect.x,
            y: placement.rect.y,
            width: placement.rect.width,
            height: placement.rect.height,
            bg_color: Color::rgba(11, 15, 23, 240),
            border_color: border_col,
            accent_color,
            action_name,
            keycap,
            reason_tag,
            metrics_line,
            metrics_color: Some(metrics_color),
            winrate_label,
            winrate_color,
            sparkline: effective_sparkline,
        },
    );

    (scene, Some(placement.resolved_side))
}

fn compact_keycap_from_label(label: &str) -> String {
    label
        .split('·')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(label)
        .to_string()
}

/// 供区域调试或其他外部模块快速构造 `Custom` 图层的调试框场景
#[allow(dead_code)]
pub fn build_custom_rect_scene(name: &str, rect: PixelRect, color: Color) -> OverlayScene {
    let mut scene = OverlayScene::new();
    let (cx, cy) = rect.center();
    scene.push(
        LAYER_CUSTOM,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            fill: Some(color.with_alpha(32)),
            stroke: Some((
                color.with_alpha(235),
                2.0,
                StrokeStyle::Dashed {
                    dash: 6.0,
                    gap: 4.0,
                },
            )),
            radius: 2.0,
        },
    );
    scene.push(
        LAYER_CUSTOM,
        OverlayPrimitive::Crosshair {
            space: CoordSpace::WindowFramePixel,
            x: cx,
            y: cy,
            radius: 6.0,
            color,
            stroke_width: 1.5,
        },
    );
    scene.push(
        LAYER_CUSTOM,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: rect.x + 3.0,
            y: (rect.y - 20.0).max(2.0),
            text: format!(
                "{name} ({:.0},{:.0}) {:.0}×{:.0}",
                rect.x, rect.y, rect.width, rect.height
            ),
            text_color: color,
            bg_color: Color::LABEL_BG,
            font_size: 11.5,
            padding: (4.5, 2.0),
            radius: 3.0,
            border_color: None,
            bold: false,
        },
    );
    scene
}

fn push_key_reading_box(scene: &mut OverlayScene, rect: PixelRect, label: &str, color: Color) {
    // 标签胶囊高度约 18~24px（含内边距与描边），留出足够上移间隙避免压住 condition_text 等框顶边
    let label_offset = (rect.height * 0.72).clamp(20.0, 26.0);
    push_key_reading_box_with_label_y(
        scene,
        rect,
        label,
        color,
        (rect.y - label_offset).max(2.0),
    );
}

fn push_key_reading_box_below(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
) {
    push_key_reading_box_with_label_y(scene, rect, label, color, rect.y + rect.height + 2.0);
}

fn push_key_reading_box_muted_below(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
) {
    scene.push(
        LAYER_KEY_READINGS,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            fill: Some(color.with_alpha(6)),
            stroke: Some((
                color.with_alpha(132),
                1.0,
                StrokeStyle::Dashed {
                    dash: 4.0,
                    gap: 3.0,
                },
            )),
            radius: 2.0,
        },
    );
    scene.push(
        LAYER_KEY_READINGS,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: rect.y + rect.height + 2.0,
            text: label.to_string(),
            text_color: color.with_alpha(210),
            bg_color: Color::rgba(14, 18, 26, 176),
            font_size: 10.0,
            padding: (3.5, 1.5),
            radius: 2.5,
            border_color: None,
            bold: false,
        },
    );
}

fn push_key_reading_box_with_label_y(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
    label_y: f32,
) {
    scene.push(
        LAYER_KEY_READINGS,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            fill: Some(color.with_alpha(12)),
            stroke: Some((color.with_alpha(205), 1.25, StrokeStyle::Solid)),
            radius: 2.0,
        },
    );
    scene.push(
        LAYER_KEY_READINGS,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: label_y,
            text: label.to_string(),
            text_color: color,
            bg_color: Color::rgba(14, 18, 26, 196),
            font_size: 10.5,
            padding: (3.5, 1.5),
            radius: 2.5,
            border_color: None,
            bold: false,
        },
    );
}

fn push_roi_box(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
    style: StrokeStyle,
) {
    push_roi_box_with_label_y(scene, rect, label, color, style, (rect.y - 17.0).max(2.0));
}

fn push_roi_box_below(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
    style: StrokeStyle,
) {
    push_roi_box_with_label_y(scene, rect, label, color, style, rect.y + rect.height + 2.0);
}

fn push_roi_box_with_label_y(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
    style: StrokeStyle,
    label_y: f32,
) {
    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Rect {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            fill: Some(color.with_alpha(20)),
            stroke: Some((color.with_alpha(235), 1.6, style)),
            radius: 2.0,
        },
    );
    scene.push(
        LAYER_VISION_ROIS,
        OverlayPrimitive::Label {
            space: CoordSpace::WindowFramePixel,
            x: rect.x,
            y: label_y,
            text: label.to_string(),
            text_color: color,
            bg_color: Color::LABEL_BG,
            font_size: 11.0,
            padding: (3.5, 1.5),
            radius: 2.5,
            border_color: None,
            bold: false,
        },
    );
}

fn format_compact_shortcut(sc: Shortcut) -> String {
    let mut prefix = String::new();
    if sc.modifiers.ctrl {
        prefix.push_str("C+");
    }
    if sc.modifiers.alt {
        prefix.push_str("A+");
    }
    if sc.modifiers.shift {
        prefix.push_str("S+");
    }
    let key = sc.key.display_name();
    let short_key = match key.as_str() {
        "Mouse1" => "M1",
        "Mouse2" => "M2",
        "Mouse3" => "M3",
        "Mouse4" => "M4",
        "Mouse5" => "M5",
        "Space" => "Spc",
        "Backspace" => "Bksp",
        other => other,
    };
    format!("{prefix}{short_key}")
}

fn condition_color(cond: CraftCondition) -> Color {
    match cond {
        CraftCondition::Normal => Color::WHITE,
        CraftCondition::Good => Color::CORAL,
        CraftCondition::Excellent => Color::rgb(238, 120, 255),
        CraftCondition::Poor => Color::rgb(142, 134, 168),
        CraftCondition::Centered => Color::AMBER,
        CraftCondition::Sturdy => Color::CYAN,
        CraftCondition::Pliant => Color::GREEN,
        CraftCondition::Malleable => Color::rgb(120, 200, 255),
        CraftCondition::Primed => Color::VIOLET,
        CraftCondition::GoodOmen => Color::rgb(255, 166, 102),
        CraftCondition::Robust => Color::rgb(96, 232, 255),
    }
}

#[cfg(test)]
mod cosmic_debug_overlay_tests {
    use super::*;
    use vision::{
        WKS_RECIPE_NOTEBOOK_BASE_HEIGHT, WKS_RECIPE_NOTEBOOK_BASE_WIDTH, WksRecipeNotebookReading,
    };

    #[test]
    fn wks_recipe_notebook_debug_overlay_draws_exact_rois_with_non_overlapping_labels() {
        let sc = 1.5f32;
        let ox = 120.0f32;
        let oy = 80.0f32;
        let nb_rect = PixelRect::new(
            ox,
            oy,
            WKS_RECIPE_NOTEBOOK_BASE_WIDTH * sc,
            WKS_RECIPE_NOTEBOOK_BASE_HEIGHT * sc,
        );
        let reading = WksRecipeNotebookReading {
            rect: nb_rect,
            eff_scale: sc,
            title_score: 0.92,
            n53_divider_verified: true,
            difficulty: 12300,
            durability: 60,
            max_quality: 2500,
            craftable_count: 2,
            held_nq: 0,
            held_hq_or_collectable: 0,
            material_req_per_craft: Some(1),
            material_owned_nq: Some(2),
            material_owned_hq: Some(0),
            material_self_consistent: true,
        };
        let debug_snap = CosmicWindowsDebugSnapshot {
            mission_board_rect: None,
            mission_board_scale: 1.0,
            mission_board_detection: None,
            mission_board_confirmed_open: false,
            notebook_rect: Some(nb_rect),
            notebook_scale: sc,
            notebook_reading: Some(reading),
            notebook_resolution_tag: Some("重现加工强化建材".to_string()),
        };

        let scene = build_cosmic_windows_debug_scene(
            None,
            (1920, 1080),
            &CalibrationOffset::default(),
            1.0,
            Some(&debug_snap),
        );

        let mut rects: Vec<PixelRect> = Vec::new();
        let mut labels: Vec<(String, f32, f32, f32)> = Vec::new();
        for item in &scene.items {
            match &item.primitive {
                OverlayPrimitive::Rect {
                    x,
                    y,
                    width,
                    height,
                    ..
                } => rects.push(PixelRect::new(*x, *y, *width, *height)),
                OverlayPrimitive::Label {
                    x,
                    y,
                    text,
                    font_size,
                    ..
                } => labels.push((text.clone(), *x, *y, *font_size)),
                _ => {}
            }
        }

        // Outer frame + 8 exact sub-ROIs (title, N22, N25, N30, N34, N36 NQ, N36 HQ, N43 N4)
        assert_eq!(
            rects.len(),
            9,
            "expected outer + 8 sub-ROI rects, got {}",
            rects.len()
        );

        let has_roi = |roi: (f32, f32, f32, f32)| -> bool {
            let exp = cosmic_logical_sub_rect(ox, oy, sc, roi);
            rects.iter().any(|r| {
                (r.x - exp.x).abs() < 0.25
                    && (r.y - exp.y).abs() < 0.25
                    && (r.width - exp.width).abs() < 0.25
                    && (r.height - exp.height).abs() < 0.25
            })
        };
        assert!(has_roi(WKS_NB_TITLE_ROI), "missing exact title ROI");
        assert!(has_roi(WKS_NB_N22_DIFFICULTY_ROI), "missing exact N22 ROI");
        assert!(has_roi(WKS_NB_N25_DURABILITY_ROI), "missing exact N25 ROI");
        assert!(has_roi(WKS_NB_N30_MAX_QUALITY_ROI), "missing exact N30 ROI");
        assert!(has_roi(WKS_NB_N34_CRAFTABLE_ROI), "missing exact N34 ROI");
        assert!(has_roi(WKS_NB_N36_HELD_NQ_ROI), "missing exact N36 NQ ROI");
        assert!(has_roi(WKS_NB_N36_HELD_HQ_ROI), "missing exact N36 HQ ROI");
        assert!(has_roi(WKS_NB_N43_MAT1_REQ_ROI), "missing exact N43 N4 ROI");

        // Verify key label placements clear neighboring boxes:
        let find_lbl = |prefix: &str| {
            labels
                .iter()
                .find(|(t, _, _, _)| t.starts_with(prefix))
                .unwrap_or_else(|| panic!("missing label starting with {prefix}"))
                .clone()
        };
        let (_, title_lx, title_ly, _) = find_lbl("标题:");
        let title_box = cosmic_logical_sub_rect(ox, oy, sc, WKS_NB_TITLE_ROI);
        assert!(
            title_lx > title_box.x + title_box.width,
            "title label must sit to the right of title ROI, not over category header"
        );
        assert!(
            title_ly < oy + 34.0 * sc,
            "title label must remain inside the title bar above N51"
        );

        let (_, dur_lx, dur_ly, _) = find_lbl("耐久 ");
        let dur_box = cosmic_logical_sub_rect(ox, oy, sc, WKS_NB_N25_DURABILITY_ROI);
        let craft_box = cosmic_logical_sub_rect(ox, oy, sc, WKS_NB_N34_CRAFTABLE_ROI);
        assert!(
            dur_lx < dur_box.x,
            "durability label must sit left of N25 box so it never collides with craftable box"
        );
        assert!(
            dur_ly + 14.0 < craft_box.y,
            "durability label must not touch craftable box top edge"
        );

        let (_, qual_lx, qual_ly, _) = find_lbl("品质 ");
        let qual_box = cosmic_logical_sub_rect(ox, oy, sc, WKS_NB_N30_MAX_QUALITY_ROI);
        assert!(
            qual_lx < qual_box.x,
            "max-quality label must sit left of N30 box so it never overlaps N28 initial quality"
        );
        assert!(
            (qual_ly - qual_box.y).abs() <= 2.0,
            "max-quality label must align vertically with N30 row"
        );

        let (_, held_lx, held_ly, _) = find_lbl("持有 ");
        let held_hq_box = cosmic_logical_sub_rect(ox, oy, sc, WKS_NB_N36_HELD_HQ_ROI);
        assert!(
            held_ly >= held_hq_box.y + held_hq_box.height,
            "held label must sit strictly below N36 Row 2 HQ/Collectable box"
        );
        assert!((held_lx - held_hq_box.x).abs() < 0.5);
    }
}
