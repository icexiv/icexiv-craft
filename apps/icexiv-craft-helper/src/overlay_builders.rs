use craft_sim::{
    CraftCondition, DoHJob, ExpertAction, LowWinrateSeverity, evaluate_low_winrate_alert,
};
use ffprofile::{
    AddonGeometryProjector, DutyActionLayoutMode, FfxivProfileSnapshot, GeometryCalibration,
    PixelRect,
};
use icexiv_data::dat::{HotbarGridLayout, Shortcut};
use overlay::{
    Color, CoordSpace, HudAnchor, HudRow, HudRowStyle, HudSparkline, OverlayLayer,
    OverlayPrimitive, OverlayScene, SparklineSeries, StrokeStyle,
};
use vision::{
    ActionDispatch, AnchorPrior, CharacterStatsReading, CharacterWindowRois, ExpBarReading,
    ExpBarRois, ParameterWidgetRois, SkillDispatchTable, SynthesisObservation, SynthesisWindowRois,
    ValuePair, WindowCalibration, resolve_hotbar_action,
};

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
    (
        "_Exp",
        "经验条 (_Exp)",
        Color::rgb(110, 178, 250),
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
/// - 常驻 HUD 控件（热键栏 `_ActionBar*`、状态栏 `_ParameterWidget`、经验条 `_Exp`）保持绘制；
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

    // 1. 常驻 HUD 控件（状态栏 / 经验条）+ 当前实际已打开的弹窗（制作作业 / 角色面板）
    for &(addon_name, label, color, dashed, always_visible) in TRACKED_CRAFT_WINDOWS {
        let should_draw = always_visible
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

        // 仅绘制 HUD 可见或包含当前职业制作技能的热键栏
        if !entry.is_hud_visible() && !bar_has_craft_skill {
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
        scene.push(
            LAYER_ADDON_LAYOUT,
            OverlayPrimitive::Label {
                space: CoordSpace::WindowFramePixel,
                x: bar_rect.x,
                y: (bar_rect.y - 19.0).max(2.0),
                text: format!("HB{} {}{}", bar + 1, layout.label(), shared_tag),
                text_color: bar_color,
                bg_color: Color::LABEL_BG,
                font_size: 11.0,
                padding: (4.0, 2.0),
                radius: 3.0,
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
        if synthesis_open && let Some(entry) = snapshot.addon.get_by_name("_ParameterWidget") {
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

        // 1c. 制作窗口打开且含宇宙稳手充能/推荐时：紧凑绘制 `特殊1 · 1/2` 读数
        if synthesis_open
            && input.action_contents_visible
            && let Some(slot_rect) =
                projector.project_duty_action_slot(input.duty_action_layout_mode, 0)
        {
            let slot_zero = input
                .duty_steady_hand_charges
                .is_some_and(|(rem, max)| max > 0 && rem == 0);
            let slot_col = if slot_zero {
                Color::rgb(176, 184, 196)
            } else {
                Color::AMBER
            };
            let base = vision::duty_action_1_shortcut(&snapshot.keybind)
                .map(|s| format!("特殊1 ({})", format_compact_shortcut(s)))
                .unwrap_or_else(|| "特殊1".to_string());
            let slot_label = match input.duty_steady_hand_charges {
                Some((0, max)) if max > 0 => format!("{base} · 不可用(0/{max})"),
                Some((rem, max)) if max > 0 => format!("{base} · {rem}/{max}"),
                _ => base,
            };
            push_key_reading_box_below(&mut scene, slot_rect, &slot_label, slot_col);
        }

        // 2. 角色面板 (`Character`) 打开并识别到三围时：绘制三围紧凑框与实时读数（作业 / 加工 / CP）
        if input.character_panel_open
            && let Some(stats) = input.character_stats
            && (stats.craftsmanship.is_some() || stats.control.is_some() || stats.max_cp.is_some())
            && let Some(entry) = snapshot.addon.get_by_name("Character")
        {
            let cal = character_window_calibration(&projector, entry, Some(stats));
            let rois = CharacterWindowRois::default();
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
/// - 经验条 (`_Exp`) 外框 + 职业/等级 OCR ROI（常驻 HUD）
/// - 角色面板 (`Character`) 外框 + 状态页角标 + `ROI: CP条`（未识别到具体三围数字时补画 `ROI: 作业精度/加工精度/制作力` 调试占位框；已识别到数字时由 `LAYER_KEY_READINGS` 共享绘制）
#[allow(clippy::too_many_arguments)]
pub fn build_auxiliary_vision_roi_scene(
    snapshot: &DatSnapshot,
    frame_size: (u32, u32),
    calibration: &CalibrationOffset,
    buffer_to_game_scale: f32,
    synthesis_open: bool,
    cp_reading: Option<ValuePair>,
    exp_bar: Option<&ExpBarReading>,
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
                    "角色面板 (Character) · 三围 OCR · scale {:.2}",
                    cal.eff_scale
                ),
                text_color: Color::AMBER,
                bg_color: Color::LABEL_BG,
                font_size: 11.5,
                padding: (4.5, 2.0),
                radius: 3.0,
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

    // 3. 经验条 (_Exp): 职业名 + 等级识别 ROI
    if let Some(entry) = snapshot.addon.get_by_name("_Exp") {
        let projected = projector.project_entry(entry);
        let cal = WindowCalibration::from_prior(AnchorPrior {
            projected_window: projected,
            base_width: f32::from(entry.width.max(1)),
            base_height: f32::from(entry.height.max(1)),
        });
        let rois = ExpBarRois::default();
        let accent = Color::rgb(110, 178, 250);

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
                    1.6,
                    StrokeStyle::Dashed {
                        dash: 5.0,
                        gap: 3.0,
                    },
                )),
                radius: 3.0,
            },
        );
        let exp_label = match exp_bar.and_then(|e| e.job.map(|j| (j, e.level))) {
            Some((job, Some(lv))) => format!("经验条: {} Lv.{lv}", job.full_name_cn()),
            Some((job, None)) => format!("经验条: {}", job.full_name_cn()),
            None => "ROI: 职业/等级 (_Exp)".to_string(),
        };
        push_roi_box_below(
            &mut scene,
            cal.to_pixel_rect(rois.job_level_row),
            &exp_label,
            accent,
            StrokeStyle::Solid,
        );
    }

    scene
}

/// 构造高难实时助手 HUD 底部迷你走势图（进展绿 + 品质紫 + 胜率金带柔和面积填充）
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
                .with_stroke_width(2.2)
                .with_fill(Color::AMBER.with_alpha(44)),
        );
    }
    if !progress_series.is_empty() {
        series.push(
            SparklineSeries::new("进展", progress_series, Color::GREEN).with_stroke_width(1.8),
        );
    }
    if !quality_series.is_empty() {
        series.push(
            SparklineSeries::new("品质", quality_series, Color::VIOLET).with_stroke_width(1.8),
        );
    }

    Some(
        HudSparkline::new(series)
            .with_height(56.0)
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
    /// 是否渲染实时决策 HUD 卡片（与热键栏高亮彻底解耦）
    pub show_hud_card: bool,
    /// 是否渲染推荐技能热键栏高亮框（`LAYER_HOTBAR_HIGHLIGHT`）
    pub show_hotbar_highlight: bool,
    /// 非制作待机时是否自动隐藏 HUD 卡片
    pub hide_when_idle: bool,
    /// 紧凑模式：仅展示核心推荐、预估与必要告警
    pub compact_mode: bool,
    /// HUD 卡片底部迷你走势图独立开关（默认开启）
    pub show_sparkline: bool,
    /// 当前炉的迷你走势图数据（进展 / 品质 / 胜率）
    pub sparkline: Option<HudSparkline>,
}

/// 将实时助手 HUD 卡片 + Top-1 推荐技能热键栏格子联动高亮构建为解耦的双图层场景：
/// - `LAYER_HOTBAR_HIGHLIGHT`：热键栏金框与角标（单独开关，互不干扰）
/// - `LAYER_CRAFT_HUD`：实时决策 HUD 卡片（支持完整 10 槽 / 紧凑模式 / 待机隐藏或极简胶囊）
pub fn build_expert_copilot_scene(hud: &ExpertHudSnapshot) -> OverlayScene {
    let mut scene = OverlayScene::new();

    // 施法/GCD 动画结算门控期或新工次求解中：严格熄灭旧热键栏金框
    let suppress_hotbar_and_recs =
        hud.is_casting_transition || hud.is_pending_solve || hud.casting_transition_badge.is_some();

    // 1. 热键栏高亮图元（独立于 HUD 卡片开关，放入 LAYER_HOTBAR_HIGHLIGHT）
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
                    fill: Some(hl_color.with_alpha(32)),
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
            let label_y = if rect.y >= 46.0 {
                rect.y - 34.0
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
                    text_color: hl_color,
                    bg_color: Color::rgba(13, 17, 25, 242),
                    font_size: 15.0,
                    padding: (9.0, 4.5),
                    radius: 5.0,
                },
            );
        }

        if let Some(top2) = hud.recommendations.get(1)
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

    // 2. HUD 决策卡片开关关闭时绝不推送 HudCard
    if !hud.show_hud_card {
        return scene;
    }

    // 3. 非制作待机态处理：默认自动隐藏；若关闭自动隐藏则仅渲染极简 1 行小胶囊（不再挂 10 行大黑卡）
    if !hud.is_crafting {
        if hud.hide_when_idle && hud.dat_loaded {
            return scene;
        }
        let (title, msg, col, border) = if !hud.dat_loaded {
            (
                "未配置 FF14 目录".to_string(),
                "请在主窗口「设置 → 游戏与目录」中指定角色配置目录".to_string(),
                Color::AMBER,
                Color::AMBER.with_alpha(200),
            )
        } else if !hud.monitoring {
            (
                format!("制作助手 · {}", hud.job.name_cn()),
                hud.info_hint
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("监控已暂停")
                    .to_string(),
                Color::rgb(164, 174, 192),
                Color::rgba(148, 166, 198, 110),
            )
        } else {
            (
                format!("制作助手 · {}", hud.job.name_cn()),
                "等待进入制作…".to_string(),
                Color::rgb(184, 194, 210),
                Color::rgba(148, 166, 198, 128),
            )
        };
        scene.push(
            LAYER_CRAFT_HUD,
            OverlayPrimitive::HudCard {
                anchor: hud.anchor,
                margin: hud.margin,
                title,
                rows: vec![
                    HudRow::new("", msg)
                        .with_color(col)
                        .with_style(HudRowStyle::Muted),
                ],
                bg_color: Color::rgba(11, 15, 23, 238),
                border_color: border,
                title_color: Color::rgb(242, 246, 252),
                width: 310.0,
                sparkline: None,
            },
        );
        return scene;
    }

    let mut rows = Vec::with_capacity(10);
    let placeholder_col = Color::rgba(136, 148, 168, 170);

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

    // 槽位 0..=1（HeroAction + 预估）以及完整模式下的 #2 / #3
    if suppress_hotbar_and_recs {
        let hero_name = if hud.is_casting_transition || hud.casting_transition_badge.is_some() {
            "结算中…".to_string()
        } else {
            "求解中…".to_string()
        };
        rows.push(
            HudRow::new("推荐", format!("{hero_name} (暂隐高亮)"))
                .with_color(Color::AMBER)
                .with_style(HudRowStyle::HeroAction {
                    action_name: hero_name,
                    keycap: None,
                    strategy_tag: Some("暂隐高亮".to_string()),
                    kill_zone: false,
                    accent_override: Some(Color::AMBER),
                }),
        );
        rows.push(
            HudRow::new("预估", "技能结算中，等待下一工次…")
                .with_color(Color::AMBER)
                .with_style(HudRowStyle::Muted),
        );
        if !hud.compact_mode {
            rows.push(
                HudRow::new("#2", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
            rows.push(
                HudRow::new("#3", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
        }
    } else if let Some(top1) = hud.recommendations.first() {
        let keycap_text = if top1.missing_from_hotbar {
            Some("未在快捷栏".to_string())
        } else {
            top1.shortcut_label
                .as_deref()
                .map(compact_keycap_from_label)
        };
        let hero_accent = if top1_break_risk {
            Some(Color::CORAL)
        } else if top1.missing_from_hotbar {
            Some(Color::rgb(245, 158, 11))
        } else {
            None
        };
        let key_tag = keycap_text
            .as_deref()
            .map(|k| format!(" [{k}]"))
            .unwrap_or_default();
        let kill_tag = if hud.in_deterministic_kill_zone {
            " ★稳斩"
        } else {
            ""
        };
        rows.push(
            HudRow::new(
                "推荐",
                format!(
                    "{}{key_tag}  ({}){kill_tag}",
                    top1.name_cn, top1.strategy_tag
                ),
            )
            .with_color(hero_accent.unwrap_or(if hud.in_deterministic_kill_zone {
                Color::GREEN
            } else {
                Color::AMBER
            }))
            .with_style(HudRowStyle::HeroAction {
                action_name: top1.name_cn.clone(),
                keycap: keycap_text,
                strategy_tag: Some(if hud.in_deterministic_kill_zone {
                    "确定性斩杀".to_string()
                } else {
                    top1.strategy_tag.clone()
                }),
                kill_zone: hud.in_deterministic_kill_zone,
                accent_override: hero_accent,
            }),
        );

        let steps_suffix = hud
            .expected_remaining_steps
            .filter(|s| s.is_finite() && *s >= 0.5)
            .map(|s| format!(" · 剩{:.0}步", s.round()))
            .unwrap_or_default();
        let risk_prefix = if top1_break_risk {
            "【炸炉风险】"
        } else {
            ""
        };
        let eval_text = if hud.in_deterministic_kill_zone {
            format!(
                "稳斩满品{} · CP{:+} 耐{:+}{steps_suffix}",
                top1.expected_quality, top1.delta_cp, top1.delta_durability
            )
        } else if top1.max_quality_prob >= 0.05 {
            format!(
                "{risk_prefix}满品{:.0}% · 均品{} · 完工{:.0}% · CP{:+} 耐{:+}{steps_suffix}",
                top1.max_quality_prob * 100.0,
                top1.expected_quality,
                top1.completion_prob * 100.0,
                top1.delta_cp,
                top1.delta_durability,
            )
        } else {
            format!(
                "{risk_prefix}均品{} · 完工{:.0}% · CP{:+} 耐{:+}{steps_suffix}",
                top1.expected_quality,
                top1.completion_prob * 100.0,
                top1.delta_cp,
                top1.delta_durability,
            )
        };
        rows.push(
            HudRow::new("预估", eval_text)
                .with_color(if top1_break_risk {
                    Color::CORAL
                } else {
                    Color::rgb(232, 206, 134)
                })
                .with_style(HudRowStyle::Muted),
        );

        if !hud.compact_mode {
            for slot_idx in 0..2 {
                let label = format!("#{}", slot_idx + 2);
                if let Some(alt) = hud.recommendations.get(slot_idx + 1) {
                    let alt_key = if alt.missing_from_hotbar {
                        " [未在快捷栏]".to_string()
                    } else {
                        alt.shortcut_label
                            .as_deref()
                            .map(|k| format!(" [{}]", compact_keycap_from_label(k)))
                            .unwrap_or_default()
                    };
                    let summary = if alt.visits == 0 {
                        if let Some(prior) = alt.policy_prior.filter(|p| p.is_finite() && *p >= 0.0)
                        {
                            format!(
                                "{}{alt_key} · 先验{:.0}% · 未展开",
                                alt.name_cn,
                                (prior * 100.0).clamp(0.0, 100.0)
                            )
                        } else {
                            format!("{}{alt_key} · 未展开", alt.name_cn)
                        }
                    } else {
                        format!(
                            "{}{alt_key} · {} · 品{}",
                            alt.name_cn, alt.strategy_tag, alt.expected_quality
                        )
                    };
                    rows.push(
                        HudRow::new(label, summary)
                            .with_color(Color::rgb(184, 194, 210))
                            .with_style(HudRowStyle::Muted),
                    );
                } else {
                    rows.push(
                        HudRow::new(label, "—")
                            .with_color(placeholder_col)
                            .with_style(HudRowStyle::Muted),
                    );
                }
            }
        }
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
        rows.push(
            HudRow::new("推荐", format!("制作完成 ({tag})"))
                .with_color(hero_col)
                .with_style(HudRowStyle::HeroAction {
                    action_name: "制作完成".to_string(),
                    keycap: None,
                    strategy_tag: Some(tag.to_string()),
                    kill_zone: reached_goal || pure_completion,
                    accent_override: Some(hero_col),
                }),
        );
        let eval_text = match hud.quality {
            Some(q) if q.max > 0 => {
                format!(
                    "已完工 · 品质 {}/{} · 终局胜率 {:.0}%",
                    q.current, q.max, win_pct
                )
            }
            _ => format!("已完工 · 纯完工配方 · 终局胜率 {win_pct:.0}%"),
        };
        rows.push(
            HudRow::new("预估", eval_text)
                .with_color(hero_col)
                .with_style(HudRowStyle::Muted),
        );
        if !hud.compact_mode {
            rows.push(
                HudRow::new("#2", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
            rows.push(
                HudRow::new("#3", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
        }
    } else if is_terminal_broken {
        rows.push(
            HudRow::new("推荐", "制作失败 (耐久归零)")
                .with_color(Color::CORAL)
                .with_style(HudRowStyle::HeroAction {
                    action_name: "制作失败".to_string(),
                    keycap: None,
                    strategy_tag: Some("耐久归零".to_string()),
                    kill_zone: false,
                    accent_override: Some(Color::CORAL),
                }),
        );
        let prog_part = hud
            .progress
            .map(|p| format!("进展 {}/{} · ", p.current, p.max))
            .unwrap_or_default();
        rows.push(
            HudRow::new("预估", format!("耐久归零炸炉 · {prog_part}终局胜率 0%"))
                .with_color(Color::CORAL)
                .with_style(HudRowStyle::Muted),
        );
        if !hud.compact_mode {
            rows.push(
                HudRow::new("#2", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
            rows.push(
                HudRow::new("#3", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
        }
    } else {
        rows.push(
            HudRow::new("推荐", "等待求解…")
                .with_color(Color::rgb(176, 186, 202))
                .with_style(HudRowStyle::HeroAction {
                    action_name: "等待求解".to_string(),
                    keycap: None,
                    strategy_tag: None,
                    kill_zone: false,
                    accent_override: None,
                }),
        );
        rows.push(
            HudRow::new("预估", "正在同步当前工次状态")
                .with_color(Color::rgb(176, 186, 202))
                .with_style(HudRowStyle::Muted),
        );
        if !hud.compact_mode {
            rows.push(
                HudRow::new("#2", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
            rows.push(
                HudRow::new("#3", "—")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
        }
    }

    // 计算统一提示行（告警 > 开局高危 > 缺快捷栏 > 中盘预警 > 一般提示 > 结算中 > 状态正常）
    let (notice_text, notice_col, notice_is_actionable) = if let Some(ref warn) = hud.warning_banner
    {
        (warn.clone(), Color::CORAL, true)
    } else if !hud.dat_loaded {
        (
            "未加载 FF14 角色配置目录 · 请在主窗口「设置」中指定".to_string(),
            Color::AMBER,
            true,
        )
    } else if let Some(ref alert) = low_winrate_alert
        && alert.severity == LowWinrateSeverity::OpeningCritical
    {
        (alert.message.clone(), Color::CORAL, true)
    } else if top1_missing && let Some(top1) = hud.recommendations.first() {
        (
            format!("「{}」未在快捷栏，拖入后自动生效", top1.name_cn),
            Color::AMBER,
            true,
        )
    } else if let Some(ref alert) = low_winrate_alert {
        (alert.message.clone(), Color::AMBER, true)
    } else if let Some(ref hint) = hud.info_hint {
        let col = if hint.starts_with('✓') {
            Color::GREEN
        } else {
            Color::AMBER
        };
        (hint.clone(), col, true)
    } else if hud.is_casting_transition || hud.casting_transition_badge.is_some() {
        ("技能结算中，等待下一工次…".to_string(), Color::AMBER, true)
    } else {
        ("状态正常".to_string(), placeholder_col, false)
    };

    if hud.compact_mode {
        if notice_is_actionable {
            rows.push(
                HudRow::new("提示", notice_text)
                    .with_color(notice_col)
                    .with_style(HudRowStyle::Muted),
            );
        }
    } else {
        // 完整模式：保留 10 槽位防抖骨架
        let (p_val, p_ratio) = match hud.progress {
            Some(p) => {
                let ratio = if p.max > 0 {
                    (p.current as f32 / p.max as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (
                    format!("{} / {}  ({:.0}%)", p.current, p.max, ratio * 100.0),
                    ratio,
                )
            }
            None => ("— / —  (0%)".to_string(), 0.0),
        };
        rows.push(
            HudRow::new("进展", p_val)
                .with_color(Color::GREEN)
                .with_style(HudRowStyle::ProgressBar {
                    ratio: p_ratio,
                    bar_color: Color::GREEN,
                    target_ratio: None,
                }),
        );

        let (q_val, q_ratio, q_target_ratio) = match hud.quality {
            Some(q) => {
                let ratio = if q.max > 0 {
                    (q.current as f32 / q.max as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let target_ratio = hud.target_quality.and_then(|tq| {
                    (q.max > 0 && tq > 0 && tq < q.max).then_some(tq as f32 / q.max as f32)
                });
                let target_tag = hud
                    .target_quality
                    .filter(|&tq| tq > 0)
                    .map(|tq| format!(" · 门槛 {tq}"))
                    .unwrap_or_default();
                (
                    format!(
                        "{} / {}  ({:.0}%){target_tag}",
                        q.current,
                        q.max,
                        ratio * 100.0
                    ),
                    ratio,
                    target_ratio,
                )
            }
            None => ("— / —  (0%)".to_string(), 0.0, None),
        };
        rows.push(
            HudRow::new("品质", q_val)
                .with_color(Color::VIOLET)
                .with_style(HudRowStyle::ProgressBar {
                    ratio: q_ratio,
                    bar_color: Color::VIOLET,
                    target_ratio: q_target_ratio,
                }),
        );

        let step_str = hud
            .step
            .map(|s| format!("#{s}"))
            .unwrap_or_else(|| "—".to_string());
        let (cond_str, cond_col) = match hud.condition {
            Some(c) => (format!("● {}", c.name_cn()), condition_color(c)),
            None => ("● 未知".to_string(), Color::WHITE),
        };
        let dur_str = hud
            .durability
            .map(|d| format!("{}/{}", d.current, d.max))
            .unwrap_or_else(|| "—".to_string());
        let cp_str = hud
            .cp
            .map(|c| format!("{}/{}", c.current, c.max))
            .unwrap_or_else(|| "—".to_string());
        let dur_low = hud.durability.is_some_and(|d| d.current <= 10);
        rows.push(
            HudRow::new(
                "态势",
                format!("{step_str} · {cond_str} · 耐 {dur_str} · CP {cp_str}"),
            )
            .with_color(if dur_low { Color::CORAL } else { cond_col }),
        );

        if hud.buff_capsules.is_empty() {
            rows.push(
                HudRow::new("增益", "无活跃增益")
                    .with_color(placeholder_col)
                    .with_style(HudRowStyle::Muted),
            );
        } else {
            rows.push(
                HudRow::new("增益", hud.buff_capsules.join(" · "))
                    .with_color(Color::rgb(130, 206, 245))
                    .with_style(HudRowStyle::Muted),
            );
        }

        rows.push(
            HudRow::new("提示", notice_text)
                .with_color(notice_col)
                .with_style(HudRowStyle::Muted),
        );

        let solve_str = if suppress_hotbar_and_recs {
            "等待求解…".to_string()
        } else if hud.simulations > 0 {
            format!("求解 {}ms", hud.solve_elapsed_ms)
        } else if hud.solve_elapsed_us > 0 {
            if hud.solve_elapsed_us < 1000 {
                format!("求解 {}μs", hud.solve_elapsed_us)
            } else {
                format!("求解 {:.1}ms", hud.solve_elapsed_us as f32 / 1000.0)
            }
        } else {
            "就绪".to_string()
        };
        let stance_str = hud
            .stance_badge
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| format!(" · {}", s.replace('·', "")))
            .unwrap_or_default();
        let state_line = format!("{} · {solve_str}{stance_str}", hud.job.name_cn());
        rows.push(
            HudRow::new("状态", state_line)
                .with_color(Color::rgb(154, 166, 186))
                .with_style(HudRowStyle::Muted),
        );
    }

    let title = match hud.recipe_source_tag.as_deref() {
        Some(tag) if !tag.is_empty() && !hud.compact_mode => {
            format!("{}  [{tag}]", hud.recipe_name)
        }
        _ => hud.recipe_name.clone(),
    };
    let border_col = if is_terminal_broken
        || top1_break_risk
        || hud.warning_banner.is_some()
        || low_winrate_alert
            .as_ref()
            .is_some_and(|a| a.severity == LowWinrateSeverity::OpeningCritical)
    {
        Color::CORAL.with_alpha(225)
    } else if top1_missing || low_winrate_alert.is_some() || !hud.dat_loaded {
        Color::AMBER.with_alpha(200)
    } else if suppress_hotbar_and_recs {
        Color::AMBER.with_alpha(165)
    } else if is_terminal_completed || hud.in_deterministic_kill_zone {
        Color::GREEN.with_alpha(180)
    } else {
        Color::rgba(148, 166, 198, 128)
    };

    scene.push(
        LAYER_CRAFT_HUD,
        OverlayPrimitive::HudCard {
            anchor: hud.anchor,
            margin: hud.margin,
            title,
            rows,
            bg_color: Color::rgba(11, 15, 23, 246),
            border_color: border_col,
            title_color: Color::rgb(242, 246, 252),
            width: 424.0,
            sparkline: (!hud.compact_mode && hud.show_sparkline)
                .then(|| hud.sparkline.clone())
                .flatten(),
        },
    );

    scene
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
        },
    );
    scene
}

fn push_key_reading_box(scene: &mut OverlayScene, rect: PixelRect, label: &str, color: Color) {
    push_key_reading_box_with_label_y(scene, rect, label, color, (rect.y - 16.0).max(2.0));
}

fn push_key_reading_box_below(
    scene: &mut OverlayScene,
    rect: PixelRect,
    label: &str,
    color: Color,
) {
    push_key_reading_box_with_label_y(scene, rect, label, color, rect.y + rect.height + 2.0);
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
    }
}
