use craft_rl::CollectibleGoalMode;
use craft_sim::DoHJob;
use eframe::egui;
use rl_models::{CompatibilityStatus, ModelCapabilities, ModelEntry};
use updater::{UpdateChannel, current_platform_key};

use crate::config::{
    HudDockSide, HudMode, MirrorPreference, OverlayPresetMode, ThemeMode, UI_FONT_SYSTEM_DEFAULT,
    UI_ZOOM_PRESETS, sanitize_ui_zoom,
};
use crate::overlay_builders::{
    HUD_SYNTHESIS_GAP, HUD_VIEWPORT_MARGIN, HudPlacementInput, VirtualHudElementKind,
    VirtualHudObstacle, collect_virtual_hud_elements, free_anchor_from_top_left,
    resolve_hud_strip_placement,
};
use crate::state::{
    AppState, ChangelogModalTab, Message, PendingRetentionChange, SettingsTab, UpdaterUiState,
    format_character_button_label, friendly_model_display_name,
};
use crate::theme::{
    Palette, accent_frame, alt_frame, bold_text, card_frame, chip_button, danger_button,
    danger_frame, danger_outline_button, disabled_button, disabled_frame, flat_slider,
    metric_progress_bar, pill_badge, primary_button, secondary_button, segmented_toggle_2,
    segmented_toggle_2_ex, segmented_toggle_3, segmented_toggle_4, segmented_toggle_5_with_dots,
    toggle_switch,
};
use crate::ui::DESKTOP_SCROLL_SOURCE;
use crate::ui::notifications::open_https_url;

pub fn show(ui: &mut egui::Ui, state: &mut AppState, p: Palette, actions: &mut Vec<Message>) {
    match state.settings_tab {
        SettingsTab::General => {
            appearance_card(ui, state, p, actions);
            ui.add_space(10.0);
            overlay_player_card(ui, state, p, actions);
        }
        SettingsTab::Game => {
            ffxiv_paths_and_dat_card(ui, state, p, actions);
            ui.add_space(10.0);
            capture_backend_card(ui, state, p, actions);
        }
        SettingsTab::Model => {
            solver_goal_card(ui, state, p, actions);
            ui.add_space(10.0);
            models_card(ui, state, p, actions);
            ui.add_space(10.0);
            updater_card(ui, state, p, actions);
        }
        SettingsTab::Advanced => {
            history_storage_card(ui, state, p, actions);
            ui.add_space(10.0);
            telemetry_card(ui, state, p, actions);
            ui.add_space(10.0);
            advanced_debug_and_api_card(ui, state, p, actions);
        }
        SettingsTab::Experimental => {
            experimental_features_card(ui, state, p, actions);
        }
    }
}

pub(crate) fn settings_header_bar(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                ui.add(
                    egui::Label::new(bold_text("设置", 16.0, p.text))
                        .wrap_mode(egui::TextWrapMode::Extend),
                );
                ui.add_space(4.0);

                let active_idx = SettingsTab::ALL
                    .iter()
                    .position(|&t| t == state.settings_tab)
                    .unwrap_or(0);
                let has_update = state.has_any_update();
                let tab_dots = [false, false, has_update, false, false];
                let tab_tips = [None, None, state.update_summary_tooltip(), None, None];
                if let Some(clicked) = segmented_toggle_5_with_dots(
                    ui,
                    "settings_main_tabs",
                    SettingsTab::ALL.map(SettingsTab::label),
                    active_idx,
                    tab_dots,
                    tab_tips,
                    26.0,
                    p,
                ) {
                    actions.push(Message::SelectSettingsTab(SettingsTab::ALL[clicked]));
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if secondary_button(ui, "返回实时助手", p)
                        .on_hover_text("返回实时制作界面 (Esc)")
                        .clicked()
                    {
                        actions.push(Message::SelectLiveSession);
                    }
                });
            });
        });
}

// ── Tab 1: 常规与浮层 ──────────────────────────────────────────────────────────────────

fn appearance_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(12.0, 6.0);
            ui.add(
                egui::Label::new(bold_text("外观主题", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let active_idx = match state.config.theme_mode {
                ThemeMode::Light => 0,
                ThemeMode::Dark => 1,
                ThemeMode::System => 2,
            };
            if let Some(clicked) = segmented_toggle_3(
                ui,
                "theme_mode_toggle",
                [
                    ThemeMode::Light.label(),
                    ThemeMode::Dark.label(),
                    ThemeMode::System.label(),
                ],
                active_idx,
                26.0,
                p,
            ) {
                let mode = match clicked {
                    0 => ThemeMode::Light,
                    1 => ThemeMode::Dark,
                    _ => ThemeMode::System,
                };
                actions.push(Message::SetThemeMode(mode));
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !state.sim_mode {
                    let cfg_dir = state
                        .config_path
                        .parent()
                        .unwrap_or(state.config_path.as_path())
                        .to_path_buf();
                    if secondary_button(ui, "打开配置目录", p)
                        .on_hover_text(state.config_path.display().to_string())
                        .clicked()
                    {
                        actions.push(Message::OpenDirectory(cfg_dir));
                    }
                }
            });
        });
        ui.add_space(7.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(12.0, 6.0);
            ui.add(
                egui::Label::new(bold_text("界面缩放", 13.0, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let cur_zoom = sanitize_ui_zoom(state.config.ui_zoom);
            let zoom_idx = UI_ZOOM_PRESETS
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    ((*a - cur_zoom).abs())
                        .partial_cmp(&((*b - cur_zoom).abs()))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .unwrap_or(1);
            if let Some(clicked) = segmented_toggle_5_with_dots(
                ui,
                "settings_ui_zoom_toggle",
                ["90%", "100%", "110%", "125%", "150%"],
                zoom_idx,
                [false; 5],
                [None; 5],
                25.0,
                p,
            ) {
                actions.push(Message::SetUiZoom(UI_ZOOM_PRESETS[clicked]));
            }
            ui.label(
                egui::RichText::new("低分屏或高分屏下可微调主界面文字与控件尺寸")
                    .size(12.5)
                    .color(p.text_muted),
            );
        });
        ui.add_space(7.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(12.0, 6.0);
            ui.add(
                egui::Label::new(bold_text("界面字体", 13.0, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let embedded_label =
                format!("内置默认（{}）", crate::theme::EMBEDDED_DEFAULT_FONT_NAME);
            let system_default_label = match crate::theme::default_cjk_font_family() {
                Some(name) => format!("跟随系统默认（{name}）"),
                None => "跟随系统默认".to_string(),
            };
            let families = crate::theme::available_system_font_families();
            let active_choice =
                crate::theme::UiFontChoice::from_config(state.config.ui_font_family.as_deref());
            let selected_text = match active_choice {
                crate::theme::UiFontChoice::EmbeddedDefault => embedded_label.clone(),
                crate::theme::UiFontChoice::SystemDefault => system_default_label.clone(),
                crate::theme::UiFontChoice::SystemFamily(fam) => {
                    if families.iter().any(|f| f.eq_ignore_ascii_case(fam)) {
                        fam.to_string()
                    } else {
                        format!("{fam}（未安装，已回退默认）")
                    }
                }
            };
            let combo_w = (ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    selected_text.clone(),
                    egui::FontId::proportional(12.5),
                    p.text,
                )
                .size()
                .x
            }) + 32.0)
                .clamp(220.0, 320.0);
            let ofl_tip = format!(
                "内置 {}（{} 开源字体），极生僻字自动回退系统字体",
                crate::theme::EMBEDDED_DEFAULT_FONT_NAME,
                crate::theme::EMBEDDED_DEFAULT_FONT_LICENSE
            );
            egui::ComboBox::from_id_salt("settings_ui_font_combo")
                .width(combo_w)
                .selected_text(egui::RichText::new(&selected_text).size(12.5).color(p.text))
                .show_ui(ui, |ui| {
                    ui.set_min_width(combo_w.max(250.0));
                    if ui
                        .selectable_label(
                            active_choice == crate::theme::UiFontChoice::EmbeddedDefault,
                            egui::RichText::new(&embedded_label).size(12.5),
                        )
                        .on_hover_text(&ofl_tip)
                        .clicked()
                    {
                        actions.push(Message::SetUiFontFamily(None));
                    }
                    if ui
                        .selectable_label(
                            active_choice == crate::theme::UiFontChoice::SystemDefault,
                            egui::RichText::new(&system_default_label).size(12.5),
                        )
                        .clicked()
                    {
                        actions.push(Message::SetUiFontFamily(Some(
                            UI_FONT_SYSTEM_DEFAULT.to_string(),
                        )));
                    }
                    for fam in families {
                        let is_sel = matches!(
                            active_choice,
                            crate::theme::UiFontChoice::SystemFamily(cur)
                                if cur.eq_ignore_ascii_case(fam)
                        );
                        if ui
                            .selectable_label(is_sel, egui::RichText::new(fam).size(12.5))
                            .clicked()
                        {
                            actions.push(Message::SetUiFontFamily(Some(fam.clone())));
                        }
                    }
                });
            ui.label(
                egui::RichText::new("同步作用于主界面与悬浮浮层")
                    .size(12.5)
                    .color(p.text_muted),
            )
            .on_hover_text(&ofl_tip);
        });
        ui.add_space(5.0);
        let cfg_hint = if state.sim_mode {
            "沙盒演示模式：主题与所有设置修改仅保留在内存中，不会写入本地配置文件"
        } else {
            "更改即时保存"
        };
        ui.label(egui::RichText::new(cfg_hint).size(12.5).color(p.text_muted));
        if state.config.theme_mode == ThemeMode::System && state.detected_system_dark.is_none() {
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new("当前桌面环境未能读取系统主题，默认使用浅色外观")
                    .size(12.2)
                    .color(p.text_muted),
            );
        }
    });
}

fn overlay_player_card(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let layers = state.config.overlay_layers;
    let status = state.overlay_status();

    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(10.0, 5.0);
            ui.add(
                egui::Label::new(bold_text("悬浮浮层", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );

            if toggle_switch(
                ui,
                "settings_overlay_master_switch",
                state.overlay_enabled,
                "启用悬浮浮层",
                p,
            )
            .clicked()
            {
                actions.push(Message::ToggleOverlay);
            }

            let (clean_r, debug_r) = segmented_toggle_2_ex(
                ui,
                "settings_overlay_preset",
                "简洁",
                "调试",
                state.config.overlay_preset == OverlayPresetMode::Clean,
                24.0,
                !state.overlay_enabled,
                p,
            );
            let clean_r = clean_r.on_hover_text(OverlayPresetMode::Clean.description());
            let debug_r = debug_r.on_hover_text(OverlayPresetMode::Debug.description());
            if clean_r.clicked() {
                actions.push(Message::SetOverlayPreset(OverlayPresetMode::Clean));
            }
            if debug_r.clicked() {
                actions.push(Message::SetOverlayPreset(OverlayPresetMode::Debug));
            }
            ui.label(
                egui::RichText::new(state.config.overlay_preset.description())
                    .size(12.2)
                    .color(p.text_muted),
            );
        });

        if state.overlay_enabled
            && let Some(ref ovl_err) = status.last_error
        {
            ui.add_space(7.0);
            danger_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                    ui.label(
                        egui::RichText::new(format!("浮层启动异常：{ovl_err}"))
                            .size(12.5)
                            .color(p.danger),
                    );
                    if secondary_button(ui, "重试启动浮层", p).clicked() {
                        actions.push(Message::RetryOverlay);
                    }
                });
            });
        } else if state.overlay_enabled && !layers.any_enabled() {
            ui.add_space(6.0);
            pill_badge(ui, "当前未开启任何浮层内容", p.winrate, p.winrate_soft);
        }

        ui.add_space(9.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(14.0, 6.0);
            if toggle_switch(
                ui,
                "overlay_layer_hotbar_highlight",
                layers.hotbar_highlight,
                "热键栏高亮",
                p,
            )
            .on_hover_text("在游戏热键栏或特殊技能栏对应技能格上绘制高亮框")
            .clicked()
            {
                actions.push(Message::ToggleOverlayLayer {
                    layer: "hotbar_highlight",
                    enabled: !layers.hotbar_highlight,
                });
            }
            if toggle_switch(
                ui,
                "overlay_show_secondary_highlight",
                state.config.overlay_show_secondary_highlight,
                "备选技能蓝框",
                p,
            )
            .on_hover_text("开启热键栏高亮时，用蓝色虚线框标出第 2 推荐技能；关闭后仅保留主推荐框")
            .clicked()
            {
                actions.push(Message::SetOverlayShowSecondaryHighlight(
                    !state.config.overlay_show_secondary_highlight,
                ));
            }
            if toggle_switch(
                ui,
                "overlay_layer_key_readings",
                layers.key_readings,
                "关键识别读数",
                p,
            )
            .on_hover_text("轻量显示制作步数、进展、品质、耐久、状态、CP 与角色三围识别框及读数")
            .clicked()
            {
                actions.push(Message::ToggleOverlayLayer {
                    layer: "key_readings",
                    enabled: !layers.key_readings,
                });
            }
            if toggle_switch(
                ui,
                "overlay_hide_when_idle",
                state.config.overlay_hide_when_idle,
                "仅在制作中显示",
                p,
            )
            .on_hover_text("开启后在非制作状态自动隐藏浮层卡片")
            .clicked()
            {
                actions.push(Message::SetOverlayHideWhenIdle(
                    !state.config.overlay_hide_when_idle,
                ));
            }
            if toggle_switch(
                ui,
                "overlay_show_sparkline",
                state.config.overlay_show_sparkline,
                "右侧迷你走势图",
                p,
            )
            .on_hover_text("在横条右侧展示胜率、进展与品质曲线")
            .clicked()
            {
                actions.push(Message::SetOverlayShowSparkline(
                    !state.config.overlay_show_sparkline,
                ));
            }
        });

        ui.add_space(10.0);
        let sep = ui
            .allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover())
            .0;
        ui.painter().hline(
            sep.x_range(),
            sep.center().y,
            egui::Stroke::new(1.0_f32, p.border),
        );
        ui.add_space(10.0);

        // Compute real (or representative fallback) HUD layout once for both the interactive canvas & readout.
        let vp_u32 = state.effective_overlay_viewport_size();
        let vp_size = (vp_u32.0 as f32, vp_u32.1 as f32);
        let scale = state.live.buffer_to_game_scale.clamp(0.5, 4.0);
        let (syn_rect, obstacles, is_real_dat) = collect_virtual_hud_elements(
            state.dat_snapshot.as_ref(),
            vp_u32,
            &state.config.roi_calibration,
            scale,
            state.live.synthesis_window_rect,
            false,
            false,
        );
        let obstacle_rects: Vec<ffprofile::PixelRect> = obstacles.iter().map(|o| o.rect).collect();
        let placement = resolve_hud_strip_placement(&HudPlacementInput {
            mode: state.config.hud_mode,
            dock_side: state.config.hud_dock_side,
            free_anchor: state.config.hud_free_anchor,
            viewport_size: vp_size,
            scale,
            synthesis_rect: Some(syn_rect),
            obstacles: &obstacle_rects,
            last_resolved_side: state.get_last_resolved_hud_dock_side(),
            is_idle_pill: false,
        });

        let avail_w = ui.available_width();
        let side_by_side = avail_w >= 720.0;
        let aspect = (vp_size.0 / vp_size.1.max(1.0)).clamp(1.25, 2.5);
        let canvas_w = if side_by_side {
            (avail_w * 0.52).clamp(400.0, 464.0)
        } else {
            avail_w.min(460.0)
        };
        let canvas_h = (canvas_w / aspect).clamp(180.0, 286.0);

        let render_controls = |ui: &mut egui::Ui, actions: &mut Vec<Message>| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 9.0);

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                    ui.label(bold_text("卡片位置", 13.0, p.text));
                    let mode_idx = HudMode::ALL
                        .iter()
                        .position(|&m| m == state.config.hud_mode)
                        .unwrap_or(0);
                    if let Some(idx) = segmented_toggle_3(
                        ui,
                        "settings_hud_mode_toggle",
                        HudMode::ALL.map(HudMode::label),
                        mode_idx,
                        25.0,
                        p,
                    ) {
                        actions.push(Message::SetHudMode(HudMode::ALL[idx]));
                    }
                });

                match state.config.hud_mode {
                    HudMode::DockSynthesis => {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                            ui.label(
                                egui::RichText::new("停靠方向")
                                    .size(12.5)
                                    .color(p.text_muted),
                            );
                            let side_idx = HudDockSide::ALL
                                .iter()
                                .position(|&s| s == state.config.hud_dock_side)
                                .unwrap_or(0);
                            if let Some(idx) = segmented_toggle_3(
                                ui,
                                "settings_hud_dock_side_toggle",
                                HudDockSide::ALL.map(HudDockSide::label),
                                side_idx,
                                24.0,
                                p,
                            ) {
                                actions.push(Message::SetHudDockSide(HudDockSide::ALL[idx]));
                            }
                        });
                        let dock_note = if state.config.hud_dock_side == HudDockSide::Auto {
                            format!(
                                "自动避让结果：贴合制作窗{}（跟随制作窗移动）",
                                placement.resolved_side.label()
                            )
                        } else {
                            format!(
                                "已固定在制作窗{}，宽度自动对齐制作窗",
                                placement.resolved_side.label()
                            )
                        };
                        ui.label(
                            egui::RichText::new(dock_note)
                                .size(12.2)
                                .color(p.text_muted),
                        );
                    }
                    HudMode::FreePosition => {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                            ui.label(
                                egui::RichText::new("相对坐标")
                                    .size(12.5)
                                    .color(p.text_muted),
                            );
                            let ax = state.config.hud_free_anchor[0].clamp(0.0, 1.0) * 100.0;
                            let ay = state.config.hud_free_anchor[1].clamp(0.0, 1.0) * 100.0;
                            pill_badge(
                                ui,
                                &format!("X {ax:.0}% · Y {ay:.0}%"),
                                p.accent_text,
                                p.accent_soft,
                            );
                            if secondary_button(ui, "重置位置", p).clicked() {
                                actions.push(Message::ResetHudFreeAnchor);
                            }
                        });
                        ui.label(
                            egui::RichText::new(
                                "直接在画布上拖动预览条即可调整，靠近边缘或制作窗自动吸附",
                            )
                            .size(12.2)
                            .color(p.text_muted),
                        );
                    }
                    HudMode::Hidden => {
                        ui.label(
                            egui::RichText::new("已隐藏决策卡片，仅保留热键栏高亮与关键识别读数")
                                .size(12.2)
                                .color(p.text_muted),
                        );
                    }
                }

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                    ui.label(
                        egui::RichText::new("不透明度")
                            .size(12.5)
                            .color(p.text_muted),
                    );
                    let mut opacity = state.config.overlay_opacity;
                    if flat_slider(
                        ui,
                        "settings_overlay_opacity_slider",
                        &mut opacity,
                        0.25..=1.0,
                        0.05,
                        132.0,
                        !state.overlay_enabled,
                        p,
                    )
                    .changed()
                    {
                        actions.push(Message::SetOverlayOpacity(opacity));
                    }
                    ui.label(
                        egui::RichText::new(format!(
                            "{:.0}%",
                            state.config.overlay_opacity * 100.0
                        ))
                        .size(12.2)
                        .monospace()
                        .color(p.text_secondary),
                    );
                });

                // Minimalist canvas element legend
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(12.0, 4.0);
                    let legend_items = [
                        (egui::Color32::from_rgb(0x4A, 0xDA, 0x80), "制作窗"),
                        (egui::Color32::from_rgb(0x64, 0x74, 0x8B), "热键栏 / HUD"),
                        (egui::Color32::from_rgb(0xF4, 0xBA, 0x44), "浮层决策条"),
                    ];
                    for (dot_col, label) in legend_items {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let (r, _) =
                                ui.allocate_exact_size(egui::vec2(7.0, 14.0), egui::Sense::hover());
                            ui.painter().circle_filled(r.center(), 3.0, dot_col);
                            ui.label(egui::RichText::new(label).size(11.8).color(p.text_muted));
                        });
                    }
                });
            });
        };

        if side_by_side {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 18.0;
                render_virtual_hud_canvas(
                    ui,
                    egui::vec2(canvas_w, canvas_h),
                    state.config.hud_mode,
                    state.config.overlay_show_sparkline,
                    vp_u32,
                    scale,
                    syn_rect,
                    &obstacles,
                    is_real_dat,
                    placement.rect,
                    p,
                    actions,
                );
                ui.vertical(|ui| {
                    ui.set_width((avail_w - canvas_w - 18.0).max(240.0));
                    render_controls(ui, actions);
                });
            });
        } else {
            render_virtual_hud_canvas(
                ui,
                egui::vec2(canvas_w, canvas_h),
                state.config.hud_mode,
                state.config.overlay_show_sparkline,
                vp_u32,
                scale,
                syn_rect,
                &obstacles,
                is_real_dat,
                placement.rect,
                p,
                actions,
            );
            ui.add_space(10.0);
            render_controls(ui, actions);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn render_virtual_hud_canvas(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    hud_mode: HudMode,
    show_sparkline: bool,
    vp_u32: (u32, u32),
    scale: f32,
    syn_rect: ffprofile::PixelRect,
    obstacles: &[VirtualHudObstacle],
    is_real_dat: bool,
    strip_rect: ffprofile::PixelRect,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let sense = if hud_mode == HudMode::FreePosition {
        egui::Sense::click_and_drag()
    } else {
        egui::Sense::hover()
    };
    let (canvas_rect, resp) = ui.allocate_exact_size(size, sense);
    let vp_w = vp_u32.0.max(320) as f32;
    let vp_h = vp_u32.1.max(200) as f32;
    let sx = canvas_rect.width() / vp_w;
    let sy = canvas_rect.height() / vp_h;

    let to_canvas = |r: ffprofile::PixelRect| -> egui::Rect {
        egui::Rect::from_min_size(
            egui::pos2(canvas_rect.min.x + r.x * sx, canvas_rect.min.y + r.y * sy),
            egui::vec2((r.width * sx).max(6.0), (r.height * sy).max(4.0)),
        )
    };

    let syn_c = to_canvas(syn_rect);
    let mut strip_c = to_canvas(strip_rect);
    let mut snap_x_line: Option<f32> = None;
    let mut snap_y_line: Option<f32> = None;

    // Interactive smooth drag + soft magnetic snapping in FreePosition mode
    if hud_mode == HudMode::FreePosition {
        let grab_id = ui.make_persistent_id("virtual_hud_canvas_grab_offset");
        if resp.hovered()
            && let Some(pos) = ui.input(|i| i.pointer.hover_pos())
        {
            if strip_c.expand(6.0).contains(pos) {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
            } else {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
        }
        if resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        }

        if resp.drag_started()
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let offset = if strip_c.expand(8.0).contains(pos) {
                pos - strip_c.min
            } else {
                strip_c.size() * 0.5
            };
            ui.ctx().data_mut(|d| d.insert_temp(grab_id, offset));
        }

        if (resp.dragged() || resp.clicked())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let offset = if resp.clicked() && !resp.dragged() {
                strip_c.size() * 0.5
            } else {
                ui.ctx()
                    .data(|d| d.get_temp::<egui::Vec2>(grab_id))
                    .unwrap_or(strip_c.size() * 0.5)
            };
            let raw_cx = pos.x - offset.x;
            let raw_cy = pos.y - offset.y;
            let mut gx = (raw_cx - canvas_rect.min.x) / sx;
            let mut gy = (raw_cy - canvas_rect.min.y) / sy;

            let margin = HUD_VIEWPORT_MARGIN * scale;
            let gap = HUD_SYNTHESIS_GAP * scale;
            let cw = strip_rect.width;
            let ch = strip_rect.height;

            // Soft magnetic snap targets in game-pixel coordinates (~8px in canvas space)
            let snap_tol_x = 8.0 / sx.max(1e-3);
            let snap_tol_y = 8.0 / sy.max(1e-3);

            let x_targets: [(f32, f32); 6] = [
                (margin, margin),
                (vp_w - margin - cw, vp_w - margin),
                ((vp_w - cw) * 0.5, vp_w * 0.5),
                (syn_rect.x, syn_rect.x),
                (
                    syn_rect.x + (syn_rect.width - cw) * 0.5,
                    syn_rect.x + syn_rect.width * 0.5,
                ),
                (
                    syn_rect.x + syn_rect.width - cw,
                    syn_rect.x + syn_rect.width,
                ),
            ];
            let mut best_dx = snap_tol_x;
            for (cand_x, guide_gx) in x_targets {
                let d = (gx - cand_x).abs();
                if d < best_dx {
                    best_dx = d;
                    gx = cand_x;
                    snap_x_line = Some(canvas_rect.min.x + guide_gx * sx);
                }
            }

            let y_targets: [(f32, f32); 5] = [
                (margin, margin),
                (vp_h - margin - ch, vp_h - margin),
                ((vp_h - ch) * 0.5, vp_h * 0.5),
                (syn_rect.y - gap - ch, syn_rect.y - gap),
                (
                    syn_rect.y + syn_rect.height + gap,
                    syn_rect.y + syn_rect.height + gap,
                ),
            ];
            let mut best_dy = snap_tol_y;
            for (cand_y, guide_gy) in y_targets {
                let d = (gy - cand_y).abs();
                if d < best_dy {
                    best_dy = d;
                    gy = cand_y;
                    snap_y_line = Some(canvas_rect.min.y + guide_gy * sy);
                }
            }

            gx = gx.clamp(margin, (vp_w - margin - cw).max(margin));
            gy = gy.clamp(margin, (vp_h - margin - ch).max(margin));

            let anchor = free_anchor_from_top_left(gx, gy, cw, ch, (vp_w, vp_h), scale);
            strip_c = to_canvas(ffprofile::PixelRect::new(gx, gy, cw, ch));
            actions.push(Message::SetHudFreeAnchor(anchor));
        }
    }

    if !ui.is_rect_visible(canvas_rect) {
        return;
    }

    let painter = ui.painter_at(canvas_rect);
    let muted_mode = hud_mode == HudMode::Hidden;

    // 1. Sleek architectural dark viewport backdrop (gives authentic contrast in both Light & Dark themes)
    let vp_bg = if p.dark {
        egui::Color32::from_rgb(0x0B, 0x0F, 0x17)
    } else {
        egui::Color32::from_rgb(0x13, 0x1A, 0x26)
    };
    let vp_border = if p.dark {
        p.border_strong
    } else {
        egui::Color32::from_rgb(0x2B, 0x36, 0x4A)
    };
    painter.rect(
        canvas_rect,
        egui::CornerRadius::same(7),
        vp_bg,
        egui::Stroke::new(1.0_f32, vp_border),
        egui::StrokeKind::Inside,
    );

    // Subtle 4×3 architectural guide grid
    let grid_col = egui::Color32::from_rgba_unmultiplied(148, 166, 198, 16);
    for i in 1..4 {
        let gx = canvas_rect.min.x + canvas_rect.width() * (i as f32 / 4.0);
        painter.line_segment(
            [
                egui::pos2(gx, canvas_rect.min.y + 4.0),
                egui::pos2(gx, canvas_rect.max.y - 4.0),
            ],
            egui::Stroke::new(1.0_f32, grid_col),
        );
    }
    for j in 1..3 {
        let gy = canvas_rect.min.y + canvas_rect.height() * (j as f32 / 3.0);
        painter.line_segment(
            [
                egui::pos2(canvas_rect.min.x + 4.0, gy),
                egui::pos2(canvas_rect.max.x - 4.0, gy),
            ],
            egui::Stroke::new(1.0_f32, grid_col),
        );
    }

    // 2. Player real ADDON.DAT (or representative default) UI obstacle outlines
    let alpha_scale = if muted_mode { 0.45 } else { 1.0 };
    for obs in obstacles {
        let r = to_canvas(obs.rect).intersect(canvas_rect.shrink(2.0));
        if r.width() < 4.0 || r.height() < 3.0 {
            continue;
        }
        let (fill, stroke, text_col) = match obs.kind {
            VirtualHudElementKind::Hotbar => (
                egui::Color32::from_rgba_unmultiplied(100, 120, 152, (28.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(140, 162, 196, (95.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(172, 188, 212, (195.0 * alpha_scale) as u8),
            ),
            VirtualHudElementKind::ParameterWidget => (
                egui::Color32::from_rgba_unmultiplied(156, 126, 232, (24.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(174, 146, 242, (92.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(198, 176, 248, (195.0 * alpha_scale) as u8),
            ),
            VirtualHudElementKind::DutyAction => (
                egui::Color32::from_rgba_unmultiplied(234, 184, 72, (22.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(234, 184, 72, (96.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(244, 204, 108, (195.0 * alpha_scale) as u8),
            ),
            VirtualHudElementKind::Character => (
                egui::Color32::from_rgba_unmultiplied(148, 166, 198, (20.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(148, 166, 198, (80.0 * alpha_scale) as u8),
                egui::Color32::from_rgba_unmultiplied(178, 192, 212, (185.0 * alpha_scale) as u8),
            ),
        };
        painter.rect(
            r,
            egui::CornerRadius::same(2),
            fill,
            egui::Stroke::new(1.0_f32, stroke),
            egui::StrokeKind::Inside,
        );
        // Subtle hotbar slot ticks for visual clarity
        if obs.kind == VirtualHudElementKind::Hotbar && r.width() >= 72.0 && r.height() <= 24.0 {
            let tick_col =
                egui::Color32::from_rgba_unmultiplied(148, 168, 198, (36.0 * alpha_scale) as u8);
            for slot in 1..12 {
                let tx = r.min.x + r.width() * (slot as f32 / 12.0);
                painter.line_segment(
                    [egui::pos2(tx, r.min.y + 1.5), egui::pos2(tx, r.max.y - 1.5)],
                    egui::Stroke::new(0.75_f32, tick_col),
                );
            }
        }
        if r.width() >= 28.0 && r.height() >= 9.0 {
            painter.text(
                r.center(),
                egui::Align2::CENTER_CENTER,
                &obs.label,
                egui::FontId::proportional(8.8),
                text_col,
            );
        }
    }

    // 3. Synthesis window architectural outline (`制作窗`)
    let syn_draw = syn_c.intersect(canvas_rect.shrink(2.0));
    let syn_fill = egui::Color32::from_rgba_unmultiplied(74, 218, 128, (22.0 * alpha_scale) as u8);
    let syn_stroke =
        egui::Color32::from_rgba_unmultiplied(74, 218, 128, (148.0 * alpha_scale) as u8);
    painter.rect(
        syn_draw,
        egui::CornerRadius::same(4),
        syn_fill,
        egui::Stroke::new(1.15_f32, syn_stroke),
        egui::StrokeKind::Inside,
    );
    // Faint miniature header + progress/quality bar hints inside Synthesis outline
    if syn_draw.height() >= 48.0 {
        let bar_l = syn_draw.min.x + 10.0;
        let bar_r = syn_draw.max.x - 10.0;
        if bar_r > bar_l + 16.0 {
            let y1 = syn_draw.center().y + 12.0;
            let y2 = syn_draw.center().y + 20.0;
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(bar_l, y1), egui::pos2(bar_r, y1 + 3.0)),
                egui::CornerRadius::same(1),
                egui::Color32::from_rgba_unmultiplied(74, 218, 128, (56.0 * alpha_scale) as u8),
            );
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(bar_l, y2),
                    egui::pos2(bar_l + (bar_r - bar_l) * 0.72, y2 + 3.0),
                ),
                egui::CornerRadius::same(1),
                egui::Color32::from_rgba_unmultiplied(192, 138, 252, (64.0 * alpha_scale) as u8),
            );
        }
    }
    painter.text(
        egui::pos2(syn_draw.center().x, syn_draw.center().y - 6.0),
        egui::Align2::CENTER_CENTER,
        "制作窗",
        egui::FontId::proportional(11.0),
        egui::Color32::from_rgba_unmultiplied(154, 238, 186, (232.0 * alpha_scale) as u8),
    );

    // 4. Magnetic alignment guide lines while dragging in FreePosition mode
    let guide_col = egui::Color32::from_rgba_unmultiplied(96, 165, 250, 175);
    if let Some(gx) = snap_x_line {
        painter.line_segment(
            [
                egui::pos2(gx, canvas_rect.min.y + 3.0),
                egui::pos2(gx, canvas_rect.max.y - 3.0),
            ],
            egui::Stroke::new(1.0_f32, guide_col),
        );
    }
    if let Some(gy) = snap_y_line {
        painter.line_segment(
            [
                egui::pos2(canvas_rect.min.x + 3.0, gy),
                egui::pos2(canvas_rect.max.x - 3.0, gy),
            ],
            egui::Stroke::new(1.0_f32, guide_col),
        );
    }

    // 5. HUD Strip Preview Block (or muted Hidden caption)
    if hud_mode == HudMode::Hidden {
        let cap_text = "仅显示热键栏高亮与关键读数";
        let galley = painter.layout_no_wrap(
            cap_text.to_string(),
            egui::FontId::proportional(11.5),
            egui::Color32::from_rgb(0xC8, 0xD2, 0xE2),
        );
        let pill_w = galley.size().x + 22.0;
        let pill_h = galley.size().y + 12.0;
        let pill_rect = egui::Rect::from_center_size(
            egui::pos2(canvas_rect.center().x, canvas_rect.center().y),
            egui::vec2(pill_w, pill_h),
        );
        painter.rect(
            pill_rect,
            egui::CornerRadius::same(6),
            egui::Color32::from_rgba_unmultiplied(13, 18, 28, 224),
            egui::Stroke::new(
                1.0_f32,
                egui::Color32::from_rgba_unmultiplied(148, 166, 198, 110),
            ),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            egui::pos2(
                pill_rect.center().x - galley.size().x * 0.5,
                pill_rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            egui::Color32::from_rgb(0xC8, 0xD2, 0xE2),
        );
    } else {
        // Subtle docking tether lines in DockSynthesis mode
        if hud_mode == HudMode::DockSynthesis {
            let tether_col = egui::Color32::from_rgba_unmultiplied(244, 186, 68, 92);
            let is_above = strip_c.center().y < syn_draw.center().y;
            let (y_a, y_b) = if is_above {
                (strip_c.max.y, syn_draw.min.y)
            } else {
                (syn_draw.max.y, strip_c.min.y)
            };
            if (y_b - y_a).abs() >= 1.0 && (y_b - y_a).abs() <= 24.0 {
                for edge_x in [strip_c.min.x + 6.0, strip_c.max.x - 6.0] {
                    painter.line_segment(
                        [egui::pos2(edge_x, y_a), egui::pos2(edge_x, y_b)],
                        egui::Stroke::new(1.0_f32, tether_col),
                    );
                }
            }
        }

        // Miniature high-craft HUD strip preview block
        let gold = egui::Color32::from_rgb(0xF4, 0xBA, 0x44);
        let emerald = egui::Color32::from_rgb(0x4A, 0xDA, 0x80);
        let violet = egui::Color32::from_rgb(0xC0, 0x8A, 0xFC);
        let active_border = if hud_mode == HudMode::FreePosition
            && (resp.dragged()
                || resp
                    .hover_pos()
                    .is_some_and(|pos| strip_c.expand(6.0).contains(pos)))
        {
            egui::Color32::from_rgb(0x60, 0xA5, 0xFA)
        } else {
            gold
        };
        painter.rect(
            strip_c,
            egui::CornerRadius::same(4),
            egui::Color32::from_rgba_unmultiplied(11, 15, 24, 244),
            egui::Stroke::new(1.4_f32, active_border),
            egui::StrokeKind::Inside,
        );
        // Left accent stripe
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(strip_c.min.x + 2.0, strip_c.min.y + 3.5),
                egui::pos2(strip_c.min.x + 4.2, strip_c.max.y - 3.5),
            ),
            egui::CornerRadius::same(1),
            gold,
        );

        let split_x = strip_c.min.x + strip_c.width() * 0.52;
        if show_sparkline && strip_c.width() >= 96.0 {
            painter.line_segment(
                [
                    egui::pos2(split_x, strip_c.min.y + 4.0),
                    egui::pos2(split_x, strip_c.max.y - 4.0),
                ],
                egui::Stroke::new(
                    0.8_f32,
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 36),
                ),
            );
        }

        // Left half miniature label (`坚信 [3]`)
        let left_cx = if show_sparkline {
            (strip_c.min.x + 6.0 + split_x) * 0.5
        } else {
            strip_c.center().x
        };
        painter.text(
            egui::pos2(left_cx, strip_c.center().y),
            egui::Align2::CENTER_CENTER,
            "坚信 [3]",
            egui::FontId::proportional((strip_c.height() * 0.44).clamp(8.5, 11.0)),
            egui::Color32::from_rgb(0xF8, 0xFA, 0xFC),
        );

        // Right half miniature sparkline curves
        if show_sparkline && strip_c.width() >= 96.0 {
            let rx0 = split_x + 5.0;
            let rx1 = strip_c.max.x - 5.0;
            let ry0 = strip_c.min.y + 5.0;
            let ry1 = strip_c.max.y - 4.5;
            if rx1 > rx0 + 16.0 && ry1 > ry0 + 6.0 {
                let rw = rx1 - rx0;
                let rh = ry1 - ry0;
                let pts = |vals: &[f32]| -> Vec<egui::Pos2> {
                    let denom = (vals.len() - 1).max(1) as f32;
                    vals.iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            egui::pos2(rx0 + (i as f32 / denom) * rw, ry1 - v.clamp(0.0, 1.0) * rh)
                        })
                        .collect()
                };
                painter.add(egui::Shape::line(
                    pts(&[0.72, 0.78, 0.84, 0.81, 0.90, 0.95]),
                    egui::Stroke::new(1.4_f32, gold),
                ));
                painter.add(egui::Shape::line(
                    pts(&[0.10, 0.25, 0.42, 0.56, 0.72, 0.88]),
                    egui::Stroke::new(1.1_f32, emerald),
                ));
                painter.add(egui::Shape::line(
                    pts(&[0.05, 0.14, 0.30, 0.55, 0.78, 0.92]),
                    egui::Stroke::new(1.1_f32, violet),
                ));
            }
        }
    }

    // 6. Top-left crisp viewport metadata badge (`1600×900 · 实时布局` / `1920×1080 · 示例布局`)
    let meta_text = format!(
        "{}×{} · {}",
        vp_u32.0,
        vp_u32.1,
        if is_real_dat {
            "游戏布局"
        } else {
            "示例布局"
        }
    );
    painter.text(
        egui::pos2(canvas_rect.min.x + 8.0, canvas_rect.min.y + 7.0),
        egui::Align2::LEFT_TOP,
        meta_text,
        egui::FontId::proportional(9.5),
        egui::Color32::from_rgba_unmultiplied(166, 180, 204, 185),
    );
}

// ── Tab 2: 游戏与目录 ──────────────────────────────────────────────────────────────────

fn ffxiv_paths_and_dat_card(
    ui: &mut egui::Ui,
    state: &mut AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let detected_cfg = state.detected_config_dirs.first();
    let detected_game = state.detected_game_dirs.first();

    let saved_cfg_str = state
        .config
        .ffxiv_config_dir_override
        .as_ref()
        .map(|p| p.display().to_string())
        .or_else(|| detected_cfg.map(|d| d.path.display().to_string()))
        .unwrap_or_default();
    let saved_game_str = state
        .config
        .ffxiv_game_dir_override
        .as_ref()
        .map(|p| p.display().to_string())
        .or_else(|| detected_game.map(|d| d.path.display().to_string()))
        .unwrap_or_default();
    let has_unsaved = state.config_dir_input.trim() != saved_cfg_str.trim()
        || state.game_dir_input.trim() != saved_game_str.trim();

    let card_resp = card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
            ui.add(
                egui::Label::new(bold_text("FFXIV 目录与角色档案", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let (badge_fg, badge_bg) =
                if state.dat_snapshot.is_some() || state.dat_mapped_skill_count > 0 {
                    (p.progress, p.progress_soft)
                } else if state.dat_load_error.is_some() {
                    (p.danger, p.danger_soft)
                } else {
                    (p.warning_text, p.warning_bg)
                };
            pill_badge(ui, &state.dat_status_summary, badge_fg, badge_bg);

            if let Some(dir) = state
                .active_config_dir
                .clone()
                .or_else(|| detected_cfg.map(|d| d.path.clone()))
            {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if secondary_button(ui, "打开配置目录", p)
                        .on_hover_text(dir.display().to_string())
                        .clicked()
                    {
                        actions.push(Message::OpenDirectory(dir));
                    }
                });
            }
        });

        if let Some(ref err) = state.dat_load_error {
            ui.add_space(7.0);
            danger_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("⚠ {err}"))
                            .size(12.5)
                            .color(p.danger),
                    )
                    .wrap(),
                );
            });
        }

        // FFXIV.cfg ScreenMode: 0=普通窗口, 1=全屏模式（独占全屏）, 2=窗口全屏模式（无边框）
        if state.is_ffxiv_exclusive_fullscreen() {
            ui.add_space(7.0);
            egui::Frame::new()
                .fill(p.warning_bg)
                .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
                .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(
                        egui::Label::new(bold_text(
                            "提示：检测到游戏当前设为「全屏模式（独占全屏）」",
                            12.5,
                            p.warning_text,
                        ))
                        .wrap(),
                    );
                    ui.add_space(2.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(
                                "纯外置工具无法在独占全屏下抓帧或叠加浮层，建议在游戏「系统设置 → 显示设置」中切换为「窗口全屏模式（无边框）」或「普通窗口模式」。",
                            )
                            .size(12.2)
                            .color(p.warning_text),
                        )
                        .wrap(),
                    );
                });
        }

        // COMMON.DAT PadMode: 0=键鼠模式 (CONTROL0.DAT), 1=手柄模式 (CONTROL1.DAT)
        if state.is_ffxiv_gamepad_mode() {
            ui.add_space(7.0);
            egui::Frame::new()
                .fill(p.warning_bg)
                .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
                .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(
                        egui::Label::new(bold_text(
                            "提示：当前角色为手柄模式",
                            12.5,
                            p.warning_text,
                        ))
                        .wrap(),
                    );
                    ui.add_space(2.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(
                                "暂未适配手柄十字热键栏，热键栏高亮与键位提示目前仅支持键鼠模式。",
                            )
                            .size(12.2)
                            .color(p.warning_text),
                        )
                        .wrap(),
                    );
                });
        }

        // Native game CJK font availability warning (surfaces missing game directory / SqPack activation)
        if let Some(font_warn) = vision::cjk_font_status().warning.as_deref() {
            ui.add_space(7.0);
            egui::Frame::new()
                .fill(p.warning_bg)
                .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
                .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(
                        egui::Label::new(bold_text(
                            "提示：未激活游戏原生字体（请配置游戏安装目录）",
                            12.5,
                            p.warning_text,
                        ))
                        .wrap(),
                    );
                    ui.add_space(2.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(font_warn)
                                .size(12.2)
                                .color(p.warning_text),
                        )
                        .wrap(),
                    );
                });
        }

        ui.add_space(9.0);
        let browse_btn_reserve = 78.0_f32;
        let input_w = (ui.available_width() - browse_btn_reserve - 8.0).max(180.0);

        // Input 1 (Primary): FF14 游戏安装目录（驱动原生字体、配方库、物品图标与自动推导角色配置目录）
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(7.0, 2.0);
            ui.add(
                egui::Label::new(bold_text("FF14 游戏安装目录", 13.0, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            if state.config.ffxiv_game_dir_override.is_some() {
                pill_badge(ui, "手动指定", p.accent_text, p.accent_soft);
            } else if let Some(det) = detected_game {
                pill_badge(
                    ui,
                    &format!("自动探测 · {}", det.source.label_cn()),
                    p.progress,
                    p.progress_soft,
                );
            } else {
                pill_badge(ui, "未探测到", p.warning_text, p.warning_bg);
            }

            // SqPack 资源就绪状态徽章
            if state.sqpack_loading {
                pill_badge(ui, "SqPack 加载中…", p.accent_text, p.accent_soft);
            } else if state.sqpack_reader.is_some() || vision::is_cjk_font_available() {
                let ver_suffix = state
                    .sqpack_game_version
                    .as_deref()
                    .filter(|v| !v.is_empty() && *v != "local-sqpack")
                    .map(|v| format!(" · {v}"))
                    .unwrap_or_default();
                pill_badge(
                    ui,
                    &format!("SqPack 资源就绪{ver_suffix}"),
                    p.progress,
                    p.progress_soft,
                );
            } else if state.sqpack_load_error.is_some() {
                pill_badge(ui, "SqPack 加载失败", p.danger, p.danger_soft);
            } else {
                pill_badge(ui, "未加载游戏资源", p.warning_text, p.warning_bg);
            }

            ui.label(
                egui::RichText::new(
                    "指向含 game/sqpack 的安装目录，自动加载原版字体、配方库与物品图标",
                )
                .size(12.2)
                .color(p.text_muted),
            );
        });
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let mut game_in = state.game_dir_input.clone();
            let game_resp = ui.add(
                egui::TextEdit::singleline(&mut game_in)
                    .desired_width(input_w)
                    .hint_text(
                        egui::RichText::new(
                            "未自动探测到，请点击右侧「浏览…」或粘贴 FF14 游戏安装目录路径",
                        )
                        .color(p.text_muted),
                    ),
            );
            if game_resp.changed() {
                actions.push(Message::SetGameDirOverride(game_in));
            }
            if game_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                actions.push(Message::ApplyDataPaths);
            }
            if secondary_button(ui, "浏览…", p).clicked() {
                actions.push(Message::BrowseGameDir);
            }
        });

        ui.add_space(8.0);

        // Input 2 (Secondary / Optional Override): 角色配置目录（可选覆盖）
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(7.0, 2.0);
            ui.add(
                egui::Label::new(bold_text("角色配置目录（可选覆盖）", 13.0, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            if state.config.ffxiv_config_dir_override.is_some() {
                pill_badge(ui, "手动指定", p.accent_text, p.accent_soft);
            } else if let Some(det) = detected_cfg {
                pill_badge(
                    ui,
                    &format!("自动探测 · {}", det.source.label_cn()),
                    p.progress,
                    p.progress_soft,
                );
            } else {
                pill_badge(ui, "未探测到（可选）", p.text_muted, p.surface_alt);
            }
            ui.label(
                egui::RichText::new(
                    "留空自动从游戏目录推导；也可手动指定配置根目录或 FFXIV_CHR* 角色文件夹",
                )
                .size(12.2)
                .color(p.text_muted),
            );
        });
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let mut cfg_in = state.config_dir_input.clone();
            let cfg_hint = if let Some(det) = detected_cfg {
                format!("留空自动推导：{}", det.path.display())
            } else {
                "留空将自动推导；如需覆盖请点击右侧「浏览…」或粘贴角色配置目录路径".to_string()
            };
            let cfg_resp = ui.add(
                egui::TextEdit::singleline(&mut cfg_in)
                    .desired_width(input_w)
                    .hint_text(egui::RichText::new(cfg_hint).color(p.text_muted)),
            );
            if cfg_resp.changed() {
                actions.push(Message::SetConfigDirOverride(cfg_in));
            }
            if cfg_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                actions.push(Message::ApplyDataPaths);
            }
            if secondary_button(ui, "浏览…", p).clicked() {
                actions.push(Message::BrowseConfigDir);
            }
        });

        ui.add_space(9.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
            if primary_button(ui, "保存路径并重新扫描", p).clicked() {
                actions.push(Message::ApplyDataPaths);
            }
            if secondary_button(ui, "恢复自动探测", p).clicked() {
                actions.push(Message::ResetDataPathsToAuto);
            }
            if has_unsaved {
                pill_badge(ui, "有未保存的路径修改", p.winrate, p.winrate_soft);
            } else {
                ui.label(
                    egui::RichText::new("支持粘贴带引号路径，按 Enter 也可直接保存")
                        .size(12.2)
                        .color(p.text_muted),
                );
            }
        });

        // Multi-character readable selector (P1-12)
        if !state.characters.is_empty() {
            ui.add_space(10.0);
            let sep = ui
                .allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover())
                .0;
            ui.painter().hline(
                sep.x_range(),
                sep.center().y,
                egui::Stroke::new(1.0_f32, p.border),
            );
            ui.add_space(8.0);

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 5.0);
                ui.label(bold_text("角色档案", 13.0, p.text));
                for (idx, ch) in state.characters.iter().enumerate() {
                    let active = state.active_character_id.as_deref() == Some(ch.id.as_str());
                    let label = format_character_button_label(idx, ch);
                    let tip = format!("目录 ID：{}\n路径：{}", ch.id, ch.path.display());
                    let resp = chip_button(
                        ui,
                        &label,
                        if active { p.accent_soft } else { p.surface },
                        if active { p.accent } else { p.border },
                        if active {
                            p.accent_text
                        } else {
                            p.text_secondary
                        },
                        false,
                    )
                    .on_hover_text(tip);
                    if resp.clicked() && !active {
                        actions.push(Message::SelectCharacter(ch.id.clone()));
                    }
                }
            });
        }

        // Per-job hotbar diagnostic preview table (P0-02)
        if !state.dat_diagnostics.is_empty() {
            ui.add_space(9.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                ui.label(bold_text("热键栏键位核对", 13.0, p.text));
                let mut preview_job = state.config.selected_job;
                egui::ComboBox::from_id_salt("settings_dat_job_preview_combo")
                    .width(96.0)
                    .selected_text(
                        egui::RichText::new(preview_job.full_name_cn())
                            .size(12.5)
                            .color(p.text),
                    )
                    .show_ui(ui, |ui| {
                        for j in DoHJob::ALL {
                            ui.selectable_value(&mut preview_job, j, j.full_name_cn());
                        }
                    });
                if preview_job != state.config.selected_job {
                    actions.push(Message::SelectJob(preview_job));
                }
                ui.label(
                    egui::RichText::new("切换可预览任意生产职业的快捷栏绑定")
                        .size(12.2)
                        .color(p.text_muted),
                );
            });
            ui.add_space(5.0);
            alt_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::Grid::new("settings_dat_diag_grid")
                    .num_columns(4)
                    .spacing([16.0, 4.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for hdr in ["技能", "热键栏位置", "快捷键", "状态"] {
                            ui.label(bold_text(hdr, 11.8, p.text_muted));
                        }
                        ui.end_row();
                        for d in &state.dat_diagnostics {
                            ui.label(egui::RichText::new(&d.action_cn).size(12.5).color(p.text));
                            ui.label(
                                egui::RichText::new(&d.hotbar)
                                    .size(12.2)
                                    .monospace()
                                    .color(p.text_muted),
                            );
                            ui.label(
                                egui::RichText::new(&d.keybind)
                                    .size(12.2)
                                    .monospace()
                                    .color(p.accent_text),
                            );
                            pill_badge(
                                ui,
                                &d.status,
                                if d.status == "未放置" {
                                    p.text_muted
                                } else {
                                    p.progress
                                },
                                if d.status == "未放置" {
                                    p.surface
                                } else {
                                    p.progress_soft
                                },
                            );
                            ui.end_row();
                        }
                    });
            });
        }
    });

    if state.scroll_to_ffxiv_paths {
        ui.scroll_to_rect_animation(
            card_resp.response.rect,
            Some(egui::Align::TOP),
            egui::style::ScrollAnimation::none(),
        );
        state.scroll_to_ffxiv_paths = false;
    }
}

fn capture_backend_card(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(10.0, 5.0);
            ui.add(
                egui::Label::new(bold_text("抓帧方案", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );

            let options = platform::available_capture_backends();
            let current_pref = state.config.capture_backend_preference;
            let selected_label = options
                .iter()
                .find(|o| o.preference == current_pref)
                .map(|o| o.label)
                .unwrap_or_else(|| current_pref.display_label());
            let combo_w = (ui.fonts_mut(|f| {
                options
                    .iter()
                    .map(|o| {
                        f.layout_no_wrap(
                            o.label.to_string(),
                            egui::FontId::proportional(12.0),
                            p.text,
                        )
                        .size()
                        .x
                    })
                    .fold(170.0_f32, f32::max)
            }) + 30.0)
                .clamp(200.0, 340.0);

            egui::ComboBox::from_id_salt("settings_capture_backend_combo")
                .width(combo_w)
                .selected_text(egui::RichText::new(selected_label).size(12.5).color(p.text))
                .show_ui(ui, |ui| {
                    ui.set_min_width(combo_w.max(260.0));
                    for opt in &options {
                        let is_selected = opt.preference == current_pref;
                        let resp = ui
                            .selectable_label(is_selected, opt.label)
                            .on_hover_text(opt.description);
                        if resp.clicked() && !is_selected {
                            actions.push(Message::SetCaptureBackendPreference(opt.preference));
                        }
                    }
                });

            let friendly_backend = friendly_capture_backend_name(&state.live.capture_backend_label);
            let (badge_text, badge_fg, badge_bg) = if state.live.capture_degraded.is_some() {
                (
                    format!("当前生效：{friendly_backend}（已降级）"),
                    p.warning_text,
                    p.warning_bg,
                )
            } else {
                (
                    format!("当前生效：{friendly_backend}"),
                    p.text_muted,
                    p.surface_alt,
                )
            };
            pill_badge(ui, &badge_text, badge_fg, badge_bg)
                .on_hover_text(state.live.capture_diagnostics_tooltip());
        });
        if let Some(ref deg) = state.live.capture_degraded {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(format!(
                    "⚠ 已从 {} 临时降级（每 5 秒自动尝试恢复）：{}；若长期处于 GDI 降级且画面冻结，请确认未以管理员权限运行游戏或切回窗口全屏",
                    deg.primary_backend_name, deg.reason
                ))
                .size(12.0)
                .color(p.warning_text),
            );
        }
        ui.add_space(5.0);
        ui.label(
            egui::RichText::new(
                "默认推荐「自动选择」；独占全屏模式不可抓帧或叠加浮层，推荐在游戏中使用「窗口全屏」或「普通窗口」模式；若遇到黑屏或闪烁，可在此即时切换兼容抓帧方案（无需重启）",
            )
            .size(12.2)
            .color(p.text_muted),
        );
    });
}

// ── Tab 3: 模型与更新 ──────────────────────────────────────────────────────────────────

fn solver_goal_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(12.0, 6.0);
            ui.add(
                egui::Label::new(bold_text("多档收藏目标", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let is_multi = state.config.collectible_goal_mode == CollectibleGoalMode::MultiTier;
            let (multi_r, top_r) = segmented_toggle_2(
                ui,
                "collectible_goal_mode_toggle",
                "多档保底",
                "冲最高档",
                is_multi,
                26.0,
                p,
            );
            if multi_r.clicked() {
                actions.push(Message::SetCollectibleGoalMode(
                    CollectibleGoalMode::MultiTier,
                ));
            }
            if top_r.clicked() {
                actions.push(Message::SetCollectibleGoalMode(
                    CollectibleGoalMode::TopTier,
                ));
            }
        });
        ui.add_space(5.0);
        let hint = match state.config.collectible_goal_mode {
            CollectibleGoalMode::MultiTier => {
                "默认多档保底权重，稳健兼顾低中档提交；仅作用于多档收藏品与宇宙探索三档配方"
            }
            CollectibleGoalMode::TopTier => {
                "冲最高档模式，按单最高档门槛优化以提升满档率；常规 HQ 与单一硬门槛配方不受影响"
            }
        };
        ui.label(egui::RichText::new(hint).size(12.5).color(p.text_muted));
    });
}

fn models_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let active = &state.active_model;
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.add(
                egui::Label::new(bold_text("模型", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            if active.loaded_in_memory {
                pill_badge(ui, "已启用", p.progress, p.progress_soft)
                    .on_hover_text(active.tech_summary());
            } else {
                pill_badge(ui, "未加载模型", p.text_muted, p.surface_alt);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if state.manifest_refreshing {
                    let _ = disabled_button(ui, "刷新中…", p);
                } else if secondary_button(ui, "刷新列表", p).clicked() {
                    actions.push(Message::RefreshModelManifest);
                }
            });
        });

        ui.add_space(6.0);
        alt_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                ui.label(bold_text(active.compact_badge(), 14.0, p.text))
                    .on_hover_text(active.tech_summary());
                if active.size_bytes > 0 {
                    ui.label(
                        egui::RichText::new(format!("{:.0} KB", active.size_bytes as f64 / 1024.0))
                            .size(12.2)
                            .monospace()
                            .color(p.text_muted),
                    )
                    .on_hover_text(active.tech_summary());
                }
            });
            if active.loaded_in_memory {
                ui.add_space(5.0);
                capability_pills(ui, &active.capabilities, p);
            }
        });

        if let Some(ref dl) = state.model_download {
            ui.add_space(7.0);
            accent_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                let dl_mb = dl.downloaded_bytes as f64 / (1024.0 * 1024.0);
                let total_mb = dl.total_bytes as f64 / (1024.0 * 1024.0);
                metric_progress_bar(
                    ui,
                    &format!(
                        "正在下载 {}（{}）",
                        friendly_model_display_name(&dl.display_name),
                        dl.source_label
                    ),
                    &format!("{dl_mb:.2} / {total_mb:.2} MB ({}%)", dl.progress_pct()),
                    dl.progress_ratio(),
                    None,
                    p.accent_solid,
                    p,
                );
                ui.add_space(4.0);
                if secondary_button(ui, "取消下载", p).clicked() {
                    actions.push(Message::CancelModelDownload);
                }
            });
        }

        if let Some(ref banner) = state.model_status_banner {
            ui.add_space(6.0);
            pill_badge(ui, banner, p.accent_text, p.accent_soft);
        }

        if state.model_manifest.is_none() && !active.loaded_in_memory {
            ui.add_space(8.0);
            accent_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                    ui.label(
                        egui::RichText::new("尚未下载模型，可获取模型列表后下载")
                            .size(12.5)
                            .color(p.accent_text),
                    );
                    if state.manifest_refreshing {
                        let _ = disabled_button(ui, "正在获取…", p);
                    } else if primary_button(ui, "获取模型列表", p).clicked() {
                        actions.push(Message::RefreshModelManifest);
                    }
                });
            });
        }

        // Model list sorted: Active/Default compatible -> Historical compatible -> Incompatible (bottom)
        if let Some(ref manifest) = state.model_manifest {
            ui.add_space(8.0);
            let download_busy = state.model_download.is_some();
            let mut sorted: Vec<&ModelEntry> = manifest.models_by_version_desc();
            sorted.sort_by_key(|e| {
                let compat_rank = if e.compatibility().is_compatible() {
                    0u8
                } else {
                    2u8
                };
                let active_rank = if e.id == active.id && active.loaded_in_memory {
                    0u8
                } else if e.id == manifest.default_model_id && !e.deprecated {
                    1u8
                } else if !e.deprecated {
                    2u8
                } else {
                    3u8
                };
                (compat_rank, active_rank)
            });

            for entry in sorted {
                let is_active = entry.id == active.id && active.loaded_in_memory;
                let compat = entry.compatibility();
                let is_local = state.local_model_paths.contains_key(&entry.id);
                let arch_tag = if entry.abi_version >= 2 || entry.arch.num_res_blocks == 0 {
                    "Hybrid".to_string()
                } else {
                    format!("{}×Block", entry.arch.num_res_blocks)
                };
                let tech_tip = format!(
                    "ID: {} · {}d/{}a/{}v · H={} · {}",
                    entry.id,
                    entry.arch.feature_dim,
                    entry.arch.action_dim,
                    entry.arch.value_heads,
                    entry.arch.hidden_dim,
                    arch_tag
                );

                match compat {
                    CompatibilityStatus::IncompatibleAppTooOld {
                        required_app_version,
                        ..
                    } => {
                        disabled_frame(p).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(7.0, 4.0);
                                ui.add(
                                    egui::Label::new(bold_text(
                                        friendly_model_display_name(&entry.display_name),
                                        13.0,
                                        p.disabled_text,
                                    ))
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                )
                                .on_hover_text(&tech_tip);
                                pill_badge(
                                    ui,
                                    &format!("需升级客户端 (>= v{required_app_version})"),
                                    p.danger,
                                    p.danger_soft,
                                );
                                if let Some(notes_url) = entry.https_notes_url() {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if secondary_button(ui, "说明 ↗", p)
                                                .on_hover_text(format!(
                                                    "在浏览器查看模型说明\n{notes_url}"
                                                ))
                                                .clicked()
                                            {
                                                open_https_url(ui.ctx(), notes_url);
                                            }
                                        },
                                    );
                                }
                            });
                            if let Some(summary) = entry.summary_text() {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(summary)
                                            .size(12.2)
                                            .color(p.disabled_text),
                                    )
                                    .wrap(),
                                );
                            }
                        });
                    }
                    CompatibilityStatus::Compatible => {
                        let frame = if is_active {
                            accent_frame(p)
                        } else {
                            alt_frame(p)
                        };
                        frame.show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(7.0, 4.0);
                                ui.add(
                                    egui::Label::new(bold_text(
                                        friendly_model_display_name(&entry.display_name),
                                        13.0,
                                        p.text,
                                    ))
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                )
                                .on_hover_text(&tech_tip);
                                let size_kb = entry.size_bytes as f64 / 1024.0;
                                let size_label = if size_kb >= 1024.0 {
                                    format!("{:.2} MB", size_kb / 1024.0)
                                } else {
                                    format!("{size_kb:.0} KB")
                                };
                                ui.label(
                                    egui::RichText::new(size_label)
                                        .size(11.8)
                                        .monospace()
                                        .color(p.text_muted),
                                );
                                if entry.id == manifest.default_model_id && !entry.deprecated {
                                    pill_badge(ui, "默认", p.accent_text, p.accent_soft);
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                                        if is_active {
                                            pill_badge(ui, "当前使用", p.progress, p.progress_soft);
                                        } else if is_local {
                                            if secondary_button(ui, "切换使用", p).clicked() {
                                                actions
                                                    .push(Message::ActivateModel(entry.id.clone()));
                                            }
                                        } else if download_busy {
                                            let _ = disabled_button(ui, "下载中…", p);
                                        } else if primary_button(ui, "下载并启用", p).clicked()
                                        {
                                            actions.push(Message::DownloadModel(entry.id.clone()));
                                        }
                                        if let Some(notes_url) = entry.https_notes_url()
                                            && secondary_button(ui, "说明 ↗", p)
                                                .on_hover_text(format!(
                                                    "在浏览器查看模型说明\n{notes_url}"
                                                ))
                                                .clicked()
                                        {
                                            open_https_url(ui.ctx(), notes_url);
                                        }
                                    },
                                );
                            });
                            if let Some(summary) = entry.summary_text() {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(summary).size(12.2).color(p.text_muted),
                                    )
                                    .wrap(),
                                );
                            }
                        });
                    }
                }
                ui.add_space(5.0);
            }
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let mut import_path = state.local_import_input.clone();
            let edit_w = (ui.available_width() - 178.0).max(150.0);
            let resp = ui.add(
                egui::TextEdit::singleline(&mut import_path)
                    .desired_width(edit_w)
                    .hint_text(
                        egui::RichText::new("选择本地模型文件 (.icxv)…").color(p.text_muted),
                    ),
            );
            if resp.changed() {
                actions.push(Message::SetLocalImportPath(import_path));
            }
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                actions.push(Message::ImportLocalModel);
            }
            if secondary_button(ui, "浏览…", p).clicked() {
                actions.push(Message::BrowseLocalModel);
            }
            if secondary_button(ui, "导入启用", p).clicked() {
                actions.push(Message::ImportLocalModel);
            }
        });
    });
}

fn updater_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let platform = current_platform_key().unwrap_or("unknown");
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
            ui.add(
                egui::Label::new(bold_text("应用更新", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let version_badge = state.version_badge_text();
            let mut version_tip =
                format!("平台：{platform} · {}", state.install_update_mode_label());
            if let Some(full_sha) = state
                .identity
                .commit
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                version_tip = format!("Commit: {full_sha}\n{version_tip}");
            }
            pill_badge(ui, &version_badge, p.text_secondary, p.surface_alt)
                .on_hover_text(version_tip);

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                let busy = matches!(
                    state.updater_state,
                    UpdaterUiState::Checking
                        | UpdaterUiState::Downloading { .. }
                        | UpdaterUiState::Applying { .. }
                        | UpdaterUiState::RelaunchFailed { .. }
                );
                if busy {
                    let label = match state.updater_state {
                        UpdaterUiState::Applying { .. } => "正在更新…",
                        UpdaterUiState::RelaunchFailed { .. } => "待重启",
                        _ => "检查中…",
                    };
                    let _ = disabled_button(ui, label, p);
                } else if secondary_button(ui, "检查更新", p).clicked() {
                    actions.push(Message::CheckForUpdates);
                }
                if secondary_button(ui, "更新日志", p).clicked() {
                    actions.push(Message::OpenChangelogModal(
                        ChangelogModalTab::CurrentHistory,
                    ));
                }
            });
        });

        ui.add_space(7.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.label(
                egui::RichText::new("更新通道")
                    .size(12.5)
                    .color(p.text_muted),
            );
            let (stable_r, dev_r) = segmented_toggle_2(
                ui,
                "updater_channel_toggle",
                "稳定版",
                "测试版",
                state.config.update_channel == UpdateChannel::Stable,
                24.0,
                p,
            );
            if stable_r.clicked() {
                actions.push(Message::SetUpdateChannel(UpdateChannel::Stable));
            }
            if dev_r.clicked() {
                actions.push(Message::SetUpdateChannel(UpdateChannel::Dev));
            }

            ui.add_space(6.0);
            ui.label(egui::RichText::new("下载源").size(12.5).color(p.text_muted));
            let (cn_r, gh_r) = segmented_toggle_2(
                ui,
                "updater_mirror_toggle",
                "国内加速",
                "GitHub",
                state.config.mirror_preference == MirrorPreference::CnFirst,
                24.0,
                p,
            );
            if cn_r.clicked() {
                actions.push(Message::SetMirrorPreference(MirrorPreference::CnFirst));
            }
            if gh_r.clicked() {
                actions.push(Message::SetMirrorPreference(MirrorPreference::GithubFirst));
            }
        });

        ui.add_space(8.0);
        match &state.updater_state {
            UpdaterUiState::Idle => {
                ui.label(
                    egui::RichText::new("自动选择最快下载源，更新包自动校验完整性")
                        .size(12.2)
                        .color(p.text_muted),
                );
            }
            UpdaterUiState::Checking => {
                ui.label(
                    egui::RichText::new("正在检查新版本…")
                        .size(12.5)
                        .color(p.accent_text),
                );
            }
            UpdaterUiState::UpToDate => {
                pill_badge(
                    ui,
                    &format!("当前 {} 已是最新版本", state.version_badge_text()),
                    p.progress,
                    p.progress_soft,
                );
            }
            UpdaterUiState::Available {
                version,
                notes,
                size_bytes,
                source_label,
                ..
            } => {
                let ver_label = format_ui_version(version);
                accent_frame(p).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(7.0, 4.0);
                        pill_badge(
                            ui,
                            &format!("发现新版本 {ver_label}"),
                            p.winrate,
                            p.winrate_soft,
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "{source_label} · {:.1} MB",
                                *size_bytes as f64 / (1024.0 * 1024.0)
                            ))
                            .size(12.2)
                            .monospace()
                            .color(p.text_muted),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                            if primary_button(ui, "下载更新", p).clicked() {
                                actions.push(Message::StartDownloadUpdate);
                            }
                            if secondary_button(ui, "更新内容", p).clicked() {
                                actions.push(Message::OpenChangelogModal(
                                    ChangelogModalTab::IncomingUpdate,
                                ));
                            }
                        });
                    });
                    if !notes.trim().is_empty() {
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(notes).size(12.5).color(p.text));
                    }
                });
            }
            UpdaterUiState::Downloading {
                version,
                downloaded_bytes,
                total_bytes,
                progress,
                source_label,
            } => {
                let dl_mb = *downloaded_bytes as f64 / (1024.0 * 1024.0);
                let total_mb = *total_bytes as f64 / (1024.0 * 1024.0);
                let ratio = if *total_bytes > 0 {
                    (*downloaded_bytes as f32 / *total_bytes as f32).clamp(0.0, 1.0)
                } else {
                    *progress as f32 / 100.0
                };
                metric_progress_bar(
                    ui,
                    &format!("正在从 {source_label} 下载 {}", format_ui_version(version)),
                    &format!("{dl_mb:.2} / {total_mb:.2} MB ({progress}%)"),
                    ratio,
                    None,
                    p.accent_solid,
                    p,
                );
                ui.add_space(5.0);
                if secondary_button(ui, "取消下载", p).clicked() {
                    actions.push(Message::CancelUpdateDownload);
                }
            }
            UpdaterUiState::Staged {
                version,
                sha256_verified,
            } => {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                    pill_badge(
                        ui,
                        &format!(
                            "{} 已就绪{}",
                            format_ui_version(version),
                            if *sha256_verified {
                                " · 校验通过"
                            } else {
                                ""
                            }
                        ),
                        p.progress,
                        p.progress_soft,
                    );
                    if state.sim_mode {
                        let _ = disabled_button(ui, "重启并应用更新（沙盒模式禁用）", p);
                    } else if state.confirm_apply_update {
                        if danger_button(ui, "确认重启并替换当前程序？", p).clicked() {
                            actions.push(Message::ConfirmApplyStagedUpdate);
                        }
                        if secondary_button(ui, "取消", p).clicked() {
                            actions.push(Message::CancelApplyStagedUpdate);
                        }
                    } else if primary_button(ui, "重启并应用更新", p).clicked() {
                        actions.push(Message::RequestApplyStagedUpdate);
                    }
                });
                if let Some((ref err, ref dir_opt)) = state.apply_update_error {
                    ui.add_space(6.0);
                    danger_frame(p).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                            ui.label(egui::RichText::new(err).size(12.5).color(p.danger));
                            if let Some(dir) = dir_opt
                                && secondary_button(ui, "打开下载目录手动替换", p).clicked()
                            {
                                actions.push(Message::OpenDirectory(dir.clone()));
                            }
                        });
                    });
                }
            }
            UpdaterUiState::Applying { version } => {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                    pill_badge(
                        ui,
                        &format!("正在替换 {}…", format_ui_version(version)),
                        p.progress,
                        p.progress_soft,
                    );
                    let _ = disabled_button(ui, "正在替换并重启…", p);
                });
            }
            UpdaterUiState::RelaunchFailed {
                version,
                plan,
                error,
            } => {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
                    pill_badge(
                        ui,
                        &format!("{} 已替换 · 自动启动失败", format_ui_version(version)),
                        p.danger,
                        p.danger_soft,
                    );
                    if state.sim_mode {
                        let _ = disabled_button(ui, "重试启动", p);
                    } else if primary_button(ui, "重试启动", p).clicked() {
                        actions.push(Message::ConfirmApplyStagedUpdate);
                    }
                    if let Some(dir) = plan.executable.parent()
                        && secondary_button(ui, "打开程序目录", p).clicked()
                    {
                        actions.push(Message::OpenDirectory(dir.to_path_buf()));
                    }
                });
                ui.add_space(6.0);
                danger_frame(p).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        egui::RichText::new(format!(
                            "新版本已替换完成，自动启动失败：{error}，请点击重试启动或手动重新打开"
                        ))
                        .size(12.5)
                        .color(p.danger),
                    );
                });
            }
            UpdaterUiState::ManualOnly { version, reason } => {
                pill_badge(
                    ui,
                    &format!("发现新版本 {}（仅检查提示）", format_ui_version(version)),
                    p.winrate,
                    p.winrate_soft,
                );
                ui.add_space(4.0);
                ui.label(egui::RichText::new(reason).size(12.5).color(p.text));
            }
            UpdaterUiState::Error(err) => {
                ui.label(
                    egui::RichText::new(format!("检查更新失败：{err}"))
                        .size(12.5)
                        .color(p.danger),
                );
            }
        }
    });
}

fn format_ui_version(version: &str) -> String {
    if version.starts_with('v') || version.starts_with("dev") || version.starts_with("nightly") {
        version.to_string()
    } else {
        format!("v{version}")
    }
}

// ── Tab 5: 实验性 ─────────────────────────────────────────────────────────────────────

fn experimental_features_card(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let enabled = state.config.experimental_cosmic_mission_mode;
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
            ui.add(
                egui::Label::new(bold_text("实验性功能", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            if enabled {
                pill_badge(ui, "已开启", p.winrate, p.winrate_soft);
            } else {
                pill_badge(ui, "默认关闭", p.text_muted, p.surface_alt);
            }
        });

        ui.add_space(7.0);
        if toggle_switch(
            ui,
            "settings_experimental_cosmic_mission_mode",
            enabled,
            "宇宙探索任务级模式（实验性）",
            p,
        )
        .clicked()
        {
            actions.push(Message::SetExperimentalCosmicMissionMode(!enabled));
        }

        ui.add_space(7.0);
        alt_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 3.0;
            for line in [
                "• 开启后按整场宇宙任务追踪材料、评分与技能池，每步双路比价自动决定是否交出宇宙技能，并按各星级分差调整补分目标；",
                "• 需在接任务前保持助手开启；若中途开启、漏帧脱轨或状态不完整，将自动回退至默认单炉模式；",
                "• 不读取透明目的列表（_ToDoList），也不依赖任务倒计时，无需手动打开「当前任务」窗口。",
            ] {
                ui.add(
                    egui::Label::new(egui::RichText::new(line).size(12.2).color(p.text_secondary))
                        .wrap(),
                );
            }
        });
    });
}

// ── Tab 4: 记录与高级 ──────────────────────────────────────────────────────────────────

fn history_storage_card(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let stats = state.history_stats;
    let size_mb = stats.db_bytes as f64 / (1024.0 * 1024.0);
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
            ui.add(
                egui::Label::new(bold_text("本地制作记录", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            if state.config.history_enabled {
                pill_badge(ui, "记录中", p.progress, p.progress_soft);
            } else {
                pill_badge(ui, "已暂停写入", p.text_muted, p.surface_alt);
            }

            if !state.sim_mode {
                let db_path = state.history_db_display_path();
                let data_dir = std::path::Path::new(&db_path)
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new(&db_path))
                    .to_path_buf();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if secondary_button(ui, "打开数据目录", p)
                        .on_hover_text(&db_path)
                        .clicked()
                    {
                        actions.push(Message::OpenDirectory(data_dir));
                    }
                });
            }
        });

        ui.add_space(6.0);
        if toggle_switch(
            ui,
            "settings_history_enabled_switch",
            state.config.history_enabled,
            "保存本地制作记录（供左侧列表复盘走势与步骤明细）",
            p,
        )
        .clicked()
        {
            actions.push(Message::SetHistoryEnabled(!state.config.history_enabled));
        }

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
            ui.label(
                egui::RichText::new("保留天数")
                    .size(12.5)
                    .color(p.text_muted),
            );
            let days_idx = match state.config.history_max_days {
                None => 0,
                Some(30) => 1,
                Some(90) => 2,
                Some(365) => 3,
                Some(d) if d <= 45 => 1,
                Some(d) if d <= 180 => 2,
                Some(_) => 3,
            };
            if let Some(clicked) = segmented_toggle_4(
                ui,
                "history_max_days_toggle",
                ["不限", "30 天", "90 天", "365 天"],
                days_idx,
                24.0,
                p,
            ) {
                let next = match clicked {
                    0 => None,
                    1 => Some(30),
                    2 => Some(90),
                    _ => Some(365),
                };
                actions.push(Message::SetHistoryMaxDays(next));
            }

            ui.add_space(8.0);
            ui.label(
                egui::RichText::new("容量上限")
                    .size(12.5)
                    .color(p.text_muted),
            );
            let mb_idx = match state.config.history_max_mb {
                None => 0,
                Some(50) => 1,
                Some(200) => 2,
                Some(500) => 3,
                Some(m) if m <= 100 => 1,
                Some(m) if m <= 350 => 2,
                Some(_) => 3,
            };
            if let Some(clicked) = segmented_toggle_4(
                ui,
                "history_max_mb_toggle",
                ["不限", "50 MB", "200 MB", "500 MB"],
                mb_idx,
                24.0,
                p,
            ) {
                let next = match clicked {
                    0 => None,
                    1 => Some(50),
                    2 => Some(200),
                    _ => Some(500),
                };
                actions.push(Message::SetHistoryMaxMb(next));
            }
        });

        if let Some(pending) = state.pending_retention_change {
            ui.add_space(7.0);
            let desc = match pending {
                PendingRetentionChange::MaxDays(Some(d)) => {
                    format!("将保留天数缩短为 {d} 天会立即删除更早的记录，确认应用？")
                }
                PendingRetentionChange::MaxMb(Some(m)) => {
                    format!("将容量上限缩减为 {m} MB 会立即裁剪最旧记录，确认应用？")
                }
                _ => "确认应用新的保留策略？".to_string(),
            };
            danger_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                    ui.label(egui::RichText::new(desc).size(12.5).color(p.danger));
                    if danger_button(ui, "确认裁剪", p).clicked() {
                        actions.push(Message::ConfirmRetentionChange);
                    }
                    if secondary_button(ui, "取消", p).clicked() {
                        actions.push(Message::CancelRetentionChange);
                    }
                });
            });
        }

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.label(
                egui::RichText::new(format!(
                    "已记录 {} 炉 · 占用 {:.1} MB",
                    stats.total_sessions, size_mb
                ))
                .size(12.5)
                .monospace()
                .color(p.text_secondary),
            );
            if stats.total_sessions == 0 {
                let _ = disabled_button(ui, "清空历史记录", p);
            } else if state.confirm_clear_history_at.is_some() {
                if danger_button(
                    ui,
                    &format!("确认清空全部 {} 炉？", stats.total_sessions),
                    p,
                )
                .clicked()
                {
                    actions.push(Message::ClearHistoryDb);
                }
                if secondary_button(ui, "取消", p).clicked() {
                    actions.push(Message::CancelClearHistoryDb);
                }
            } else if danger_outline_button(ui, "清空历史记录", p).clicked() {
                actions.push(Message::RequestClearHistoryDb);
            }
        });
    });
}

fn telemetry_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let telemetry_status = state.telemetry_status();
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
            ui.add(
                egui::Label::new(bold_text("匿名数据反馈（可选）", 14.5, p.text))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            if state.telemetry_endpoint_error.is_some() {
                pill_badge(ui, "端点无效 · 已关闭", p.danger, p.danger_soft);
            } else if telemetry_status.opt_in {
                if state.sim_mode {
                    pill_badge(ui, "沙盒模式 · 已禁用上传", p.winrate, p.winrate_soft);
                } else {
                    pill_badge(ui, "已启用 · 仅匿名数值", p.progress, p.progress_soft);
                }
            } else {
                pill_badge(ui, "默认关闭", p.text_muted, p.surface_alt);
            }
        });

        if let Some(ref err_msg) = state.telemetry_endpoint_error {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(err_msg).size(12.2).color(p.danger));
        }

        ui.add_space(6.0);
        if toggle_switch(
            ui,
            "settings_telemetry_opt_in_switch",
            state.config.telemetry_opt_in,
            "参与匿名数据反馈（仅上传配方与步骤数值，绝不收集角色名、聊天或截图）",
            p,
        )
        .clicked()
        {
            actions.push(Message::SetTelemetryOptIn(!state.config.telemetry_opt_in));
        }

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.label(
                egui::RichText::new(format!(
                    "待上传：{} 条 · 已上传：{} 条",
                    telemetry_status.pending_count, telemetry_status.uploaded_count
                ))
                .size(12.2)
                .monospace()
                .color(p.text_muted),
            );
            let preview_lbl = if state.telemetry_preview_expanded {
                "收起上报示例"
            } else {
                "查看上报示例"
            };
            if secondary_button(ui, preview_lbl, p).clicked() {
                actions.push(Message::ToggleTelemetryPreview);
            }
            if secondary_button(ui, "重置匿名 ID", p).clicked() {
                actions.push(Message::ResetTelemetryInstallId);
            }
        });

        if state.telemetry_preview_expanded {
            ui.add_space(6.0);
            alt_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                let sample_json = state.telemetry_preview_json();
                egui::ScrollArea::vertical()
                    .id_salt("telemetry_sample_preview_scroll")
                    .scroll_source(DESKTOP_SCROLL_SOURCE)
                    .max_height(200.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(sample_json)
                                    .size(11.8)
                                    .monospace()
                                    .color(p.text_secondary),
                            )
                            .selectable(true)
                            .wrap(),
                        );
                    });
            });
        }
    });
}

fn advanced_debug_and_api_card(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let layers = state.config.overlay_layers;
    let status = state.overlay_status();
    let platform = current_platform_key().unwrap_or("unknown");

    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.add(
            egui::Label::new(bold_text("高级与调试", 14.5, p.text))
                .wrap_mode(egui::TextWrapMode::Extend),
        );

        ui.add_space(7.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(14.0, 6.0);
            if toggle_switch(
                ui,
                "overlay_layer_addon_layout",
                layers.addon_layout,
                "热键栏布局线",
                p,
            )
            .on_hover_text("调试层：额外叠加显示热键栏网格、制作窗与常驻控件外框")
            .clicked()
            {
                actions.push(Message::ToggleOverlayLayer {
                    layer: "addon_layout",
                    enabled: !layers.addon_layout,
                });
            }
            if toggle_switch(
                ui,
                "overlay_layer_vision_roi",
                layers.vision_roi,
                "画面识别框",
                p,
            )
            .on_hover_text("调试层：额外叠加显示标定状态头、锚点、状态球与辅助 ROI 外框")
            .clicked()
            {
                actions.push(Message::ToggleOverlayLayer {
                    layer: "vision_roi",
                    enabled: !layers.vision_roi,
                });
            }
        });

        ui.add_space(7.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
            ui.label(
                egui::RichText::new(format!(
                    "识别位置微调 X={:+.1}px  Y={:+.1}px",
                    state.config.roi_calibration.dx, state.config.roi_calibration.dy
                ))
                .size(12.5)
                .monospace()
                .color(p.text_secondary),
            );
            if secondary_button(ui, "X-1", p).clicked() {
                actions.push(Message::AdjustRoiOffset { dx: -1.0, dy: 0.0 });
            }
            if secondary_button(ui, "X+1", p).clicked() {
                actions.push(Message::AdjustRoiOffset { dx: 1.0, dy: 0.0 });
            }
            if secondary_button(ui, "Y-1", p).clicked() {
                actions.push(Message::AdjustRoiOffset { dx: 0.0, dy: -1.0 });
            }
            if secondary_button(ui, "Y+1", p).clicked() {
                actions.push(Message::AdjustRoiOffset { dx: 0.0, dy: 1.0 });
            }
            if secondary_button(ui, "重置", p).clicked() {
                actions.push(Message::ResetRoiOffset);
            }
        });

        ui.add_space(9.0);
        let sep = ui
            .allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover())
            .0;
        ui.painter().hline(
            sep.x_range(),
            sep.center().y,
            egui::Stroke::new(1.0_f32, p.border),
        );
        ui.add_space(8.0);

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(10.0, 5.0);
            if toggle_switch(
                ui,
                "settings_local_api_switch",
                state.config.local_api_enabled,
                &format!(
                    "启用本地只读 API（127.0.0.1:{}）",
                    state.config.local_api_port
                ),
                p,
            )
            .clicked()
            {
                actions.push(Message::ToggleLocalApi(!state.config.local_api_enabled));
            }
            pill_badge(
                ui,
                &state.local_api_status,
                if state.config.local_api_enabled {
                    p.progress
                } else {
                    p.text_muted
                },
                if state.config.local_api_enabled {
                    p.progress_soft
                } else {
                    p.surface_alt
                },
            );
        });

        ui.add_space(9.0);
        alt_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(bold_text("诊断与运行参数", 12.2, p.text_secondary));
            ui.add_space(3.0);
            ui.label(
                egui::RichText::new(format!(
                    "平台：{platform} · 浮层后端：{} · 抓帧后端：{} · 缓冲缩放：{:.2}x",
                    status.backend,
                    state.live.capture_backend_label,
                    state.live.buffer_to_game_scale
                ))
                .size(11.8)
                .monospace()
                .color(p.text_muted),
            );
            ui.label(
                egui::RichText::new(format!("模型参数：{}", state.active_model.tech_summary()))
                    .size(11.8)
                    .monospace()
                    .color(p.text_muted),
            );
        });
    });
}

fn friendly_capture_backend_name(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("wayland") && lower.contains("hyprland") {
        "Wayland 抓帧（Hyprland）".to_string()
    } else if lower.contains("wayland") {
        "Wayland 抓帧".to_string()
    } else if lower.contains("x11") {
        "X11 窗口抓帧".to_string()
    } else if lower.contains("wgc") {
        "Windows.Graphics.Capture (WGC)".to_string()
    } else if lower.contains("printwindow") {
        "PrintWindow (GDI)".to_string()
    } else if lower.contains("bitblt") {
        "BitBlt (GDI)".to_string()
    } else if lower.contains("sck") || lower.contains("macos") {
        "macOS 屏幕抓帧".to_string()
    } else if lower.contains("sim") {
        "内置沙盒画面".to_string()
    } else {
        raw.to_string()
    }
}

fn capability_pills(ui: &mut egui::Ui, caps: &ModelCapabilities, p: Palette) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 4.0);
        if caps.supports_splendorous_175() {
            pill_badge(ui, "1.75x 肝武", p.quality, p.quality_soft);
        }
        if caps.supports_cosmic_steady_hand() {
            pill_badge(ui, "宇宙稳手", p.accent_text, p.accent_soft);
        }
        if caps.supports_step_penalty_slider() {
            pill_badge(ui, "速度调节", p.progress, p.progress_soft);
        }
        if caps.supports_expected_steps() {
            pill_badge(ui, "余步预测", p.winrate, p.winrate_soft);
        }
        if caps.supports_auto_speed_mode() {
            pill_badge(ui, "自动提速", p.accent_text, p.accent_soft);
        }
    });
}
