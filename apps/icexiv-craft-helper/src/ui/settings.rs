use craft_rl::CollectibleGoalMode;
use craft_sim::DoHJob;
use eframe::egui;
use rl_models::{CompatibilityStatus, ModelCapabilities, ModelEntry};
use updater::{UpdateChannel, current_platform_key};

use crate::config::{MirrorPreference, OverlayAnchor, OverlayPresetMode, ThemeMode};
use crate::state::{
    AppState, ChangelogModalTab, Message, PendingRetentionChange, SettingsTab, UpdaterUiState,
    format_character_button_label, friendly_model_display_name,
};
use crate::theme::{
    Palette, accent_frame, alt_frame, card_frame, chip_button, danger_button, danger_frame,
    danger_outline_button, disabled_button, disabled_frame, flat_slider, metric_progress_bar,
    pill_badge, primary_button, secondary_button, segmented_toggle_2, segmented_toggle_2_ex,
    segmented_toggle_3, segmented_toggle_4, toggle_switch,
};
use crate::ui::DESKTOP_SCROLL_SOURCE;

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
                    egui::Label::new(
                        egui::RichText::new("设置")
                            .size(15.5)
                            .strong()
                            .color(p.text),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );
                ui.add_space(4.0);

                let active_idx = SettingsTab::ALL
                    .iter()
                    .position(|&t| t == state.settings_tab)
                    .unwrap_or(0);
                if let Some(clicked) = segmented_toggle_4(
                    ui,
                    "settings_main_tabs",
                    SettingsTab::ALL.map(SettingsTab::label),
                    active_idx,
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
                egui::Label::new(
                    egui::RichText::new("外观主题")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
        ui.add_space(5.0);
        let cfg_hint = if state.sim_mode {
            "沙盒演示模式：主题与所有设置修改仅保留在内存中，不会写入本地配置文件"
        } else {
            "更改即时保存"
        };
        ui.label(egui::RichText::new(cfg_hint).size(12.0).color(p.text_muted));
        if state.config.theme_mode == ThemeMode::System && state.detected_system_dark.is_none() {
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new("当前桌面环境未能读取系统主题，默认使用浅色外观")
                    .size(11.5)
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
                egui::Label::new(
                    egui::RichText::new("悬浮浮层")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
                    .size(11.5)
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
                            .size(12.0)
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
                "overlay_layer_craft_hud",
                layers.craft_hud,
                "实时决策卡片",
                p,
            )
            .on_hover_text("关闭后可仅保留高亮键与关键识别读数，减少画面遮挡")
            .clicked()
            {
                actions.push(Message::ToggleOverlayLayer {
                    layer: "craft_hud",
                    enabled: !layers.craft_hud,
                });
            }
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
                "仅在制作中显示（待机自动隐藏）",
                p,
            )
            .on_hover_text("开启后在跑图、打本、整理背包时自动隐藏浮层")
            .clicked()
            {
                actions.push(Message::SetOverlayHideWhenIdle(
                    !state.config.overlay_hide_when_idle,
                ));
            }
        });

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(10.0, 6.0);
            ui.label(
                egui::RichText::new("停靠位置")
                    .size(12.0)
                    .color(p.text_muted),
            );
            let anchor_idx = OverlayAnchor::ALL
                .iter()
                .position(|&a| a == state.config.overlay_anchor)
                .unwrap_or(0);
            if let Some(idx) = segmented_toggle_4(
                ui,
                "overlay_anchor_toggle",
                OverlayAnchor::ALL.map(OverlayAnchor::label),
                anchor_idx,
                24.0,
                p,
            ) {
                actions.push(Message::SetOverlayAnchor(OverlayAnchor::ALL[idx]));
            }

            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(format!(
                    "不透明度 {:.0}%",
                    state.config.overlay_opacity * 100.0
                ))
                .size(12.0)
                .monospace()
                .color(p.text_muted),
            );
            let mut opacity = state.config.overlay_opacity;
            if flat_slider(
                ui,
                "settings_overlay_opacity_slider",
                &mut opacity,
                0.25..=1.0,
                0.05,
                116.0,
                !state.overlay_enabled,
                p,
            )
            .changed()
            {
                actions.push(Message::SetOverlayOpacity(opacity));
            }
        });

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(12.0, 6.0);
            if toggle_switch(
                ui,
                "overlay_compact_mode",
                state.config.overlay_compact_mode,
                "紧凑模式（精简高度）",
                p,
            )
            .on_hover_text("仅保留推荐技能、按键与核心预估，减少画面占用")
            .clicked()
            {
                actions.push(Message::SetOverlayCompactMode(
                    !state.config.overlay_compact_mode,
                ));
            }
            if !state.config.overlay_compact_mode
                && toggle_switch(
                    ui,
                    "overlay_show_sparkline",
                    state.config.overlay_show_sparkline,
                    "显示底部迷你走势图",
                    p,
                )
                .clicked()
            {
                actions.push(Message::SetOverlayShowSparkline(
                    !state.config.overlay_show_sparkline,
                ));
            }

            ui.label(
                egui::RichText::new(format!(
                    "边距 {:.0}×{:.0}px",
                    state.config.overlay_margin_x, state.config.overlay_margin_y
                ))
                .size(11.5)
                .monospace()
                .color(p.text_muted),
            );
            if secondary_button(ui, "X-5", p).clicked() {
                actions.push(Message::AdjustOverlayMargin { dx: -5.0, dy: 0.0 });
            }
            if secondary_button(ui, "X+5", p).clicked() {
                actions.push(Message::AdjustOverlayMargin { dx: 5.0, dy: 0.0 });
            }
            if secondary_button(ui, "Y-5", p).clicked() {
                actions.push(Message::AdjustOverlayMargin { dx: 0.0, dy: -5.0 });
            }
            if secondary_button(ui, "Y+5", p).clicked() {
                actions.push(Message::AdjustOverlayMargin { dx: 0.0, dy: 5.0 });
            }
        });
    });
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
                egui::Label::new(
                    egui::RichText::new("FFXIV 目录与角色档案")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
                            .size(12.0)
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
                        egui::Label::new(
                            egui::RichText::new("提示：检测到游戏当前设为「全屏模式（独占全屏）」")
                                .size(12.0)
                                .strong()
                                .color(p.warning_text),
                        )
                        .wrap(),
                    );
                    ui.add_space(2.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(
                                "纯外置工具无法在独占全屏下抓帧或叠加浮层，建议在游戏「系统设置 → 显示设置」中切换为「窗口全屏模式（无边框）」或「普通窗口模式」。",
                            )
                            .size(11.5)
                            .color(p.warning_text),
                        )
                        .wrap(),
                    );
                });
        }

        ui.add_space(9.0);
        let browse_btn_reserve = 78.0_f32;
        let input_w = (ui.available_width() - browse_btn_reserve - 8.0).max(180.0);

        // Input 1: 角色配置目录（自动命中时直接将真实路径展示在输入框内并标注「自动探测」）
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(7.0, 2.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("角色配置目录")
                        .size(12.5)
                        .strong()
                        .color(p.text),
                )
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
                pill_badge(ui, "未探测到", p.warning_text, p.warning_bg);
            }
            ui.label(
                egui::RichText::new(
                    "支持游戏目录、game 目录、配置根目录或角色文件夹（自动识别层级）",
                )
                .size(11.5)
                .color(p.text_muted),
            );
        });
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let mut cfg_in = state.config_dir_input.clone();
            let cfg_resp = ui.add(
                egui::TextEdit::singleline(&mut cfg_in)
                    .desired_width(input_w)
                    .hint_text(
                        egui::RichText::new(
                            "未自动探测到，请点击右侧「浏览…」或粘贴游戏/配置目录路径",
                        )
                        .color(p.text_muted),
                    ),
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

        ui.add_space(8.0);

        // Input 2: 游戏安装目录（可选，自动命中时直接展示真实路径）
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(7.0, 2.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("游戏安装目录（可选）")
                        .size(12.5)
                        .strong()
                        .color(p.text),
                )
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
                pill_badge(ui, "未探测到（可选）", p.text_muted, p.surface_alt);
            }
            ui.label(
                egui::RichText::new("用于辅助定位国服配置目录，清空后保存即可恢复自动探测")
                    .size(11.5)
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
                        egui::RichText::new("未自动探测到（可选），留空将仅使用上方角色配置目录")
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
                        .size(11.5)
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
                ui.label(
                    egui::RichText::new("角色档案")
                        .size(12.5)
                        .strong()
                        .color(p.text),
                );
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
                ui.label(
                    egui::RichText::new("热键栏键位核对")
                        .size(12.5)
                        .strong()
                        .color(p.text),
                );
                let mut preview_job = state.config.selected_job;
                egui::ComboBox::from_id_salt("settings_dat_job_preview_combo")
                    .width(96.0)
                    .selected_text(
                        egui::RichText::new(preview_job.full_name_cn())
                            .size(12.0)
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
                        .size(11.5)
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
                            ui.label(
                                egui::RichText::new(hdr)
                                    .size(11.0)
                                    .strong()
                                    .color(p.text_muted),
                            );
                        }
                        ui.end_row();
                        for d in &state.dat_diagnostics {
                            ui.label(egui::RichText::new(&d.action_cn).size(12.0).color(p.text));
                            ui.label(
                                egui::RichText::new(&d.hotbar)
                                    .size(11.5)
                                    .monospace()
                                    .color(p.text_muted),
                            );
                            ui.label(
                                egui::RichText::new(&d.keybind)
                                    .size(11.5)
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
                egui::Label::new(
                    egui::RichText::new("抓帧方案")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
                .selected_text(egui::RichText::new(selected_label).size(12.0).color(p.text))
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
            pill_badge(
                ui,
                &format!("当前生效：{friendly_backend}"),
                p.text_muted,
                p.surface_alt,
            )
            .on_hover_text(format!(
                "底层后端：{} · 缓冲缩放：{:.2}x",
                state.live.capture_backend_label, state.live.buffer_to_game_scale
            ));
        });
        ui.add_space(5.0);
        ui.label(
            egui::RichText::new(
                "默认推荐「自动选择」；独占全屏模式不可抓帧或叠加浮层，推荐在游戏中使用「窗口全屏」或「普通窗口」模式；若遇到黑屏或闪烁，可在此即时切换兼容抓帧方案（无需重启）",
            )
            .size(11.5)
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
                egui::Label::new(
                    egui::RichText::new("多档收藏目标")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
        ui.label(egui::RichText::new(hint).size(12.0).color(p.text_muted));
    });
}

fn models_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let active = &state.active_model;
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("模型")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
                ui.label(
                    egui::RichText::new(active.compact_badge())
                        .size(13.5)
                        .strong()
                        .color(p.text),
                )
                .on_hover_text(active.tech_summary());
                if active.size_bytes > 0 {
                    ui.label(
                        egui::RichText::new(format!("{:.0} KB", active.size_bytes as f64 / 1024.0))
                            .size(11.5)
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
                            .size(12.0)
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
                let tech_tip = format!(
                    "ID: {} · {}d/{}a/{}v · H={} · {}×Block",
                    entry.id,
                    entry.arch.feature_dim,
                    entry.arch.action_dim,
                    entry.arch.value_heads,
                    entry.arch.hidden_dim,
                    entry.arch.num_res_blocks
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
                                    egui::Label::new(
                                        egui::RichText::new(friendly_model_display_name(
                                            &entry.display_name,
                                        ))
                                        .size(12.5)
                                        .strong()
                                        .color(p.disabled_text),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                )
                                .on_hover_text(&tech_tip);
                                pill_badge(
                                    ui,
                                    &format!("需升级客户端 (>= v{required_app_version})"),
                                    p.danger,
                                    p.danger_soft,
                                );
                            });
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
                                    egui::Label::new(
                                        egui::RichText::new(friendly_model_display_name(
                                            &entry.display_name,
                                        ))
                                        .size(12.5)
                                        .strong()
                                        .color(p.text),
                                    )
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
                                        .size(11.0)
                                        .monospace()
                                        .color(p.text_muted),
                                );
                                if entry.id == manifest.default_model_id && !entry.deprecated {
                                    pill_badge(ui, "默认", p.accent_text, p.accent_soft);
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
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
                                    },
                                );
                            });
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
                egui::Label::new(
                    egui::RichText::new("应用更新")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
                    UpdaterUiState::Checking | UpdaterUiState::Downloading { .. }
                );
                if busy {
                    let _ = disabled_button(ui, "检查中…", p);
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
                    .size(12.0)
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
            ui.label(egui::RichText::new("下载源").size(12.0).color(p.text_muted));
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
                        .size(11.5)
                        .color(p.text_muted),
                );
            }
            UpdaterUiState::Checking => {
                ui.label(
                    egui::RichText::new("正在检查新版本…")
                        .size(12.0)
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
                            .size(11.5)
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
                        ui.label(egui::RichText::new(notes).size(12.0).color(p.text));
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
                            ui.label(egui::RichText::new(err).size(12.0).color(p.danger));
                            if let Some(dir) = dir_opt
                                && secondary_button(ui, "打开下载目录手动替换", p).clicked()
                            {
                                actions.push(Message::OpenDirectory(dir.clone()));
                            }
                        });
                    });
                }
            }
            UpdaterUiState::ManualOnly { version, reason } => {
                pill_badge(
                    ui,
                    &format!("发现新版本 {}（仅检查提示）", format_ui_version(version)),
                    p.winrate,
                    p.winrate_soft,
                );
                ui.add_space(4.0);
                ui.label(egui::RichText::new(reason).size(12.0).color(p.text));
            }
            UpdaterUiState::Error(err) => {
                ui.label(
                    egui::RichText::new(format!("检查更新失败：{err}"))
                        .size(12.0)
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
                egui::Label::new(
                    egui::RichText::new("本地制作记录")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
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
                    .size(12.0)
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
                    .size(12.0)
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
                    ui.label(egui::RichText::new(desc).size(12.0).color(p.danger));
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
                .size(12.0)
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
                egui::Label::new(
                    egui::RichText::new("匿名数据反馈（可选）")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            if telemetry_status.opt_in {
                if state.sim_mode {
                    pill_badge(ui, "沙盒模式 · 已禁用上传", p.winrate, p.winrate_soft);
                } else {
                    pill_badge(ui, "已启用 · 仅匿名数值", p.progress, p.progress_soft);
                }
            } else {
                pill_badge(ui, "默认关闭", p.text_muted, p.surface_alt);
            }
        });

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
                .size(11.5)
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
                                    .size(11.0)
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
            egui::Label::new(
                egui::RichText::new("高级与调试")
                    .size(14.0)
                    .strong()
                    .color(p.text),
            )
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
                .size(12.0)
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
            ui.label(
                egui::RichText::new("诊断与运行参数")
                    .size(11.5)
                    .strong()
                    .color(p.text_secondary),
            );
            ui.add_space(3.0);
            ui.label(
                egui::RichText::new(format!(
                    "平台：{platform} · 浮层后端：{} · 抓帧后端：{} · 缓冲缩放：{:.2}x",
                    status.backend,
                    state.live.capture_backend_label,
                    state.live.buffer_to_game_scale
                ))
                .size(11.0)
                .monospace()
                .color(p.text_muted),
            );
            ui.label(
                egui::RichText::new(format!("模型参数：{}", state.active_model.tech_summary()))
                    .size(11.0)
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
        "Windows 窗口抓帧 (WGC)".to_string()
    } else if lower.contains("bitblt") || lower.contains("gdi") {
        "Windows 兼容抓帧 (BitBlt)".to_string()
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
