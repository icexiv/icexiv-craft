use craft_sim::DoHJob;
use eframe::egui;
use telemetry::HistoryOutcome;

use crate::chart::{ChartSourceMode, draw_telemetry_chart};
use crate::config::OverlayPresetMode;
use crate::icon_cache::{draw_item_icon, resolve_recipe_icon_id};
use crate::state::{AppState, Message, SettingsTab, format_history_timestamp};
use crate::theme::{
    Palette, alt_frame, card_frame, chip_button, condition_colors, condition_dot_color,
    condition_effect_cn, condition_label_cn, danger_button, danger_frame, danger_outline_button,
    disabled_button, dot_badge, draw_kpi_block, flat_slider, keycap_badge, legend_toggle_chip,
    metric_progress_bar, missing_hotbar_badge, pill_badge, primary_button, secondary_button,
    segmented_toggle_2, segmented_toggle_2_ex, toggle_switch,
};

/// Locked equal height for the upper 2-column cards (left craft status + embedded crafter stats,
/// right decision card) in the clean 2-tier main workspace layout.
const UPPER_CARD_INNER_H: f32 = 316.0;

pub fn show(ui: &mut egui::Ui, state: &mut AppState, p: Palette, actions: &mut Vec<Message>) {
    if state.chart_mode == ChartSourceMode::Replay {
        history_replay_detail_view(ui, state, p, actions);
        return;
    }

    // 1. Single-row crisp top action bar
    topbar_card(ui, state, p, actions);
    ui.add_space(10.0);

    // 2. Low winrate or error banner (only shown when actually triggered)
    if let Some(ref warn) = state.live.low_winrate_warning {
        danger_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            let banner_text = if warn.starts_with('⚠') {
                warn.clone()
            } else {
                format!("⚠ {warn}")
            };
            ui.label(
                egui::RichText::new(banner_text)
                    .size(12.5)
                    .strong()
                    .color(p.danger),
            );
        });
        ui.add_space(8.0);
    } else if let Some(ref err) = state.live.last_error {
        danger_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(format!("采集提示：{err}"))
                    .size(12.0)
                    .color(p.danger),
            );
        });
        ui.add_space(8.0);
    }

    // 2a. Overlay backend error banner (P1-11: surface overlay failures instead of staying silent)
    if state.overlay_enabled
        && let Some(ref ovl_err) = state.overlay_status().last_error
    {
        danger_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                ui.label(
                    egui::RichText::new(format!("悬浮浮层异常：{ovl_err}"))
                        .size(12.0)
                        .color(p.danger),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if secondary_button(ui, "重试启动浮层", p).clicked() {
                        actions.push(Message::RetryOverlay);
                    }
                });
            });
        });
        ui.add_space(8.0);
    }

    // 2a2. Temporary hidden / minimized game window notice (P1-13: keep live state intact)
    if state.live.window_temporarily_hidden {
        alt_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(
                    "游戏窗口暂不可见或已最小化（已保留当前制作状态，切回游戏自动恢复）",
                )
                .size(12.0)
                .color(p.text_muted),
            );
        });
        ui.add_space(8.0);
    }

    // 2b. Prominent yet restrained callout when FFXIV .DAT directory has not been detected
    if state.dat_snapshot.is_none() && !state.sim_mode {
        no_dat_guidance_banner(ui, state, p, actions);
        ui.add_space(10.0);
    }

    // 2c. Friendly yellow callout on idle home when FFXIV.cfg uses Exclusive Fullscreen
    //     (ScreenMode=1; 0=普通窗口, 1=全屏模式/独占全屏, 2=窗口全屏模式/无边框)
    if !state.live.is_crafting && !state.sim_mode && state.is_ffxiv_exclusive_fullscreen() {
        exclusive_fullscreen_guidance_banner(ui, p);
        ui.add_space(10.0);
    }

    // 3. Upper Main Area: Adaptive clean 2-column layout without hard height clipping
    let total_w = ui.available_width().max(540.0);
    let col_gap = 10.0_f32;
    let left_w = ((total_w - col_gap) * 0.44).floor();
    let right_w = (total_w - col_gap - left_w).max(260.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = col_gap;

        ui.vertical(|ui| {
            ui.set_width(left_w);
            craft_status_left_card(ui, state, left_w, p, actions);
        });

        ui.vertical(|ui| {
            ui.set_width(right_w);
            decision_right_card(ui, state, right_w, p, actions);
        });
    });

    ui.add_space(12.0);

    // 4. Lower Main Area (Full Width): Pure-vector Telemetry Chart stretched cleanly
    //    to fill the remaining vertical space, reserving room for the orb-dot legend caption.
    let chart_h = (ui.available_height() - 88.0).clamp(176.0, 310.0);
    telemetry_chart_card(ui, state, chart_h, p, actions);
}

fn no_dat_guidance_banner(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    egui::Frame::new()
        .fill(p.warning_bg)
        .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
        .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(14, 9))
        .show(ui, |ui| {
            let total_w = ui.available_width();
            ui.set_width(total_w);

            let btn_label = "前往设置配置目录";
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if primary_button(ui, btn_label, p).clicked() {
                        actions.push(Message::NavigateToFfxivPathsSettings);
                    }
                    ui.add_space(12.0);
                    let text_w = ui.available_width().max(200.0);
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.set_max_width(text_w);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(
                                    "⚠ 尚未检测到 FF14 角色配置目录（无法读取界面布局与热键栏，实时识别暂未启用）",
                                )
                                .size(12.5)
                                .strong()
                                .color(p.warning_text),
                            )
                            .wrap(),
                        );
                    });
                });
            });

            if let Some(ref err) = state.dat_load_error {
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(egui::RichText::new(err).size(11.5).color(p.warning_text))
                        .wrap(),
                );
            }
        });
}

fn exclusive_fullscreen_guidance_banner(ui: &mut egui::Ui, p: Palette) {
    egui::Frame::new()
        .fill(p.warning_bg)
        .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
        .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(
                egui::Label::new(
                    egui::RichText::new("提示：当前游戏设为「全屏模式（独占全屏）」")
                        .size(12.5)
                        .strong()
                        .color(p.warning_text),
                )
                .wrap(),
            );
            ui.add_space(3.0);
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

fn topbar_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(7.0, 0.0);

                // Visual weight governance: primary solid blue only when paused ("开始监控");
                // restrained secondary button when actively monitoring ("暂停监控").
                let monitor_clicked = if state.live.monitoring {
                    secondary_button(ui, "暂停监控", p).clicked()
                } else {
                    primary_button(ui, "开始监控", p).clicked()
                };
                if monitor_clicked {
                    actions.push(Message::ToggleMonitoring);
                }

                if toggle_switch(
                    ui,
                    "topbar_overlay_switch",
                    state.overlay_enabled,
                    "悬浮浮层",
                    p,
                )
                .clicked()
                {
                    actions.push(Message::ToggleOverlay);
                }

                let (clean_r, debug_r) = segmented_toggle_2_ex(
                    ui,
                    "topbar_overlay_preset",
                    "简洁",
                    "调试",
                    state.config.overlay_preset == OverlayPresetMode::Clean,
                    26.0,
                    !state.overlay_enabled,
                    p,
                );
                if clean_r.clicked() {
                    actions.push(Message::SetOverlayPreset(OverlayPresetMode::Clean));
                }
                if debug_r.clicked() {
                    actions.push(Message::SetOverlayPreset(OverlayPresetMode::Debug));
                }

                if state.live.is_crafting {
                    if !state.live.recipe_identified {
                        dot_badge(ui, "识别中", p.accent, p.accent_text, p.accent_soft);
                    } else if let Some(term) = state.live.terminal_outcome {
                        if !term.completed {
                            dot_badge(ui, "炸炉", p.danger, p.danger, p.danger_soft);
                        } else if term.pure_completion {
                            dot_badge(ui, "已完工", p.progress, p.progress, p.progress_soft);
                        } else if term.reached_goal {
                            dot_badge(ui, "已满品", p.progress, p.progress, p.progress_soft);
                        } else {
                            dot_badge(ui, "已完工", p.winrate, p.winrate, p.winrate_soft);
                        }
                    } else if state.live.window_temporarily_hidden {
                        dot_badge(ui, "暂不可见", p.winrate, p.winrate, p.winrate_soft);
                    } else {
                        dot_badge(ui, "制作中", p.progress, p.progress, p.progress_soft);
                    }
                } else if state.live.session_phase == craft_session::SessionPhase::Suspended {
                    dot_badge(ui, "挂起中", p.winrate, p.winrate, p.winrate_soft);
                } else if state.live.window_connected {
                    dot_badge(ui, "待机中", p.accent, p.accent_text, p.accent_soft);
                } else if state.live.monitoring {
                    dot_badge(ui, "等待游戏", p.text_muted, p.text_muted, p.surface_alt);
                } else {
                    dot_badge(ui, "已暂停", p.text_muted, p.text_muted, p.surface_alt);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(7.0, 0.0);

                    if let Some(update_label) = state.has_update_badge()
                        && chip_button(
                            ui,
                            &update_label,
                            p.winrate,
                            p.winrate,
                            egui::Color32::WHITE,
                            false,
                        )
                        .clicked()
                    {
                        actions.push(Message::NavigateToSettingsTab(SettingsTab::Model));
                    }

                    let badge_text = state.active_model.compact_badge();
                    let badge_w = ui.fonts_mut(|f| {
                        f.layout_no_wrap(
                            badge_text.clone(),
                            egui::FontId::proportional(11.5),
                            p.accent_text,
                        )
                        .size()
                        .x
                    });
                    let combo_w = (badge_w + 30.0).clamp(64.0, 178.0);
                    let model_options = state.local_compatible_models();
                    let model_tip = state.active_model.tech_summary();
                    ui.spacing_mut().item_spacing.x = 3.0;
                    egui::ComboBox::from_id_salt("topbar_model_selector")
                        .width(combo_w)
                        .selected_text(egui::RichText::new(&badge_text).size(11.5).color(
                            if state.active_model.loaded_in_memory {
                                p.accent_text
                            } else {
                                p.text_secondary
                            },
                        ))
                        .show_ui(ui, |ui| {
                            if model_options.is_empty() {
                                ui.set_min_width(116.0);
                            } else {
                                ui.set_min_width(200.0);
                                let is_none = !state.active_model.loaded_in_memory;
                                if ui.selectable_label(is_none, "无").clicked() && !is_none {
                                    actions.push(Message::UnloadModel);
                                }
                                for opt in &model_options {
                                    let is_active = state.active_model.loaded_in_memory
                                        && opt.id == state.active_model.id;
                                    if ui.selectable_label(is_active, &opt.label).clicked()
                                        && !is_active
                                    {
                                        actions.push(Message::ActivateModel(opt.id.clone()));
                                    }
                                }
                                ui.separator();
                            }
                            if ui.selectable_label(false, "管理模型...").clicked() {
                                actions.push(Message::NavigateToSettingsTab(SettingsTab::Model));
                            }
                        })
                        .response
                        .on_hover_text(model_tip);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("模型：")
                                .size(12.0)
                                .color(p.text_secondary),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                });
            });
        });
}

/// Left Column: Current Crafting State mirroring FF14's vertical Progress-over-Quality layout,
/// with the compact crafter stats footer merged cleanly into the bottom partition.
fn craft_status_left_card(
    ui: &mut egui::Ui,
    state: &mut AppState,
    card_w: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            let inner_w = (card_w - 28.0).max(180.0);
            ui.set_width(inner_w);
            ui.set_min_height(UPPER_CARD_INNER_H);
            let card_start_y = ui.cursor().min.y;

            let prof = state.effective_profile();

            if !state.live.is_crafting {
                // Clean true-idle card (zero fake recipe data, zero duplicate job/level in header)
                ui.allocate_ui_with_layout(
                    egui::vec2(inner_w, 22.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("当前制作状态")
                                    .size(14.0)
                                    .strong()
                                    .color(p.text),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                        if state.dat_mapped_skill_count > 0 {
                            let char_tip = state
                                .active_character_id
                                .as_deref()
                                .map(|id| format!("已加载角色档案：{id}"))
                                .unwrap_or_else(|| "已加载角色快捷栏与键位配置".to_string());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    pill_badge(
                                        ui,
                                        &format!("快捷栏已就绪 ({})", state.dat_mapped_skill_count),
                                        p.progress,
                                        p.progress_soft,
                                    )
                                    .on_hover_text(char_tip);
                                },
                            );
                        }
                    },
                );

                ui.add_space(16.0);
                metric_progress_bar(ui, "进展", "— / —", 0.0, None, p.progress, p);
                ui.add_space(14.0);
                metric_progress_bar(ui, "品质", "— / —", 0.0, None, p.quality, p);
                ui.add_space(16.0);

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 5.0);
                    pill_badge(ui, "耐久 —/—", p.text_muted, p.surface_alt);
                    pill_badge(
                        ui,
                        &format!("CP {}/{}", prof.cp, prof.cp),
                        p.text_muted,
                        p.surface_alt,
                    );
                });

                crafter_stats_embedded_footer(ui, state, inner_w, card_start_y, p, actions);
                return;
            }

            if !state.live.recipe_identified {
                // Synthesis window is open, but recipe limits are not yet uniquely identified:
                // display real observed fields only, never leak a placeholder recipe!
                let (cond_bg, cond_fg) = condition_colors(state.live.condition, p.dark);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("正在识别配方…")
                                .size(15.0)
                                .strong()
                                .color(p.text),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    pill_badge(ui, "识别中", p.accent_text, p.accent_soft);
                    if state.live.step > 0 {
                        pill_badge(
                            ui,
                            &format!("工次 #{}", state.live.step),
                            p.text,
                            p.surface_alt,
                        );
                    }
                    pill_badge(
                        ui,
                        condition_label_cn(state.live.condition),
                        cond_fg,
                        cond_bg,
                    );
                });

                ui.add_space(14.0);
                let (prog_val, prog_pct) = if state.live.progress.max > 0 {
                    let pct = (state.live.progress.current as f32
                        / state.live.progress.max.max(1) as f32)
                        .clamp(0.0, 1.0);
                    (
                        format!(
                            "{} / {} ({:.1}%)",
                            state.live.progress.current,
                            state.live.progress.max,
                            pct * 100.0
                        ),
                        pct,
                    )
                } else {
                    ("— / —".to_string(), 0.0)
                };
                let (qual_val, qual_pct) = if state.live.quality.max > 0 {
                    let pct = (state.live.quality.current as f32
                        / state.live.quality.max.max(1) as f32)
                        .clamp(0.0, 1.0);
                    (
                        format!(
                            "{} / {} ({:.1}%)",
                            state.live.quality.current,
                            state.live.quality.max,
                            pct * 100.0
                        ),
                        pct,
                    )
                } else {
                    ("— / —".to_string(), 0.0)
                };
                metric_progress_bar(ui, "进展", &prog_val, prog_pct, None, p.progress, p);
                ui.add_space(14.0);
                metric_progress_bar(ui, "品质", &qual_val, qual_pct, None, p.quality, p);
                ui.add_space(14.0);

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                    let dur_text = if state.live.durability.max > 0 {
                        format!(
                            "耐久 {}/{}",
                            state.live.durability.current, state.live.durability.max
                        )
                    } else {
                        "耐久 —/—".to_string()
                    };
                    pill_badge(
                        ui,
                        &dur_text,
                        if state.live.durability.max > 0 {
                            p.text
                        } else {
                            p.text_muted
                        },
                        p.surface_alt,
                    );
                    pill_badge(
                        ui,
                        &format!("CP {}/{}", state.live.cp.current, state.live.cp.max),
                        p.text,
                        p.surface_alt,
                    );
                });

                ui.add_space(7.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("等待配方参数稳定后自动开始求解")
                            .size(11.0)
                            .color(p.text_muted),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );

                crafter_stats_embedded_footer(ui, state, inner_w, card_start_y, p, actions);
                return;
            }

            // Active crafting state: mirrors FF14 synthesis window vertically!
            let (cond_bg, cond_fg) = condition_colors(state.live.condition, p.dark);
            let live_icon_id = state
                .live
                .item_icon_id
                .or_else(|| resolve_recipe_icon_id(state.live.recipe_id, &state.live.recipe_name));

            // Header row: Item Icon + Recipe Name + Category + Step + Condition
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                draw_item_icon(ui, &mut state.icon_cache, live_icon_id, 22.0, p);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(&state.live.recipe_name)
                            .size(15.0)
                            .strong()
                            .color(p.text),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );
                pill_badge(
                    ui,
                    state.live.recipe_category.label(),
                    p.text_muted,
                    p.surface_alt,
                );
                pill_badge(
                    ui,
                    &format!("工次 #{}", state.live.step),
                    p.text,
                    p.surface_alt,
                );
                pill_badge(
                    ui,
                    condition_label_cn(state.live.condition),
                    cond_fg,
                    cond_bg,
                )
                .on_hover_text(format!(
                    "{}：{}",
                    condition_label_cn(state.live.condition),
                    condition_effect_cn(state.live.condition)
                ));
            });

            ui.add_space(14.0);

            // Middle: Progress ON TOP, Quality DIRECTLY BELOW (1:1 FF14 in-game layout)
            let prog_pct = (state.live.progress.current as f32
                / state.live.progress.max.max(1) as f32)
                .clamp(0.0, 1.0);
            let qual_pct = (state.live.quality.current as f32
                / state.live.quality.max.max(1) as f32)
                .clamp(0.0, 1.0);
            let target_ratio = (state.live.target_quality as f32
                / state.live.quality.max.max(1) as f32)
                .clamp(0.0, 1.0);

            let prog_val = format!(
                "{} / {} ({:.1}%)",
                state.live.progress.current,
                state.live.progress.max,
                prog_pct * 100.0
            );
            let qual_val = if state.live.quality.max > 0 {
                format!(
                    "{} / {} ({:.1}%)",
                    state.live.quality.current,
                    state.live.quality.max,
                    qual_pct * 100.0
                )
            } else {
                "纯完工配方".to_string()
            };

            metric_progress_bar(ui, "进展", &prog_val, prog_pct, None, p.progress, p);
            ui.add_space(14.0);
            metric_progress_bar(
                ui,
                "品质",
                &qual_val,
                qual_pct,
                (state.live.quality.max > 0).then_some(target_ratio),
                p.quality,
                p,
            );

            ui.add_space(14.0);

            // Row 1: Durability & CP strictly on their own row
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                pill_badge(
                    ui,
                    &format!(
                        "耐久 {}/{}",
                        state.live.durability.current, state.live.durability.max
                    ),
                    p.text,
                    p.surface_alt,
                );
                pill_badge(
                    ui,
                    &format!("CP {}/{}", state.live.cp.current, state.live.cp.max),
                    p.text,
                    p.surface_alt,
                );
            });

            ui.add_space(7.0);

            // Row 2: Dedicated Buffs row (never mixed/wrapped with Durability/CP)
            let has_cosmic_sh = state.live.cosmic_steady_hand_charges > 0
                && state
                    .active_model
                    .capabilities
                    .supports_cosmic_steady_hand();
            let has_material_miracle = state.live.material_miracle_charges > 0;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 5.0);
                if has_cosmic_sh {
                    pill_badge(
                        ui,
                        &format!("宇宙稳手 {}次", state.live.cosmic_steady_hand_charges),
                        p.accent_text,
                        p.accent_soft,
                    );
                }
                if has_material_miracle {
                    pill_badge(
                        ui,
                        &format!("奇迹之材 {}次", state.live.material_miracle_charges),
                        p.accent_text,
                        p.accent_soft,
                    );
                }
                for buff in &state.live.active_buffs {
                    pill_badge(ui, buff, p.quality, p.quality_soft);
                }
                if !has_cosmic_sh && !has_material_miracle && state.live.active_buffs.is_empty() {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("无活跃增益")
                                .size(11.0)
                                .color(p.text_muted),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                }
            });

            // Merged compact crafter stats footer pinned cleanly to card bottom
            crafter_stats_embedded_footer(ui, state, inner_w, card_start_y, p, actions);
        });
}

/// Right Column: Decision Recommendations (clean borderless inline KPIs, zero 5-box nesting).
fn decision_right_card(
    ui: &mut egui::Ui,
    state: &AppState,
    card_w: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let caps = &state.active_model.capabilities;

    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            let inner_w = (card_w - 28.0).max(220.0);
            ui.set_width(inner_w);
            ui.set_min_height(UPPER_CARD_INNER_H);

            // Row 1: Header (locked 22px height)
            ui.allocate_ui_with_layout(
                egui::vec2(inner_w, 22.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("决策推荐")
                                .size(14.0)
                                .strong()
                                .color(p.text),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    if state.live.is_crafting && !state.live.is_settling {
                        if state.live.in_deterministic_kill_zone {
                            pill_badge(ui, "确定性斩杀", p.progress, p.progress_soft);
                        }
                        if state.live.simulations > 0 || state.live.solve_elapsed_ms > 0.0 {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let telemetry = format!(
                                        "{:.1}ms · {} 次模拟",
                                        state.live.solve_elapsed_ms, state.live.simulations
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(telemetry)
                                                .size(11.5)
                                                .monospace()
                                                .color(p.text_muted),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    )
                                    .on_hover_text(format!(
                                        "求解引擎：{} · {}",
                                        state.live.engine_badge,
                                        state.active_model.tech_summary()
                                    ));
                                },
                            );
                        }
                    }
                },
            );

            ui.add_space(6.0);

            // Row 2: Strategy bar (only shown when a loaded model supports speed tuning;
            // plain status when unloaded; never show invented "旧版模型" copy)
            if !state.active_model.loaded_in_memory {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("未加载模型")
                                .size(11.5)
                                .color(p.text_muted),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                });
                ui.add_space(10.0);
            } else if caps.supports_step_penalty_slider() {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                    let effective_u = state.effective_speed_u();
                    let rate_pct = state.current_lambda_pct_per_step();
                    let stance = state.stance_label();

                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("策略").size(12.0).color(p.text_muted),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );

                    let (auto_r, manual_r) = segmented_toggle_2(
                        ui,
                        "speed_mode_toggle",
                        "自动",
                        "手动",
                        state.config.speed_auto,
                        22.0,
                        p,
                    );
                    if auto_r.clicked() {
                        actions.push(Message::SetSpeedAuto(true));
                    }
                    if manual_r.clicked() {
                        actions.push(Message::SetSpeedAuto(false));
                    }

                    pill_badge(ui, &stance, p.accent_text, p.accent_soft);

                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("求稳").size(10.5).color(p.text_muted),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );

                    let mut u_val = (effective_u * 50.0).round() / 50.0;
                    let slider_w = (inner_w - 310.0).clamp(62.0, 108.0);
                    let slider_tip = if state.config.speed_auto {
                        "当前由 AI 根据满品率自动调节；拖动滑块可切换为手动"
                    } else {
                        "向左更求稳、向右更省步"
                    };
                    let slider_resp = flat_slider(
                        ui,
                        "live_speed_slider",
                        &mut u_val,
                        0.0..=1.0,
                        0.02,
                        slider_w,
                        state.config.speed_auto,
                        p,
                    )
                    .on_hover_text(slider_tip);
                    if slider_resp.changed() {
                        actions.push(Message::SetSpeedManualU(u_val));
                    }

                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("省步").size(10.5).color(p.text_muted),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );

                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!("步数权重 {rate_pct:.2}%"))
                                .size(11.0)
                                .monospace()
                                .color(p.text_muted),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    )
                    .on_hover_text("每多走 1 步愿意牺牲的满品率折算权重（越低越求稳，越高越省步）");
                });
                ui.add_space(10.0);
            } else {
                ui.add_space(4.0);
            }

            // Row 3: Fixed-height Hero Decision Block (130px) + two crisp single-line alternatives (2x30px)
            let hero_inner_h = 130.0_f32;
            let alt_row_h = 30.0_f32;

            if state.live.is_crafting && !state.live.recipe_identified {
                alt_frame(p)
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.set_min_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.set_max_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.vertical_centered(|ui| {
                            ui.add_space(32.0);
                            ui.label(
                                egui::RichText::new("正在识别当前配方…")
                                    .size(15.0)
                                    .strong()
                                    .color(p.accent_text),
                            );
                            ui.add_space(5.0);
                            ui.label(
                                egui::RichText::new("等待进展 / 品质 / 耐久读取稳定")
                                    .size(12.0)
                                    .color(p.text_muted),
                            );
                            ui.add_space(3.0);
                            ui.label(
                                egui::RichText::new("参数确认后自动开始求解")
                                    .size(11.5)
                                    .color(p.text_muted),
                            );
                        });
                    });
                ui.add_space(6.0);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 2, p);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 3, p);
            } else if state.live.is_settling {
                alt_frame(p)
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.set_min_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.set_max_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.vertical_centered(|ui| {
                            ui.add_space(38.0);
                            ui.label(
                                egui::RichText::new("技能结算中，等待下一工次…")
                                    .size(15.0)
                                    .strong()
                                    .color(p.winrate),
                            );
                            ui.add_space(4.0);
                            let resp = ui.label(
                                egui::RichText::new("已暂停高亮推荐，避免施法动画期误按")
                                    .size(12.0)
                                    .color(p.text_muted),
                            );
                            if let Some(ref raw_detail) = state.live.settling_detail {
                                resp.on_hover_text(raw_detail);
                            }
                        });
                    });
                ui.add_space(6.0);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 2, p);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 3, p);
            } else if let Some(top1) = state.live.top1() {
                let hero_border = if state.live.low_winrate_warning.is_some() {
                    p.danger
                } else if top1.missing_from_hotbar {
                    p.warning_border
                } else if state.live.in_deterministic_kill_zone {
                    p.progress
                } else {
                    p.border_strong
                };
                egui::Frame::new()
                    .fill(p.surface_alt)
                    .stroke(egui::Stroke::new(1.0_f32, hero_border))
                    .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        let hw = (inner_w - 24.0).max(160.0);
                        ui.set_min_size(egui::vec2(hw, hero_inner_h));
                        ui.set_max_size(egui::vec2(hw, hero_inner_h));

                        // Top-1 Skill Name + Keycap (or high-contrast Missing-from-Hotbar pill) + Reason Tag
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&top1.name_cn)
                                        .size(20.0)
                                        .strong()
                                        .color(p.text),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                            if let Some(ref kb) = top1.keybind {
                                let kc = keycap_badge(ui, kb, p, true);
                                if kb.starts_with('栏') {
                                    kc.on_hover_text(format!("{kb}（未绑键盘快捷键，可点击施放）"));
                                }
                            } else if top1.missing_from_hotbar {
                                missing_hotbar_badge(ui, p, true);
                            }
                            let (tag_fg, tag_bg) = if state.live.in_deterministic_kill_zone {
                                (p.progress, p.progress_soft)
                            } else {
                                (p.accent_text, p.accent_soft)
                            };
                            pill_badge(ui, &top1.reason_tag, tag_fg, tag_bg);
                        });

                        if top1.missing_from_hotbar {
                            ui.add_space(4.0);
                            egui::Frame::new()
                                .fill(p.warning_bg)
                                .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
                                .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_PILL))
                                .inner_margin(egui::Margin::symmetric(8, 2))
                                .show(ui, |ui| {
                                    ui.set_width((hw - 16.0).max(120.0));
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(format!(
                                                "⚠ 「{}」未在当前职业快捷栏找到，拖入快捷栏后会自动热更新键位",
                                                top1.name_cn
                                            ))
                                            .size(11.0)
                                            .strong()
                                            .color(p.warning_text),
                                        )
                                        .truncate(),
                                    );
                                });
                            ui.add_space(5.0);
                        } else {
                            ui.add_space(8.0);
                            let sep = ui
                                .allocate_exact_size(egui::vec2(hw, 1.0), egui::Sense::hover())
                                .0;
                            ui.painter().hline(
                                sep.x_range(),
                                sep.center().y,
                                egui::Stroke::new(1.0_f32, p.border),
                            );
                            ui.add_space(9.0);
                        }

                        // Borderless clean inline KPI metrics row (flat style, zero nested boxes)
                        let win_str = if state.live.in_deterministic_kill_zone {
                            "100% 稳斩".to_string()
                        } else {
                            format!("{:.1}%", top1.win_prob * 100.0)
                        };
                        let win_col = if state.live.in_deterministic_kill_zone {
                            p.progress
                        } else {
                            p.winrate
                        };
                        let qual_str = if state.live.quality.max > 0 {
                            format!("{} / {}", top1.expected_quality, state.live.quality.max)
                        } else {
                            "纯完工".to_string()
                        };
                        let comp_str = format!("{:.1}%", top1.completion_prob * 100.0);
                        let cost_str =
                            format!("CP {:+} 耐 {:+}", top1.delta_cp, top1.delta_durability);

                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(14.0, 6.0);
                            draw_kpi_block(ui, "满品率", &win_str, win_col, p);
                            draw_kpi_block(ui, "预估品质", &qual_str, p.quality, p);
                            draw_kpi_block(ui, "完工率", &comp_str, p.progress, p);
                            draw_kpi_block(ui, "消耗", &cost_str, p.text, p);
                            if caps.supports_expected_steps()
                                && let Some(rem) = top1
                                    .expected_remaining_steps
                                    .or(state.live.expected_remaining_steps)
                                    .filter(|s| s.is_finite() && *s >= 0.5)
                            {
                                draw_kpi_block(
                                    ui,
                                    "预计剩余",
                                    &format!("约 {:.0} 步", rem.round()),
                                    p.accent_text,
                                    p,
                                );
                            }
                        });
                    });

                ui.add_space(6.0);
                // Clean single-line #2 and #3 alternatives
                for idx in 0..2 {
                    if let Some(alt) = state.live.recommendations.get(idx + 1) {
                        draw_alt_row(
                            ui,
                            inner_w,
                            alt_row_h,
                            idx + 2,
                            alt,
                            caps.supports_expected_steps(),
                            p,
                        );
                    } else {
                        draw_empty_alt_row(ui, inner_w, alt_row_h, idx + 2, p);
                    }
                }
            } else if let Some(term) = state.live.terminal_outcome {
                let (hero_border, title_text, title_col, badge_text, badge_fg, badge_bg) =
                    if !term.completed {
                        (
                            p.danger,
                            "制作失败",
                            p.danger,
                            "耐久归零 · 炸炉",
                            p.danger,
                            p.danger_soft,
                        )
                    } else if term.pure_completion {
                        (
                            p.progress,
                            "制作完成",
                            p.progress,
                            "已完工",
                            p.progress,
                            p.progress_soft,
                        )
                    } else if term.reached_goal {
                        (
                            p.progress,
                            "制作完成",
                            p.progress,
                            "满品完工",
                            p.progress,
                            p.progress_soft,
                        )
                    } else if term.win_prob <= 0.001 {
                        (
                            p.danger,
                            "制作完成",
                            p.winrate,
                            "已完工 · 未达门槛",
                            p.danger,
                            p.danger_soft,
                        )
                    } else {
                        (
                            p.winrate,
                            "制作完成",
                            p.winrate,
                            "已完工",
                            p.winrate,
                            p.winrate_soft,
                        )
                    };
                egui::Frame::new()
                    .fill(p.surface_alt)
                    .stroke(egui::Stroke::new(1.0_f32, hero_border))
                    .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        let hw = (inner_w - 24.0).max(160.0);
                        ui.set_min_size(egui::vec2(hw, hero_inner_h));
                        ui.set_max_size(egui::vec2(hw, hero_inner_h));

                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(title_text)
                                        .size(20.0)
                                        .strong()
                                        .color(title_col),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                            pill_badge(ui, badge_text, badge_fg, badge_bg);
                        });

                        ui.add_space(8.0);
                        let sep = ui
                            .allocate_exact_size(egui::vec2(hw, 1.0), egui::Sense::hover())
                            .0;
                        ui.painter().hline(
                            sep.x_range(),
                            sep.center().y,
                            egui::Stroke::new(1.0_f32, p.border),
                        );
                        ui.add_space(9.0);

                        let win_str = format!("{:.1}%", (term.win_prob * 100.0).clamp(0.0, 100.0));
                        let prog_str = format!(
                            "{} / {}",
                            state.live.progress.current, state.live.progress.max
                        );
                        let qual_str = if state.live.quality.max > 0 {
                            format!("{} / {}", state.live.quality.current, state.live.quality.max)
                        } else {
                            "纯完工".to_string()
                        };
                        let step_str = format!("#{}", state.live.step);

                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 16.0;
                            draw_kpi_block(ui, "终局胜率", &win_str, title_col, p);
                            draw_kpi_block(ui, "最终品质", &qual_str, p.quality, p);
                            draw_kpi_block(
                                ui,
                                "最终进展",
                                &prog_str,
                                if term.completed { p.progress } else { p.danger },
                                p,
                            );
                            draw_kpi_block(ui, "总工次", &step_str, p.text, p);
                        });
                    });

                ui.add_space(6.0);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 2, p);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 3, p);
            } else {
                // Clean true-idle Hero box (exact same fixed height, ZERO fake recommendations)
                alt_frame(p)
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.set_min_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.set_max_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.vertical_centered(|ui| {
                            ui.add_space(32.0);
                            let headline = if state.live.window_connected {
                                "等待进入制作界面…"
                            } else if state.live.monitoring {
                                "等待 FF14 游戏窗口…"
                            } else {
                                "监控已暂停"
                            };
                            ui.label(
                                egui::RichText::new(headline)
                                    .size(15.0)
                                    .strong()
                                    .color(p.text_secondary),
                            );
                            ui.add_space(5.0);
                            ui.label(
                                egui::RichText::new(&state.live.window_status_text)
                                    .size(12.0)
                                    .color(p.text_muted),
                            );
                            if state.live.window_connected {
                                ui.add_space(3.0);
                                ui.label(
                                    egui::RichText::new("打开制作窗口即自动开始推荐")
                                        .size(11.5)
                                        .color(p.text_muted),
                                );
                            }
                        });
                    });
                ui.add_space(6.0);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 2, p);
                draw_empty_alt_row(ui, inner_w, alt_row_h, 3, p);
            }
        });
}

fn draw_alt_row(
    ui: &mut egui::Ui,
    row_w: f32,
    row_h: f32,
    rank: usize,
    alt: &crate::state::RecommendationView,
    show_steps: bool,
    p: Palette,
) {
    ui.allocate_ui_with_layout(
        egui::vec2(row_w, row_h),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 7.0;
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("#{rank}"))
                        .size(11.5)
                        .monospace()
                        .color(p.text_muted),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            ui.add(
                egui::Label::new(
                    egui::RichText::new(&alt.name_cn)
                        .size(12.5)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            if let Some(ref kb) = alt.keybind {
                keycap_badge(ui, kb, p, false);
            } else if alt.missing_from_hotbar {
                missing_hotbar_badge(ui, p, false);
            }
            ui.add(
                egui::Label::new(
                    egui::RichText::new(&alt.reason_tag)
                        .size(11.5)
                        .color(p.text_muted),
                )
                .truncate(),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let metric = if alt.visits == 0 {
                    if let Some(prior) = alt.policy_prior.filter(|p| p.is_finite() && *p >= 0.0) {
                        format!(
                            "先验 {:.0}% · 未展开 · CP {:+} 耐 {:+}",
                            (prior * 100.0).clamp(0.0, 100.0),
                            alt.delta_cp,
                            alt.delta_durability
                        )
                    } else {
                        format!(
                            "未展开 · CP {:+} 耐 {:+}",
                            alt.delta_cp, alt.delta_durability
                        )
                    }
                } else {
                    let steps_part = if show_steps {
                        alt.expected_remaining_steps
                            .filter(|s| s.is_finite() && *s >= 0.5)
                            .map(|s| format!(" · 约{:.0}步", s.round()))
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };
                    format!(
                        "满品 {:.0}% · 均品 {} · CP {:+} 耐 {:+}{steps_part}",
                        alt.win_prob * 100.0,
                        alt.expected_quality,
                        alt.delta_cp,
                        alt.delta_durability
                    )
                };
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(metric)
                            .size(11.0)
                            .monospace()
                            .color(p.text_muted),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );
            });
        },
    );
}

fn draw_empty_alt_row(ui: &mut egui::Ui, row_w: f32, row_h: f32, rank: usize, p: Palette) {
    ui.allocate_ui_with_layout(
        egui::vec2(row_w, row_h),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 7.0;
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("#{rank}"))
                        .size(11.5)
                        .monospace()
                        .color(p.text_muted),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            ui.add(
                egui::Label::new(egui::RichText::new("—").size(11.5).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
        },
    );
}

fn telemetry_chart_card(
    ui: &mut egui::Ui,
    state: &AppState,
    chart_height: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("进展 · 品质 · 胜率走势")
                            .size(13.5)
                            .strong()
                            .color(p.text),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if state.live_points.is_empty() {
                        let _ = disabled_button(ui, "清空", p);
                    } else if state.confirm_clear_chart_at.is_some() {
                        if secondary_button(ui, "取消", p).clicked() {
                            actions.push(Message::CancelClearChart);
                        }
                        if danger_button(ui, "确认清空本炉？", p).clicked() {
                            actions.push(Message::ClearChart);
                        }
                    } else if secondary_button(ui, "清空", p).clicked() {
                        actions.push(Message::RequestClearChart);
                    }

                    // Unified 5-curve legend bar: 2 toggleable auxiliary chips + 3 primary color-dot capsules
                    let show_cp = state.config.chart_show_cp;
                    if legend_toggle_chip(ui, "CP%", p.chart_cp, show_cp, p)
                        .on_hover_text("切换显示制作力 (CP%) 辅助曲线")
                        .clicked()
                    {
                        actions.push(Message::ToggleChartCp(!show_cp));
                    }
                    let show_dur = state.config.chart_show_durability;
                    if legend_toggle_chip(ui, "耐久%", p.chart_durability, show_dur, p)
                        .on_hover_text("切换显示耐久 (%) 辅助曲线")
                        .clicked()
                    {
                        actions.push(Message::ToggleChartDurability(!show_dur));
                    }
                    dot_badge(ui, "胜率", p.chart_winrate, p.winrate, p.winrate_soft);
                    dot_badge(ui, "品质", p.quality, p.quality, p.quality_soft);
                    dot_badge(ui, "进展", p.progress, p.progress, p.progress_soft);
                });
            });

            ui.add_space(8.0);

            let _ = draw_telemetry_chart(
                ui,
                &state.live_points,
                state.config.chart_show_durability,
                state.config.chart_show_cp,
                chart_height,
                None,
                p,
            );

            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("胜率折线上的圆点颜色代表当步球色，悬停任意工次可查看详情")
                    .size(11.0)
                    .color(p.text_muted),
            );
        });
}

fn history_replay_detail_view(
    ui: &mut egui::Ui,
    state: &mut AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let replay_icon_id = if let Some(ref rec) = state.selected_replay_record {
        resolve_recipe_icon_id(rec.recipe_id, &rec.recipe_name)
    } else if let Some(ref sum) = state.selected_replay_summary {
        resolve_recipe_icon_id(sum.recipe_id, &sum.recipe_name)
    } else {
        None
    };
    let summary = state.selected_replay_summary.clone();
    let record = state.selected_replay_record.clone();

    // 1. Clean flat replay summary header card (zero nested boxes)
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());

            let (
                recipe_name,
                outcome,
                reached_full,
                total_steps,
                final_prog,
                max_prog,
                final_qual,
                max_qual,
                started_at,
            ) = if let Some(ref rec) = record {
                let reached_full = rec.outcome == HistoryOutcome::Completed
                    && (rec.max_quality == 0
                        || rec.final_quality >= rec.target_quality.unwrap_or(rec.max_quality));
                (
                    rec.recipe_name.as_str(),
                    rec.outcome,
                    reached_full,
                    rec.total_steps,
                    rec.final_progress,
                    rec.max_progress,
                    rec.final_quality,
                    rec.max_quality,
                    rec.started_at,
                )
            } else if let Some(ref sum) = summary {
                (
                    sum.recipe_name.as_str(),
                    sum.outcome,
                    sum.reached_full_quality(),
                    sum.total_steps,
                    0,
                    0,
                    sum.final_quality,
                    sum.max_quality,
                    sum.started_at,
                )
            } else {
                (
                    "未选择历史炉次",
                    HistoryOutcome::Aborted,
                    false,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            };

            let (badge_txt, badge_fg, badge_bg) = match outcome {
                HistoryOutcome::Completed if reached_full => ("满品", p.progress, p.progress_soft),
                HistoryOutcome::Completed => ("完工", p.winrate, p.winrate_soft),
                HistoryOutcome::Broken => ("炸炉", p.danger, p.danger_soft),
                HistoryOutcome::InProgress => ("制作中", p.accent_text, p.accent_soft),
                HistoryOutcome::Aborted => ("中断", p.text_muted, p.surface_alt),
            };

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                draw_item_icon(ui, &mut state.icon_cache, replay_icon_id, 26.0, p);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(recipe_name)
                            .size(16.5)
                            .strong()
                            .color(p.text),
                    )
                    .truncate(),
                );
                pill_badge(ui, badge_txt, badge_fg, badge_bg);
                if let Some(ref rec) = record {
                    if rec.is_expert {
                        pill_badge(ui, "高难配方", p.text_muted, p.surface_alt);
                    } else if rec.is_collectable {
                        pill_badge(ui, "收藏品", p.text_muted, p.surface_alt);
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if secondary_button(ui, "返回当前实时", p)
                        .on_hover_text("返回实时助手 (Esc)")
                        .clicked()
                    {
                        actions.push(Message::SelectLiveSession);
                    }
                    if let Some(ref sel_id) = state.selected_replay_id {
                        if state.confirm_delete_replay_at.is_some() {
                            if secondary_button(ui, "取消", p).clicked() {
                                actions.push(Message::CancelDeleteReplaySession);
                            }
                            if danger_button(ui, "确认删除？", p).clicked() {
                                actions.push(Message::DeleteReplaySession(sel_id.clone()));
                            }
                        } else if danger_outline_button(ui, "删除", p).clicked() {
                            actions.push(Message::RequestDeleteReplaySession);
                        }
                        if secondary_button(ui, "导出 JSON", p).clicked() {
                            actions.push(Message::ExportReplaySession(sel_id.clone()));
                        }
                    }
                });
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

            let time_str = if started_at > 0 {
                format_history_timestamp(started_at)
            } else {
                "—".to_string()
            };
            let steps_str = format!("{total_steps} 步");
            let prog_str = if max_prog > 0 {
                format!("{final_prog} / {max_prog}")
            } else {
                "—".to_string()
            };
            let qual_str = if max_qual > 0 {
                format!("{final_qual} / {max_qual}")
            } else {
                "纯完工".to_string()
            };
            let final_win_str = state
                .replay_points
                .last()
                .map(|pt| format!("{:.1}%", pt.winrate_pct))
                .unwrap_or_else(|| "—".to_string());
            let prog_col = if outcome == HistoryOutcome::Broken {
                p.danger
            } else {
                p.progress
            };

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(22.0, 8.0);
                draw_kpi_block(ui, "时间", &time_str, p.text_secondary, p);
                draw_kpi_block(ui, "总步数", &steps_str, p.text, p);
                draw_kpi_block(ui, "最终进展", &prog_str, prog_col, p);
                draw_kpi_block(ui, "最终品质", &qual_str, p.quality, p);
                draw_kpi_block(ui, "终局胜率", &final_win_str, badge_fg, p);
            });

            if let Some(ref rec) = record {
                let job_name = DoHJob::ALL
                    .iter()
                    .find(|j| j.class_job_id() == rec.job_id)
                    .map(|j| j.full_name_cn())
                    .unwrap_or("生产职业");
                ui.add_space(9.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!(
                            "{} Lv.{} · 作业 {} · 加工 {} · CP {} · AI 模型 {}",
                            job_name,
                            rec.job_level,
                            rec.craftsmanship,
                            rec.control,
                            rec.cp,
                            rec.model_id,
                        ))
                        .size(11.5)
                        .monospace()
                        .color(p.text_muted),
                    )
                    .truncate(),
                )
                .on_hover_text(format!("底层求解引擎：{}", rec.engine));
                if let Some(comp_summary) = rec.completeness().detail_summary_cn() {
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(comp_summary)
                                .size(11.2)
                                .color(p.text_muted),
                        )
                        .truncate(),
                    );
                }
            }
        });

    ui.add_space(10.0);

    // 2. Clean replay trajectory chart card with unified 5-curve legend bar & bidirectional table hover
    let mut chart_hovered: Option<usize> = None;
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("复盘走势 · 进展 / 品质 / 胜率 / 球色轨迹")
                            .size(13.5)
                            .strong()
                            .color(p.text),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );

                if let Some(ref rec) = record
                    && rec.total_steps >= 3
                    && state.replay_points.len() <= 2
                {
                    pill_badge(
                        ui,
                        &format!("仅记录首尾 ({}/{}步)", state.replay_points.len(), rec.total_steps),
                        p.winrate,
                        p.winrate_soft,
                    )
                    .on_hover_text(
                        "该历史记录仅包含少量首尾采样点，无法还原中间步骤；新录制的制作会逐工次绘制完整折线",
                    );
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let show_cp = state.config.chart_show_cp;
                    if legend_toggle_chip(ui, "CP%", p.chart_cp, show_cp, p)
                        .on_hover_text("切换显示制作力 (CP%) 辅助曲线")
                        .clicked()
                    {
                        actions.push(Message::ToggleChartCp(!show_cp));
                    }
                    let show_dur = state.config.chart_show_durability;
                    if legend_toggle_chip(ui, "耐久%", p.chart_durability, show_dur, p)
                        .on_hover_text("切换显示耐久 (%) 辅助曲线")
                        .clicked()
                    {
                        actions.push(Message::ToggleChartDurability(!show_dur));
                    }
                    dot_badge(ui, "胜率", p.chart_winrate, p.winrate, p.winrate_soft);
                    dot_badge(ui, "品质", p.quality, p.quality, p.quality_soft);
                    dot_badge(ui, "进展", p.progress, p.progress, p.progress_soft);
                });
            });

            ui.add_space(8.0);

            chart_hovered = draw_telemetry_chart(
                ui,
                &state.replay_points,
                state.config.chart_show_durability,
                state.config.chart_show_cp,
                238.0,
                state.hovered_replay_step,
                p,
            );

            ui.add_space(5.0);
            ui.label(
                egui::RichText::new("胜率折线上的圆点颜色代表当步球色 · 悬停折线或下方步骤明细表可双向联动高亮")
                    .size(11.0)
                    .color(p.text_muted),
            );
        });

    // 3. Compact Step Detail Timeline Table (P1-12)
    let mut table_hovered: Option<usize> = None;
    if let Some(ref rec) = record
        && !rec.steps.is_empty()
    {
        let decision_count = rec.steps.iter().filter(|s| !s.is_terminal).count();
        let has_terminal_row = rec.steps.iter().any(|s| s.is_terminal);
        let goal_q = rec
            .target_quality
            .filter(|&q| q > 0)
            .unwrap_or(rec.max_quality);
        ui.add_space(10.0);
        card_frame(p)
            .inner_margin(egui::Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("步骤明细表")
                                .size(13.5)
                                .strong()
                                .color(p.text),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    ui.add_space(6.0);
                    let count_label = if has_terminal_row {
                        format!("共 {decision_count} 步决策 + 终局")
                    } else {
                        format!("共 {decision_count} 步决策")
                    };
                    ui.label(
                        egui::RichText::new(count_label)
                            .size(11.5)
                            .color(p.text_muted),
                    );
                });
                ui.add_space(6.0);

                let table_w = ui.available_width();
                let mut prev_prog: u32 = 0;
                let mut prev_qual: u32 = 0;
                egui::Grid::new("replay_step_timeline_grid")
                    .num_columns(8)
                    .min_col_width(((table_w - 84.0) / 8.0).clamp(44.0, 108.0))
                    .spacing([11.0, 5.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for hdr in [
                            "步骤",
                            "工次",
                            "球色",
                            "释放技能",
                            "进展",
                            "品质",
                            "耐久 / CP",
                            "满品率",
                        ] {
                            ui.label(
                                egui::RichText::new(hdr)
                                    .size(11.0)
                                    .strong()
                                    .color(p.text_muted),
                            );
                        }
                        ui.end_row();

                        for (idx, step) in rec.steps.iter().enumerate() {
                            let d_prog = step.progress as i64 - prev_prog as i64;
                            let d_qual = step.quality as i64 - prev_qual as i64;
                            prev_prog = step.progress;
                            prev_qual = step.quality;

                            let is_hl = state.hovered_replay_step == Some(idx)
                                || chart_hovered == Some(idx);
                            let row_col = if is_hl { p.accent_text } else { p.text };

                            // Column 1: Monotonic sequence (`1, 2, 3...` or `终局`)
                            let seq_text = if step.is_terminal {
                                "终局".to_string()
                            } else {
                                format!("{}", step.effective_seq(idx))
                            };
                            let seq_resp = ui.add(
                                egui::Label::new(
                                    egui::RichText::new(seq_text).size(11.2).monospace().color(
                                        if step.is_terminal {
                                            p.text_secondary
                                        } else {
                                            p.text_muted
                                        },
                                    ),
                                )
                                .sense(egui::Sense::hover()),
                            );
                            if seq_resp.hovered() {
                                table_hovered = Some(idx);
                            }

                            // Column 2: In-game panel `craft_step` (`#1, #1, #2...`)
                            let step_resp = ui.add(
                                egui::Label::new(
                                    egui::RichText::new(format!("#{}", step.step))
                                        .size(11.5)
                                        .monospace()
                                        .strong()
                                        .color(row_col),
                                )
                                .sense(egui::Sense::hover()),
                            );
                            if step_resp.hovered() {
                                table_hovered = Some(idx);
                            }

                            // Column 3: Condition orb
                            let cond_resp = ui
                                .horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    let (dot_r, _) = ui.allocate_exact_size(
                                        egui::vec2(8.0, 8.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().circle_filled(
                                        dot_r.center(),
                                        3.6,
                                        condition_dot_color(step.condition),
                                    );
                                    ui.label(
                                        egui::RichText::new(condition_label_cn(step.condition))
                                            .size(11.5)
                                            .color(row_col),
                                    );
                                })
                                .response;
                            if cond_resp.hovered() {
                                table_hovered = Some(idx);
                            }

                            // Column 4: Honest 3-level confidence action display or standalone terminal badge
                            let rec_top1 = step.top3.first().map(|a| a.action.name_cn());
                            let act_resp = if step.is_terminal {
                                let (t_txt, t_fg, t_bg) = match rec.outcome {
                                    HistoryOutcome::Broken => ("炸炉", p.danger, p.danger_soft),
                                    HistoryOutcome::Completed
                                        if goal_q > 0 && step.quality >= goal_q =>
                                    {
                                        ("满品", p.progress, p.progress_soft)
                                    }
                                    HistoryOutcome::Completed => {
                                        ("完工", p.winrate, p.winrate_soft)
                                    }
                                    HistoryOutcome::Aborted => {
                                        ("中断", p.text_muted, p.surface_alt)
                                    }
                                    HistoryOutcome::InProgress => {
                                        ("终局", p.accent_text, p.accent_soft)
                                    }
                                };
                                let r = pill_badge(ui, t_txt, t_fg, t_bg);
                                if step.terminal_inferred {
                                    r.on_hover_text("终局由按键信号 + 关窗推断")
                                } else {
                                    r
                                }
                            } else {
                                match (step.inferred_action, step.inferred_action_confidence) {
                                    (Some(act), Some(telemetry::ActionConfidence::Guessed)) => {
                                        let label = format!("{}?", act.name_cn());
                                        let tip = match rec_top1 {
                                            Some(top) => format!(
                                                "低置信度推断：{}\n当时推荐：{}",
                                                act.name_cn(),
                                                top
                                            ),
                                            None => format!("低置信度推断：{}", act.name_cn()),
                                        };
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(label)
                                                    .size(11.8)
                                                    .strong()
                                                    .color(p.winrate),
                                            )
                                            .sense(egui::Sense::hover()),
                                        )
                                        .on_hover_text(tip)
                                    }
                                    (Some(act), _) => {
                                        let r = ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(act.name_cn())
                                                    .size(11.8)
                                                    .strong()
                                                    .color(row_col),
                                            )
                                            .sense(egui::Sense::hover()),
                                        );
                                        if let Some(top) = rec_top1 {
                                            r.on_hover_text(format!("当时推荐：{top}"))
                                        } else {
                                            r
                                        }
                                    }
                                    (None, _) => {
                                        let tip = match rec_top1 {
                                            Some(top) => {
                                                format!("未推断实按技能\n当时推荐：{top}")
                                            }
                                            None => "未推断实按技能".to_string(),
                                        };
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new("—")
                                                    .size(11.8)
                                                    .color(p.text_muted),
                                            )
                                            .sense(egui::Sense::hover()),
                                        )
                                        .on_hover_text(tip)
                                    }
                                }
                            };
                            if act_resp.hovered() {
                                table_hovered = Some(idx);
                            }

                            let prog_txt = if d_prog > 0 {
                                format!("{} (+{d_prog})", step.progress)
                            } else {
                                format!("{}", step.progress)
                            };
                            let p_resp = ui.add(
                                egui::Label::new(
                                    egui::RichText::new(prog_txt).size(11.2).monospace().color(
                                        if d_prog > 0 {
                                            p.progress
                                        } else {
                                            p.text_secondary
                                        },
                                    ),
                                )
                                .sense(egui::Sense::hover()),
                            );
                            if p_resp.hovered() {
                                table_hovered = Some(idx);
                            }

                            let qual_txt = if d_qual > 0 {
                                format!("{} (+{d_qual})", step.quality)
                            } else {
                                format!("{}", step.quality)
                            };
                            let q_resp = ui.add(
                                egui::Label::new(
                                    egui::RichText::new(qual_txt).size(11.2).monospace().color(
                                        if d_qual > 0 {
                                            p.quality
                                        } else {
                                            p.text_secondary
                                        },
                                    ),
                                )
                                .sense(egui::Sense::hover()),
                            );
                            if q_resp.hovered() {
                                table_hovered = Some(idx);
                            }

                            let dur_col = if step.durability == 0 {
                                p.danger
                            } else {
                                p.text_secondary
                            };
                            let res_resp = ui.add(
                                egui::Label::new(
                                    egui::RichText::new(format!(
                                        "{}/{} · {}",
                                        step.durability, rec.max_durability, step.cp
                                    ))
                                    .size(11.2)
                                    .monospace()
                                    .color(dur_col),
                                )
                                .sense(egui::Sense::hover()),
                            );
                            if res_resp.hovered() {
                                table_hovered = Some(idx);
                            }

                            let win_txt = step
                                .effective_winrate()
                                .map(|w| format!("{:.1}%", (w * 100.0).clamp(0.0, 100.0)))
                                .unwrap_or_else(|| "—".to_string());
                            let w_resp = ui.add(
                                egui::Label::new(
                                    egui::RichText::new(win_txt)
                                        .size(11.2)
                                        .monospace()
                                        .color(p.winrate),
                                )
                                .sense(egui::Sense::hover()),
                            );
                            if w_resp.hovered() {
                                table_hovered = Some(idx);
                            }
                            ui.end_row();
                        }
                    });
                let _ = table_w;
            });
    }
    state.hovered_replay_step = table_hovered.or(chart_hovered);
}

/// Compact crafter stats partition embedded cleanly at the bottom of `craft_status_left_card`.
fn crafter_stats_embedded_footer(
    ui: &mut egui::Ui,
    state: &AppState,
    inner_w: f32,
    card_start_y: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let job = state.config.selected_job;
    let prof = state.effective_profile();
    let is_override = state.is_manual_stats_override();
    let is_editing = state.stats_editing;
    let is_synced = state.config.synced_jobs.contains(&job);
    let sync_pulse = state.stats_sync_flash_at.is_some_and(|(j, _)| j == job);

    // Push footer cleanly to the bottom of UPPER_CARD_INNER_H without overflowing or overlapping
    let est_footer_h = if is_editing { 96.0 } else { 64.0 };
    let used_h = (ui.cursor().min.y - card_start_y).max(0.0);
    let spacer = (UPPER_CARD_INNER_H - used_h - est_footer_h).max(10.0);
    ui.add_space(spacer);

    let sep = ui
        .allocate_exact_size(egui::vec2(inner_w, 1.0), egui::Sense::hover())
        .0;
    ui.painter().hline(
        sep.x_range(),
        sep.center().y,
        egui::Stroke::new(1.0_f32, p.border),
    );
    ui.add_space(7.0);

    if !is_editing {
        // Top line of footer: Interactive 8-DoH-Job selector + Red-orb / Specialist toggles + 修正/恢复
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(5.0, 4.0);
            let mut selected_job = job;
            egui::ComboBox::from_id_salt("live_doh_job_selector")
                .width(104.0)
                .selected_text(
                    egui::RichText::new(format!("{} Lv.{}", job.full_name_cn(), prof.level))
                        .size(12.2)
                        .strong()
                        .color(p.text),
                )
                .show_ui(ui, |ui| {
                    for j in DoHJob::ALL {
                        ui.selectable_value(&mut selected_job, j, j.full_name_cn());
                    }
                });
            if selected_job != job {
                actions.push(Message::SelectJob(selected_job));
            }

            if is_override {
                pill_badge(ui, "手动修正", p.winrate, p.winrate_soft);
            }

            if state.is_splendorous_auto_detected() {
                pill_badge(ui, "1.75x 自动", p.progress, p.progress_soft).on_hover_text(
                    "已在高品质 (Good) 加工残差中自动检出辉煌/宇宙肝武主手 1.75 倍品质加成并参与求解",
                );
            } else {
                let splendorous = prof.splendorous_good_bonus;
                if toggle_switch(ui, "live_splendorous_toggle", splendorous, "1.75x 肝武", p)
                    .on_hover_text("装备辉煌/宇宙肝武主手时开启（高品质球品质提升 1.75 倍）")
                    .clicked()
                {
                    actions.push(Message::ToggleSplendorous(!splendorous));
                }
            }

            let specialist = state.active_profile().is_specialist();
            if toggle_switch(ui, "live_specialist_toggle", specialist, "专家技", p)
                .on_hover_text(
                    "当前职业是否装备专家证（开启后允许推荐专心致志 / 快速改革 / 慎重观察）",
                )
                .clicked()
            {
                actions.push(Message::ToggleSpecialist(!specialist));
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if is_override {
                    if chip_button(ui, "恢复自动", p.surface, p.border, p.text_secondary, false)
                        .on_hover_text("清空当前职业手动修正，恢复后台自动同步三围")
                        .clicked()
                    {
                        actions.push(Message::ResetManualStatsOverride);
                    }
                    if chip_button(ui, "编辑", p.surface, p.border, p.text_secondary, false)
                        .clicked()
                    {
                        actions.push(Message::EnterManualStatsOverride);
                    }
                } else if chip_button(ui, "修正", p.surface, p.border, p.text_secondary, false)
                    .on_hover_text("开启当前职业的独立手动三围修正（不会覆盖后台自动同步记录）")
                    .clicked()
                {
                    actions.push(Message::EnterManualStatsOverride);
                }
            });
        });

        ui.add_space(4.0);

        // Bottom line: numeric stats + sync status hint/pulse + optional subtle live capture latency
        // Reserve explicit space for right-aligned latency so it can never overlap the left stats/sync hint.
        let stats_tip = state
            .stats_sync_status
            .as_deref()
            .unwrap_or("游戏中按 C 打开角色属性页可自动同步当前职业三围");
        let live_ms = state
            .live
            .is_crafting
            .then_some(state.live.capture_ms)
            .flatten();
        let ms_text = live_ms.map(|ms| format!("{ms:.1}ms"));
        let ms_reserve = ms_text
            .as_ref()
            .map(|txt| {
                let w = ui.fonts_mut(|f| {
                    f.layout_no_wrap(txt.clone(), egui::FontId::monospace(10.5), p.text_muted)
                        .size()
                        .x
                });
                w + 10.0
            })
            .unwrap_or(0.0);
        let left_w = (inner_w - ms_reserve).max(120.0);

        ui.allocate_ui_with_layout(
            egui::vec2(inner_w, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(left_w, 18.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!(
                                    "作业 {} · 加工 {} · CP {}",
                                    prof.craftsmanship, prof.control, prof.cp
                                ))
                                .size(11.5)
                                .monospace()
                                .color(p.text_secondary),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        )
                        .on_hover_text(stats_tip);

                        if sync_pulse {
                            pill_badge(ui, "✓ 已同步", p.progress, p.progress_soft)
                                .on_hover_text("已同步最新三围");
                        } else if !is_synced && !is_override && !state.sim_mode {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new("未同步 · 按 C 同步")
                                        .size(10.8)
                                        .color(p.winrate),
                                )
                                .truncate(),
                            )
                            .on_hover_text(stats_tip);
                        }
                    },
                );

                if let Some(txt) = ms_text {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(txt)
                                    .size(10.5)
                                    .monospace()
                                    .color(p.text_muted),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        )
                        .on_hover_text(format!(
                            "{}\n抓帧后端: {} · 缓冲缩放: {:.2}x",
                            state.live.window_status_text,
                            state.live.capture_backend_label,
                            state.live.buffer_to_game_scale
                        ));
                    });
                }
            },
        );
    } else {
        // Inline editing mode: header + validated numeric fields + Enter/Esc actions
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(job.full_name_cn())
                        .size(12.5)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            pill_badge(ui, "手动修正", p.winrate, p.winrate_soft);

            let splendorous = prof.splendorous_good_bonus;
            if toggle_switch(
                ui,
                "override_splendorous_toggle",
                splendorous,
                "1.75x 肝武",
                p,
            )
            .clicked()
            {
                actions.push(Message::ToggleSplendorous(!splendorous));
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if chip_button(ui, "重置", p.surface, p.border, p.text_secondary, false)
                    .on_hover_text("清空手动修正，立即恢复后台自动同步三围")
                    .clicked()
                {
                    actions.push(Message::ResetManualStatsOverride);
                }
                if chip_button(ui, "取消", p.surface, p.border, p.text_secondary, false)
                    .on_hover_text("收起编辑 (Esc)")
                    .clicked()
                {
                    actions.push(Message::CancelManualStatsEdit);
                }
                if chip_button(
                    ui,
                    "完成",
                    p.accent_solid,
                    p.accent_solid,
                    egui::Color32::WHITE,
                    false,
                )
                .on_hover_text("应用并收起 (Enter)")
                .clicked()
                {
                    actions.push(Message::ApplyManualStatsEdit);
                }
            });
        });

        ui.add_space(5.0);

        let lv_ok = state
            .stats_level_input
            .trim()
            .parse::<u8>()
            .is_ok_and(|v| (1..=100).contains(&v));
        let craft_ok = state
            .stats_craft_input
            .trim()
            .parse::<u16>()
            .is_ok_and(|v| (100..=12000).contains(&v));
        let ctrl_ok = state
            .stats_control_input
            .trim()
            .parse::<u16>()
            .is_ok_and(|v| (100..=12000).contains(&v));
        let cp_ok = state
            .stats_cp_input
            .trim()
            .parse::<u16>()
            .is_ok_and(|v| (100..=2000).contains(&v));

        let mut submit_enter = false;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            ui.add(
                egui::Label::new(egui::RichText::new("Lv").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut lv = state.stats_level_input.clone();
            let lv_r = ui.add(
                egui::TextEdit::singleline(&mut lv)
                    .desired_width(30.0)
                    .text_color(if lv_ok { p.text } else { p.danger }),
            );
            if lv_r.changed() {
                actions.push(Message::UpdateStatLevel(lv));
            }
            if lv_r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                submit_enter = true;
            }

            ui.add(
                egui::Label::new(egui::RichText::new("作业").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut craft = state.stats_craft_input.clone();
            let cr_r = ui.add(
                egui::TextEdit::singleline(&mut craft)
                    .desired_width(46.0)
                    .text_color(if craft_ok { p.text } else { p.danger }),
            );
            if cr_r.changed() {
                actions.push(Message::UpdateStatCraftsmanship(craft));
            }
            if cr_r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                submit_enter = true;
            }

            ui.add(
                egui::Label::new(egui::RichText::new("加工").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut ctrl = state.stats_control_input.clone();
            let co_r = ui.add(
                egui::TextEdit::singleline(&mut ctrl)
                    .desired_width(46.0)
                    .text_color(if ctrl_ok { p.text } else { p.danger }),
            );
            if co_r.changed() {
                actions.push(Message::UpdateStatControl(ctrl));
            }
            if co_r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                submit_enter = true;
            }

            ui.add(
                egui::Label::new(egui::RichText::new("CP").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut cp = state.stats_cp_input.clone();
            let cp_r = ui.add(
                egui::TextEdit::singleline(&mut cp)
                    .desired_width(38.0)
                    .text_color(if cp_ok { p.text } else { p.danger }),
            );
            if cp_r.changed() {
                actions.push(Message::UpdateStatMaxCp(cp));
            }
            if cp_r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                submit_enter = true;
            }
        });
        if submit_enter {
            actions.push(Message::ApplyManualStatsEdit);
        }

        ui.add_space(4.0);
        if let Some(ref err) = state.stats_validation_error {
            ui.label(egui::RichText::new(err).size(10.8).color(p.danger));
        } else {
            let auto_p = state.config.active_profile();
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!(
                        "自动同步值：Lv.{} · 作业 {} / 加工 {} / CP {}（点重置可恢复）",
                        auto_p.level, auto_p.craftsmanship, auto_p.control, auto_p.cp
                    ))
                    .size(10.5)
                    .color(p.text_muted),
                )
                .truncate(),
            );
        }
    }
}
