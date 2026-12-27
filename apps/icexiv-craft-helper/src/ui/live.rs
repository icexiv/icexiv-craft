use craft_sim::DoHJob;
use eframe::egui;
use telemetry::HistoryOutcome;

use crate::chart::{ChartSourceMode, draw_telemetry_chart};
use crate::config::OverlayPresetMode;
use crate::icon_cache::{draw_item_icon, resolve_recipe_icon_id};
use crate::state::{AppState, Message, NavPage, format_history_timestamp};
use crate::theme::{
    Palette, alt_frame, card_frame, chip_button, condition_colors, condition_effect_cn,
    condition_label_cn, danger_button, danger_frame, disabled_button, dot_badge, draw_kpi_block,
    keycap_badge, metric_progress_bar, missing_hotbar_badge, pill_badge, primary_button,
    secondary_button, segmented_toggle_2, segmented_toggle_2_ex, toggle_switch,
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
    //    to fill the remaining vertical space (clean 2-tier layout with zero separate bottom bar).
    let chart_h = (ui.available_height() - 62.0).clamp(240.0, 340.0);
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
                    if let Some(term) = state.live.terminal_outcome {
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
                        actions.push(Message::Navigate(NavPage::Settings));
                    }

                    let badge_text = state.active_model.compact_badge();
                    let badge_w = ui.fonts_mut(|f| {
                        f.layout_no_wrap(
                            badge_text.clone(),
                            egui::FontId::monospace(11.5),
                            p.accent_text,
                        )
                        .size()
                        .x
                    });
                    let combo_w = (badge_w + 32.0).clamp(152.0, 232.0);
                    let model_options = state.local_compatible_models();
                    egui::ComboBox::from_id_salt("topbar_model_selector")
                        .width(combo_w)
                        .selected_text(
                            egui::RichText::new(&badge_text)
                                .size(11.5)
                                .monospace()
                                .color(p.accent_text),
                        )
                        .show_ui(ui, |ui| {
                            ui.set_min_width(240.0);
                            if model_options.is_empty() {
                                ui.label(
                                    egui::RichText::new("暂无本地已安装模型")
                                        .size(11.5)
                                        .color(p.text_muted),
                                );
                            } else {
                                for opt in &model_options {
                                    let is_active = opt.id == state.active_model.id;
                                    if ui.selectable_label(is_active, &opt.label).clicked()
                                        && !is_active
                                    {
                                        actions.push(Message::ActivateModel(opt.id.clone()));
                                    }
                                }
                            }
                            ui.separator();
                            if ui.selectable_label(false, "管理与下载模型…").clicked() {
                                actions.push(Message::Navigate(NavPage::Settings));
                            }
                        });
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
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    pill_badge(
                                        ui,
                                        &format!(".DAT {} 技能就绪", state.dat_mapped_skill_count),
                                        p.progress,
                                        p.progress_soft,
                                    );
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
                for buff in &state.live.active_buffs {
                    pill_badge(ui, buff, p.quality, p.quality_soft);
                }
                if !has_cosmic_sh && state.live.active_buffs.is_empty() {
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
                                        "{} · {:.1}ms · {} 次模拟",
                                        state.live.engine_badge,
                                        state.live.solve_elapsed_ms,
                                        state.live.simulations
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(telemetry)
                                                .size(11.5)
                                                .monospace()
                                                .color(p.text_muted),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    );
                                },
                            );
                        }
                    }
                },
            );

            ui.add_space(6.0);

            // Row 2: Strategy bar (capability-gated, adaptive width for narrow 960px windows)
            ui.allocate_ui_with_layout(
                egui::vec2(inner_w, 24.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                    if !caps.supports_step_penalty_slider() {
                        pill_badge(
                            ui,
                            &format!("ABI v{}", state.active_model.abi_version),
                            p.text_muted,
                            p.surface_alt,
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("当前模型不支持步数滑块")
                                    .size(11.5)
                                    .color(p.text_muted),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    } else {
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

                        let mut u_val = (effective_u * 50.0).round() / 50.0;
                        ui.spacing_mut().slider_width = (inner_w - 255.0).clamp(64.0, 108.0);
                        let slider_resp = ui.add(
                            egui::Slider::new(&mut u_val, 0.0..=1.0)
                                .step_by(0.02)
                                .show_value(false),
                        );
                        if slider_resp.changed()
                            && (slider_resp.dragged() || slider_resp.has_focus())
                        {
                            actions.push(Message::SetSpeedManualU(u_val));
                        }

                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!("{rate_pct:.2}%/步"))
                                    .size(11.5)
                                    .monospace()
                                    .color(p.text_muted),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    }
                },
            );

            ui.add_space(10.0);

            // Row 3: Fixed-height Hero Decision Block (130px) + two crisp single-line alternatives (2x30px)
            let hero_inner_h = 130.0_f32;
            let alt_row_h = 30.0_f32;

            if state.live.is_settling {
                alt_frame(p)
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.set_min_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.set_max_size(egui::vec2((inner_w - 28.0).max(160.0), hero_inner_h));
                        ui.vertical_centered(|ui| {
                            ui.add_space(38.0);
                            ui.label(
                                egui::RichText::new("结算中，等待新工次…")
                                    .size(15.0)
                                    .strong()
                                    .color(p.winrate),
                            );
                            ui.add_space(4.0);
                            let detail = state
                                .live
                                .settling_detail
                                .as_deref()
                                .unwrap_or("已暂停高亮推荐，避免施法动画期误按");
                            ui.label(egui::RichText::new(detail).size(12.0).color(p.text_muted));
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
                                keycap_badge(ui, kb, p, true);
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
                            ui.add_space(38.0);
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
                let steps_part = if show_steps {
                    alt.expected_remaining_steps
                        .filter(|s| s.is_finite() && *s >= 0.5)
                        .map(|s| format!(" · 约{:.0}步", s.round()))
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                let metric = format!(
                    "满品 {:.0}% · 均品 {} · CP {:+} 耐 {:+}{steps_part}",
                    alt.win_prob * 100.0,
                    alt.expected_quality,
                    alt.delta_cp,
                    alt.delta_durability
                );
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

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("进展 · 品质 · 胜率走势")
                            .size(13.5)
                            .strong()
                            .color(p.text),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );

                let mut show_dur = state.config.chart_show_durability;
                if ui.checkbox(&mut show_dur, "耐久%").changed() {
                    actions.push(Message::ToggleChartDurability(show_dur));
                }

                let mut show_cp = state.config.chart_show_cp;
                if ui.checkbox(&mut show_cp, "CP%").changed() {
                    actions.push(Message::ToggleChartCp(show_cp));
                }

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
                    pill_badge(ui, "胜率", p.winrate, p.winrate_soft);
                    pill_badge(ui, "品质", p.quality, p.quality_soft);
                    pill_badge(ui, "进展", p.progress, p.progress_soft);
                });
            });

            ui.add_space(8.0);

            draw_telemetry_chart(
                ui,
                &state.live_points,
                state.config.chart_show_durability,
                state.config.chart_show_cp,
                chart_height,
                p,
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
                    if primary_button(ui, "返回当前实时", p).clicked() {
                        actions.push(Message::SelectLiveSession);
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
                            "{} Lv.{} · 作业 {} · 加工 {} · CP {} · 模型 {} · 引擎 {}",
                            job_name,
                            rec.job_level,
                            rec.craftsmanship,
                            rec.control,
                            rec.cp,
                            rec.model_id,
                            rec.engine
                        ))
                        .size(11.5)
                        .monospace()
                        .color(p.text_muted),
                    )
                    .truncate(),
                );
            }
        });

    ui.add_space(10.0);

    // 2. Full-height clean replay trajectory chart card
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("复盘走势 · 进展 / 品质 / 胜率 / 球色轨迹")
                            .size(13.5)
                            .strong()
                            .color(p.text),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );

                let mut show_dur = state.config.chart_show_durability;
                if ui.checkbox(&mut show_dur, "耐久%").changed() {
                    actions.push(Message::ToggleChartDurability(show_dur));
                }

                let mut show_cp = state.config.chart_show_cp;
                if ui.checkbox(&mut show_cp, "CP%").changed() {
                    actions.push(Message::ToggleChartCp(show_cp));
                }

                if let Some(ref rec) = record
                    && rec.total_steps >= 3
                    && state.replay_points.len() <= 2
                {
                    pill_badge(
                        ui,
                        &format!("稀疏采样 ({}/{}步)", state.replay_points.len(), rec.total_steps),
                        p.winrate,
                        p.winrate_soft,
                    )
                    .on_hover_text(
                        "该历史记录仅包含少量首尾采样点，无法还原中间步骤；新录制的制作会逐工次绘制完整折线",
                    );
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    pill_badge(ui, "胜率", p.winrate, p.winrate_soft);
                    pill_badge(ui, "品质", p.quality, p.quality_soft);
                    pill_badge(ui, "进展", p.progress, p.progress_soft);
                });
            });

            ui.add_space(8.0);

            draw_telemetry_chart(
                ui,
                &state.replay_points,
                state.config.chart_show_durability,
                state.config.chart_show_cp,
                340.0,
                p,
            );

            ui.add_space(6.0);
            ui.label(
                egui::RichText::new("悬停走势图任意工次可查看当步技能、球色机制效果与各项指标")
                    .size(11.5)
                    .color(p.text_muted),
            );
        });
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

    // Push footer cleanly to the bottom of UPPER_CARD_INNER_H without overflowing or overlapping
    let est_footer_h = if is_override { 86.0 } else { 58.0 };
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

    if !is_override {
        // Top line of footer: Interactive 8-DoH-Job selector + Red-orb badge + Specialist toggle + 修正
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
            let mut selected_job = job;
            egui::ComboBox::from_id_salt("live_doh_job_selector")
                .width(114.0)
                .selected_text(
                    egui::RichText::new(format!("{} Lv.{}", job.full_name_cn(), prof.level))
                        .size(12.5)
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

            if state.is_splendorous_auto_detected() {
                pill_badge(ui, "红球 1.75x (自动检出)", p.progress, p.progress_soft).on_hover_text(
                    "已在高品质 (Good) 加工残差中自动检出辉煌/宇宙肝武主手 1.75 倍品质加成并参与求解",
                );
            } else if prof.splendorous_good_bonus {
                pill_badge(ui, "红球 1.75x", p.quality, p.quality_soft);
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
                if chip_button(ui, "修正", p.surface, p.border, p.text_secondary, false)
                    .on_hover_text("开启当前职业的独立手动三围修正（不会覆盖后台自动同步记录）")
                    .clicked()
                {
                    actions.push(Message::EnterManualStatsOverride);
                }
            });
        });

        ui.add_space(4.0);

        // Bottom line: numeric stats + optional subtle live capture latency
        let stats_tip = state
            .stats_sync_status
            .as_deref()
            .unwrap_or("按 C 打开游戏角色页可自动同步当前职业三围");
        ui.horizontal(|ui| {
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

            if state.live.is_crafting
                && let Some(ms) = state.live.capture_ms
            {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!("{ms:.1}ms"))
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
        });
    } else {
        // Override mode (clean top-down order: header -> inputs -> hint)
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
                if chip_button(ui, "重置", p.surface, p.border, p.text_secondary, false)
                    .on_hover_text("清空手动修正，立即恢复后台自动同步三围")
                    .clicked()
                {
                    actions.push(Message::ResetManualStatsOverride);
                }
            });
        });

        ui.add_space(5.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 0.0);
            ui.add(
                egui::Label::new(egui::RichText::new("Lv").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut lv = state.stats_level_input.clone();
            if ui
                .add(egui::TextEdit::singleline(&mut lv).desired_width(30.0))
                .changed()
            {
                actions.push(Message::UpdateStatLevel(lv));
            }

            ui.add(
                egui::Label::new(egui::RichText::new("作业").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut craft = state.stats_craft_input.clone();
            if ui
                .add(egui::TextEdit::singleline(&mut craft).desired_width(46.0))
                .changed()
            {
                actions.push(Message::UpdateStatCraftsmanship(craft));
            }

            ui.add(
                egui::Label::new(egui::RichText::new("加工").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut ctrl = state.stats_control_input.clone();
            if ui
                .add(egui::TextEdit::singleline(&mut ctrl).desired_width(46.0))
                .changed()
            {
                actions.push(Message::UpdateStatControl(ctrl));
            }

            ui.add(
                egui::Label::new(egui::RichText::new("CP").size(11.0).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
            let mut cp = state.stats_cp_input.clone();
            if ui
                .add(egui::TextEdit::singleline(&mut cp).desired_width(38.0))
                .changed()
            {
                actions.push(Message::UpdateStatMaxCp(cp));
            }
        });

        ui.add_space(4.0);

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
