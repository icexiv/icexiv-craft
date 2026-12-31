use craft_session::{
    COSMIC_DUTY_LIMIT_MAX, CosmicMissionArchetype, CosmicMissionState, CosmicStarTier,
};
use craft_sim::DoHJob;
use eframe::egui;
use telemetry::HistoryOutcome;

use crate::chart::{ChartSourceMode, draw_telemetry_chart};
use crate::config::OverlayPresetMode;
use crate::icon_cache::{draw_item_icon, resolve_recipe_icon_id};
use crate::state::{AppState, Message, SettingsTab, format_history_timestamp};
use crate::theme::{
    Palette, STRATEGY_ICON_SIZE, STRATEGY_SLIDER_PAD_X, alt_frame, card_frame, compact_u8_stepper,
    condition_dot_color, condition_label_cn, custom_checkbox_ex, danger_button, danger_frame,
    danger_outline_button, disabled_button, dot_badge, draw_kpi_block, draw_strategy_bolt_icon,
    draw_strategy_shield_icon, keycap_badge, legend_toggle_chip, missing_hotbar_badge,
    paint_update_red_dot, pill_badge, primary_button, secondary_button, segmented_toggle_2,
    segmented_toggle_2_ex, strategy_semantic_colors, strategy_slider, toggle_switch,
};

pub fn show(ui: &mut egui::Ui, state: &mut AppState, p: Palette, actions: &mut Vec<Message>) {
    if state.chart_mode == ChartSourceMode::Replay {
        history_replay_detail_view(ui, state, p, actions);
        return;
    }

    // 1. Low winrate or error banner (only shown when actually triggered)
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

    // 2d. Restrained gamepad mode notice when COMMON.DAT has PadMode=1 (kept stable across crafting
    //     transitions so layout never shifts).
    if !state.sim_mode && state.is_ffxiv_gamepad_mode() {
        gamepad_mode_guidance_banner(ui, p);
        ui.add_space(10.0);
    }

    // 2e. Explicit warning banner on idle home when no usable CJK font was found
    //     (e.g. macOS without PingFang/SC), preventing silent degradation while keeping
    //     the active crafting layout clean (also surfaced in Settings & status bar tooltip).
    if !state.live.is_crafting
        && !state.sim_mode
        && let Some(warn) = vision::cjk_font_status().warning.as_deref()
    {
        missing_cjk_font_guidance_banner(ui, warn, p);
        ui.add_space(10.0);
    }

    // 2f. Experimental slim Cosmic Mission strip (~38px, Scheme B): shown ONLY when the
    //     experimental toggle is enabled AND a Cosmic mission is Armed / Active / Fallback / Completed.
    if state.config.experimental_cosmic_mission_mode
        && state.live.cosmic_mission.state.should_show_strip()
    {
        cosmic_mission_strip_card(ui, state, p, actions);
        ui.add_space(8.0);
    }

    // 3. Card 1 (100% Full Width): Decision Recommendations + Semantic 2-Group Strategy Bar
    decision_card(ui, state, p, actions);

    ui.add_space(10.0);

    // 4. Card 2 (100% Full Width): Pure-vector Telemetry Chart with generous vertical height
    let chart_h = (ui.available_height() - 86.0).clamp(140.0, 380.0);
    telemetry_chart_card(ui, state, chart_h, p, actions);
}

fn cosmic_mission_strip_card(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let snap = &state.live.cosmic_mission;
    let border_col = match &snap.state {
        CosmicMissionState::ArmedFromMissionBoard { .. } => p.accent.gamma_multiply(0.50),
        CosmicMissionState::Active(_) => p.accent.gamma_multiply(0.60),
        CosmicMissionState::FallbackSingleCraft { .. } => p.warning_border,
        CosmicMissionState::Completed(_) => p.progress.gamma_multiply(0.65),
        _ => p.border,
    };

    egui::Frame::new()
        .fill(p.surface)
        .stroke(egui::Stroke::new(1.0_f32, border_col))
        .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CARD))
        .inner_margin(egui::Margin::symmetric(12, 7))
        .show(ui, |ui| {
            let inner_w = ui.available_width();
            ui.set_width(inner_w);
            const STRIP_INNER_H: f32 = 24.0;

            match &snap.state {
                CosmicMissionState::ArmedFromMissionBoard { board_open, .. } => {
                    ui.allocate_ui_with_layout(
                        egui::vec2(inner_w, STRIP_INNER_H),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_min_size(egui::vec2(inner_w, STRIP_INNER_H));
                            ui.set_max_height(STRIP_INNER_H);
                            ui.spacing_mut().item_spacing.x = 8.0;

                            if crate::theme::chip_button(
                                ui,
                                "取消",
                                p.surface_alt,
                                p.border,
                                p.text_muted,
                                false,
                            )
                            .on_hover_text(
                                "取消本次宇宙任务就绪状态（重新打开「探索任务」面板将再次就绪）",
                            )
                            .clicked()
                            {
                                actions.push(Message::FinishCosmicMission);
                            }

                            if inner_w >= 540.0 {
                                let hint = if *board_open {
                                    "点击「开始」接取任务后自动追踪"
                                } else {
                                    "打开宇宙制作笔记或直接开炉即可追踪"
                                };
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(hint).size(11.0).color(p.text_muted),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            }

                            let left_w = ui.available_width().max(80.0);
                            ui.allocate_ui_with_layout(
                                egui::vec2(left_w, STRIP_INNER_H),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.set_min_size(egui::vec2(left_w, STRIP_INNER_H));
                                    ui.set_max_height(STRIP_INNER_H);
                                    ui.spacing_mut().item_spacing.x = 7.0;

                                    pill_badge(ui, "宇宙任务", p.accent_text, p.accent_soft);
                                    if *board_open {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new("已就绪 · 检测到探索任务面板")
                                                    .size(12.2)
                                                    .strong()
                                                    .color(p.text),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Extend),
                                        )
                                        .on_hover_text(
                                            "已识别「探索任务」面板打开，接取任务并开炉后将自动开启整场宇宙任务追踪",
                                        );
                                    } else {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new("已就绪 · 等待开炉")
                                                    .size(12.2)
                                                    .strong()
                                                    .color(p.text),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Extend),
                                        )
                                        .on_hover_text(
                                            "已识别「探索任务」面板关闭，打开宇宙制作笔记或直接开炉后将自动开启整场宇宙任务追踪",
                                        );
                                    }
                                },
                            );
                        },
                    );
                }
                CosmicMissionState::Active(m) => {
                    ui.allocate_ui_with_layout(
                        egui::vec2(inner_w, STRIP_INNER_H),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_min_size(egui::vec2(inner_w, STRIP_INNER_H));
                            ui.set_max_height(STRIP_INNER_H);
                            ui.spacing_mut().item_spacing.x = 7.0;

                            if crate::theme::chip_button(
                                ui,
                                "结束本轮",
                                p.surface_alt,
                                p.border,
                                p.text_secondary,
                                false,
                            )
                            .on_hover_text("手动结束当前宇宙任务追踪，下一场任务重新开始")
                            .clicked()
                            {
                                actions.push(Message::FinishCosmicMission);
                            }

                            if let Some(ref dir) = snap.directive
                                && !dir.decision_badge_cn.is_empty()
                            {
                                let (fg, bg) = if dir.display_target_quality().is_some() {
                                    (p.progress, p.progress_soft)
                                } else if dir.b_low < dir.b_high {
                                    (p.winrate, p.winrate_soft)
                                } else {
                                    (p.accent_text, p.accent_soft)
                                };
                                pill_badge(ui, &dir.decision_badge_cn, fg, bg)
                                    .on_hover_text(&dir.detail_cn);
                            }

                            if let Some(kind) = m.duty_action_kind {
                                let short_kind = match kind {
                                    craft_session::CosmicDutyActionKind::StellarSteadyHand => {
                                        "稳手"
                                    }
                                    craft_session::CosmicDutyActionKind::MaterialMiracle => "奇迹",
                                };
                                let pool_txt = format!(
                                    "{short_kind} {}/{}",
                                    m.duty_charges_left,
                                    m.duty_charges_max_known.max(m.duty_initial_charges)
                                );
                                let (fg, bg) = if m.duty_charges_left > 0 {
                                    (p.accent_text, p.accent_soft)
                                } else {
                                    (p.winrate, p.winrate_soft)
                                };
                                pill_badge(ui, &pool_txt, fg, bg).on_hover_text(format!(
                                    "整场任务{}剩余池：{}/{}",
                                    kind.name_cn(),
                                    m.duty_charges_left,
                                    m.duty_charges_max_known.max(m.duty_initial_charges)
                                ));
                            }

                            // Compact score progress readout + mini progress bar with silver tick
                            let target = m.display_target_score();
                            let score_txt = if target > 0 {
                                format!("{} / {}", m.estimated_score, target)
                            } else {
                                format!("{} 分", m.estimated_score)
                            };
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(score_txt)
                                        .size(11.5)
                                        .monospace()
                                        .strong()
                                        .color(p.text),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            )
                            .on_hover_text(format!(
                                "预计累计评价分：{}（银星 {} / 金星 {}）",
                                m.estimated_score, m.silver_score, m.gold_score
                            ));

                            if target > 0 && inner_w >= 640.0 {
                                let track_w = 74.0_f32;
                                let (track_rect, _) = ui.allocate_exact_size(
                                    egui::vec2(track_w, 6.0),
                                    egui::Sense::hover(),
                                );
                                if ui.is_rect_visible(track_rect) {
                                    let painter = ui.painter();
                                    painter.rect_filled(
                                        track_rect,
                                        egui::CornerRadius::same(3),
                                        p.surface_alt,
                                    );
                                    let fill_ratio =
                                        (m.estimated_score as f32 / target as f32).clamp(0.0, 1.0);
                                    if fill_ratio > 0.0 {
                                        let fill_rect = egui::Rect::from_min_size(
                                            track_rect.min,
                                            egui::vec2(
                                                (track_w * fill_ratio).max(3.0),
                                                track_rect.height(),
                                            ),
                                        );
                                        let fill_col = if m.star_tier() == CosmicStarTier::Gold {
                                            p.winrate
                                        } else {
                                            p.accent
                                        };
                                        painter.rect_filled(
                                            fill_rect,
                                            egui::CornerRadius::same(3),
                                            fill_col,
                                        );
                                    }
                                    if m.silver_score > 0 && m.silver_score < target {
                                        let sx = track_rect.min.x
                                            + track_w
                                                * (m.silver_score as f32 / target as f32)
                                                    .clamp(0.05, 0.95);
                                        painter.vline(
                                            sx,
                                            track_rect.y_range(),
                                            egui::Stroke::new(1.5_f32, p.surface),
                                        );
                                    }
                                }
                            }

                            // Remaining left space: mission tag + title + crate/stage meta
                            let left_w = ui.available_width().max(80.0);
                            ui.allocate_ui_with_layout(
                                egui::vec2(left_w, STRIP_INNER_H),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.set_min_size(egui::vec2(left_w, STRIP_INNER_H));
                                    ui.set_max_height(STRIP_INNER_H);
                                    ui.spacing_mut().item_spacing.x = 6.0;

                                    pill_badge(ui, "宇宙任务", p.accent_text, p.accent_soft);

                                    let meta_txt =
                                        if m.archetype == CosmicMissionArchetype::Mastery3Stage {
                                            format!(
                                                "阶段{} · {:.1}×",
                                                m.stage_idx + 1,
                                                f32::from(m.stage_multiplier_pct) / 100.0
                                            )
                                        } else if m.total_intermediates_held() > 0 {
                                            format!(
                                                "剩 {} 箱 · 持半成品 {}",
                                                m.crates_left,
                                                m.total_intermediates_held()
                                            )
                                        } else {
                                            format!("剩 {} 箱", m.crates_left)
                                        };
                                    let meta_w = ui.fonts_mut(|f| {
                                        f.layout_no_wrap(
                                            meta_txt.clone(),
                                            egui::FontId::proportional(11.0),
                                            p.text_muted,
                                        )
                                        .size()
                                        .x
                                    });
                                    let title_max_w =
                                        (ui.available_width() - meta_w - 10.0).max(40.0);
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(title_max_w, STRIP_INNER_H),
                                        egui::Layout::left_to_right(egui::Align::Center),
                                        |ui| {
                                            ui.set_max_width(title_max_w);
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(&m.mission_name)
                                                        .size(12.2)
                                                        .strong()
                                                        .color(p.text),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(format!(
                                                "{} (U{})",
                                                m.mission_name, m.mission_id
                                            ));
                                        },
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(meta_txt)
                                                .size(11.0)
                                                .color(p.text_muted),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    );
                                },
                            );
                        },
                    );
                }
                CosmicMissionState::FallbackSingleCraft {
                    mission_name,
                    reason,
                    ..
                } => {
                    ui.allocate_ui_with_layout(
                        egui::vec2(inner_w, STRIP_INNER_H),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_min_size(egui::vec2(inner_w, STRIP_INNER_H));
                            ui.set_max_height(STRIP_INNER_H);
                            ui.spacing_mut().item_spacing.x = 8.0;

                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new("下场新任务自动恢复")
                                        .size(11.0)
                                        .color(p.text_muted),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );

                            let left_w = ui.available_width().max(80.0);
                            ui.allocate_ui_with_layout(
                                egui::vec2(left_w, STRIP_INNER_H),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.set_min_size(egui::vec2(left_w, STRIP_INNER_H));
                                    ui.set_max_height(STRIP_INNER_H);
                                    ui.spacing_mut().item_spacing.x = 6.0;

                                    pill_badge(ui, "单炉回退", p.warning_text, p.warning_bg);
                                    let msg = if mission_name.is_empty() {
                                        reason.short_label_cn().to_string()
                                    } else {
                                        format!("{} · {}", mission_name, reason.short_label_cn())
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&msg)
                                                .size(12.0)
                                                .color(p.text_secondary),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(msg);
                                },
                            );
                        },
                    );
                }
                CosmicMissionState::Completed(c) => {
                    ui.allocate_ui_with_layout(
                        egui::vec2(inner_w, STRIP_INNER_H),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.set_min_size(egui::vec2(inner_w, STRIP_INNER_H));
                            ui.set_max_height(STRIP_INNER_H);
                            ui.spacing_mut().item_spacing.x = 7.0;

                            if crate::theme::chip_button(
                                ui,
                                "收起",
                                p.surface_alt,
                                p.border,
                                p.text_muted,
                                false,
                            )
                            .clicked()
                            {
                                actions.push(Message::FinishCosmicMission);
                            }

                            let (star_fg, star_bg) = match c.star_tier {
                                CosmicStarTier::Gold => (p.winrate, p.winrate_soft),
                                CosmicStarTier::Silver => (p.accent_text, p.accent_soft),
                                _ => (p.progress, p.progress_soft),
                            };
                            let star_lbl = if c.star_tier == CosmicStarTier::None {
                                "已结束"
                            } else {
                                c.star_tier.label_cn()
                            };
                            pill_badge(ui, star_lbl, star_fg, star_bg);

                            let score_txt = if c.target_score > 0 {
                                format!("{} / {}", c.estimated_score, c.target_score)
                            } else {
                                format!("{} 分", c.estimated_score)
                            };
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(score_txt)
                                        .size(11.5)
                                        .monospace()
                                        .strong()
                                        .color(p.text),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );

                            let left_w = ui.available_width().max(80.0);
                            ui.allocate_ui_with_layout(
                                egui::vec2(left_w, STRIP_INNER_H),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.set_min_size(egui::vec2(left_w, STRIP_INNER_H));
                                    ui.set_max_height(STRIP_INNER_H);
                                    ui.spacing_mut().item_spacing.x = 6.0;

                                    pill_badge(ui, "本轮完成", p.progress, p.progress_soft);
                                    let txt = format!("{} · {} 炉", c.mission_name, c.crafts.len());
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&txt)
                                                .size(12.0)
                                                .strong()
                                                .color(p.text),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(txt);
                                },
                            );
                        },
                    );
                }
                _ => {}
            }
        });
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

fn gamepad_mode_guidance_banner(ui: &mut egui::Ui, p: Palette) {
    egui::Frame::new()
        .fill(p.warning_bg)
        .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
        .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(
                egui::Label::new(
                    egui::RichText::new("提示：当前角色为手柄模式")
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
                        "暂未适配手柄十字热键栏，热键栏高亮与键位提示目前仅支持键鼠模式。",
                    )
                    .size(11.5)
                    .color(p.warning_text),
                )
                .wrap(),
            );
        });
}

fn missing_cjk_font_guidance_banner(ui: &mut egui::Ui, warning: &str, p: Palette) {
    egui::Frame::new()
        .fill(p.warning_bg)
        .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
        .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(
                egui::Label::new(
                    egui::RichText::new("提示：未激活游戏原生字体（请配置游戏安装目录）")
                        .size(12.5)
                        .strong()
                        .color(p.warning_text),
                )
                .wrap(),
            );
            ui.add_space(3.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(warning)
                        .size(11.5)
                        .color(p.warning_text),
                )
                .wrap(),
            );
        });
}

pub(crate) fn topbar_card(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let narrow = ui.available_width() < 600.0;
    let margin = if narrow {
        egui::Margin::symmetric(9, 7)
    } else {
        egui::Margin::symmetric(12, 8)
    };
    let gap_x = if narrow { 5.0 } else { 7.0 };

    card_frame(p).inner_margin(margin).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(gap_x, 0.0);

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
            let clean_r = clean_r.on_hover_text(OverlayPresetMode::Clean.description());
            let debug_r = debug_r.on_hover_text(OverlayPresetMode::Debug.description());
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
                dot_badge(ui, "挂起中", p.winrate, p.winrate, p.winrate_soft)
                    .on_hover_text("制作窗暂时被遮挡，等待恢复");
            } else if state.live.window_connected {
                dot_badge(ui, "待机中", p.accent, p.accent_text, p.accent_soft);
            } else if state.live.monitoring {
                dot_badge(ui, "等待游戏", p.text_muted, p.text_muted, p.surface_alt);
            } else {
                dot_badge(ui, "已暂停", p.text_muted, p.text_muted, p.surface_alt);
            }

            let remaining_right_w = ui.available_width();

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(gap_x, 0.0);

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
                let max_combo_w = (remaining_right_w - 46.0).clamp(58.0, 178.0);
                let combo_w = (badge_w + 28.0).clamp(58.0, max_combo_w);
                let model_options = state.local_compatible_models();
                let has_model_upd = state.has_model_update();
                let model_tip = state.model_selector_tooltip();
                ui.spacing_mut().item_spacing.x = 3.0;
                let combo_resp = egui::ComboBox::from_id_salt("topbar_model_selector")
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
                        let mut manage_resp = ui.selectable_label(false, "管理模型...");
                        if has_model_upd && ui.is_rect_visible(manage_resp.rect) {
                            let halo = if manage_resp.hovered() {
                                p.surface_hover
                            } else {
                                p.surface
                            };
                            let row_right = manage_resp.rect.max.x.min(ui.clip_rect().max.x);
                            let dot_x = (row_right - 8.0).max(manage_resp.rect.min.x + 74.0);
                            paint_update_red_dot(
                                ui.painter(),
                                egui::pos2(dot_x, manage_resp.rect.center().y),
                                halo,
                                p,
                            );
                            let manage_tip = if model_options.is_empty() {
                                "有默认推荐模型可供下载，前往模型与更新"
                            } else {
                                "有新版兼容模型可用，前往模型与更新"
                            };
                            manage_resp = manage_resp.on_hover_text(manage_tip);
                        }
                        if manage_resp.clicked() {
                            actions.push(Message::NavigateToSettingsTab(SettingsTab::Model));
                        }
                    })
                    .response;
                if has_model_upd && ui.is_rect_visible(combo_resp.rect) {
                    let dot_painter = ui
                        .painter()
                        .with_clip_rect(ui.clip_rect().union(combo_resp.rect.expand(6.0)));
                    paint_update_red_dot(
                        &dot_painter,
                        egui::pos2(combo_resp.rect.max.x - 1.0, combo_resp.rect.min.y + 1.0),
                        p.surface,
                        p,
                    );
                }
                combo_resp.on_hover_text(model_tip);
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

/// Measure a compact inline KPI block width so Hero KPI rows can pick an adaptive single-row
/// gap and NEVER wrap onto a second vertical line (zero layout shift across all widths/states).
fn measure_compact_kpi_width(ui: &mut egui::Ui, label: &str, value: &str, p: Palette) -> f32 {
    let lw = ui.fonts_mut(|f| {
        f.layout_no_wrap(
            label.to_string(),
            egui::FontId::proportional(10.4),
            p.text_muted,
        )
        .size()
        .x
    });
    let vw = ui.fonts_mut(|f| {
        f.layout_no_wrap(value.to_string(), egui::FontId::monospace(13.0), p.text)
            .size()
            .x
    });
    lw.max(vw).ceil()
}

/// Compact inline KPI block for the sleek Hero recommendation card.
fn draw_compact_kpi(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    value_color: egui::Color32,
    p: Palette,
) {
    let label_galley = ui.fonts_mut(|f| {
        f.layout_no_wrap(
            label.to_string(),
            egui::FontId::proportional(10.4),
            p.text_muted,
        )
    });
    let value_galley = ui.fonts_mut(|f| {
        f.layout_no_wrap(
            value.to_string(),
            egui::FontId::monospace(13.0),
            value_color,
        )
    });
    let w = label_galley.size().x.max(value_galley.size().x).ceil();
    let gap = 1.0;
    let h = (label_galley.size().y + gap + value_galley.size().y).ceil();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let val_y = rect.min.y + label_galley.size().y + gap;
        ui.painter().galley(rect.min, label_galley, p.text_muted);
        ui.painter()
            .galley(egui::pos2(rect.min.x, val_y), value_galley, value_color);
    }
}

/// Paint a single-line pill badge capped to `max_w` (truncating text cleanly if narrow) so Hero
/// title rows never wrap to 2 lines or overflow the card border.
fn pill_badge_clamped(
    ui: &mut egui::Ui,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
    max_w: f32,
) {
    if max_w < 24.0 || text.is_empty() {
        return;
    }
    let font_id = egui::FontId::proportional(11.5);
    let pad_x = 8.0_f32;
    let pad_y = 3.0_f32;
    let max_text_w = (max_w - pad_x * 2.0).max(8.0);
    let galley = ui.fonts_mut(|f| {
        let full = f.layout_no_wrap(text.to_string(), font_id.clone(), fg);
        if full.size().x <= max_text_w {
            return full;
        }
        let chars: Vec<char> = text.chars().collect();
        let mut lo = 0usize;
        let mut hi = chars.len();
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let cand: String = chars[..mid].iter().chain(std::iter::once(&'…')).collect();
            if f.layout_no_wrap(cand, font_id.clone(), fg).size().x <= max_text_w {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let truncated: String = chars[..lo].iter().chain(std::iter::once(&'…')).collect();
        f.layout_no_wrap(truncated, font_id, fg)
    });
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil().min(max_w),
        (galley.size().y + pad_y * 2.0).ceil().max(20.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(crate::theme::RADIUS_PILL),
            bg,
        );
        let pos = egui::pos2(rect.min.x + pad_x, rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(pos, galley, fg);
    }
    resp.on_hover_text(text);
}

/// Draw an exact-height, single-row KPI strip with adaptive spacing so it never wraps.
fn draw_hero_kpi_row(
    ui: &mut egui::Ui,
    hw: f32,
    row_h: f32,
    preferred_gap: f32,
    items: &[(&str, &str, egui::Color32)],
    p: Palette,
) {
    let total_w: f32 = items
        .iter()
        .map(|(lbl, val, _)| measure_compact_kpi_width(ui, lbl, val, p))
        .sum();
    let gaps = items.len().saturating_sub(1) as f32;
    let gap_x = if gaps > 0.0 {
        ((hw - total_w) / gaps).clamp(4.0, preferred_gap)
    } else {
        0.0
    };
    ui.allocate_ui_with_layout(
        egui::vec2(hw, row_h),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_size(egui::vec2(hw, row_h));
            ui.set_max_height(row_h);
            ui.spacing_mut().item_spacing = egui::vec2(gap_x, 0.0);
            for &(lbl, val, col) in items {
                draw_compact_kpi(ui, lbl, val, col, p);
            }
        },
    );
}

/// Full-width Card 1: Compact Decision Recommendations + Single-Row Strategy Bar + Hero #1 + #2/#3 rows.
///
/// Strictly height-invariant across Active Normal <-> Active GCD Transition (`is_settling`) <->
/// Active Settled <-> Terminal so the Trend Chart below NEVER bounces vertically on skill presses.
fn decision_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let caps = &state.active_model.capabilities;

    card_frame(p)
        .inner_margin(egui::Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            let inner_w = ui.available_width();
            ui.set_width(inner_w);

            // Row 1: Fixed-height Header (24px >= toggle_switch & pill_badge height so toggling causes 0px shift)
            const HEADER_ROW_H: f32 = 24.0;
            ui.allocate_ui_with_layout(
                egui::vec2(inner_w, HEADER_ROW_H),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_size(egui::vec2(inner_w, HEADER_ROW_H));
                    ui.set_max_height(HEADER_ROW_H);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("决策推荐")
                                .size(13.5)
                                .strong()
                                .color(p.text),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    if state.live.is_crafting {
                        if state.live.is_settling {
                            let badge = pill_badge(ui, "技能结算中", p.winrate, p.winrate_soft);
                            if let Some(ref raw_detail) = state.live.settling_detail {
                                badge.on_hover_text(raw_detail);
                            }
                        } else if state.live.in_deterministic_kill_zone {
                            pill_badge(ui, "确定性斩杀", p.progress, p.progress_soft);
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;

                        let specialist = state.active_profile().is_specialist();
                        let spec_tip = format!(
                            "允许推荐当前职业（{}）的专家技能（专心致志 / 快速改革 / 设计变动），按职业单独保存",
                            state.config.selected_job.full_name_cn()
                        );
                        if toggle_switch(
                            ui,
                            "decision_specialist_toggle",
                            specialist,
                            "专家技能",
                            p,
                        )
                        .on_hover_text(spec_tip)
                        .clicked()
                        {
                            actions.push(Message::ToggleSpecialist(!specialist));
                        }

                        if state.live.is_crafting
                            && (state.live.simulations > 0 || state.live.solve_elapsed_ms > 0.0)
                        {
                            let (sep_rect, _) = ui.allocate_exact_size(
                                egui::vec2(1.0, 12.0),
                                egui::Sense::hover(),
                            );
                            if ui.is_rect_visible(sep_rect) {
                                ui.painter().vline(
                                    sep_rect.center().x,
                                    sep_rect.y_range(),
                                    egui::Stroke::new(1.0_f32, p.border),
                                );
                            }
                            let telemetry = if inner_w >= 580.0 {
                                format!(
                                    "{:.1}ms · {} 次模拟",
                                    state.live.solve_elapsed_ms, state.live.simulations
                                )
                            } else {
                                format!("{:.1}ms", state.live.solve_elapsed_ms)
                            };
                            let tel_color = if state.live.is_settling {
                                p.text_muted.gamma_multiply(0.55)
                            } else {
                                p.text_muted
                            };
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(telemetry)
                                        .size(11.0)
                                        .monospace()
                                        .color(tel_color),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            )
                            .on_hover_text(format!(
                                "{:.1}ms · {} 次模拟 · 求解引擎：{} · {}",
                                state.live.solve_elapsed_ms,
                                state.live.simulations,
                                state.live.engine_badge,
                                state.active_model.tech_summary()
                            ));
                        }
                    });
                },
            );

            // Row 2: Flexible single-row Strategy Bar (custom semantic slider, ticks, detent & vector icons)
            if !state.active_model.loaded_in_memory {
                ui.allocate_ui_with_layout(
                    egui::vec2(inner_w, 24.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("未加载模型")
                                    .size(11.5)
                                    .color(p.text_muted),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    },
                );
            } else if caps.supports_step_penalty_slider() {
                render_strategy_bar(ui, state, inner_w, p, actions);
            }

            // Row 2b: Always-present single-craft Cosmic duty-action limit control
            // (0.0px layout shift across Idle / Normal / Cosmic / Limit-Off / Exhausted states).
            render_cosmic_duty_limit_row(ui, state, inner_w, p, actions);
            ui.add_space(1.0);

            // Row 3: Strictly height-invariant Hero #1 Decision Block + fixed-height #2/#3 rows.
            // Every active state (Normal / GCD Settling / Solving / Identifying / Terminal) shares
            // the EXACT same `HERO_INNER_H` so entering/exiting GCD produces 0.0px vertical shift.
            const HERO_MARGIN_X: i8 = 11;
            const HERO_MARGIN_Y: i8 = 7;
            const HERO_TITLE_ROW_H: f32 = 26.0;
            const HERO_DIVIDER_ROW_H: f32 = 8.0;
            const HERO_KPI_ROW_H: f32 = 35.0;
            const HERO_INNER_H: f32 = HERO_TITLE_ROW_H + HERO_DIVIDER_ROW_H + HERO_KPI_ROW_H;
            const ALT_ROW_H: f32 = 23.0;
            const ALT_ROW_GAP: f32 = 2.0;
            const ALT_BLOCK_H: f32 = ALT_ROW_H * 2.0 + ALT_ROW_GAP;

            let hw = (inner_w - f32::from(HERO_MARGIN_X) * 2.0 - 2.0).max(160.0);
            let kpi_gap_x = if inner_w >= 620.0 { 18.0 } else { 12.0 };

            let show_active_alts = if state.live.is_crafting && !state.live.recipe_identified {
                alt_frame(p)
                    .inner_margin(egui::Margin::symmetric(HERO_MARGIN_X, HERO_MARGIN_Y))
                    .show(ui, |ui| {
                        ui.allocate_ui_with_layout(
                            egui::vec2(hw, HERO_INNER_H),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                ui.set_min_size(egui::vec2(hw, HERO_INNER_H));
                                ui.set_max_height(HERO_INNER_H);
                                ui.spacing_mut().item_spacing.y = 0.0;
                                ui.add_space(13.0);
                                ui.label(
                                    egui::RichText::new("正在识别当前配方…")
                                        .size(14.0)
                                        .strong()
                                        .color(p.accent_text),
                                );
                                ui.add_space(5.0);
                                ui.label(
                                    egui::RichText::new(
                                        "等待进展 / 品质 / 耐久读取稳定，参数确认后自动开始求解",
                                    )
                                    .size(11.5)
                                    .color(p.text_muted),
                                );
                            },
                        );
                    });
                false
            } else if state.live.is_settling {
                egui::Frame::new()
                    .fill(p.surface_alt)
                    .stroke(egui::Stroke::new(1.0_f32, p.winrate.gamma_multiply(0.55)))
                    .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_CONTROL))
                    .inner_margin(egui::Margin::symmetric(HERO_MARGIN_X, HERO_MARGIN_Y))
                    .show(ui, |ui| {
                        ui.allocate_ui_with_layout(
                            egui::vec2(hw, HERO_INNER_H),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                ui.set_min_size(egui::vec2(hw, HERO_INNER_H));
                                ui.set_max_height(HERO_INNER_H);
                                ui.spacing_mut().item_spacing.y = 0.0;
                                ui.add_space(13.0);
                                ui.label(
                                    egui::RichText::new("技能结算中，等待下一工次…")
                                        .size(14.0)
                                        .strong()
                                        .color(p.winrate),
                                );
                                ui.add_space(5.0);
                                let resp = ui.label(
                                    egui::RichText::new("已暂停高亮推荐，避免施法动画期误按")
                                        .size(11.5)
                                        .color(p.text_muted),
                                );
                                if let Some(ref raw_detail) = state.live.settling_detail {
                                    resp.on_hover_text(raw_detail);
                                }
                            },
                        );
                    });
                false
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
                    .inner_margin(egui::Margin::symmetric(HERO_MARGIN_X, HERO_MARGIN_Y))
                    .show(ui, |ui| {
                        let draw_hero_body = |ui: &mut egui::Ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;

                            // Sub-row 1: Fixed-height single-line Skill Name + Keycap + Reason Tag
                            ui.allocate_ui_with_layout(
                                egui::vec2(hw, HERO_TITLE_ROW_H),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.set_min_size(egui::vec2(hw, HERO_TITLE_ROW_H));
                                    ui.set_max_height(HERO_TITLE_ROW_H);
                                    ui.spacing_mut().item_spacing = egui::vec2(7.0, 0.0);
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&top1.name_cn)
                                                .size(17.5)
                                                .strong()
                                                .color(p.text),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    );
                                    if let Some(ref kb) = top1.keybind {
                                        let kc = keycap_badge(ui, kb, p, true);
                                        if kb.starts_with('栏') {
                                            kc.on_hover_text(format!(
                                                "{kb}（未绑键盘快捷键，可点击施放）"
                                            ));
                                        }
                                    } else if top1.missing_from_hotbar {
                                        missing_hotbar_badge(ui, p, true);
                                    }
                                    let (tag_fg, tag_bg) = if state.live.in_deterministic_kill_zone {
                                        (p.progress, p.progress_soft)
                                    } else {
                                        (p.accent_text, p.accent_soft)
                                    };
                                    let avail_tag_w = ui.available_width();
                                    pill_badge_clamped(
                                        ui,
                                        &top1.reason_tag,
                                        tag_fg,
                                        tag_bg,
                                        avail_tag_w,
                                    );
                                },
                            );

                            // Sub-row 2: Divider (or missing-from-hotbar warning strip when unmapped)
                            if top1.missing_from_hotbar {
                                ui.add_space(3.0);
                                egui::Frame::new()
                                    .fill(p.warning_bg)
                                    .stroke(egui::Stroke::new(1.0_f32, p.warning_border))
                                    .corner_radius(egui::CornerRadius::same(
                                        crate::theme::RADIUS_PILL,
                                    ))
                                    .inner_margin(egui::Margin::symmetric(8, 2))
                                    .show(ui, |ui| {
                                        ui.set_width((hw - 18.0).max(120.0));
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(format!(
                                                    "⚠ 「{}」未在当前职业快捷栏找到，拖入快捷栏后会自动热更新键位",
                                                    top1.name_cn
                                                ))
                                                .size(10.8)
                                                .strong()
                                                .color(p.warning_text),
                                            )
                                            .truncate(),
                                        );
                                    });
                                ui.add_space(4.0);
                            } else {
                                let (sep, _) = ui.allocate_exact_size(
                                    egui::vec2(hw, HERO_DIVIDER_ROW_H),
                                    egui::Sense::hover(),
                                );
                                ui.painter().hline(
                                    sep.x_range(),
                                    sep.center().y,
                                    egui::Stroke::new(1.0_f32, p.border),
                                );
                            }

                            // Sub-row 3: Fixed-height single-line compact inline KPI metrics row
                            let makeup_target = if state.config.experimental_cosmic_mission_mode
                                && state.live.cosmic_mission.state.is_active()
                            {
                                state
                                    .live
                                    .cosmic_mission
                                    .directive
                                    .as_ref()
                                    .and_then(|d| d.display_target_quality())
                                    .filter(|&tq| tq < state.live.quality.max)
                            } else {
                                None
                            };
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
                            let (win_lbl, qual_lbl, qual_str) = match makeup_target {
                                Some(0) => (
                                    "达标率",
                                    "目标品质",
                                    "纯完工 · 已达标".to_string(),
                                ),
                                Some(tq) => {
                                    let pct = ((u64::from(tq) * 100)
                                        / u64::from(state.live.quality.max.max(1)))
                                    .min(99);
                                    (
                                        "达标率",
                                        "预估 / 目标",
                                        format!("{} / {} ({pct}%)", top1.expected_quality, tq),
                                    )
                                }
                                None => (
                                    "满品率",
                                    "预估品质",
                                    if state.live.quality.max > 0 {
                                        format!(
                                            "{} / {}",
                                            top1.expected_quality, state.live.quality.max
                                        )
                                    } else {
                                        "纯完工".to_string()
                                    },
                                ),
                            };
                            let comp_str = format!("{:.1}%", top1.completion_prob * 100.0);
                            let cost_str =
                                format!("CP {:+} 耐 {:+}", top1.delta_cp, top1.delta_durability);
                            let rem_str = if caps.supports_expected_steps() {
                                top1.expected_remaining_steps
                                    .or(state.live.expected_remaining_steps)
                                    .filter(|s| s.is_finite() && *s >= 0.5)
                                    .map(|rem| format!("约 {:.0} 步", rem.round()))
                            } else {
                                None
                            };

                            let mut kpis: Vec<(&str, &str, egui::Color32)> = vec![
                                (win_lbl, &win_str, win_col),
                                (qual_lbl, &qual_str, p.quality),
                                ("完工率", &comp_str, p.progress),
                                ("消耗", &cost_str, p.text),
                            ];
                            if let Some(ref rem) = rem_str {
                                kpis.push(("预计剩余", rem.as_str(), p.accent_text));
                            }
                            draw_hero_kpi_row(ui, hw, HERO_KPI_ROW_H, kpi_gap_x, &kpis, p);
                        };

                        if top1.missing_from_hotbar {
                            ui.set_width(hw);
                            ui.set_min_height(HERO_INNER_H);
                            draw_hero_body(ui);
                        } else {
                            ui.allocate_ui_with_layout(
                                egui::vec2(hw, HERO_INNER_H),
                                egui::Layout::top_down(egui::Align::LEFT),
                                |ui| {
                                    ui.set_min_size(egui::vec2(hw, HERO_INNER_H));
                                    ui.set_max_height(HERO_INNER_H);
                                    draw_hero_body(ui);
                                },
                            );
                        }
                    });
                true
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
                    .inner_margin(egui::Margin::symmetric(HERO_MARGIN_X, HERO_MARGIN_Y))
                    .show(ui, |ui| {
                        ui.allocate_ui_with_layout(
                            egui::vec2(hw, HERO_INNER_H),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.set_min_size(egui::vec2(hw, HERO_INNER_H));
                                ui.set_max_height(HERO_INNER_H);
                                ui.spacing_mut().item_spacing.y = 0.0;

                                ui.allocate_ui_with_layout(
                                    egui::vec2(hw, HERO_TITLE_ROW_H),
                                    egui::Layout::left_to_right(egui::Align::Center),
                                    |ui| {
                                        ui.set_min_size(egui::vec2(hw, HERO_TITLE_ROW_H));
                                        ui.set_max_height(HERO_TITLE_ROW_H);
                                        ui.spacing_mut().item_spacing = egui::vec2(7.0, 0.0);
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(title_text)
                                                    .size(17.5)
                                                    .strong()
                                                    .color(title_col),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Extend),
                                        );
                                        pill_badge(ui, badge_text, badge_fg, badge_bg);
                                    },
                                );

                                let (sep, _) = ui.allocate_exact_size(
                                    egui::vec2(hw, HERO_DIVIDER_ROW_H),
                                    egui::Sense::hover(),
                                );
                                ui.painter().hline(
                                    sep.x_range(),
                                    sep.center().y,
                                    egui::Stroke::new(1.0_f32, p.border),
                                );

                                let win_str =
                                    format!("{:.1}%", (term.win_prob * 100.0).clamp(0.0, 100.0));
                                let prog_str = format!(
                                    "{} / {}",
                                    state.live.progress.current, state.live.progress.max
                                );
                                let qual_str = if state.live.quality.max > 0 {
                                    format!(
                                        "{} / {}",
                                        state.live.quality.current, state.live.quality.max
                                    )
                                } else {
                                    "纯完工".to_string()
                                };
                                let step_str = format!("#{}", state.live.step);
                                let prog_col = if term.completed { p.progress } else { p.danger };

                                let kpis = [
                                    ("终局胜率", win_str.as_str(), title_col),
                                    ("最终品质", qual_str.as_str(), p.quality),
                                    ("最终进展", prog_str.as_str(), prog_col),
                                    ("总工次", step_str.as_str(), p.text),
                                ];
                                draw_hero_kpi_row(ui, hw, HERO_KPI_ROW_H, kpi_gap_x, &kpis, p);
                            },
                        );
                    });
                false
            } else {
                // Clean true-idle Hero box (optically centered, ZERO fake recommendations)
                alt_frame(p)
                    .inner_margin(egui::Margin::symmetric(HERO_MARGIN_X, HERO_MARGIN_Y))
                    .show(ui, |ui| {
                        ui.allocate_ui_with_layout(
                            egui::vec2(hw, HERO_INNER_H),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                ui.set_min_size(egui::vec2(hw, HERO_INNER_H));
                                ui.set_max_height(HERO_INNER_H);
                                ui.spacing_mut().item_spacing.y = 0.0;
                                let is_suspended = state.live.session_phase
                                    == craft_session::SessionPhase::Suspended;
                                let top_pad = if is_suspended || state.live.window_connected {
                                    6.0
                                } else {
                                    13.0
                                };
                                ui.add_space(top_pad);
                                let headline = if is_suspended {
                                    "制作已挂起…"
                                } else if state.live.window_connected {
                                    "等待进入制作界面…"
                                } else if state.live.monitoring {
                                    "等待 FF14 游戏窗口…"
                                } else {
                                    "监控已暂停"
                                };
                                ui.label(
                                    egui::RichText::new(headline)
                                        .size(14.0)
                                        .strong()
                                        .color(p.text_secondary),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    egui::RichText::new(&state.live.window_status_text)
                                        .size(11.5)
                                        .color(p.text_muted),
                                );
                                if is_suspended {
                                    ui.add_space(3.0);
                                    ui.label(
                                        egui::RichText::new("制作窗恢复可见后自动继续推荐")
                                            .size(11.0)
                                            .color(p.text_muted),
                                    );
                                } else if state.live.window_connected {
                                    ui.add_space(3.0);
                                    ui.label(
                                        egui::RichText::new("打开制作窗口即自动开始推荐")
                                            .size(11.0)
                                            .color(p.text_muted),
                                    );
                                }
                            },
                        );
                    });
                false
            };

            if state.live.is_crafting || state.live.recommendations.len() > 1 {
                let has_makeup_target = state.config.experimental_cosmic_mission_mode
                    && state.live.cosmic_mission.state.is_active()
                    && state
                        .live
                        .cosmic_mission
                        .directive
                        .as_ref()
                        .and_then(|d| d.display_target_quality())
                        .is_some_and(|tq| tq < state.live.quality.max);
                ui.add_space(1.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(inner_w, ALT_BLOCK_H),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        ui.set_min_size(egui::vec2(inner_w, ALT_BLOCK_H));
                        ui.set_max_height(ALT_BLOCK_H);
                        ui.spacing_mut().item_spacing.y = ALT_ROW_GAP;
                        for idx in 0..2 {
                            if show_active_alts
                                && let Some(alt) = state.live.recommendations.get(idx + 1)
                            {
                                draw_alt_row(
                                    ui,
                                    inner_w,
                                    ALT_ROW_H,
                                    idx + 2,
                                    alt,
                                    caps.supports_expected_steps(),
                                    has_makeup_target,
                                    p,
                                );
                            } else {
                                draw_empty_alt_row(ui, inner_w, ALT_ROW_H, idx + 2, p);
                            }
                        }
                    },
                );
            }
        });
}

/// Minimum remaining track width required to keep Group 1 + Group 2 on ONE single row.
pub(crate) const STRATEGY_MIN_SINGLE_ROW_TRACK_W: f32 = 72.0;
/// Maximum track width cap so wide desktop viewports stay well-proportioned inline.
pub(crate) const STRATEGY_MAX_TRACK_W: f32 = 240.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StrategyBarLayout {
    pub single_row: bool,
    pub track_w: f32,
    pub group_gap: f32,
}

/// Pure flexible layout planner for the 2-group Strategy Bar:
/// Keeps Group 1 and Group 2 on a single horizontal row whenever the dynamically computed
/// remaining slider track width is `>= 72px` (clamped sensibly to `72..=240px`), and only
/// wraps Group 2 cleanly onto Row 2 when remaining track width genuinely falls below `72px`.
pub(crate) fn plan_strategy_bar_layout(
    inner_w: f32,
    group1_w: f32,
    group2_non_track_w: f32,
) -> StrategyBarLayout {
    let group_gap = if inner_w >= 620.0 { 16.0 } else { 12.0 };
    let safety_slack = 2.0_f32;
    let remaining_track_w = inner_w - group1_w - group_gap - group2_non_track_w - safety_slack;
    if remaining_track_w >= STRATEGY_MIN_SINGLE_ROW_TRACK_W {
        StrategyBarLayout {
            single_row: true,
            track_w: remaining_track_w.clamp(STRATEGY_MIN_SINGLE_ROW_TRACK_W, STRATEGY_MAX_TRACK_W),
            group_gap,
        }
    } else {
        let row2_track_w = (inner_w - group2_non_track_w - safety_slack)
            .clamp(STRATEGY_MIN_SINGLE_ROW_TRACK_W, STRATEGY_MAX_TRACK_W);
        StrategyBarLayout {
            single_row: false,
            track_w: row2_track_w,
            group_gap,
        }
    }
}

/// Always-present single-craft Cosmic duty-action limit control row (`宇宙技能限制` +
/// fixed-width `[-] N [+]` stepper `0..=99` + read-only `已用 N` counter + trailing badges).
///
/// Strict 2-layer dimming & zero-jitter rules:
/// 1. `!has_cosmic_duty` (Idle / Normal / Cosmic without SSH/MM): entire group is greyed out and
///    non-interactive; the checkbox renders as UNCHECKED without mutating persisted config.
/// 2. `has_cosmic_duty && limit_enabled`: checkbox is checked & clickable, stepper is clickable
///    (`-` disabled at `0`, `+` disabled at `99`), read-only `已用 N` highlights normally.
/// 3. `has_cosmic_duty && !limit_enabled`: checkbox is unchecked & clickable, stepper is greyed out
///    and non-interactive, read-only `已用 N` still updates live.
fn render_cosmic_duty_limit_row(
    ui: &mut egui::Ui,
    state: &AppState,
    inner_w: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let has_cosmic_duty = state.live.is_crafting
        && state.live.recipe_identified
        && state.live.cosmic_duty_state.action_kind.is_some();
    let mission_auto_managed = state.config.experimental_cosmic_mission_mode
        && state.live.cosmic_mission.state.is_active()
        && has_cosmic_duty;
    let limit_enabled = state.config.cosmic_duty_limit_enabled;
    let per_craft_limit = state
        .config
        .cosmic_duty_per_craft_limit
        .min(COSMIC_DUTY_LIMIT_MAX);

    let mut duty_st = state.live.cosmic_duty_state;
    let _ = duty_st.sync_limit_config(limit_enabled, per_craft_limit);

    ui.allocate_ui_with_layout(
        egui::vec2(inner_w, 24.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_size(egui::vec2(inner_w, 24.0));
            ui.set_max_height(24.0);
            ui.spacing_mut().item_spacing.x = 8.0;

            if mission_auto_managed {
                let font_id = egui::FontId::proportional(11.5);
                let mk_fmt = |color: egui::Color32| egui::TextFormat {
                    font_id: font_id.clone(),
                    color,
                    line_height: Some(14.0),
                    ..Default::default()
                };
                pill_badge(ui, "任务模式自动调度", p.text_secondary, p.surface_alt).on_hover_text(
                    "当前处于宇宙探索任务级模式，每步双路比价自动分配本炉技能次数（回退单炉或关闭实验开关后恢复手动单炉限制）",
                );

                let active_m = state.live.cosmic_mission.state.active();
                let (obs_rem, obs_max) = duty_st.pool_display();
                let pool_max = active_m.map_or(obs_max, |m| {
                    m.duty_charges_max_known
                        .max(m.duty_initial_charges)
                        .max(obs_max)
                });
                let pool_obs = match obs_rem {
                    Some(rem) => Some(rem.min(pool_max)),
                    None => active_m.map(|m| m.duty_charges_left.min(pool_max)),
                };
                let allow_now = state
                    .live
                    .cosmic_mission
                    .directive
                    .as_ref()
                    .is_none_or(|d| d.allow_duty_action());
                let pool_desc = match pool_obs {
                    Some(0) => format!("游戏内实际充能 0/{pool_max}（已耗尽）"),
                    Some(rem) => format!("游戏内实际充能 {rem}/{pool_max}"),
                    None => format!("游戏内实际充能 —/{pool_max}（未读到任务指令栏）"),
                };
                let mode_desc = if allow_now {
                    "任务模式自动调度（允许本炉使用）"
                } else {
                    "任务模式自动调度（本炉暂留备用）"
                };

                let mut job = egui::text::LayoutJob::default();
                job.append(
                    &format!("已用 {}", duty_st.used_this_craft),
                    0.0,
                    mk_fmt(p.text_secondary),
                );
                ui.add(egui::Label::new(job).wrap_mode(egui::TextWrapMode::Extend))
                    .on_hover_text(format!(
                        "本炉已用 {} 次 · {mode_desc} · {pool_desc}",
                        duty_st.used_this_craft,
                    ));

                if let Some(duty_kind) = duty_st.action_kind {
                    let skill_text = match pool_obs {
                        Some(rem) => format!("{} {rem}/{pool_max}", duty_kind.name_cn()),
                        None => format!("{} —/{pool_max}", duty_kind.name_cn()),
                    };
                    let (skill_fg, skill_bg) = match pool_obs {
                        Some(0) => (p.winrate, p.winrate_soft),
                        Some(_) if allow_now => (p.accent_text, p.accent_soft),
                        _ => (p.text_muted, p.surface_alt),
                    };
                    let skill_tip = format!(
                        "{}：{pool_desc} · 本炉已用 {} 次 · {mode_desc}",
                        duty_kind.name_cn(),
                        duty_st.used_this_craft,
                    );
                    pill_badge(ui, &skill_text, skill_fg, skill_bg).on_hover_text(skill_tip);
                }
                return;
            }

            // 1. Enable-limit checkbox: render unchecked when `!has_cosmic_duty` without
            //    ever overwriting persisted `config.cosmic_duty_limit_enabled`.
            let mut display_checked = has_cosmic_duty && limit_enabled;
            let checkbox_tip = if !has_cosmic_duty {
                "当前配方不含宇宙稳手或奇迹之材，开启宇宙探索任务技能配方后自动启用"
            } else if limit_enabled {
                "已启用本炉宇宙技能次数限制（立即生效并保存）；取消勾选则本炉不限次"
            } else {
                "本炉不限次（仍受配方最大充能与局内可用状态约束）；勾选后按右侧次数限制"
            };
            let cb_resp = custom_checkbox_ex(
                ui,
                "decision_cosmic_duty_limit_enabled",
                &mut display_checked,
                "宇宙技能限制",
                has_cosmic_duty,
                p,
            )
            .on_hover_text(checkbox_tip);
            if has_cosmic_duty && cb_resp.changed() {
                actions.push(Message::SetCosmicDutyLimitEnabled(display_checked));
            }

            // 2. Fixed-width compact numeric stepper `[-] N [+]` (0..=99, default 1)
            let stepper_enabled = has_cosmic_duty && limit_enabled;
            let stepper_tip = if !has_cosmic_duty {
                "仅在含宇宙稳手或奇迹之材的配方中可调整"
            } else if !limit_enabled {
                "勾选左侧「宇宙技能限制」后可调整本炉次数上限"
            } else {
                "本炉最多使用次数（0~99，受配方最大充能兜底；调整后立即生效并保存）"
            };
            if let Some(next_limit) = compact_u8_stepper(
                ui,
                "decision_cosmic_duty_limit_stepper",
                per_craft_limit,
                0,
                COSMIC_DUTY_LIMIT_MAX,
                stepper_enabled,
                stepper_tip,
                p,
            ) {
                actions.push(Message::SetCosmicDutyPerCraftLimit(next_limit));
            }

            // 3. Read-only in-craft usage counter (`已用 —` when greyed out; `已用 N` when active).
            let disabled_fg = if p.dark {
                egui::Color32::from_rgb(0x63, 0x6E, 0x7E)
            } else {
                egui::Color32::from_rgb(0x9C, 0xA3, 0xAF)
            };
            let font_id = egui::FontId::proportional(11.5);
            // Lock a fixed 14px line height so the counter galley height and baseline stay
            // strictly invariant across `—` vs ASCII digits even on headless Linux runners
            // without system CJK fonts.
            let mk_fmt = |color: egui::Color32| egui::TextFormat {
                font_id: font_id.clone(),
                color,
                line_height: Some(14.0),
                ..Default::default()
            };
            let (pool_obs, pool_max) = duty_st.pool_display();
            let limit_desc = if duty_st.limit_enabled {
                format!(
                    "每炉限制 {} 次（本炉余量 {}）",
                    duty_st.per_craft_limit,
                    duty_st.budget_remaining()
                )
            } else {
                "每炉不限次".to_string()
            };
            let pool_desc = match pool_obs {
                Some(0) => format!("游戏内实际充能 0/{pool_max}（已耗尽）"),
                Some(rem) => format!("游戏内实际充能 {rem}/{pool_max}"),
                None => format!("游戏内实际充能 —/{pool_max}（未读到任务指令栏）"),
            };
            let mut job = egui::text::LayoutJob::default();
            let counter_tip = if !has_cosmic_duty {
                job.append("已用 —", 0.0, mk_fmt(disabled_fg));
                "本炉宇宙技能已用次数（只读，每开新炉自动归零）".to_string()
            } else {
                job.append(
                    &format!("已用 {}", duty_st.used_this_craft),
                    0.0,
                    mk_fmt(p.text_secondary),
                );
                let src_desc = if duty_st.observed_pool_remaining.is_some() {
                    "依据任务指令栏 x/y 实测"
                } else {
                    "未读到任务指令栏 x/y，暂由状态追踪兜底"
                };
                format!(
                    "本炉已用 {} 次（{src_desc}）· {limit_desc} · {pool_desc}（求解器同时受每炉限制与游戏内实际充能约束）",
                    duty_st.used_this_craft,
                )
            };
            ui.add(egui::Label::new(job).wrap_mode(egui::TextWrapMode::Extend))
                .on_hover_text(counter_tip);

            // 4. Trailing active skill + live in-game pool charge pill (strictly after the
            //    fixed-position controls so Idle / Normal / Cosmic transitions produce 0.0px
            //    layout shift).
            if has_cosmic_duty && let Some(duty_kind) = duty_st.action_kind {
                let skill_text = match pool_obs {
                    Some(rem) => format!("{} {rem}/{pool_max}", duty_kind.name_cn()),
                    None => format!("{} —/{pool_max}", duty_kind.name_cn()),
                };
                let (skill_fg, skill_bg) = match pool_obs {
                    Some(0) => (p.winrate, p.winrate_soft),
                    Some(_) if duty_st.effective_usable() => (p.accent_text, p.accent_soft),
                    _ => (p.text_muted, p.surface_alt),
                };
                let skill_tip = match pool_obs {
                    Some(0) => format!(
                        "{}：游戏内实际充能 0/{pool_max}（已耗尽）· 本炉已用 {} 次 · {limit_desc}（当前无可用充能，暂不推荐）",
                        duty_kind.name_cn(),
                        duty_st.used_this_craft,
                    ),
                    Some(rem) if duty_st.effective_usable() => format!(
                        "{}：游戏内实际充能 {rem}/{pool_max} · 本炉已用 {} 次 · {limit_desc}（求解器同时受每炉限制与实际充能约束）",
                        duty_kind.name_cn(),
                        duty_st.used_this_craft,
                    ),
                    Some(rem) => format!(
                        "{}：游戏内实际充能 {rem}/{pool_max} · 已达本炉限制（已用 {} / 上限 {}），本炉暂不再推荐",
                        duty_kind.name_cn(),
                        duty_st.used_this_craft,
                        duty_st.per_craft_limit,
                    ),
                    None => format!(
                        "{}：未读到任务指令栏实际充能（上限 {pool_max}）· 本炉已用 {} 次 · {limit_desc}（暂由状态追踪兜底）",
                        duty_kind.name_cn(),
                        duty_st.used_this_craft,
                    ),
                };
                pill_badge(ui, &skill_text, skill_fg, skill_bg).on_hover_text(skill_tip);
            }
        },
    );
}

/// Flexible single-row Strategy Bar with custom semantic slider, ticks, center detent & vector icons:
/// - Group 1 (atomic): `策略` + `[自动 | 手动]` + `[自动·均衡]`
/// - Group 2 (atomic): `[shield]` `求稳` + `[custom semantic slider]` + `省步` `[bolt]` + `0.18%`
///
/// Stays cleanly on ONE row whenever remaining slider track width is `>= 72px` (filling the
/// right gap smoothly at 800x640 minimum width), and only wraps Group 2 onto Row 2 if the
/// remaining track width genuinely falls below `72px`.
pub(crate) fn render_strategy_bar(
    ui: &mut egui::Ui,
    state: &AppState,
    inner_w: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let effective_u = state.effective_speed_u();
    let rate_pct = state.current_lambda_pct_per_step();
    let stance = state.stance_label();
    let rate_text = format!("{rate_pct:.2}%");
    let sem_colors = strategy_semantic_colors(effective_u, state.config.speed_auto, p);

    let item_gap = 6.0_f32;
    let icon_gap = 3.0_f32;
    let slider_gap = 5.0_f32;

    // Exact width measurements matching our `item_spacing.x = 0.0` + explicit `add_space` layout
    let measure_prop = |text: &str, size: f32| -> f32 {
        ui.fonts_mut(|f| {
            f.layout_no_wrap(text.to_string(), egui::FontId::proportional(size), p.text)
                .size()
                .x
                .ceil()
        })
    };
    let measure_mono = |text: &str, size: f32| -> f32 {
        ui.fonts_mut(|f| {
            f.layout_no_wrap(text.to_string(), egui::FontId::monospace(size), p.text)
                .size()
                .x
                .ceil()
        })
    };

    let lbl_strategy_w = measure_prop("策略", 12.0);
    let seg_left_w = (measure_prop("自动", 12.0) + 20.0).max(42.0);
    let seg_right_w = (measure_prop("手动", 12.0) + 20.0).max(42.0);
    let seg_total_w = 4.0 + seg_left_w + 2.0 + seg_right_w;
    let stance_w = measure_prop(&stance, 11.5).max(measure_prop("自动·均衡", 11.5)) + 16.0;
    let group1_w = lbl_strategy_w + item_gap + seg_total_w + item_gap + stance_w;

    let lbl_safe_w = measure_prop("求稳", 11.0);
    let lbl_fast_w = measure_prop("省步", 11.0);
    let rate_w = measure_mono(&rate_text, 11.5).max(measure_mono("1.50%", 11.5));
    let group2_non_track_w = STRATEGY_ICON_SIZE
        + icon_gap
        + lbl_safe_w
        + slider_gap
        + STRATEGY_SLIDER_PAD_X * 2.0
        + slider_gap
        + lbl_fast_w
        + icon_gap
        + STRATEGY_ICON_SIZE
        + item_gap
        + rate_w;

    let layout = plan_strategy_bar_layout(inner_w, group1_w, group2_non_track_w);

    let (stance_fg, stance_bg) = if stance.contains("求稳") {
        (p.progress, p.progress_soft)
    } else if stance.contains("极速") || stance.contains("提速") {
        (p.danger, p.danger_soft)
    } else {
        (p.accent_text, p.accent_soft)
    };

    let draw_group1 = |ui: &mut egui::Ui, actions: &mut Vec<Message>| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add(
            egui::Label::new(egui::RichText::new("策略").size(12.0).color(p.text_muted))
                .wrap_mode(egui::TextWrapMode::Extend),
        );
        ui.add_space(item_gap);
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
        ui.add_space(item_gap);
        pill_badge(ui, &stance, stance_fg, stance_bg);
    };

    let draw_group2 = |ui: &mut egui::Ui, track_w: f32, actions: &mut Vec<Message>| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let safe_tip = "偏向稳健满品（降低步数惩罚，优先保满品率）";
        let fast_tip = "偏向极速省步（提高步数惩罚，更积极压缩总工次）";

        draw_strategy_shield_icon(ui, sem_colors.safe_icon, p.dark, safe_tip);
        ui.add_space(icon_gap);
        ui.add(
            egui::Label::new(egui::RichText::new("求稳").size(11.0).color(p.text_muted))
                .wrap_mode(egui::TextWrapMode::Extend),
        )
        .on_hover_text(safe_tip);
        ui.add_space(slider_gap);

        let mut u_val = effective_u.clamp(0.0, 1.0);
        let slider_tip = if state.config.speed_auto {
            "当前由 AI 根据满品率自动调节；拖动或点击滑块可切换为手动（中点 50% 带磁吸均衡刻度）"
        } else {
            "向左更求稳、向右更省步；拖动至中点附近自动磁吸对齐 50% 均衡点"
        };
        let slider_resp = strategy_slider(
            ui,
            "live_speed_slider",
            &mut u_val,
            track_w,
            state.config.speed_auto,
            p,
        )
        .on_hover_text(slider_tip);
        if slider_resp.changed() {
            actions.push(Message::SetSpeedManualU(u_val));
        }

        ui.add_space(slider_gap);
        ui.add(
            egui::Label::new(egui::RichText::new("省步").size(11.0).color(p.text_muted))
                .wrap_mode(egui::TextWrapMode::Extend),
        )
        .on_hover_text(fast_tip);
        ui.add_space(icon_gap);
        draw_strategy_bolt_icon(ui, sem_colors.fast_icon, fast_tip);
        ui.add_space(item_gap);

        ui.add(
            egui::Label::new(
                egui::RichText::new(&rate_text)
                    .size(11.5)
                    .monospace()
                    .color(p.text_secondary),
            )
            .wrap_mode(egui::TextWrapMode::Extend),
        )
        .on_hover_text("步数权重：每多走 1 步愿意牺牲的满品率折算权重（越低越求稳，越高越省步）");
    };

    if layout.single_row {
        ui.allocate_ui_with_layout(
            egui::vec2(inner_w, 24.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                draw_group1(ui, actions);
                ui.add_space(layout.group_gap);
                draw_group2(ui, layout.track_w, actions);
            },
        );
    } else {
        // Row 1: Atomic Group 1
        ui.allocate_ui_with_layout(
            egui::vec2(inner_w, 24.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                draw_group1(ui, actions);
            },
        );
        ui.add_space(4.0);
        // Row 2: Atomic Group 2 (only when remaining single-row track width < 72px)
        ui.allocate_ui_with_layout(
            egui::vec2(inner_w, 24.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                draw_group2(ui, layout.track_w, actions);
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_alt_row(
    ui: &mut egui::Ui,
    row_w: f32,
    row_h: f32,
    rank: usize,
    alt: &crate::state::RecommendationView,
    show_steps: bool,
    has_makeup_target: bool,
    p: Palette,
) {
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
        let win_prefix = if has_makeup_target {
            "达标"
        } else {
            "满品"
        };
        format!(
            "{win_prefix} {:.0}% · 均品 {} · CP {:+} 耐 {:+}{steps_part}",
            alt.win_prob * 100.0,
            alt.expected_quality,
            alt.delta_cp,
            alt.delta_durability
        )
    };

    let metric_w = ui.fonts_mut(|f| {
        f.layout_no_wrap(metric.clone(), egui::FontId::monospace(11.0), p.text_muted)
            .size()
            .x
            .ceil()
    });

    ui.allocate_ui_with_layout(
        egui::vec2(row_w, row_h),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_size(egui::vec2(row_w, row_h));
            ui.set_max_height(row_h);
            let row_max_x = ui.max_rect().max.x;
            let metric_guard_x = row_max_x - metric_w - 10.0;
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

            let reason_avail_w = (metric_guard_x - ui.cursor().min.x).max(0.0);
            if reason_avail_w >= 28.0 && !alt.reason_tag.is_empty() {
                ui.allocate_ui_with_layout(
                    egui::vec2(reason_avail_w, row_h),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_max_width(reason_avail_w);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&alt.reason_tag)
                                    .size(11.5)
                                    .color(p.text_muted),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&alt.reason_tag);
                    },
                );
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(&metric)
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
            ui.set_min_size(egui::vec2(row_w, row_h));
            ui.set_max_height(row_h);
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

fn render_chart_legend_chips(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    dot_badge(ui, "进展", p.progress, p.progress, p.progress_soft);
    dot_badge(ui, "品质", p.quality, p.quality, p.quality_soft);
    dot_badge(ui, "胜率", p.chart_winrate, p.winrate, p.winrate_soft);
    let show_dur = state.config.chart_show_durability;
    if legend_toggle_chip(ui, "耐久%", p.chart_durability, show_dur, p)
        .on_hover_text("切换显示耐久 (%) 辅助曲线")
        .clicked()
    {
        actions.push(Message::ToggleChartDurability(!show_dur));
    }
    let show_cp = state.config.chart_show_cp;
    if legend_toggle_chip(ui, "CP%", p.chart_cp, show_cp, p)
        .on_hover_text("切换显示制作力 (CP%) 辅助曲线")
        .clicked()
    {
        actions.push(Message::ToggleChartCp(!show_cp));
    }
}

fn telemetry_chart_card(
    ui: &mut egui::Ui,
    state: &AppState,
    chart_height: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    card_frame(p)
        .inner_margin(egui::Margin::symmetric(14, 11))
        .show(ui, |ui| {
            let inner_w = ui.available_width();
            ui.set_width(inner_w);

            let title_str = "进展 · 品质 · 胜率走势";
            let title_w = ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    title_str.to_string(),
                    egui::FontId::proportional(13.5),
                    p.text,
                )
                .size()
                .x
                .ceil()
            });
            let clear_w = if state.confirm_clear_chart_at.is_some() {
                168.0
            } else {
                52.0
            };
            let legend_w = 292.0; // 3 dot badges + 2 toggle chips + internal gaps
            let fits_one_row = inner_w >= title_w + 14.0 + legend_w + 6.0 + clear_w;

            let draw_clear_controls = |ui: &mut egui::Ui, actions: &mut Vec<Message>| {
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
            };

            if fits_one_row {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(title_str)
                                .size(13.5)
                                .strong()
                                .color(p.text),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        draw_clear_controls(ui, actions);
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
            } else {
                // Row 1: Title (left) + Clear button (right)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(title_str)
                                .size(13.5)
                                .strong()
                                .color(p.text),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        draw_clear_controls(ui, actions);
                    });
                });
                ui.add_space(5.0);
                // Row 2: Wrapped legend chips cleanly below title (zero collision!)
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                    render_chart_legend_chips(ui, state, p, actions);
                });
            }

            ui.add_space(7.0);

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
                HistoryOutcome::OcrLost => ("断开", p.text_muted, p.surface_alt),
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
                if let Some(ref rec) = record
                    && let Some(cat_badge) = history_record_category_badge(rec)
                {
                    pill_badge(ui, &cat_badge, p.text_muted, p.surface_alt);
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
            let inner_w = ui.available_width();
            ui.set_width(inner_w);

            let replay_title = "复盘走势 · 进展 / 品质 / 胜率 / 球色轨迹";
            let title_w = ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    replay_title.to_string(),
                    egui::FontId::proportional(13.5),
                    p.text,
                )
                .size()
                .x
                .ceil()
            });
            let has_sparse_badge = record
                .as_ref()
                .is_some_and(|rec| rec.total_steps >= 3 && state.replay_points.len() <= 2);
            let sparse_w = if has_sparse_badge { 130.0 } else { 0.0 };
            let fits_one_row = inner_w >= title_w + sparse_w + 14.0 + 292.0;

            if fits_one_row {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(replay_title)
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
                            &format!(
                                "仅记录首尾 ({}/{}步)",
                                state.replay_points.len(),
                                rec.total_steps
                            ),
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
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(replay_title)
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
                            &format!(
                                "仅记录首尾 ({}/{}步)",
                                state.replay_points.len(),
                                rec.total_steps
                            ),
                            p.winrate,
                            p.winrate_soft,
                        )
                        .on_hover_text(
                            "该历史记录仅包含少量首尾采样点，无法还原中间步骤；新录制的制作会逐工次绘制完整折线",
                        );
                    }
                });
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                    render_chart_legend_chips(ui, state, p, actions);
                });
            }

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
                                    HistoryOutcome::OcrLost => {
                                        ("断开", p.text_muted, p.surface_alt)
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

pub(crate) fn history_record_category_badge(
    rec: &telemetry::HistorySessionRecord,
) -> Option<String> {
    if rec.is_expert {
        return Some("高难配方".to_string());
    }
    if let Some(req_q) = rec.target_quality.filter(|&q| q > 0) {
        return Some(format!("需品质 {req_q}"));
    }
    if rec.is_collectable {
        let db = craft_session::RecipeDatabase::global();
        let confirmed_collectable = rec
            .recipe_id
            .and_then(|rid| db.recipe(rid))
            .map(|r| db.is_item_collectable(r.item_id))
            .unwrap_or(true);
        if confirmed_collectable {
            return Some("收藏品".to_string());
        }
    }
    None
}
