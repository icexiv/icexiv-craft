pub mod live;
pub mod notifications;
pub mod settings;

use craft_sim::DoHJob;
use eframe::egui;
use telemetry::{HistoryOutcome, HistorySessionSummary};

use crate::chart::ChartSourceMode;
use crate::icon_cache::{ItemIconCache, paint_item_icon_in_rect, resolve_recipe_icon_id};
use crate::sim_sandbox::{SIM_CONDITIONS, SimRecipeKind, SimScene, sim_condition_label_cn};
use crate::state::{
    AppState, ChangelogModalTab, HistoryFilter, Message, NavPage, SettingsTab,
    format_history_timestamp,
};
use crate::theme::{
    Palette, RADIUS_CARD, RADIUS_CONTROL, RADIUS_PILL, SidebarIconKind, alt_frame, chip_button,
    condition_colors, condition_dot_color, condition_effect_cn, condition_label_cn, dot_badge,
    pill_badge, primary_button, secondary_button, sidebar_icon_button_at, toggle_switch,
};

/// Fixed minimalist sidebar width (never folds or mutates across window widths).
pub const SIDEBAR_WIDTH: f32 = 236.0;

/// Fixed minimalist global bottom status bar height.
pub const STATUS_BAR_HEIGHT: f32 = 24.0;

/// Desktop scroll source: allow wheel/trackpad + scrollbar drag, strictly disable left-click drag-to-scroll.
pub const DESKTOP_SCROLL_SOURCE: egui::scroll_area::ScrollSource =
    egui::scroll_area::ScrollSource {
        scroll_bar: true,
        drag: false,
        mouse_wheel: true,
    };

pub fn show(ctx: &egui::Context, state: &mut AppState) {
    state.sync_system_theme(ctx.system_theme().map(|t| t == egui::Theme::Dark));
    let p = state.palette();
    let mut actions: Vec<Message> = Vec::new();

    // Global desktop keyboard shortcut: Esc closes Changelog modal, exits manual stats edit, Settings, or Replay
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        if state.changelog_modal.is_some() {
            actions.push(Message::CloseChangelogModal);
        } else if state.stats_editing {
            actions.push(Message::CancelManualStatsEdit);
        } else if state.page == NavPage::Settings || state.chart_mode == ChartSourceMode::Replay {
            actions.push(Message::SelectLiveSession);
        }
    }

    // Persistent minimalist 24px bottom status bar (full width, 1px top divider, light/dark adaptive)
    let status_bar_bg = if p.dark { p.sidebar_bg } else { p.surface_alt };
    egui::TopBottomPanel::bottom("status_bar")
        .resizable(false)
        .exact_height(STATUS_BAR_HEIGHT)
        .frame(
            egui::Frame::new()
                .fill(status_bar_bg)
                .stroke(egui::Stroke::NONE)
                .inner_margin(egui::Margin::symmetric(12, 0)),
        )
        .show(ctx, |ui| {
            let panel_rect = ui.max_rect().expand2(egui::vec2(12.0, 0.0));
            ui.painter().line_segment(
                [
                    egui::pos2(panel_rect.min.x, panel_rect.min.y + 0.5),
                    egui::pos2(panel_rect.max.x, panel_rect.min.y + 0.5),
                ],
                egui::Stroke::new(1.0_f32, p.border),
            );
            render_status_bar(ui, state, p, &mut actions);
        });

    // Minimalist bottom sandbox control bar — ONLY rendered in `--sim` mode (zero footprint in production)
    if state.sim_mode {
        egui::TopBottomPanel::bottom("sim_sandbox_bar")
            .resizable(false)
            .exact_height(34.0)
            .frame(
                egui::Frame::new()
                    .fill(p.sidebar_bg)
                    .stroke(egui::Stroke::NONE)
                    .inner_margin(egui::Margin::symmetric(12, 4)),
            )
            .show(ctx, |ui| {
                let panel_rect = ui.max_rect().expand2(egui::vec2(12.0, 4.0));
                ui.painter().line_segment(
                    [
                        egui::pos2(panel_rect.min.x, panel_rect.min.y + 0.5),
                        egui::pos2(panel_rect.max.x, panel_rect.min.y + 0.5),
                    ],
                    egui::Stroke::new(1.0_f32, p.border),
                );
                render_sim_sandbox_bar(ui, state, p, &mut actions);
            });
    }

    // Unified minimalist fixed-width left sidebar:
    // Top pinned brand header + middle scrollable history + bottom anchored unified live card & profile
    egui::SidePanel::left("icexiv_sidebar")
        .resizable(false)
        .exact_width(SIDEBAR_WIDTH)
        .frame(
            egui::Frame::new()
                .fill(p.sidebar_bg)
                .stroke(egui::Stroke::NONE)
                .inner_margin(egui::Margin::symmetric(10, 10)),
        )
        .show(ctx, |ui| {
            let panel_rect = ui.max_rect().expand2(egui::vec2(10.0, 10.0));
            ui.painter().line_segment(
                [
                    egui::pos2(panel_rect.max.x - 0.5, panel_rect.min.y),
                    egui::pos2(panel_rect.max.x - 0.5, panel_rect.max.y),
                ],
                egui::Stroke::new(1.0_f32, p.border),
            );

            render_sidebar(ui, state, p, &mut actions);
        });

    // Main Central Workspace: sticky top control bar + independently scrollable content area
    egui::CentralPanel::default()
        .frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin {
            left: 12,
            right: 12,
            top: 12,
            bottom: 10,
        }))
        .show(ctx, |ui| {
            live::topbar_card(ui, state, p, &mut actions);
            if state.page == NavPage::Settings {
                ui.add_space(10.0);
                settings::settings_header_bar(ui, state, p, &mut actions);
            }
            ui.add_space(10.0);

            egui::ScrollArea::vertical()
                .id_salt((
                    "central_scroll",
                    state.page,
                    state.settings_tab,
                    state.chart_mode,
                ))
                .scroll_source(DESKTOP_SCROLL_SOURCE)
                .animated(!state.scroll_to_ffxiv_paths)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    match state.page {
                        NavPage::Live => live::show(ui, state, p, &mut actions),
                        NavPage::Settings => settings::show(ui, state, p, &mut actions),
                    }
                    ui.add_space(6.0);
                });
        });

    // Bottom-right floating version update card (zero layout shift),
    // character profile & manual stats editor modal (opened via sidebar「修正」button),
    // and centered In-App Changelog Viewer Modal.
    notifications::show_bottom_right_notifications(ctx, state, p, &mut actions);
    if state.stats_editing {
        render_profile_editor_modal(ctx, state, p, &mut actions);
    }
    notifications::show_changelog_modal(ctx, state, p, &mut actions);

    for msg in actions {
        state.update(msg);
    }
}

fn render_status_bar(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let connected = state.live.monitoring && state.live.window_connected;
    let dot_color = if connected { p.progress } else { p.text_muted };
    let conn_label = if !state.live.monitoring {
        "监控已暂停".to_string()
    } else if state.live.window_connected {
        if let Some((w, h)) = state.live.frame_size.filter(|(w, h)| *w > 0 && *h > 0) {
            format!("已连接 FF14 ({w}×{h})")
        } else {
            "已连接 FF14".to_string()
        }
    } else {
        "未检测到 FF14".to_string()
    };
    let capture_ms_label = state
        .live
        .monitoring
        .then_some(state.live.capture_ms)
        .flatten()
        .map(|ms| format!("· {ms:.1}ms"));

    let left_tip = format!(
        "抓帧后端: {} · 缩放: {:.2}x",
        state.live.capture_backend_label, state.live.buffer_to_game_scale
    );

    let version_text = state.version_badge_text();
    let version_tip = if let Some(full_sha) = state
        .identity
        .commit
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        format!("Commit: {full_sha}\n点击查看更新日志 · 右键复制版本信息")
    } else {
        "点击查看更新日志 · 右键复制版本信息".to_string()
    };

    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);

        // Bottom-left: connection status dot + clean connection label + capture latency (ms)
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
        ui.painter()
            .circle_filled(dot_rect.center(), 3.5, dot_color);

        let conn_resp = ui.add(
            egui::Label::new(
                egui::RichText::new(&conn_label)
                    .size(11.0)
                    .color(if connected {
                        p.text_secondary
                    } else {
                        p.text_muted
                    }),
            )
            .wrap_mode(egui::TextWrapMode::Extend),
        );
        if connected {
            conn_resp.on_hover_text(&left_tip);
        }

        if let Some(ms_txt) = capture_ms_label {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(ms_txt)
                        .size(10.8)
                        .monospace()
                        .color(p.text_muted),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            )
            .on_hover_text(&left_tip);
        }

        // Quiet inline status-bar notice (replaces generic floating toasts & noisy top banners)
        if let Some(ref notice) = state.notice_banner {
            let notice_max_w = (ui.available_width() - 250.0).max(0.0);
            if notice_max_w >= 80.0 {
                ui.add(
                    egui::Label::new(egui::RichText::new("·").size(10.8).color(p.text_muted))
                        .wrap_mode(egui::TextWrapMode::Extend),
                );
                let fg = if notice.is_error {
                    p.danger
                } else {
                    p.text_secondary
                };
                let tip = if notice.is_error {
                    format!("{}\n点击关闭", notice.text)
                } else {
                    notice.text.clone()
                };
                let sense = if notice.is_error {
                    egui::Sense::click()
                } else {
                    egui::Sense::hover()
                };
                let mut dismissed = false;
                ui.allocate_ui_with_layout(
                    egui::vec2(notice_max_w, STATUS_BAR_HEIGHT - 2.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        let resp = ui
                            .add(
                                egui::Label::new(
                                    egui::RichText::new(&notice.text).size(10.8).color(fg),
                                )
                                .truncate()
                                .sense(sense),
                            )
                            .on_hover_text(tip);
                        if notice.is_error && resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if notice.is_error && resp.clicked() {
                            dismissed = true;
                        }
                    },
                );
                if dismissed {
                    actions.push(Message::DismissBanner);
                }
            }
        }

        // Bottom-right: clickable version + short commit hash with full SHA tooltip & copy feedback
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);

            let ver_galley = ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    version_text.clone(),
                    egui::FontId::monospace(10.8),
                    p.text_muted,
                )
            });
            let ver_sz = egui::vec2(ver_galley.size().x + 4.0, STATUS_BAR_HEIGHT - 2.0);
            let (ver_rect, ver_resp) = ui.allocate_exact_size(ver_sz, egui::Sense::click());
            if ver_resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            if ui.is_rect_visible(ver_rect) {
                let fg = if ver_resp.hovered() {
                    p.text
                } else {
                    p.text_muted
                };
                let galley = ui.fonts_mut(|f| {
                    f.layout_no_wrap(version_text.clone(), egui::FontId::monospace(10.8), fg)
                });
                ui.painter().galley(
                    egui::pos2(
                        ver_rect.min.x + 2.0,
                        (ver_rect.center().y - galley.size().y * 0.5).round(),
                    ),
                    galley,
                    fg,
                );
            }
            let ver_resp = ver_resp.on_hover_text(version_tip);
            if ver_resp.clicked() {
                actions.push(Message::OpenChangelogModal(
                    ChangelogModalTab::CurrentHistory,
                ));
            } else if ver_resp.secondary_clicked() {
                ui.ctx().copy_text(state.version_copy_text());
                actions.push(Message::MarkVersionCopied);
            }

            if let Some(pill_resp) = notifications::status_bar_update_pill(ui, state, p)
                && pill_resp.clicked()
            {
                actions.push(Message::ReopenUpdateCard);
            }

            if state.version_copied_at.is_some() {
                ui.add(
                    egui::Label::new(egui::RichText::new("✓ 已复制").size(10.5).color(p.progress))
                        .wrap_mode(egui::TextWrapMode::Extend),
                );
            }
        });
    });
}

fn render_sidebar(ui: &mut egui::Ui, state: &mut AppState, p: Palette, actions: &mut Vec<Message>) {
    let nav_w = ui.available_width();

    // Clean restrained single-line brand header (version moved to bottom-right status bar)
    // with pixel-exact shared vertical centerline across title and both 26x26 vector icon buttons.
    let (header_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 30.0), egui::Sense::hover());
    let center_y = header_rect.center().y.round();

    if ui.is_rect_visible(header_rect) {
        let title_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                "icexiv-craft-helper".to_string(),
                egui::FontId::proportional(13.0),
                p.text,
            )
        });
        let top_y = (center_y - title_galley.size().y * 0.5).round();
        let text_x = header_rect.min.x + 2.0;
        ui.painter()
            .galley(egui::pos2(text_x, top_y), title_galley, p.text);
    }

    let btn_sz = 26.0_f32;
    let btn_gap = 4.0_f32;
    let gear_rect = egui::Rect::from_center_size(
        egui::pos2(header_rect.max.x - btn_sz * 0.5, center_y),
        egui::vec2(btn_sz, btn_sz),
    );
    let theme_rect = egui::Rect::from_center_size(
        egui::pos2(gear_rect.min.x - btn_gap - btn_sz * 0.5, center_y),
        egui::vec2(btn_sz, btn_sz),
    );

    let (theme_icon, theme_tip) = if p.dark {
        (SidebarIconKind::Sun, "切换浅色外观")
    } else {
        (SidebarIconKind::Moon, "切换深色外观")
    };
    if sidebar_icon_button_at(ui, theme_rect, "theme", theme_icon, false, theme_tip, p).clicked() {
        actions.push(Message::ToggleThemeQuick);
    }

    let settings_active = state.page == NavPage::Settings;
    let settings_tip = if settings_active {
        "返回实时助手"
    } else {
        "设置"
    };
    if sidebar_icon_button_at(
        ui,
        gear_rect,
        "settings",
        SidebarIconKind::SettingsGear,
        settings_active,
        settings_tip,
        p,
    )
    .clicked()
    {
        if settings_active {
            actions.push(Message::SelectLiveSession);
        } else {
            actions.push(Message::NavigateToSettingsTab(SettingsTab::General));
        }
    }

    ui.add_space(8.0);
    let (sep_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 1.0), egui::Sense::hover());
    ui.painter().rect_filled(sep_rect, 0, p.border);
    ui.add_space(8.0);

    // Zone 1: Scrollable Recent Crafting History List with quick outcome filter & pagination
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        ui.add(
            egui::Label::new(
                egui::RichText::new("最近记录")
                    .size(11.5)
                    .strong()
                    .color(p.text_muted),
            )
            .wrap_mode(egui::TextWrapMode::Extend),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("{} 炉", state.history_stats.total_sessions))
                        .size(10.5)
                        .monospace()
                        .color(p.text_muted),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
        });
    });
    ui.add_space(4.0);

    // Compact outcome filter bar: 全部 / 满品 / 炸炉
    ui.horizontal(|ui| {
        ui.add_space(2.0);
        ui.spacing_mut().item_spacing.x = 4.0;
        for f in HistoryFilter::ALL {
            let active = state.history_filter == f;
            let (bg, border, fg) = if active {
                (p.accent_soft, p.accent.gamma_multiply(0.55), p.accent_text)
            } else {
                (p.surface, p.border, p.text_muted)
            };
            if chip_button(ui, f.label(), bg, border, fg, false).clicked() && !active {
                actions.push(Message::SetHistoryFilter(f));
            }
        }
    });
    ui.add_space(5.0);

    // Measure/estimate bottom zone (unified live card + character profile) so history fills exact remaining space.
    let on_live_page = state.page == NavPage::Live && state.chart_mode == ChartSourceMode::Live;
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    let zone3_mem_id = ui.id().with((
        "sidebar_zone3_h",
        state.live.active_buffs.len(),
        [
            on_live_page,
            state.live.is_crafting,
            state.live.recipe_identified,
            is_suspended,
            state.live.window_connected,
            state.live.monitoring,
            state.dat_mapped_skill_count > 0,
            state.live.cosmic_steady_hand_charges > 0,
            state.live.material_miracle_charges > 0,
            state.is_manual_stats_override(),
            state
                .config
                .synced_jobs
                .contains(&state.config.selected_job),
        ],
    ));
    let default_zone3_h = if on_live_page && state.live.is_crafting {
        236.0
    } else {
        136.0
    };
    let est_zone3_h = ui
        .ctx()
        .data(|d| d.get_temp::<f32>(zone3_mem_id))
        .unwrap_or(default_zone3_h);

    let avail_for_mid_and_bot = ui.available_height();
    let scroll_h = (avail_for_mid_and_bot - est_zone3_h - 4.0).max(52.0);
    let current_page = state.page;
    let current_chart_mode = state.chart_mode;
    let selected_replay_id = state.selected_replay_id.as_deref();
    let history_filter = state.history_filter;
    let total_sessions = state.history_stats.total_sessions as usize;
    let loaded_count = state.history_recent.len();
    let filtered_rows: Vec<&HistorySessionSummary> = state
        .history_recent
        .iter()
        .filter(|r| history_filter.matches(r))
        .collect();
    let icon_cache = &mut state.icon_cache;
    egui::ScrollArea::vertical()
        .id_salt("sidebar_recent_history_scroll")
        .scroll_source(DESKTOP_SCROLL_SOURCE)
        .max_height(scroll_h)
        .min_scrolled_height(scroll_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.set_width(nav_w);
            if filtered_rows.is_empty() {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    let empty_msg = if loaded_count == 0 {
                        "暂无制作记录"
                    } else {
                        "当前筛选下无记录"
                    };
                    ui.label(
                        egui::RichText::new(empty_msg)
                            .size(11.5)
                            .color(p.text_muted),
                    );
                });
            } else {
                for row in filtered_rows {
                    let is_selected = current_page == NavPage::Live
                        && current_chart_mode == ChartSourceMode::Replay
                        && selected_replay_id == Some(row.id.as_str());
                    if sidebar_history_item(ui, nav_w, row, is_selected, icon_cache, p).clicked() {
                        actions.push(Message::SelectReplaySession(row.id.clone()));
                    }
                    ui.add_space(3.0);
                }
            }

            if total_sessions > loaded_count {
                ui.add_space(6.0);
                ui.vertical_centered(|ui| {
                    if secondary_button(ui, "加载更多", p).clicked() {
                        actions.push(Message::LoadMoreHistory);
                    }
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "已显示 {loaded_count} / 共 {total_sessions} 炉"
                        ))
                        .size(10.0)
                        .color(p.text_muted),
                    );
                });
            }
        });

    // Zone 3: Bottom Anchored Craft Status & Character Profile Panel
    let zone3_start_y = ui.cursor().min.y;
    render_sidebar_bottom_panel(ui, state, nav_w, on_live_page, p, actions);
    let actual_zone3_h = (ui.min_rect().max.y - zone3_start_y).ceil().max(40.0);
    ui.ctx()
        .data_mut(|d| d.insert_temp(zone3_mem_id, actual_zone3_h));
    if (actual_zone3_h - est_zone3_h).abs() > 0.5 {
        ui.ctx().request_repaint();
    }
}

fn render_sidebar_bottom_panel(
    ui: &mut egui::Ui,
    state: &mut AppState,
    nav_w: f32,
    on_live_page: bool,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    // Clean top divider separating history scroll area from anchored unified live card + profile footer
    ui.add_space(4.0);
    let (sep_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 1.0), egui::Sense::hover());
    ui.painter().rect_filled(sep_rect, 0, p.border);
    ui.add_space(7.0);

    render_sidebar_unified_live_card(ui, state, nav_w, on_live_page, p, actions);

    ui.add_space(7.0);
    let (sub_sep, _) = ui.allocate_exact_size(egui::vec2(nav_w, 1.0), egui::Sense::hover());
    ui.painter()
        .rect_filled(sub_sep, 0, p.border.gamma_multiply(0.8));
    ui.add_space(6.0);

    render_sidebar_profile_summary(ui, state, nav_w, p, actions);
}

fn sidebar_live_header_title(ui: &mut egui::Ui, dot_color: egui::Color32, title_fg: egui::Color32) {
    let galley = ui.fonts_mut(|f| {
        f.layout_no_wrap(
            "当前实时".to_string(),
            egui::FontId::proportional(11.8),
            title_fg,
        )
    });
    let dot_r = 3.2_f32;
    let dot_gap = 5.0_f32;
    let desired = egui::vec2(
        (dot_r * 2.0 + dot_gap + galley.size().x).ceil(),
        galley.size().y.ceil().max(17.0),
    );
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let dot_c = egui::pos2(rect.min.x + dot_r, rect.center().y);
        ui.painter().circle_filled(dot_c, dot_r, dot_color);
        ui.painter().galley(
            egui::pos2(
                rect.min.x + dot_r * 2.0 + dot_gap,
                (rect.center().y - galley.size().y * 0.5).round(),
            ),
            galley,
            title_fg,
        );
    }
}

fn render_sidebar_unified_live_card(
    ui: &mut egui::Ui,
    state: &mut AppState,
    nav_w: f32,
    on_live_page: bool,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    let live_dot_color = if state.live.is_crafting {
        if !state.live.recipe_identified {
            p.accent
        } else if let Some(term) = state.live.terminal_outcome {
            if !term.completed {
                p.danger
            } else if term.reached_goal || term.pure_completion {
                p.progress
            } else {
                p.winrate
            }
        } else {
            p.progress
        }
    } else if is_suspended {
        p.winrate
    } else if state.live.window_connected {
        p.accent
    } else {
        p.text_muted
    };

    let title_fg = if on_live_page { p.accent_text } else { p.text };
    let neutral_badge_bg = if on_live_page {
        if p.dark { p.surface_alt } else { p.surface }
    } else {
        p.surface_alt
    };
    let track_bg = if on_live_page {
        if p.dark {
            egui::Color32::from_rgb(0x26, 0x3A, 0x5A)
        } else {
            egui::Color32::from_rgb(0xD4, 0xDF, 0xF0)
        }
    } else {
        p.track_bg
    };

    let card_id = ui.id().with("sidebar_unified_live_card");
    let bg_idx = ui.painter().add(egui::Shape::Noop);
    let inner = egui::Frame::new()
        .fill(egui::Color32::TRANSPARENT)
        .stroke(egui::Stroke::NONE)
        .inner_margin(egui::Margin::symmetric(9, 8))
        .show(ui, |ui| {
            let inner_w = (nav_w - 18.0).max(120.0);
            ui.set_width(inner_w);

            if on_live_page && state.live.is_crafting && state.live.recipe_identified {
                render_sidebar_active_craft(
                    ui,
                    state,
                    inner_w,
                    live_dot_color,
                    title_fg,
                    neutral_badge_bg,
                    track_bg,
                    p,
                );
            } else if on_live_page && state.live.is_crafting {
                render_sidebar_identifying_craft(
                    ui,
                    state,
                    inner_w,
                    live_dot_color,
                    title_fg,
                    neutral_badge_bg,
                    track_bg,
                    p,
                );
            } else if !on_live_page && state.live.is_crafting {
                render_sidebar_compact_active_summary(
                    ui,
                    state,
                    inner_w,
                    live_dot_color,
                    title_fg,
                    p,
                );
            } else {
                render_sidebar_idle_status(
                    ui,
                    state,
                    inner_w,
                    live_dot_color,
                    title_fg,
                    neutral_badge_bg,
                    p,
                );
            }
        });

    let card_rect = inner.response.rect;
    let hovered = if !on_live_page {
        let resp = ui.interact(card_rect, card_id, egui::Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let resp = resp.on_hover_text("点击返回当前实时");
        if resp.clicked() {
            actions.push(Message::SelectLiveSession);
        }
        resp.hovered()
    } else {
        false
    };

    let (bg, stroke) = if on_live_page {
        (
            p.accent_soft,
            egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.55)),
        )
    } else if hovered {
        (p.surface_hover, egui::Stroke::new(1.0_f32, p.border_strong))
    } else {
        (
            p.surface_alt.gamma_multiply(0.75),
            egui::Stroke::new(1.0_f32, p.border),
        )
    };

    ui.painter().set(
        bg_idx,
        egui::Shape::Rect(egui::epaint::RectShape::new(
            card_rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            bg,
            stroke,
            egui::StrokeKind::Inside,
        )),
    );
}

#[allow(clippy::too_many_arguments)]
fn render_sidebar_active_craft(
    ui: &mut egui::Ui,
    state: &mut AppState,
    inner_w: f32,
    dot_color: egui::Color32,
    title_fg: egui::Color32,
    neutral_badge_bg: egui::Color32,
    track_bg: egui::Color32,
    p: Palette,
) {
    let (cond_bg, cond_fg) = condition_colors(state.live.condition, p.dark);
    let live_icon_id = state
        .live
        .item_icon_id
        .or_else(|| resolve_recipe_icon_id(state.live.recipe_id, &state.live.recipe_name));

    // Row 1: Unified header `● 当前实时` + `#step` + condition badge + recipe category tag
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
        sidebar_live_header_title(ui, dot_color, title_fg);
        sidebar_compact_badge(
            ui,
            &format!("#{}", state.live.step),
            p.text,
            neutral_badge_bg,
            true,
        )
        .on_hover_text(format!("当前工次 #{}", state.live.step));
        sidebar_compact_badge(
            ui,
            condition_label_cn(state.live.condition),
            cond_fg,
            cond_bg,
            false,
        )
        .on_hover_text(format!(
            "{}：{}",
            condition_label_cn(state.live.condition),
            condition_effect_cn(state.live.condition)
        ));
        sidebar_compact_badge(
            ui,
            state.live.recipe_category.label().as_ref(),
            p.text_muted,
            neutral_badge_bg,
            false,
        );
    });

    ui.add_space(5.0);

    // Row 2: Recipe icon + cleanly elided recipe name (with full-name hover tooltip)
    let (title_rect, title_resp) =
        ui.allocate_exact_size(egui::vec2(inner_w, 20.0), egui::Sense::hover());
    if ui.is_rect_visible(title_rect) {
        let icon_sz = 18.0;
        let icon_rect = egui::Rect::from_min_size(
            egui::pos2(title_rect.min.x, title_rect.center().y - icon_sz * 0.5),
            egui::vec2(icon_sz, icon_sz),
        );
        paint_item_icon_in_rect(ui, &mut state.icon_cache, live_icon_id, icon_rect, p);
        let text_left = icon_rect.max.x + 6.0;
        let max_w = (title_rect.max.x - text_left).max(24.0);
        let name_galley = layout_truncated_single_line(
            ui,
            &state.live.recipe_name,
            egui::FontId::proportional(12.2),
            p.text,
            max_w,
        );
        ui.painter().galley(
            egui::pos2(
                text_left,
                (title_rect.center().y - name_galley.size().y * 0.5).round(),
            ),
            name_galley,
            p.text,
        );
    }
    title_resp.on_hover_text(&state.live.recipe_name);

    ui.add_space(6.0);

    // Slim Progress & Quality bars
    let prog_pct = (state.live.progress.current as f32 / state.live.progress.max.max(1) as f32)
        .clamp(0.0, 1.0);
    let qual_pct =
        (state.live.quality.current as f32 / state.live.quality.max.max(1) as f32).clamp(0.0, 1.0);
    let target_ratio =
        (state.live.target_quality as f32 / state.live.quality.max.max(1) as f32).clamp(0.0, 1.0);

    let prog_val = format!(
        "{}/{} ({:.0}%)",
        state.live.progress.current,
        state.live.progress.max,
        prog_pct * 100.0
    );
    let qual_val = if state.live.quality.max > 0 {
        format!(
            "{}/{} ({:.0}%)",
            state.live.quality.current,
            state.live.quality.max,
            qual_pct * 100.0
        )
    } else {
        "纯完工配方".to_string()
    };

    sidebar_slim_progress_bar(
        ui, inner_w, "进展", &prog_val, prog_pct, None, p.progress, track_bg, p,
    );
    ui.add_space(5.0);
    sidebar_slim_progress_bar(
        ui,
        inner_w,
        "品质",
        &qual_val,
        qual_pct,
        (state.live.quality.max > 0).then_some(target_ratio),
        p.quality,
        track_bg,
        p,
    );

    ui.add_space(6.0);

    // Compact Durability + CP row
    let res_text = format!(
        "耐 {}/{} · CP {}/{}",
        state.live.durability.current,
        state.live.durability.max,
        state.live.cp.current,
        state.live.cp.max
    );
    ui.add(
        egui::Label::new(
            egui::RichText::new(res_text)
                .size(11.0)
                .monospace()
                .color(p.text_secondary),
        )
        .wrap_mode(egui::TextWrapMode::Extend),
    );

    ui.add_space(5.0);

    // Wrapped buff chips
    let has_cosmic_sh = state.live.cosmic_steady_hand_charges > 0
        && state
            .active_model
            .capabilities
            .supports_cosmic_steady_hand();
    let has_material_miracle = state.live.material_miracle_charges > 0;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.5);
        if has_cosmic_sh {
            sidebar_compact_badge(
                ui,
                &format!("宇宙稳手 {}次", state.live.cosmic_steady_hand_charges),
                p.accent_text,
                neutral_badge_bg,
                false,
            );
        }
        if has_material_miracle {
            sidebar_compact_badge(
                ui,
                &format!("奇迹之材 {}次", state.live.material_miracle_charges),
                p.accent_text,
                neutral_badge_bg,
                false,
            );
        }
        for buff in &state.live.active_buffs {
            sidebar_compact_badge(ui, buff, p.quality, p.quality_soft, false);
        }
        if !has_cosmic_sh && !has_material_miracle && state.live.active_buffs.is_empty() {
            ui.add(
                egui::Label::new(
                    egui::RichText::new("无活跃增益")
                        .size(10.5)
                        .color(p.text_muted),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn render_sidebar_identifying_craft(
    ui: &mut egui::Ui,
    state: &AppState,
    inner_w: f32,
    dot_color: egui::Color32,
    title_fg: egui::Color32,
    neutral_badge_bg: egui::Color32,
    track_bg: egui::Color32,
    p: Palette,
) {
    let (cond_bg, cond_fg) = condition_colors(state.live.condition, p.dark);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
        sidebar_live_header_title(ui, dot_color, title_fg);
        sidebar_compact_badge(ui, "识别中", p.accent_text, neutral_badge_bg, false);
        if state.live.step > 0 {
            sidebar_compact_badge(
                ui,
                &format!("#{}", state.live.step),
                p.text,
                neutral_badge_bg,
                true,
            );
        }
        sidebar_compact_badge(
            ui,
            condition_label_cn(state.live.condition),
            cond_fg,
            cond_bg,
            false,
        );
    });

    ui.add_space(4.0);
    ui.add(
        egui::Label::new(
            egui::RichText::new("正在识别配方…")
                .size(11.5)
                .color(p.text_secondary),
        )
        .wrap_mode(egui::TextWrapMode::Extend),
    );

    ui.add_space(5.0);

    let (prog_val, prog_pct) = if state.live.progress.max > 0 {
        let pct = (state.live.progress.current as f32 / state.live.progress.max.max(1) as f32)
            .clamp(0.0, 1.0);
        (
            format!(
                "{}/{} ({:.0}%)",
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
        let pct = (state.live.quality.current as f32 / state.live.quality.max.max(1) as f32)
            .clamp(0.0, 1.0);
        (
            format!(
                "{}/{} ({:.0}%)",
                state.live.quality.current,
                state.live.quality.max,
                pct * 100.0
            ),
            pct,
        )
    } else {
        ("— / —".to_string(), 0.0)
    };

    sidebar_slim_progress_bar(
        ui, inner_w, "进展", &prog_val, prog_pct, None, p.progress, track_bg, p,
    );
    ui.add_space(5.0);
    sidebar_slim_progress_bar(
        ui, inner_w, "品质", &qual_val, qual_pct, None, p.quality, track_bg, p,
    );
    ui.add_space(6.0);

    let dur_txt = if state.live.durability.max > 0 {
        format!(
            "耐 {}/{} · CP {}/{}",
            state.live.durability.current,
            state.live.durability.max,
            state.live.cp.current,
            state.live.cp.max
        )
    } else {
        format!(
            "耐 —/— · CP {}/{}",
            state.live.cp.current, state.live.cp.max
        )
    };
    ui.add(
        egui::Label::new(
            egui::RichText::new(dur_txt)
                .size(11.0)
                .monospace()
                .color(p.text_muted),
        )
        .wrap_mode(egui::TextWrapMode::Extend),
    );
}

fn render_sidebar_idle_status(
    ui: &mut egui::Ui,
    state: &AppState,
    inner_w: f32,
    dot_color: egui::Color32,
    title_fg: egui::Color32,
    neutral_badge_bg: egui::Color32,
    p: Palette,
) {
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    let (tag_txt, tag_fg, tag_bg, line1, line2) = if is_suspended {
        (
            "挂起",
            p.winrate,
            p.winrate_soft,
            format!("制作挂起 (#{})", state.live.step),
            Some("等待制作窗恢复".to_string()),
        )
    } else if state.live.window_connected {
        let sub = (state.dat_mapped_skill_count > 0)
            .then(|| format!("快捷栏已就绪 ({})", state.dat_mapped_skill_count));
        (
            "待机",
            p.text_muted,
            neutral_badge_bg,
            "等待进入制作".to_string(),
            sub,
        )
    } else if state.live.monitoring {
        (
            "待机",
            p.text_muted,
            neutral_badge_bg,
            "等待 FF14 窗口".to_string(),
            None,
        )
    } else {
        (
            "已暂停",
            p.text_muted,
            neutral_badge_bg,
            "监控已暂停".to_string(),
            None,
        )
    };

    ui.allocate_ui_with_layout(
        egui::vec2(inner_w, 18.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            sidebar_live_header_title(ui, dot_color, title_fg);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                sidebar_compact_badge(ui, tag_txt, tag_fg, tag_bg, false);
            });
        },
    );

    ui.add_space(4.0);
    ui.add(
        egui::Label::new(
            egui::RichText::new(line1)
                .size(11.4)
                .color(p.text_secondary),
        )
        .truncate(),
    );
    if let Some(sub) = line2 {
        ui.add_space(2.0);
        ui.add(
            egui::Label::new(egui::RichText::new(sub).size(10.5).color(p.text_muted)).truncate(),
        );
    }
}

fn render_sidebar_compact_active_summary(
    ui: &mut egui::Ui,
    state: &mut AppState,
    inner_w: f32,
    dot_color: egui::Color32,
    title_fg: egui::Color32,
    p: Palette,
) {
    let (tag_txt, tag_fg, tag_bg) = if !state.live.recipe_identified {
        ("识别中", p.accent_text, p.accent_soft)
    } else if let Some(term) = state.live.terminal_outcome {
        if !term.completed {
            ("炸炉", p.danger, p.danger_soft)
        } else {
            ("已完工", p.progress, p.progress_soft)
        }
    } else {
        ("制作中", p.progress, p.progress_soft)
    };

    ui.allocate_ui_with_layout(
        egui::vec2(inner_w, 18.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            sidebar_live_header_title(ui, dot_color, title_fg);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                sidebar_compact_badge(ui, tag_txt, tag_fg, tag_bg, false);
            });
        },
    );

    ui.add_space(4.0);

    if state.live.recipe_identified && !state.live.recipe_name.is_empty() {
        let live_icon_id = state
            .live
            .item_icon_id
            .or_else(|| resolve_recipe_icon_id(state.live.recipe_id, &state.live.recipe_name));
        let summary_text = format!("{} · #{}", state.live.recipe_name, state.live.step);
        let (row_rect, _) = ui.allocate_exact_size(egui::vec2(inner_w, 18.0), egui::Sense::hover());
        if ui.is_rect_visible(row_rect) {
            let icon_sz = 16.0;
            let icon_rect = egui::Rect::from_min_size(
                egui::pos2(row_rect.min.x, row_rect.center().y - icon_sz * 0.5),
                egui::vec2(icon_sz, icon_sz),
            );
            paint_item_icon_in_rect(ui, &mut state.icon_cache, live_icon_id, icon_rect, p);
            let text_left = icon_rect.max.x + 5.0;
            let max_w = (row_rect.max.x - text_left).max(20.0);
            let galley = layout_truncated_single_line(
                ui,
                &summary_text,
                egui::FontId::proportional(11.2),
                p.text_secondary,
                max_w,
            );
            ui.painter().galley(
                egui::pos2(
                    text_left,
                    (row_rect.center().y - galley.size().y * 0.5).round(),
                ),
                galley,
                p.text_secondary,
            );
        }
    } else {
        ui.add(
            egui::Label::new(
                egui::RichText::new(format!("正在识别配方… · #{}", state.live.step))
                    .size(11.2)
                    .color(p.text_secondary),
            )
            .truncate(),
        );
    }
}

fn render_sidebar_profile_summary(
    ui: &mut egui::Ui,
    state: &AppState,
    nav_w: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let job = state.config.selected_job;
    let prof = state.effective_profile();
    let is_override = state.is_manual_stats_override();
    let is_synced = state.config.synced_jobs.contains(&job);
    let sync_pulse = state.stats_sync_flash_at.is_some_and(|(j, _)| j == job);
    let auto_splend = state.is_splendorous_auto_detected();
    let show_splend = auto_splend || prof.splendorous_good_bonus;
    let show_spec = state.active_profile().is_specialist();

    // Line 1: `裁衣匠 Lv.100` + subtle micro-tags (`1.75x`, `专家` only when enabled) + crisp `修正` button
    ui.allocate_ui_with_layout(
        egui::vec2(nav_w, 22.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("{} Lv.{}", job.full_name_cn(), prof.level))
                        .size(11.8)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );

            if show_splend {
                let (fg, bg, tip) = if auto_splend && !is_override {
                    (
                        p.progress,
                        p.progress_soft,
                        "已自动检出辉煌/宇宙肝武主手 1.75 倍高品质加成",
                    )
                } else {
                    (
                        p.accent_text,
                        p.accent_soft,
                        "已启用辉煌/宇宙肝武主手 1.75 倍高品质加成",
                    )
                };
                sidebar_micro_tag(ui, "1.75x", fg, bg).on_hover_text(tip);
            }

            if show_spec {
                sidebar_micro_tag(ui, "专家", p.quality, p.quality_soft)
                    .on_hover_text("已启用专家技（专心致志 / 快速改革 / 慎重观察）");
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (bg, border, fg, tip) = if is_override {
                    (
                        p.winrate_soft,
                        p.winrate.gamma_multiply(0.65),
                        p.winrate,
                        "当前职业手动修正生效中，点击编辑职业、三围、1.75x 肝武与专家技",
                    )
                } else {
                    (
                        p.surface,
                        p.border,
                        p.text_secondary,
                        "点击修改生产职业、三围、1.75x 肝武与专家技设置",
                    )
                };
                if sidebar_small_button(ui, "修正", bg, border, fg)
                    .on_hover_text(tip)
                    .clicked()
                {
                    actions.push(Message::EnterManualStatsOverride);
                }
            });
        },
    );

    ui.add_space(3.0);

    // Line 2: Compact read-only stats summary
    let stats_tip = state
        .stats_sync_status
        .as_deref()
        .unwrap_or("游戏中按 C 打开角色属性页可自动同步，或点「修正」手动设置");
    ui.add(
        egui::Label::new(
            egui::RichText::new(format!(
                "作业 {} · 加工 {} · CP {}",
                prof.craftsmanship, prof.control, prof.cp
            ))
            .size(10.5)
            .monospace()
            .color(p.text_secondary),
        )
        .wrap_mode(egui::TextWrapMode::Extend),
    )
    .on_hover_text(stats_tip);

    // Optional quiet 3rd line only for transient sync pulse, active manual override, or unsynced hint
    if sync_pulse {
        ui.add_space(2.0);
        ui.add(
            egui::Label::new(egui::RichText::new("✓ 已同步").size(10.0).color(p.progress))
                .wrap_mode(egui::TextWrapMode::Extend),
        );
    } else if is_override {
        ui.add_space(2.0);
        ui.add(
            egui::Label::new(
                egui::RichText::new("手动修正生效中")
                    .size(10.0)
                    .color(p.winrate),
            )
            .wrap_mode(egui::TextWrapMode::Extend),
        );
    } else if !is_synced && !state.sim_mode {
        ui.add_space(2.0);
        ui.add(
            egui::Label::new(
                egui::RichText::new("未同步 · 按 C 同步")
                    .size(10.0)
                    .color(p.winrate),
            )
            .wrap_mode(egui::TextWrapMode::Extend),
        )
        .on_hover_text(stats_tip);
    }
}

fn sidebar_compact_badge(
    ui: &mut egui::Ui,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
    mono: bool,
) -> egui::Response {
    let font_id = if mono {
        egui::FontId::monospace(10.2)
    } else {
        egui::FontId::proportional(10.2)
    };
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font_id, fg));
    let pad_x = 4.5;
    let pad_y = 2.0;
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(17.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(RADIUS_PILL), bg);
        ui.painter().galley(
            egui::pos2(rect.min.x + pad_x, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }
    resp
}

fn sidebar_micro_tag(
    ui: &mut egui::Ui,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
) -> egui::Response {
    let font_id = egui::FontId::proportional(9.5);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font_id, fg));
    let pad_x = 4.0;
    let desired = egui::vec2((galley.size().x + pad_x * 2.0).ceil(), 16.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(4), bg);
        ui.painter().galley(
            egui::pos2(rect.min.x + pad_x, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }
    resp
}

fn sidebar_small_button(
    ui: &mut egui::Ui,
    label: &str,
    bg: egui::Color32,
    border: egui::Color32,
    fg: egui::Color32,
) -> egui::Response {
    let font_id = egui::FontId::proportional(10.8);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, fg));
    let pad_x = 7.0;
    let desired = egui::vec2((galley.size().x + pad_x * 2.0).ceil(), 20.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let fill = if resp.hovered() {
            egui::Color32::from_rgb(
                bg.r().saturating_sub(10),
                bg.g().saturating_sub(10),
                bg.b().saturating_sub(8),
            )
        } else {
            bg
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_PILL),
            fill,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );
        ui.painter().galley(
            egui::pos2(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            fg,
        );
    }
    resp
}

#[allow(clippy::too_many_arguments)]
fn sidebar_slim_progress_bar(
    ui: &mut egui::Ui,
    width: f32,
    label: &str,
    value_text: &str,
    ratio: f32,
    target_ratio: Option<f32>,
    fill_color: egui::Color32,
    track_bg: egui::Color32,
    p: Palette,
) {
    let frac = ratio.clamp(0.0, 1.0);
    let (hdr_rect, _) = ui.allocate_exact_size(egui::vec2(width, 14.0), egui::Sense::hover());
    if ui.is_rect_visible(hdr_rect) {
        let l_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                label.to_string(),
                egui::FontId::proportional(10.8),
                p.text_muted,
            )
        });
        let r_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                value_text.to_string(),
                egui::FontId::monospace(10.4),
                p.text,
            )
        });
        let painter = ui.painter();
        painter.galley(
            egui::pos2(
                hdr_rect.min.x,
                hdr_rect.center().y - l_galley.size().y * 0.5,
            ),
            l_galley,
            p.text_muted,
        );
        painter.galley(
            egui::pos2(
                (hdr_rect.max.x - r_galley.size().x).max(hdr_rect.min.x + 28.0),
                hdr_rect.center().y - r_galley.size().y * 0.5,
            ),
            r_galley,
            p.text,
        );
    }

    ui.add_space(2.0);
    let bar_h = 5.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, bar_h), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let radius = egui::CornerRadius::same(3);
        painter.rect_filled(rect, radius, track_bg);
        if frac > 0.001 {
            let fill_w = (rect.width() * frac).max(4.0).min(rect.width());
            let fill_rect = egui::Rect::from_min_size(rect.min, egui::vec2(fill_w, bar_h));
            painter.rect_filled(fill_rect, radius, fill_color);
        }
        if let Some(tr) = target_ratio.filter(|&r| r > 0.0 && r < 0.999) {
            let tx = rect.left() + rect.width() * tr.clamp(0.0, 1.0);
            painter.line_segment(
                [
                    egui::pos2(tx, rect.top() - 1.0),
                    egui::pos2(tx, rect.bottom() + 1.0),
                ],
                egui::Stroke::new(1.5_f32, p.winrate),
            );
        }
    }
}

/// Modal dialog opened by clicking the sidebar「修正」button, consolidating ALL character profile
/// controls (job selector, level, craftsmanship, control, CP, 1.75x relic toggle, specialist toggle).
fn render_profile_editor_modal(
    ctx: &egui::Context,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let screen = ctx.content_rect();
    let scrim_alpha = if p.dark { 136 } else { 84 };

    // Dimmed backdrop scrim (clicking outside cancels cleanly)
    egui::Area::new(egui::Id::new("profile_editor_scrim"))
        .order(egui::Order::Middle)
        .fade_in(false)
        .fixed_pos(screen.min)
        .show(ctx, |ui| {
            let (rect, resp) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
            ui.painter()
                .rect_filled(rect, 0, egui::Color32::from_black_alpha(scrim_alpha));
            if resp.clicked() {
                actions.push(Message::CancelManualStatsEdit);
            }
        });

    let job = state.config.selected_job;
    let prof = state.effective_profile();
    let is_override = state.is_manual_stats_override();
    let modal_w = (screen.width() - 40.0).clamp(320.0, 384.0);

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

    egui::Area::new(egui::Id::new("profile_editor_modal"))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(p.surface)
                .stroke(egui::Stroke::new(1.0_f32, p.border_strong))
                .corner_radius(egui::CornerRadius::same(RADIUS_CARD))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 8],
                    blur: 24,
                    spread: 0,
                    color: egui::Color32::from_black_alpha(if p.dark { 140 } else { 44 }),
                })
                .inner_margin(egui::Margin::symmetric(18, 16))
                .show(ui, |ui| {
                    ui.set_width(modal_w);
                    let inner_w = ui.available_width();

                    // Header
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("角色属性与职业设置")
                                    .size(14.5)
                                    .strong()
                                    .color(p.text),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                        if is_override {
                            pill_badge(ui, "手动修正", p.winrate, p.winrate_soft);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if sidebar_small_button(ui, "×", p.surface_alt, p.border, p.text_muted)
                                .on_hover_text("关闭 (Esc)")
                                .clicked()
                            {
                                actions.push(Message::CancelManualStatsEdit);
                            }
                        });
                    });

                    ui.add_space(10.0);
                    let (sep1, _) =
                        ui.allocate_exact_size(egui::vec2(inner_w, 1.0), egui::Sense::hover());
                    ui.painter().rect_filled(sep1, 0, p.border);
                    ui.add_space(12.0);

                    // Job selector row
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("生产职业")
                                    .size(12.5)
                                    .strong()
                                    .color(p.text_secondary),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let mut selected_job = job;
                            egui::ComboBox::from_id_salt("live_doh_job_selector")
                                .width(156.0)
                                .selected_text(
                                    egui::RichText::new(job.full_name_cn())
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
                        });
                    });

                    ui.add_space(12.0);

                    // 2x2 numeric input grid: 等级 / 制作力 (CP) / 作业精度 / 加工精度
                    let col_gap = 12.0_f32;
                    let col_w = ((inner_w - col_gap) * 0.5).floor();
                    let mut submit_enter = false;

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = col_gap;
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.label(
                                egui::RichText::new("等级")
                                    .size(11.5)
                                    .color(p.text_secondary),
                            );
                            ui.add_space(3.0);
                            let mut lv = state.stats_level_input.clone();
                            let r = ui.add_sized(
                                [col_w, 28.0],
                                egui::TextEdit::singleline(&mut lv)
                                    .text_color(if lv_ok { p.text } else { p.danger }),
                            );
                            if r.changed() {
                                actions.push(Message::UpdateStatLevel(lv));
                            }
                            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                submit_enter = true;
                            }
                        });
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.label(
                                egui::RichText::new("制作力 (CP)")
                                    .size(11.5)
                                    .color(p.text_secondary),
                            );
                            ui.add_space(3.0);
                            let mut cp = state.stats_cp_input.clone();
                            let r = ui.add_sized(
                                [col_w, 28.0],
                                egui::TextEdit::singleline(&mut cp)
                                    .text_color(if cp_ok { p.text } else { p.danger }),
                            );
                            if r.changed() {
                                actions.push(Message::UpdateStatMaxCp(cp));
                            }
                            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                submit_enter = true;
                            }
                        });
                    });

                    ui.add_space(10.0);

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = col_gap;
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.label(
                                egui::RichText::new("作业精度")
                                    .size(11.5)
                                    .color(p.text_secondary),
                            );
                            ui.add_space(3.0);
                            let mut craft = state.stats_craft_input.clone();
                            let r = ui.add_sized(
                                [col_w, 28.0],
                                egui::TextEdit::singleline(&mut craft)
                                    .text_color(if craft_ok { p.text } else { p.danger }),
                            );
                            if r.changed() {
                                actions.push(Message::UpdateStatCraftsmanship(craft));
                            }
                            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                submit_enter = true;
                            }
                        });
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.label(
                                egui::RichText::new("加工精度")
                                    .size(11.5)
                                    .color(p.text_secondary),
                            );
                            ui.add_space(3.0);
                            let mut ctrl = state.stats_control_input.clone();
                            let r = ui.add_sized(
                                [col_w, 28.0],
                                egui::TextEdit::singleline(&mut ctrl)
                                    .text_color(if ctrl_ok { p.text } else { p.danger }),
                            );
                            if r.changed() {
                                actions.push(Message::UpdateStatControl(ctrl));
                            }
                            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                submit_enter = true;
                            }
                        });
                    });

                    if submit_enter {
                        actions.push(Message::ApplyManualStatsEdit);
                    }

                    ui.add_space(8.0);
                    if let Some(ref err) = state.stats_validation_error {
                        ui.add(
                            egui::Label::new(egui::RichText::new(err).size(11.2).color(p.danger))
                                .wrap(),
                        );
                    } else {
                        let auto_p = state.config.active_profile();
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!(
                                    "自动同步值：Lv.{} · 作业 {} / 加工 {} / CP {}",
                                    auto_p.level, auto_p.craftsmanship, auto_p.control, auto_p.cp
                                ))
                                .size(11.0)
                                .color(p.text_muted),
                            )
                            .truncate(),
                        );
                    }

                    ui.add_space(12.0);

                    // Toggles block: 1.75x 肝武 & 专家技
                    alt_frame(p)
                        .inner_margin(egui::Margin::symmetric(12, 10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            let splendorous = prof.splendorous_good_bonus;
                            ui.horizontal(|ui| {
                                if toggle_switch(
                                    ui,
                                    "live_splendorous_toggle",
                                    splendorous,
                                    "1.75x 肝武",
                                    p,
                                )
                                .on_hover_text(
                                    "装备辉煌/宇宙肝武主手时开启（高品质球品质提升 1.75 倍）",
                                )
                                .clicked()
                                {
                                    actions.push(Message::ToggleSplendorous(!splendorous));
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if state.is_splendorous_auto_detected() {
                                            sidebar_compact_badge(
                                                ui,
                                                "自动检出",
                                                p.progress,
                                                p.progress_soft,
                                                false,
                                            );
                                        } else {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new("高品质 1.75 倍")
                                                        .size(11.0)
                                                        .color(p.text_muted),
                                                )
                                                .wrap_mode(egui::TextWrapMode::Extend),
                                            );
                                        }
                                    },
                                );
                            });

                            ui.add_space(6.0);

                            let specialist = state.active_profile().is_specialist();
                            ui.horizontal(|ui| {
                                if toggle_switch(
                                    ui,
                                    "live_specialist_toggle",
                                    specialist,
                                    "专家技",
                                    p,
                                )
                                .on_hover_text(
                                    "当前职业是否装备专家证（允许推荐专心致志 / 快速改革 / 慎重观察）",
                                )
                                .clicked()
                                {
                                    actions.push(Message::ToggleSpecialist(!specialist));
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new("专心 / 快改 / 慎重")
                                                    .size(11.0)
                                                    .color(p.text_muted),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Extend),
                                        );
                                    },
                                );
                            });
                        });

                    ui.add_space(14.0);
                    let (sep2, _) =
                        ui.allocate_exact_size(egui::vec2(inner_w, 1.0), egui::Sense::hover());
                    ui.painter().rect_filled(sep2, 0, p.border);
                    ui.add_space(12.0);

                    // Footer actions: 恢复自动 (left) | 取消 / 保存 (right)
                    ui.horizontal(|ui| {
                        if secondary_button(ui, "恢复自动", p)
                            .on_hover_text("清空当前职业手动修正，立即恢复后台自动同步三围")
                            .clicked()
                        {
                            actions.push(Message::ResetManualStatsOverride);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            if primary_button(ui, "保存", p)
                                .on_hover_text("保存并关闭 (Enter)")
                                .clicked()
                            {
                                actions.push(Message::ApplyManualStatsEdit);
                            }
                            if secondary_button(ui, "取消", p)
                                .on_hover_text("放弃修改并关闭 (Esc)")
                                .clicked()
                            {
                                actions.push(Message::CancelManualStatsEdit);
                            }
                        });
                    });
                });
        });
}

fn layout_truncated_single_line(
    ui: &egui::Ui,
    text: &str,
    font: egui::FontId,
    color: egui::Color32,
    max_width: f32,
) -> std::sync::Arc<egui::Galley> {
    ui.fonts_mut(|f| {
        let full = f.layout_no_wrap(text.to_string(), font.clone(), color);
        if full.size().x <= max_width || max_width <= 12.0 {
            return full;
        }
        let chars: Vec<char> = text.chars().collect();
        let mut lo = 0usize;
        let mut hi = chars.len();
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let candidate: String = chars[..mid].iter().chain(std::iter::once(&'…')).collect();
            let w = f.layout_no_wrap(candidate, font.clone(), color).size().x;
            if w <= max_width {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let truncated: String = chars[..lo].iter().chain(std::iter::once(&'…')).collect();
        f.layout_no_wrap(truncated, font, color)
    })
}

fn sidebar_history_item(
    ui: &mut egui::Ui,
    width: f32,
    row: &HistorySessionSummary,
    active: bool,
    icon_cache: &mut ItemIconCache,
    p: Palette,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 46.0), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let (bg, stroke, title_fg) = if active {
            (
                p.accent_soft,
                egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.45)),
                p.accent_text,
            )
        } else if resp.hovered() {
            (p.surface_hover, egui::Stroke::NONE, p.text)
        } else {
            (egui::Color32::TRANSPARENT, egui::Stroke::NONE, p.text)
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            bg,
            stroke,
            egui::StrokeKind::Inside,
        );

        let pad_x = 7.0;
        let icon_sz = 26.0;
        let icon_rect = egui::Rect::from_min_size(
            egui::pos2(rect.min.x + pad_x, rect.center().y - icon_sz * 0.5),
            egui::vec2(icon_sz, icon_sz),
        );
        let icon_id = resolve_recipe_icon_id(row.recipe_id, &row.recipe_name);
        paint_item_icon_in_rect(ui, icon_cache, icon_id, icon_rect, p);

        let text_left = icon_rect.max.x + 7.0;
        let top_y = rect.min.y + 6.5;

        let (badge_txt, badge_fg, badge_bg) = match row.outcome {
            HistoryOutcome::Completed if row.reached_full_quality() => {
                ("满品", p.progress, p.progress_soft)
            }
            HistoryOutcome::Completed => ("完工", p.winrate, p.winrate_soft),
            HistoryOutcome::Broken => ("炸炉", p.danger, p.danger_soft),
            HistoryOutcome::InProgress => ("制作中", p.accent_text, p.accent_soft),
            HistoryOutcome::Aborted => ("中断", p.text_muted, p.surface_alt),
        };

        let badge_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                badge_txt.to_string(),
                egui::FontId::proportional(10.0),
                badge_fg,
            )
        });
        let badge_pad_x = 4.5;
        let badge_w = (badge_galley.size().x + badge_pad_x * 2.0).ceil();
        let badge_h = (badge_galley.size().y + 3.0).ceil().max(15.0);
        let badge_rect = egui::Rect::from_min_size(
            egui::pos2(rect.max.x - pad_x - badge_w, top_y),
            egui::vec2(badge_w, badge_h),
        );
        ui.painter()
            .rect_filled(badge_rect, egui::CornerRadius::same(RADIUS_PILL), badge_bg);
        ui.painter().galley(
            egui::pos2(
                badge_rect.min.x + badge_pad_x,
                badge_rect.center().y - badge_galley.size().y * 0.5,
            ),
            badge_galley,
            badge_fg,
        );

        let title_max_w = (badge_rect.min.x - text_left - 5.0).max(24.0);
        let title_galley = layout_truncated_single_line(
            ui,
            &row.recipe_name,
            egui::FontId::proportional(11.8),
            title_fg,
            title_max_w,
        );
        ui.painter().galley(
            egui::pos2(
                text_left,
                badge_rect.center().y - title_galley.size().y * 0.5,
            ),
            title_galley,
            title_fg,
        );

        let meta_text = format!(
            "{}步 · {}",
            row.total_steps,
            format_history_timestamp(row.started_at)
        );
        let meta_right = if let Some(comp_tag) = row.completeness.compact_badge_cn() {
            let tag_galley = ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    comp_tag.to_string(),
                    egui::FontId::proportional(9.2),
                    p.text_muted,
                )
            });
            let tag_pad_x = 4.0;
            let tag_w = (tag_galley.size().x + tag_pad_x * 2.0).ceil();
            let tag_h = (tag_galley.size().y + 2.0).ceil().max(13.0);
            let tag_rect = egui::Rect::from_min_size(
                egui::pos2(rect.max.x - pad_x - tag_w, rect.max.y - 5.5 - tag_h),
                egui::vec2(tag_w, tag_h),
            );
            ui.painter().rect_filled(
                tag_rect,
                egui::CornerRadius::same(RADIUS_PILL),
                p.surface_alt,
            );
            ui.painter().galley(
                egui::pos2(
                    tag_rect.min.x + tag_pad_x,
                    tag_rect.center().y - tag_galley.size().y * 0.5,
                ),
                tag_galley,
                p.text_muted,
            );
            tag_rect.min.x - 4.0
        } else {
            rect.max.x - pad_x
        };

        let meta_max_w = (meta_right - text_left).max(24.0);
        let meta_galley = layout_truncated_single_line(
            ui,
            &meta_text,
            egui::FontId::monospace(10.2),
            p.text_muted,
            meta_max_w,
        );
        ui.painter().galley(
            egui::pos2(text_left, rect.max.y - 6.0 - meta_galley.size().y),
            meta_galley,
            p.text_muted,
        );
    }
    if let Some(summary) = row.completeness.detail_summary_cn() {
        resp.on_hover_text(summary)
    } else {
        resp
    }
}

fn render_sim_sandbox_bar(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let active_scene = state
        .sim_sandbox
        .as_ref()
        .map(|s| s.scene)
        .unwrap_or(SimScene::Live);
    let can_step = state
        .sim_sandbox
        .as_ref()
        .is_some_and(crate::sim_sandbox::SimSandbox::can_step);
    let cur_cond = state
        .sim_sandbox
        .as_ref()
        .map(crate::sim_sandbox::SimSandbox::current_condition)
        .unwrap_or(craft_sim::CraftCondition::Normal);

    let v_sep = |ui: &mut egui::Ui| {
        ui.add_space(2.0);
        let (r, _) = ui.allocate_exact_size(egui::vec2(1.0, 16.0), egui::Sense::hover());
        ui.painter().rect_filled(r, 0, p.border);
        ui.add_space(2.0);
    };

    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 0.0);

        // Compact sandbox identity pill
        dot_badge(ui, "SIM 沙盒", p.accent, p.accent_text, p.accent_soft);
        v_sep(ui);

        // 5 one-click scene presets
        for scene in SimScene::ALL {
            let active = active_scene == scene;
            let (bg, border, fg) = if active {
                (p.accent_solid, p.accent_solid, egui::Color32::WHITE)
            } else {
                (p.surface_alt, p.border, p.text_secondary)
            };
            if chip_button(ui, scene.label(), bg, border, fg, false).clicked() {
                actions.push(Message::SimSelectScene(scene));
            }
        }

        v_sep(ui);

        // Simulation step & new craft controls
        if can_step {
            if chip_button(
                ui,
                "▶ 执行推荐",
                p.accent_solid,
                p.accent_solid,
                egui::Color32::WHITE,
                false,
            )
            .clicked()
            {
                actions.push(Message::SimStepRecommended);
            }
        } else {
            let _ = chip_button(
                ui,
                "▶ 执行推荐",
                p.disabled_bg,
                p.border,
                p.disabled_text,
                false,
            );
        }

        if chip_button(ui, "新炉(高难)", p.surface_alt, p.border, p.text, false).clicked() {
            actions.push(Message::SimNewCraft(SimRecipeKind::ExpertWaterway));
        }
        if chip_button(ui, "新炉(750)", p.surface_alt, p.border, p.text, false).clicked() {
            actions.push(Message::SimNewCraft(SimRecipeKind::Normal750));
        }

        v_sep(ui);

        // Instant condition orb selector
        ui.add(
            egui::Label::new(egui::RichText::new("球色").size(11.5).color(p.text_muted))
                .wrap_mode(egui::TextWrapMode::Extend),
        );
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
        ui.painter()
            .circle_filled(dot_rect.center(), 4.0, condition_dot_color(cur_cond));

        ui.add_enabled_ui(can_step, |ui| {
            let mut selected = cur_cond;
            egui::ComboBox::from_id_salt("sim_cond_combo")
                .width(78.0)
                .selected_text(
                    egui::RichText::new(sim_condition_label_cn(cur_cond))
                        .size(11.5)
                        .color(if can_step { p.text } else { p.disabled_text }),
                )
                .show_ui(ui, |ui| {
                    for cond in SIM_CONDITIONS {
                        ui.selectable_value(&mut selected, cond, sim_condition_label_cn(cond));
                    }
                });
            if selected != cur_cond {
                actions.push(Message::SimSetCondition(selected));
            }
        });
    });
}
