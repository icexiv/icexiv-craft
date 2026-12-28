pub mod live;
pub mod notifications;
pub mod settings;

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
    Palette, RADIUS_CONTROL, RADIUS_PILL, SidebarIconKind, chip_button, condition_dot_color,
    dot_badge, secondary_button, sidebar_icon_button_at,
};

/// Fixed minimalist sidebar width (never folds or mutates across window widths).
pub const SIDEBAR_WIDTH: f32 = 224.0;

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
    // Top pinned live item + scrollable recent SQLite history list
    egui::SidePanel::left("icexiv_sidebar")
        .resizable(false)
        .exact_width(SIDEBAR_WIDTH)
        .frame(
            egui::Frame::new()
                .fill(p.sidebar_bg)
                .stroke(egui::Stroke::NONE)
                .inner_margin(egui::Margin::symmetric(10, 12)),
        )
        .show(ctx, |ui| {
            let panel_rect = ui.max_rect().expand2(egui::vec2(10.0, 12.0));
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
            left: 14,
            right: 14,
            top: 14,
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

    // Bottom-right floating version update card (zero layout shift)
    // and centered In-App Changelog Viewer Modal.
    notifications::show_bottom_right_notifications(ctx, state, p, &mut actions);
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

    ui.add_space(10.0);
    let (sep_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 1.0), egui::Sense::hover());
    ui.painter().rect_filled(sep_rect, 0, p.border);
    ui.add_space(8.0);

    // 1. Pinned Top Item: ● 当前实时（严格投影单一真相源 CraftSessionMachine::SessionPhase）
    let live_active = state.page == NavPage::Live && state.chart_mode == ChartSourceMode::Live;
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    let live_dot_color = if state.live.is_crafting {
        if let Some(term) = state.live.terminal_outcome {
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
    let live_subtitle = if state.live.is_crafting {
        format!("{} · #{}", state.live.recipe_name, state.live.step)
    } else if is_suspended {
        format!("挂起 · 等待制作窗 (#{})", state.live.step)
    } else if state.live.window_connected {
        "待机 · 等待制作窗".to_string()
    } else if state.live.monitoring {
        "待机 · 等待 FF14".to_string()
    } else {
        "监控已暂停".to_string()
    };
    if sidebar_live_item(ui, nav_w, live_active, live_dot_color, &live_subtitle, p).clicked() {
        actions.push(Message::SelectLiveSession);
    }

    ui.add_space(10.0);

    // 2. Scrollable Recent Crafting History List with quick outcome filter & pagination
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

    let scroll_h = ui.available_height().max(72.0);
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

fn sidebar_live_item(
    ui: &mut egui::Ui,
    width: f32,
    active: bool,
    dot_color: egui::Color32,
    subtitle: &str,
    p: Palette,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 44.0), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let (bg, stroke, title_fg, sub_fg) = if active {
            (
                p.accent_soft,
                egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.45)),
                p.accent_text,
                p.text_secondary,
            )
        } else if resp.hovered() {
            (p.surface_hover, egui::Stroke::NONE, p.text, p.text_muted)
        } else {
            (
                p.surface_alt.gamma_multiply(0.65),
                egui::Stroke::new(1.0_f32, p.border),
                p.text,
                p.text_muted,
            )
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            bg,
            stroke,
            egui::StrokeKind::Inside,
        );

        let pad_x = 9.0;
        let top_y = rect.min.y + 6.0;
        let title_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                "当前实时".to_string(),
                egui::FontId::proportional(12.5),
                title_fg,
            )
        });
        let dot_center = egui::pos2(
            rect.min.x + pad_x + 3.5,
            top_y + title_galley.size().y * 0.5,
        );
        ui.painter().circle_filled(dot_center, 3.5, dot_color);
        ui.painter().galley(
            egui::pos2(rect.min.x + pad_x + 12.0, top_y),
            title_galley,
            title_fg,
        );

        let sub_max_w = (rect.width() - pad_x * 2.0).max(20.0);
        let sub_galley = layout_truncated_single_line(
            ui,
            subtitle,
            egui::FontId::proportional(10.8),
            sub_fg,
            sub_max_w,
        );
        ui.painter().galley(
            egui::pos2(rect.min.x + pad_x, rect.max.y - 6.0 - sub_galley.size().y),
            sub_galley,
            sub_fg,
        );
    }
    resp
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
