//! Bottom-right version update notification card & changelog viewer (zero layout shift):
//! - Persistent Update Notification Card (version updates only: compact notes preview, inline download progress)
//! - Status-bar dismissed update pill (re-opens the Update Card on click)
//! - In-App Changelog Viewer Modal (embedded CHANGELOG.md + incoming manifest.release_notes)

use eframe::egui;

use crate::changelog::{
    ChangelogBlock, ChangelogVersionEntry, GITHUB_RELEASES_URL, InlineSpan,
    embedded_changelog_versions, extract_release_notes_preview, parse_incoming_release_notes,
    resolve_default_version_index, version_entry_matches,
};
use crate::state::{AppState, ChangelogModalTab, Message, UpdaterUiState};
use crate::theme::{
    Palette, RADIUS_CARD, RADIUS_CONTROL, RADIUS_PILL, danger_button, disabled_button, pill_badge,
    primary_button, secondary_button, segmented_toggle_2,
};
use crate::ui::{DESKTOP_SCROLL_SOURCE, STATUS_BAR_HEIGHT};

/// Fixed width for the bottom-right update notification card.
pub const NOTIFICATION_CARD_WIDTH: f32 = 340.0;

/// Vertical gap between bottom status bar (or sim bar) and bottom-right update card.
pub const NOTIFICATION_BOTTOM_GAP: f32 = 10.0;

/// Horizontal inset from the right edge of the window.
pub const NOTIFICATION_RIGHT_MARGIN: f32 = 12.0;

pub fn open_https_url(ctx: &egui::Context, url: &str) {
    let trimmed = url.trim();
    if trimmed.starts_with("https://") {
        ctx.open_url(egui::OpenUrl::new_tab(trimmed));
    }
}

/// Render the bottom-right floating Update Notification Card in a single `egui::Area`
/// strictly above the bottom status bar so showing/hiding it never shifts main layout.
/// Reserved exclusively for version update notifications (no generic toasts).
pub fn show_bottom_right_notifications(
    ctx: &egui::Context,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    if !state.should_show_update_card() {
        return;
    }

    let bottom_bars_h = STATUS_BAR_HEIGHT + if state.sim_mode { 34.0 } else { 0.0 };
    let offset_y = -(bottom_bars_h + NOTIFICATION_BOTTOM_GAP);

    egui::Area::new(egui::Id::new("icexiv_bottom_right_notifications"))
        .anchor(
            egui::Align2::RIGHT_BOTTOM,
            egui::vec2(-NOTIFICATION_RIGHT_MARGIN, offset_y),
        )
        .order(egui::Order::Middle)
        .fade_in(false)
        .interactable(true)
        .show(ctx, |ui| {
            ui.set_width(NOTIFICATION_CARD_WIDTH);
            ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                render_update_card(ui, state, p, actions);
            });
        });
}

fn notification_shadow(p: Palette) -> egui::Shadow {
    egui::Shadow {
        offset: [0, 3],
        blur: 10,
        spread: 0,
        color: if p.dark {
            egui::Color32::from_black_alpha(120)
        } else {
            egui::Color32::from_black_alpha(26)
        },
    }
}

fn paint_left_accent_bar(ui: &egui::Ui, card_rect: egui::Rect, accent: egui::Color32) {
    let bar_rect = egui::Rect::from_min_max(
        egui::pos2(card_rect.min.x + 1.0, card_rect.min.y + 7.0),
        egui::pos2(card_rect.min.x + 4.0, card_rect.max.y - 7.0),
    );
    if bar_rect.height() > 2.0 {
        ui.painter()
            .rect_filled(bar_rect, egui::CornerRadius::same(2), accent);
    }
}

fn close_icon_button(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash,
    p: Palette,
) -> egui::Response {
    let sz = egui::vec2(20.0, 20.0);
    let (rect, resp) = ui.allocate_exact_size(sz, egui::Sense::click());
    let _ = ui.make_persistent_id(id_salt);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        if resp.hovered() {
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(RADIUS_PILL), p.surface_hover);
        }
        let fg = if resp.hovered() { p.text } else { p.text_muted };
        let c = rect.center();
        let d = 3.5;
        let stroke = egui::Stroke::new(1.4_f32, fg);
        ui.painter().line_segment(
            [egui::pos2(c.x - d, c.y - d), egui::pos2(c.x + d, c.y + d)],
            stroke,
        );
        ui.painter().line_segment(
            [egui::pos2(c.x + d, c.y - d), egui::pos2(c.x - d, c.y + d)],
            stroke,
        );
    }
    resp.on_hover_text("关闭")
}

fn subtle_link_button(ui: &mut egui::Ui, label: &str, p: Palette) -> egui::Response {
    let font_id = egui::FontId::proportional(11.8);
    let galley =
        ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id.clone(), p.text_muted));
    let pad_x = 8.0;
    let pad_y = 4.0;
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(24.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let (bg, fg) = if resp.hovered() {
            (p.surface_hover, p.text)
        } else {
            (egui::Color32::TRANSPARENT, p.text_muted)
        };
        if bg != egui::Color32::TRANSPARENT {
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), bg);
        }
        let g = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, fg));
        ui.painter().galley(
            egui::pos2(rect.min.x + pad_x, rect.center().y - g.size().y * 0.5),
            g,
            fg,
        );
    }
    resp
}

fn compact_action_button(
    ui: &mut egui::Ui,
    label: &str,
    primary: bool,
    p: Palette,
) -> egui::Response {
    let font_id = egui::FontId::proportional(11.8);
    let fg = if primary {
        egui::Color32::WHITE
    } else {
        p.text
    };
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id.clone(), fg));
    let pad_x = 10.0;
    let pad_y = 4.0;
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + pad_y * 2.0).ceil().max(25.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let (bg, stroke) = if primary {
            let fill = if resp.hovered() {
                p.accent_solid.gamma_multiply(1.10)
            } else {
                p.accent_solid
            };
            (fill, egui::Stroke::NONE)
        } else {
            let fill = if resp.hovered() {
                p.surface_hover
            } else {
                p.surface_alt
            };
            (fill, egui::Stroke::new(1.0_f32, p.border))
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            bg,
            stroke,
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

fn render_update_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let title = state
        .update_card_title()
        .unwrap_or_else(|| "发现新版本".to_string());
    let is_staged = matches!(state.updater_state, UpdaterUiState::Staged { .. });
    let is_applying = matches!(state.updater_state, UpdaterUiState::Applying { .. });
    let is_relaunch_failed = matches!(state.updater_state, UpdaterUiState::RelaunchFailed { .. });
    let accent = if is_relaunch_failed {
        p.danger
    } else if is_staged || is_applying {
        p.progress
    } else {
        p.accent
    };

    let resp = egui::Frame::new()
        .fill(p.surface)
        .stroke(egui::Stroke::new(1.0_f32, p.border_strong))
        .corner_radius(egui::CornerRadius::same(RADIUS_CARD))
        .shadow(notification_shadow(p))
        .inner_margin(egui::Margin {
            left: 15,
            right: 12,
            top: 11,
            bottom: 11,
        })
        .show(ui, |ui| {
            ui.set_width(NOTIFICATION_CARD_WIDTH - 27.0);

            // Header: Title + optional pill + X dismiss button
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(&title)
                            .size(13.0)
                            .strong()
                            .color(p.text),
                    )
                    .wrap_mode(egui::TextWrapMode::Extend),
                );
                if is_staged {
                    pill_badge(ui, "已就绪", p.progress, p.progress_soft);
                } else if is_applying {
                    pill_badge(ui, "应用中", p.progress, p.progress_soft);
                } else if is_relaunch_failed {
                    pill_badge(ui, "重启失败", p.danger, p.danger_soft);
                }
                if !is_applying {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if close_icon_button(ui, "update_card_close", p).clicked() {
                            actions.push(Message::DismissUpdateCard);
                        }
                    });
                }
            });

            // Body: compact release notes preview OR inline download progress bar
            match &state.updater_state {
                UpdaterUiState::Downloading {
                    downloaded_bytes,
                    total_bytes,
                    progress,
                    source_label,
                    ..
                } => {
                    ui.add_space(7.0);
                    let dl_mb = *downloaded_bytes as f64 / (1024.0 * 1024.0);
                    let total_mb = *total_bytes as f64 / (1024.0 * 1024.0);
                    let ratio = if *total_bytes > 0 {
                        (*downloaded_bytes as f32 / *total_bytes as f32).clamp(0.0, 1.0)
                    } else {
                        (*progress as f32 / 100.0).clamp(0.0, 1.0)
                    };
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("正在下载（{source_label}）"))
                                .size(11.5)
                                .color(p.text_secondary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let label = if *total_bytes > 0 {
                                format!("{dl_mb:.1} / {total_mb:.1} MB · {progress}%")
                            } else {
                                format!("{progress}%")
                            };
                            ui.label(
                                egui::RichText::new(label)
                                    .size(11.0)
                                    .monospace()
                                    .color(p.text_muted),
                            );
                        });
                    });
                    ui.add_space(4.0);
                    let bar_w = ui.available_width();
                    let (bar_rect, _) =
                        ui.allocate_exact_size(egui::vec2(bar_w, 6.0), egui::Sense::hover());
                    ui.painter()
                        .rect_filled(bar_rect, egui::CornerRadius::same(3), p.track_bg);
                    let filled_w =
                        (bar_rect.width() * ratio).max(if ratio > 0.0 { 4.0 } else { 0.0 });
                    if filled_w > 0.0 {
                        let filled = egui::Rect::from_min_size(
                            bar_rect.min,
                            egui::vec2(filled_w, bar_rect.height()),
                        );
                        ui.painter().rect_filled(
                            filled,
                            egui::CornerRadius::same(3),
                            p.accent_solid,
                        );
                    }
                }
                UpdaterUiState::Applying { .. } => {
                    ui.add_space(5.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("正在替换程序并准备重启，请稍候…")
                                .size(11.6)
                                .color(p.text_secondary),
                        )
                        .wrap(),
                    );
                }
                UpdaterUiState::RelaunchFailed { error, .. } => {
                    ui.add_space(5.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "新版本已替换完成，自动启动失败：{error}，请点击重试启动或手动重新打开"
                            ))
                            .size(11.6)
                            .color(p.danger),
                        )
                        .wrap(),
                    );
                }
                UpdaterUiState::ManualOnly { reason, .. } => {
                    ui.add_space(5.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(reason)
                                .size(11.6)
                                .color(p.text_secondary),
                        )
                        .wrap(),
                    );
                }
                _ => {
                    let preview_lines = state
                        .incoming_release_notes()
                        .map(|md| extract_release_notes_preview(md, 3, 42))
                        .unwrap_or_default();
                    if !preview_lines.is_empty() {
                        ui.add_space(5.0);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(0.0, 2.5);
                            for line in &preview_lines {
                                ui.horizontal_top(|ui| {
                                    ui.spacing_mut().item_spacing = egui::vec2(5.0, 0.0);
                                    ui.label(
                                        egui::RichText::new("•").size(11.5).color(p.text_muted),
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(line)
                                                .size(11.6)
                                                .color(p.text_secondary),
                                        )
                                        .wrap(),
                                    );
                                });
                            }
                        });
                    } else {
                        ui.add_space(5.0);
                        ui.label(
                            egui::RichText::new("点击「更新内容」查看本次变更详情")
                                .size(11.6)
                                .color(p.text_muted),
                        );
                    }
                }
            }

            // Action row
            ui.add_space(9.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                match &state.updater_state {
                    UpdaterUiState::Available { .. } => {
                        if compact_action_button(ui, "立即更新", true, p).clicked() {
                            actions.push(Message::StartDownloadUpdate);
                        }
                        if compact_action_button(ui, "更新内容", false, p).clicked() {
                            actions.push(Message::OpenChangelogModal(
                                ChangelogModalTab::IncomingUpdate,
                            ));
                        }
                    }
                    UpdaterUiState::Downloading { .. } => {
                        if compact_action_button(ui, "取消下载", false, p).clicked() {
                            actions.push(Message::CancelUpdateDownload);
                        }
                        if compact_action_button(ui, "更新内容", false, p).clicked() {
                            actions.push(Message::OpenChangelogModal(
                                ChangelogModalTab::IncomingUpdate,
                            ));
                        }
                    }
                    UpdaterUiState::Staged { .. } => {
                        if state.sim_mode {
                            let _ = disabled_button(ui, "重启并更新", p);
                        } else if state.confirm_apply_update {
                            if danger_button(ui, "确认重启", p).clicked() {
                                actions.push(Message::ConfirmApplyStagedUpdate);
                            }
                            if compact_action_button(ui, "取消", false, p).clicked() {
                                actions.push(Message::CancelApplyStagedUpdate);
                            }
                        } else {
                            if compact_action_button(ui, "重启并更新", true, p).clicked() {
                                actions.push(Message::RequestApplyStagedUpdate);
                            }
                            if compact_action_button(ui, "更新内容", false, p).clicked() {
                                actions.push(Message::OpenChangelogModal(
                                    ChangelogModalTab::IncomingUpdate,
                                ));
                            }
                        }
                    }
                    UpdaterUiState::Applying { .. } => {
                        let _ = disabled_button(ui, "正在替换并重启…", p);
                    }
                    UpdaterUiState::RelaunchFailed { .. } => {
                        if state.sim_mode {
                            let _ = disabled_button(ui, "重试启动", p);
                        } else if compact_action_button(ui, "重试启动", true, p).clicked() {
                            actions.push(Message::ConfirmApplyStagedUpdate);
                        }
                    }
                    UpdaterUiState::ManualOnly { .. }
                        if compact_action_button(ui, "更新内容", false, p).clicked() =>
                    {
                        actions.push(Message::OpenChangelogModal(
                            ChangelogModalTab::IncomingUpdate,
                        ));
                    }
                    _ => {}
                }

                if !is_applying {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if subtle_link_button(ui, "稍后", p).clicked() {
                            actions.push(Message::DismissUpdateCard);
                        }
                    });
                }
            });
        });

    paint_left_accent_bar(ui, resp.response.rect, accent);
}

/// Subtle clickable status-bar pill shown next to the bottom-right version text when an update
/// is available and the Update Card has been dismissed/collapsed.
pub fn status_bar_update_pill(
    ui: &mut egui::Ui,
    state: &AppState,
    p: Palette,
) -> Option<egui::Response> {
    if !state.has_pending_update() || !state.is_current_update_dismissed() {
        return None;
    }

    let (label, dot_col, text_col, bg_col, border_col) = match &state.updater_state {
        UpdaterUiState::Applying { .. } => (
            "正在重启…".to_string(),
            p.progress,
            p.progress,
            p.progress_soft,
            p.progress.gamma_multiply(0.45),
        ),
        UpdaterUiState::RelaunchFailed { .. } => (
            "重启失败".to_string(),
            p.danger,
            p.danger,
            p.danger_soft,
            p.danger.gamma_multiply(0.45),
        ),
        UpdaterUiState::Staged { .. } => (
            "更新就绪".to_string(),
            p.progress,
            p.progress,
            p.progress_soft,
            p.progress.gamma_multiply(0.45),
        ),
        UpdaterUiState::Downloading { progress, .. } => (
            format!("更新中 {progress}%"),
            p.accent,
            p.accent_text,
            p.accent_soft,
            p.accent.gamma_multiply(0.45),
        ),
        _ => (
            "有更新".to_string(),
            p.accent,
            p.accent_text,
            p.accent_soft,
            p.accent.gamma_multiply(0.45),
        ),
    };

    let font_id = egui::FontId::proportional(10.5);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(label, font_id, text_col));
    let pad_x = 6.5;
    let dot_r = 2.6;
    let dot_gap = 4.5;
    let w = (pad_x * 2.0 + dot_r * 2.0 + dot_gap + galley.size().x).ceil();
    let h = 17.0_f32;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let fill = if resp.hovered() {
            bg_col.gamma_multiply(if p.dark { 1.25 } else { 0.94 })
        } else {
            bg_col
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_PILL),
            fill,
            egui::Stroke::new(1.0_f32, border_col),
            egui::StrokeKind::Inside,
        );
        let dot_center = egui::pos2(rect.min.x + pad_x + dot_r, rect.center().y);
        ui.painter().circle_filled(dot_center, dot_r, dot_col);
        ui.painter().galley(
            egui::pos2(
                rect.min.x + pad_x + dot_r * 2.0 + dot_gap,
                (rect.center().y - galley.size().y * 0.5).round(),
            ),
            galley,
            text_col,
        );
    }
    let tip = state
        .update_card_title()
        .map(|t| format!("{t}\n点击展开更新卡片"))
        .unwrap_or_else(|| "点击展开更新卡片".to_string());
    Some(resp.on_hover_text(tip))
}

/// Render Layer 3: In-App Changelog Viewer Modal (centered over subtle scrim backdrop).
pub fn show_changelog_modal(
    ctx: &egui::Context,
    state: &AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let Some(active_tab) = state.changelog_modal else {
        return;
    };

    let screen = ctx.content_rect();

    // Scrim backdrop
    egui::Area::new(egui::Id::new("icexiv_changelog_modal_scrim"))
        .fixed_pos(screen.min)
        .order(egui::Order::Foreground)
        .fade_in(false)
        .interactable(true)
        .show(ctx, |ui| {
            let (scrim_rect, scrim_resp) =
                ui.allocate_exact_size(screen.size(), egui::Sense::click());
            let scrim_col = if p.dark {
                egui::Color32::from_black_alpha(150)
            } else {
                egui::Color32::from_black_alpha(90)
            };
            ui.painter().rect_filled(scrim_rect, 0, scrim_col);
            if scrim_resp.clicked() {
                actions.push(Message::CloseChangelogModal);
            }
        });

    let modal_w = (screen.width() - 64.0).clamp(560.0, 780.0);
    let modal_max_h = (screen.height() - 68.0).clamp(400.0, 620.0);
    let has_incoming = state.has_pending_update() || state.incoming_release_notes().is_some();

    let dialog_resp = egui::Area::new(egui::Id::new("icexiv_changelog_modal_dialog"))
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .interactable(true)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(p.surface)
                .stroke(egui::Stroke::new(1.0_f32, p.border_strong))
                .corner_radius(egui::CornerRadius::same(RADIUS_CARD + 2))
                .shadow(egui::Shadow {
                    offset: [0, 8],
                    blur: 24,
                    spread: 0,
                    color: if p.dark {
                        egui::Color32::from_black_alpha(160)
                    } else {
                        egui::Color32::from_black_alpha(48)
                    },
                })
                .inner_margin(egui::Margin::symmetric(18, 15))
                .show(ui, |ui| {
                    let inner_w = modal_w - 36.0;
                    ui.set_width(inner_w);
                    ui.set_max_height(modal_max_h - 30.0);

                    // Header row
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("更新日志")
                                    .size(15.0)
                                    .strong()
                                    .color(p.text),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );

                        let header_badge = if active_tab == ChangelogModalTab::IncomingUpdate
                            && let Some(title) = state.update_card_title()
                        {
                            title
                        } else {
                            state.version_badge_text()
                        };
                        pill_badge(
                            ui,
                            &header_badge,
                            if active_tab == ChangelogModalTab::IncomingUpdate {
                                p.accent_text
                            } else {
                                p.text_secondary
                            },
                            if active_tab == ChangelogModalTab::IncomingUpdate {
                                p.accent_soft
                            } else {
                                p.surface_alt
                            },
                        );

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if close_icon_button(ui, "changelog_modal_close", p).clicked() {
                                actions.push(Message::CloseChangelogModal);
                            }
                        });
                    });

                    // Optional tab switch when an incoming update exists
                    if has_incoming {
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            let (inc_r, hist_r) = segmented_toggle_2(
                                ui,
                                "changelog_modal_tab_toggle",
                                "新版本内容",
                                "版本历史",
                                active_tab == ChangelogModalTab::IncomingUpdate,
                                25.0,
                                p,
                            );
                            if inc_r.clicked() {
                                actions.push(Message::SetChangelogModalTab(
                                    ChangelogModalTab::IncomingUpdate,
                                ));
                            }
                            if hist_r.clicked() {
                                actions.push(Message::SetChangelogModalTab(
                                    ChangelogModalTab::CurrentHistory,
                                ));
                            }
                        });
                    }

                    ui.add_space(10.0);
                    let sep_w = inner_w;
                    let (sep_rect, _) =
                        ui.allocate_exact_size(egui::vec2(sep_w, 1.0), egui::Sense::hover());
                    ui.painter().rect_filled(sep_rect, 0, p.border);
                    ui.add_space(10.0);

                    // Fixed-height body container so switching versions causes zero layout jitter
                    let body_h = (modal_max_h - if has_incoming { 174.0 } else { 140.0 })
                        .clamp(220.0, 440.0);

                    match active_tab {
                        ChangelogModalTab::IncomingUpdate => {
                            let markdown_source = state
                                .incoming_release_notes()
                                .unwrap_or("暂无该版本的详细更新说明。");
                            let blocks = parse_incoming_release_notes(markdown_source);
                            egui::ScrollArea::vertical()
                                .id_salt("icexiv_changelog_incoming_scroll")
                                .scroll_source(DESKTOP_SCROLL_SOURCE)
                                .max_height(body_h)
                                .min_scrolled_height(body_h)
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    ui.set_width((ui.available_width() - 6.0).max(200.0));
                                    render_changelog_blocks(ui, &blocks, p);
                                    ui.add_space(6.0);
                                });
                        }
                        ChangelogModalTab::CurrentHistory => {
                            let entries = embedded_changelog_versions();
                            render_versioned_changelog_split(
                                ui, entries, state, inner_w, body_h, p, actions,
                            );
                        }
                    }

                    ui.add_space(10.0);
                    let (foot_sep, _) =
                        ui.allocate_exact_size(egui::vec2(sep_w, 1.0), egui::Sense::hover());
                    ui.painter().rect_filled(foot_sep, 0, p.border);
                    ui.add_space(10.0);

                    // Footer: copy version / GitHub external link / update or close
                    let external_url = if active_tab == ChangelogModalTab::IncomingUpdate {
                        state
                            .incoming_release_notes_url()
                            .unwrap_or(GITHUB_RELEASES_URL)
                    } else {
                        GITHUB_RELEASES_URL
                    };

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                        let copy_label = if state.version_copied_at.is_some() {
                            "✓ 已复制"
                        } else {
                            "复制版本信息"
                        };
                        if secondary_button(ui, copy_label, p).clicked() {
                            ui.ctx().copy_text(state.version_copy_text());
                            actions.push(Message::MarkVersionCopied);
                        }
                        if secondary_button(ui, "在 GitHub 查看 ↗", p)
                            .on_hover_text(external_url)
                            .clicked()
                        {
                            open_https_url(ui.ctx(), external_url);
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if secondary_button(ui, "关闭", p).clicked() {
                                actions.push(Message::CloseChangelogModal);
                            }
                            if active_tab == ChangelogModalTab::IncomingUpdate
                                && matches!(state.updater_state, UpdaterUiState::Available { .. })
                                && primary_button(ui, "立即更新", p).clicked()
                            {
                                actions.push(Message::StartDownloadUpdate);
                                actions.push(Message::CloseChangelogModal);
                            }
                        });
                    });
                });
        });
    ctx.move_to_top(dialog_resp.response.layer_id);
}

/// Two-column versioned changelog viewer:
/// - Left: fixed-width scrollable version list (label + date + running-version indicator)
/// - Right: independently scrollable content pane for the currently selected version only
fn render_versioned_changelog_split(
    ui: &mut egui::Ui,
    entries: &[ChangelogVersionEntry],
    state: &AppState,
    inner_w: f32,
    body_h: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    if entries.is_empty() {
        ui.allocate_ui_with_layout(
            egui::vec2(inner_w, body_h),
            egui::Layout::centered_and_justified(egui::Direction::TopDown),
            |ui| {
                ui.label(
                    egui::RichText::new("暂无版本更新记录")
                        .size(12.5)
                        .color(p.text_muted),
                );
            },
        );
        return;
    }

    let selected_idx = state
        .changelog_selected_version
        .as_deref()
        .and_then(|id| entries.iter().position(|e| e.id == id))
        .or_else(|| resolve_default_version_index(entries, &state.identity.version))
        .unwrap_or(0);
    let selected_entry = &entries[selected_idx];

    let list_w = 166.0_f32.min(inner_w * 0.34);
    let divider_gap_left = 10.0_f32;
    let divider_w = 1.0_f32;
    let divider_gap_right = 14.0_f32;
    let detail_w = (inner_w - list_w - divider_gap_left - divider_w - divider_gap_right).max(240.0);

    ui.allocate_ui_with_layout(
        egui::vec2(inner_w, body_h),
        egui::Layout::left_to_right(egui::Align::Min),
        |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);

            // Left column: fixed-width scrollable version list
            ui.allocate_ui_with_layout(
                egui::vec2(list_w, body_h),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("icexiv_changelog_version_list")
                        .scroll_source(DESKTOP_SCROLL_SOURCE)
                        .max_width(list_w)
                        .max_height(body_h)
                        .min_scrolled_height(body_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let row_w = (ui.available_width().min(list_w) - 4.0).max(110.0);
                            ui.set_width(row_w);
                            for (idx, entry) in entries.iter().enumerate() {
                                let is_selected = idx == selected_idx;
                                let is_running =
                                    version_entry_matches(entry, &state.identity.version);
                                if changelog_version_list_row(
                                    ui,
                                    row_w,
                                    entry,
                                    is_selected,
                                    is_running,
                                    p,
                                )
                                .clicked()
                                    && !is_selected
                                {
                                    actions.push(Message::SelectChangelogVersion(entry.id.clone()));
                                }
                                ui.add_space(4.0);
                            }
                        });
                },
            );

            ui.add_space(divider_gap_left);
            let (div_rect, _) =
                ui.allocate_exact_size(egui::vec2(divider_w, body_h), egui::Sense::hover());
            ui.painter().rect_filled(div_rect, 0, p.border);
            ui.add_space(divider_gap_right);

            // Right column: scrollable detail pane for the selected version only
            ui.allocate_ui_with_layout(
                egui::vec2(detail_w, body_h),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt(("icexiv_changelog_detail_scroll", selected_entry.id.as_str()))
                        .scroll_source(DESKTOP_SCROLL_SOURCE)
                        .max_width(detail_w)
                        .max_height(body_h)
                        .min_scrolled_height(body_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let content_w = (ui.available_width().min(detail_w) - 6.0).max(200.0);
                            ui.set_width(content_w);

                            // Selected version title + running/unreleased badge + date
                            let is_running =
                                version_entry_matches(selected_entry, &state.identity.version);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(&selected_entry.title)
                                            .size(14.5)
                                            .strong()
                                            .color(p.text),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                                if is_running {
                                    pill_badge(ui, "当前版本", p.progress, p.progress_soft);
                                } else if selected_entry.is_unreleased {
                                    pill_badge(ui, "开发中", p.accent_text, p.accent_soft);
                                }
                                if let Some(ref date) = selected_entry.date {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                egui::RichText::new(date)
                                                    .size(11.2)
                                                    .monospace()
                                                    .color(p.text_muted),
                                            );
                                        },
                                    );
                                }
                            });

                            ui.add_space(8.0);
                            let (hdr_sep, _) = ui.allocate_exact_size(
                                egui::vec2(content_w, 1.0),
                                egui::Sense::hover(),
                            );
                            ui.painter().rect_filled(
                                hdr_sep,
                                0,
                                p.border.gamma_multiply(if p.dark { 0.8 } else { 0.7 }),
                            );
                            ui.add_space(10.0);

                            render_changelog_blocks(ui, &selected_entry.blocks, p);
                            ui.add_space(8.0);
                        });
                },
            );
        },
    );
}

fn changelog_version_list_row(
    ui: &mut egui::Ui,
    width: f32,
    entry: &ChangelogVersionEntry,
    is_selected: bool,
    is_running: bool,
    p: Palette,
) -> egui::Response {
    let row_h = 44.0_f32;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, row_h), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    if ui.is_rect_visible(rect) {
        let (fill, stroke, title_col, sub_col) = if is_selected {
            (
                p.accent_soft,
                egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.55)),
                p.accent_text,
                p.text_secondary,
            )
        } else if resp.hovered() {
            (p.surface_hover, egui::Stroke::NONE, p.text, p.text_muted)
        } else {
            (
                egui::Color32::TRANSPARENT,
                egui::Stroke::NONE,
                p.text_secondary,
                p.text_muted,
            )
        };

        if fill != egui::Color32::TRANSPARENT || stroke != egui::Stroke::NONE {
            ui.painter().rect(
                rect,
                egui::CornerRadius::same(RADIUS_CONTROL),
                fill,
                stroke,
                egui::StrokeKind::Inside,
            );
        }

        if is_selected {
            let accent_bar = egui::Rect::from_min_max(
                egui::pos2(rect.min.x + 1.5, rect.min.y + 7.0),
                egui::pos2(rect.min.x + 4.5, rect.max.y - 7.0),
            );
            ui.painter()
                .rect_filled(accent_bar, egui::CornerRadius::same(2), p.accent);
        }

        let left_x = rect.min.x + 11.0;
        let right_x = rect.max.x - 8.0;

        // Line 1: Version label + optional compact "当前" badge
        let label_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                entry.list_label.clone(),
                egui::FontId::proportional(12.2),
                title_col,
            )
        });
        let line1_cy = rect.min.y + 14.5;
        ui.painter().galley(
            egui::pos2(left_x, (line1_cy - label_galley.size().y * 0.5).round()),
            label_galley,
            title_col,
        );

        if is_running {
            let tag_galley = ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    "当前".to_string(),
                    egui::FontId::proportional(9.6),
                    p.progress,
                )
            });
            let tag_w = (tag_galley.size().x + 9.0).ceil();
            let tag_h = 15.0_f32;
            let tag_rect = egui::Rect::from_min_size(
                egui::pos2(right_x - tag_w, (line1_cy - tag_h * 0.5).round()),
                egui::vec2(tag_w, tag_h),
            );
            ui.painter()
                .rect_filled(tag_rect, egui::CornerRadius::same(4), p.progress_soft);
            ui.painter().galley(
                egui::pos2(
                    tag_rect.center().x - tag_galley.size().x * 0.5,
                    (tag_rect.center().y - tag_galley.size().y * 0.5).round(),
                ),
                tag_galley,
                p.progress,
            );
        }

        // Line 2: Date (or "Unreleased" for unreleased section)
        let sub_text = entry.date.as_deref().unwrap_or(if entry.is_unreleased {
            "Unreleased"
        } else {
            "历史版本"
        });
        let sub_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(sub_text.to_string(), egui::FontId::monospace(10.3), sub_col)
        });
        let line2_cy = rect.min.y + 31.5;
        ui.painter().galley(
            egui::pos2(left_x, (line2_cy - sub_galley.size().y * 0.5).round()),
            sub_galley,
            sub_col,
        );
    }

    resp
}

fn render_changelog_blocks(ui: &mut egui::Ui, blocks: &[ChangelogBlock], p: Palette) {
    let mut first_block = true;
    for block in blocks {
        match block {
            ChangelogBlock::H2 {
                title,
                date,
                is_unreleased,
            } => {
                if !first_block {
                    ui.add_space(12.0);
                }
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                    let (fg, bg) = if *is_unreleased {
                        (p.accent_text, p.accent_soft)
                    } else {
                        (p.text, p.surface_alt)
                    };
                    pill_badge(ui, title, fg, bg);
                    if let Some(d) = date {
                        ui.label(
                            egui::RichText::new(d)
                                .size(11.2)
                                .monospace()
                                .color(p.text_muted),
                        );
                    }
                });
                ui.add_space(4.0);
            }
            ChangelogBlock::H3(heading) => {
                if !first_block {
                    ui.add_space(8.0);
                }
                let dot_col = match heading.as_str() {
                    "新增" => p.progress,
                    "修复" => p.danger,
                    "优化" => p.accent,
                    _ => p.text_muted,
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);
                    let (dot_rect, _) =
                        ui.allocate_exact_size(egui::vec2(7.0, 14.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot_rect.center(), 3.0, dot_col);
                    ui.label(
                        egui::RichText::new(heading)
                            .size(12.6)
                            .strong()
                            .color(p.text),
                    );
                });
                ui.add_space(4.0);
            }
            ChangelogBlock::Bullet(spans) => {
                render_bullet_row(ui, spans, p);
                ui.add_space(5.0);
            }
            ChangelogBlock::Paragraph(spans) => {
                render_inline_spans_flow(ui, spans, p);
                ui.add_space(6.0);
            }
        }
        first_block = false;
    }
}

fn render_bullet_row(ui: &mut egui::Ui, spans: &[InlineSpan], p: Palette) {
    // Split trailing commit/issue reference links so they render cleanly as crisp monospace pills
    // on the same line when space permits, or cleanly aligned directly underneath on long bullets.
    let mut split_idx = spans.len();
    while split_idx > 0 {
        if matches!(spans[split_idx - 1], InlineSpan::Link { is_ref: true, .. }) {
            split_idx -= 1;
        } else {
            break;
        }
    }
    let body_spans = &spans[..split_idx];
    let trailing_refs = &spans[split_idx..];

    let total_w = ui.available_width();
    let bullet_col_w = 14.0;
    let content_w = (total_w - bullet_col_w).max(100.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);
        let (dot_rect, _) =
            ui.allocate_exact_size(egui::vec2(bullet_col_w, 18.0), egui::Sense::hover());
        ui.painter().circle_filled(
            egui::pos2(dot_rect.min.x + 5.0, dot_rect.min.y + 10.0),
            2.1,
            p.text_muted,
        );

        ui.allocate_ui_with_layout(
            egui::vec2(content_w, 0.0),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                let has_inline_links = body_spans
                    .iter()
                    .any(|s| matches!(s, InlineSpan::Link { .. }));

                if !has_inline_links && !body_spans.is_empty() {
                    let job = build_inline_layout_job(body_spans, p);
                    let single_line_w = ui.fonts_mut(|f| f.layout_job(job.clone())).size().x;
                    let refs_w = measure_ref_pills_width(ui, trailing_refs);

                    if !trailing_refs.is_empty() && single_line_w + refs_w + 8.0 <= content_w {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(5.0, 0.0);
                            ui.add(egui::Label::new(job).wrap_mode(egui::TextWrapMode::Extend));
                            for span in trailing_refs {
                                if let InlineSpan::Link { label, url, .. } = span {
                                    render_ref_pill(ui, label, url, p);
                                }
                            }
                        });
                    } else {
                        ui.add(egui::Label::new(job).wrap());
                        if !trailing_refs.is_empty() {
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(5.0, 3.0);
                                for span in trailing_refs {
                                    if let InlineSpan::Link { label, url, .. } = span {
                                        render_ref_pill(ui, label, url, p);
                                    }
                                }
                            });
                        }
                    }
                } else {
                    render_inline_spans_flow(ui, spans, p);
                }
            },
        );
    });
}

fn build_inline_layout_job(spans: &[InlineSpan], p: Palette) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let normal_fmt = egui::TextFormat {
        font_id: egui::FontId::proportional(12.2),
        color: p.text,
        ..Default::default()
    };
    let bold_fmt = egui::TextFormat {
        font_id: egui::FontId::proportional(12.2),
        color: p.text,
        ..Default::default()
    };
    let code_fmt = egui::TextFormat {
        font_id: egui::FontId::monospace(11.4),
        color: p.accent_text,
        background: p.surface_alt,
        ..Default::default()
    };

    for span in spans {
        match span {
            InlineSpan::Text(t) => job.append(t, 0.0, normal_fmt.clone()),
            InlineSpan::Bold(b) => job.append(b, 0.0, bold_fmt.clone()),
            InlineSpan::Code(c) => job.append(&format!(" {c} "), 0.0, code_fmt.clone()),
            InlineSpan::Link { label, .. } => job.append(label, 0.0, normal_fmt.clone()),
        }
    }
    job
}

fn render_inline_spans_flow(ui: &mut egui::Ui, spans: &[InlineSpan], p: Palette) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
        for span in spans {
            match span {
                InlineSpan::Text(t) => {
                    ui.add(
                        egui::Label::new(egui::RichText::new(t).size(12.2).color(p.text)).wrap(),
                    );
                }
                InlineSpan::Bold(b) => {
                    ui.add(
                        egui::Label::new(egui::RichText::new(b).size(12.2).strong().color(p.text))
                            .wrap(),
                    );
                }
                InlineSpan::Code(c) => {
                    pill_badge(ui, c, p.accent_text, p.surface_alt);
                }
                InlineSpan::Link {
                    label,
                    url,
                    is_ref: true,
                } => {
                    render_ref_pill(ui, label, url, p);
                }
                InlineSpan::Link {
                    label,
                    url,
                    is_ref: false,
                } => {
                    let resp = ui
                        .add(
                            egui::Label::new(
                                egui::RichText::new(label).size(12.2).color(p.accent_text),
                            )
                            .sense(egui::Sense::click()),
                        )
                        .on_hover_text(url);
                    if resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if resp.clicked() {
                        open_https_url(ui.ctx(), url);
                    }
                }
            }
        }
    });
}

fn measure_ref_pills_width(ui: &egui::Ui, spans: &[InlineSpan]) -> f32 {
    let mut w = 0.0_f32;
    let font_id = egui::FontId::monospace(10.5);
    for (idx, span) in spans.iter().enumerate() {
        if let InlineSpan::Link { label, .. } = span {
            let tw = ui.fonts_mut(|f| {
                f.layout_no_wrap(label.clone(), font_id.clone(), egui::Color32::WHITE)
                    .size()
                    .x
            });
            w += (tw + 11.0).ceil();
            if idx > 0 {
                w += 5.0;
            }
        }
    }
    w
}

/// Subtle muted monospace clickable pill for commit hashes (`940336b`) and issue/PR refs (`#42`).
fn render_ref_pill(ui: &mut egui::Ui, label: &str, url: &str, p: Palette) -> egui::Response {
    let font_id = egui::FontId::monospace(10.5);
    let galley =
        ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id.clone(), p.text_muted));
    let pad_x = 5.5;
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil(),
        (galley.size().y + 3.0).ceil().max(17.0),
    );
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let (bg, border, fg) = if resp.hovered() {
            (p.accent_soft, p.accent.gamma_multiply(0.65), p.accent_text)
        } else {
            (p.surface_alt, p.border, p.text_muted)
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_PILL),
            bg,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );
        let g = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, fg));
        ui.painter().galley(
            egui::pos2(
                rect.center().x - g.size().x * 0.5,
                (rect.center().y - g.size().y * 0.5).round(),
            ),
            g,
            fg,
        );
    }
    let resp = resp.on_hover_text(url);
    if resp.clicked() {
        open_https_url(ui.ctx(), url);
    }
    resp
}
