pub mod live;
pub mod notifications;
pub mod settings;

use std::sync::OnceLock;

use craft_session::{
    ActiveCosmicMission, CompletedCosmicMission, CosmicCraftOutcome, CosmicMissionCraftRecord,
    CosmicStarTier,
};
use craft_sim::DoHJob;
use eframe::egui;
use telemetry::{HistoryOutcome, HistorySessionSummary};

use crate::chart::ChartSourceMode;
use crate::config::GoodMultiplierOverride;
use crate::icon_cache::{ItemIconCache, paint_item_icon_in_rect, resolve_recipe_icon_id};
use crate::sim_sandbox::{SIM_CONDITIONS, SimRecipeKind, SimScene, sim_condition_label_cn};
use crate::state::{
    AppState, ChangelogModalTab, GoodMultiplierSource, HistoryFilter, Message, NavPage,
    SettingsTab, SimGearsetPreset, format_history_timestamp,
};
use crate::theme::{
    Palette, RADIUS_CARD, RADIUS_CONTROL, RADIUS_PILL, SidebarIconKind, alt_frame, bold_font_id,
    bold_text, chip_button, condition_colors, condition_dot_color, condition_effect_cn,
    condition_label_cn, dot_badge, paint_update_red_dot, pill_badge, primary_button,
    secondary_button, segmented_toggle_3, sidebar_icon_button_at,
};

/// Official IceXIV product homepage opened when clicking the top-left sidebar brand link.
pub const PRODUCT_PAGE_URL: &str = "https://icexiv.top/projects/craft.html";

/// Default left sidebar width (user-resizable within `SIDEBAR_MIN_WIDTH..=SIDEBAR_MAX_WIDTH`).
pub const SIDEBAR_WIDTH: f32 = 228.0;
pub const SIDEBAR_MIN_WIDTH: f32 = 204.0;
pub const SIDEBAR_MAX_WIDTH: f32 = 340.0;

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
            render_status_bar(ui, state, status_bar_bg, p, &mut actions);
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

    // Unified minimalist resizable left sidebar:
    // Top brand header + scrollable recent history + bottom merged live status card & profile
    egui::SidePanel::left("icexiv_sidebar")
        .resizable(true)
        .default_width(SIDEBAR_WIDTH)
        .width_range(SIDEBAR_MIN_WIDTH..=SIDEBAR_MAX_WIDTH)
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

fn render_status_bar(
    ui: &mut egui::Ui,
    state: &AppState,
    status_bar_bg: egui::Color32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let connected = state.live.monitoring && state.live.window_connected;
    let degraded = connected && state.live.capture_degraded.is_some();
    let dot_color = if degraded {
        p.warning_border
    } else if connected {
        p.progress
    } else {
        p.text_muted
    };
    let conn_label = if !state.live.monitoring {
        "监控已暂停".to_string()
    } else if state.live.window_connected {
        let base = if let Some((w, h)) = state.live.frame_size.filter(|(w, h)| *w > 0 && *h > 0) {
            format!("已连接 FF14 ({w}×{h})")
        } else {
            "已连接 FF14".to_string()
        };
        if degraded {
            format!("{base} · 抓帧已降级")
        } else {
            base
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

    let mut left_tip = state.live.capture_diagnostics_tooltip();
    if let Some(font_warn) = vision::cjk_font_status().warning.as_deref() {
        left_tip.push_str(&format!("\n⚠ {font_warn}"));
    }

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
                        .size(11.2)
                        .monospace()
                        .color(p.text_muted),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            )
            .on_hover_text(&left_tip);
        }

        // Quiet inline status-bar notice (replaces generic floating toasts & noisy top banners)
        if let Some(ref notice) = state.notice_banner {
            let notice_max_w = (ui.available_width() - 310.0).max(0.0);
            if notice_max_w >= 80.0 {
                ui.add(
                    egui::Label::new(egui::RichText::new("·").size(11.2).color(p.text_muted))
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
                                    egui::RichText::new(&notice.text).size(11.2).color(fg),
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

        // Bottom-right: compact 「更新日志」 button (with unread red dot after version upgrade)
        // + clickable version + short commit hash + optional dismissed update pill + copy feedback
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);

            if status_bar_changelog_button(ui, state, status_bar_bg, p).clicked() {
                actions.push(Message::OpenChangelogModal(
                    ChangelogModalTab::CurrentHistory,
                ));
            }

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

/// Compact, zero-layout-shift bottom-right status-bar button opening the Changelog modal.
/// Paints a subtle 6px unread red dot at its top-right corner when the user has not yet viewed
/// the current version's changelog after an upgrade.
fn status_bar_changelog_button(
    ui: &mut egui::Ui,
    state: &AppState,
    status_bar_bg: egui::Color32,
    p: Palette,
) -> egui::Response {
    let label = "更新日志";
    let font_id = egui::FontId::proportional(10.8);
    let measured =
        ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id.clone(), p.text_secondary));
    let pad_x = 6.5_f32;
    let w = (measured.size().x + pad_x * 2.0).ceil();
    let h = 18.0_f32;

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let has_unread = state.has_unread_changelog();
    if ui.is_rect_visible(rect) {
        let (fill, border, fg) = if resp.hovered() {
            (p.surface_hover, p.border_strong, p.text)
        } else {
            (
                if p.dark { p.surface_alt } else { p.surface },
                p.border,
                p.text_secondary,
            )
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_PILL),
            fill,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );
        let galley = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, fg));
        ui.painter().galley(
            egui::pos2(
                rect.center().x - galley.size().x * 0.5,
                (rect.center().y - galley.size().y * 0.5).round(),
            ),
            galley,
            fg,
        );
        if has_unread {
            paint_update_red_dot(
                ui.painter(),
                egui::pos2(rect.max.x - 1.5, rect.min.y + 2.0),
                status_bar_bg,
                p,
            );
        }
    }

    let tip = if has_unread {
        "查看更新日志（当前版本有未读更新）"
    } else {
        "查看更新日志"
    };
    resp.on_hover_text(tip)
}

/// Decode and Lanczos-supersample the embedded application logo once per process,
/// then lazily upload a single `egui::TextureHandle` per `egui::Context` (zero per-frame decoding).
fn sidebar_app_logo_texture(ctx: &egui::Context) -> egui::TextureHandle {
    static DECODED_LOGO: OnceLock<egui::ColorImage> = OnceLock::new();
    let tex_id = egui::Id::new("icexiv_sidebar_app_logo_tex");
    if let Some(handle) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(tex_id)) {
        return handle;
    }
    let img = DECODED_LOGO.get_or_init(|| {
        let rgba =
            image::load_from_memory_with_format(crate::APP_ICON_PNG, image::ImageFormat::Png)
                .expect("embedded icexiv-craft-helper app icon must be a valid PNG")
                .into_rgba8();
        // 48x48 Lanczos3 pre-downscale keeps 18x18 logical rendering razor-sharp across 1x–2x DPI
        // and software bilinear rasterization without high-frequency shimmering.
        let resized = image::imageops::resize(&rgba, 48, 48, image::imageops::FilterType::Lanczos3);
        egui::ColorImage::from_rgba_unmultiplied([48, 48], resized.as_raw())
    });
    let handle = ctx.load_texture(
        "icexiv_sidebar_app_logo",
        img.clone(),
        egui::TextureOptions::LINEAR,
    );
    ctx.data_mut(|d| d.insert_temp(tex_id, handle.clone()));
    handle
}

fn render_sidebar(ui: &mut egui::Ui, state: &mut AppState, p: Palette, actions: &mut Vec<Message>) {
    let nav_w = ui.available_width();

    // Clean restrained single-line brand header (app logo + title + theme/settings buttons)
    // with pixel-exact shared vertical centerline and strict fit inside SIDEBAR_MIN_WIDTH (204px).
    let (header_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 30.0), egui::Sense::hover());
    let center_y = header_rect.center().y.round();

    let btn_sz = 24.0_f32;
    let btn_gap = 3.0_f32;
    let gear_rect = egui::Rect::from_center_size(
        egui::pos2(header_rect.max.x - btn_sz * 0.5, center_y),
        egui::vec2(btn_sz, btn_sz),
    );
    let theme_rect = egui::Rect::from_center_size(
        egui::pos2(gear_rect.min.x - btn_gap - btn_sz * 0.5, center_y),
        egui::vec2(btn_sz, btn_sz),
    );

    let logo_sz = 18.0_f32;
    let logo_gap = 5.5_f32;
    let logo_rect = egui::Rect::from_min_size(
        egui::pos2(header_rect.min.x + 1.0, (center_y - logo_sz * 0.5).round()),
        egui::vec2(logo_sz, logo_sz),
    );
    let text_x = logo_rect.max.x + logo_gap;
    let max_title_w = (theme_rect.min.x - text_x - 3.0).max(20.0);
    let title_font_sz = if nav_w <= 194.0 { 12.0 } else { 12.5 };
    let measured_title = layout_truncated_single_line(
        ui,
        "icexiv-craft-helper",
        bold_font_id(title_font_sz),
        p.text,
        max_title_w,
    );
    let brand_rect = egui::Rect::from_min_max(
        egui::pos2(header_rect.min.x, center_y - btn_sz * 0.5),
        egui::pos2(
            (text_x + measured_title.size().x + 3.0).min(theme_rect.min.x - 2.0),
            center_y + btn_sz * 0.5,
        ),
    );
    let brand_resp = ui.interact(
        brand_rect,
        ui.make_persistent_id("sidebar_brand_link"),
        egui::Sense::click(),
    );
    if brand_resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    if ui.is_rect_visible(header_rect) {
        if brand_resp.hovered() {
            ui.painter().rect_filled(
                brand_rect,
                egui::CornerRadius::same(RADIUS_CONTROL),
                p.surface_hover,
            );
        }
        let logo_tex = sidebar_app_logo_texture(ui.ctx());
        ui.painter().image(
            logo_tex.id(),
            logo_rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );

        let title_color = if brand_resp.hovered() {
            p.accent_text
        } else {
            p.text
        };
        let title_galley = if brand_resp.hovered() {
            layout_truncated_single_line(
                ui,
                "icexiv-craft-helper",
                bold_font_id(title_font_sz),
                title_color,
                max_title_w,
            )
        } else {
            measured_title
        };
        let top_y = (center_y - title_galley.size().y * 0.5).round();
        ui.painter()
            .galley(egui::pos2(text_x, top_y), title_galley, title_color);
    }

    if brand_resp.on_hover_text("打开 icexiv.top 产品页").clicked() {
        notifications::open_https_url(ui.ctx(), PRODUCT_PAGE_URL);
    }

    let (theme_icon, theme_tip) = if p.dark {
        (SidebarIconKind::Sun, "切换浅色外观")
    } else {
        (SidebarIconKind::Moon, "切换深色外观")
    };
    if sidebar_icon_button_at(ui, theme_rect, "theme", theme_icon, false, theme_tip, p).clicked() {
        actions.push(Message::ToggleThemeQuick);
    }

    let settings_active = state.page == NavPage::Settings;
    let settings_tip = state.settings_gear_tooltip(settings_active);
    let gear_resp = sidebar_icon_button_at(
        ui,
        gear_rect,
        "settings",
        SidebarIconKind::SettingsGear,
        settings_active,
        settings_tip,
        p,
    );
    if state.has_any_update() && ui.is_rect_visible(gear_rect) {
        let halo = if settings_active {
            p.accent_soft
        } else if gear_resp.hovered() {
            p.surface_hover
        } else {
            p.sidebar_bg
        };
        paint_update_red_dot(
            ui.painter(),
            egui::pos2(gear_rect.max.x - 4.0, gear_rect.min.y + 4.0),
            halo,
            p,
        );
    }
    if gear_resp.clicked() {
        if settings_active {
            actions.push(Message::SelectLiveSession);
        } else {
            actions.push(Message::NavigateToSettingsTab(SettingsTab::General));
        }
    }

    ui.add_space(7.0);
    let (sep_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 1.0), egui::Sense::hover());
    ui.painter().rect_filled(sep_rect, 0, p.border);
    ui.add_space(7.0);

    // Zone 1 (Scrollable): Recent Crafting History List with quick outcome filter & pagination
    // (The former top「当前实时」pill is merged directly into the clickable bottom Live Status Card!)
    let (recent_hdr_rect, _) =
        ui.allocate_exact_size(egui::vec2(nav_w, 16.0), egui::Sense::hover());
    if ui.is_rect_visible(recent_hdr_rect) {
        let count_text = format!("{} 炉", state.history_stats.total_sessions);
        let count_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(count_text, egui::FontId::monospace(10.5), p.text_muted)
        });
        let count_x =
            (recent_hdr_rect.max.x - 2.0 - count_galley.size().x).max(recent_hdr_rect.min.x + 56.0);
        let title_x = recent_hdr_rect.min.x + 2.0;
        let title_max_w = (count_x - title_x - 6.0).max(20.0);
        let title_galley = layout_truncated_single_line(
            ui,
            "最近记录",
            egui::FontId::proportional(11.5),
            p.text_muted,
            title_max_w,
        );
        let cy = recent_hdr_rect.center().y;
        ui.painter().galley(
            egui::pos2(title_x, (cy - title_galley.size().y * 0.5).round()),
            title_galley,
            p.text_muted,
        );
        ui.painter().galley(
            egui::pos2(count_x, (cy - count_galley.size().y * 0.5).round()),
            count_galley,
            p.text_muted,
        );
    }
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

    // Measure/estimate bottom zone (merged clickable Live Status Card + compact Profile Summary)
    let on_live_page = state.page == NavPage::Live && state.chart_mode == ChartSourceMode::Live;
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    let has_suspended_card = state.live.has_suspended_craft_data();
    let show_full_live_card =
        (state.live.is_crafting && state.live.recipe_identified) || has_suspended_card;
    let is_identifying = state.live.is_crafting && !state.live.recipe_identified;
    let is_idle_suspended = is_suspended && !has_suspended_card;
    let zone3_mem_id = ui.id().with((
        "sidebar_bottom_zone_h",
        nav_w.round() as i32,
        state.live.active_buffs.len(),
        [
            on_live_page,
            show_full_live_card,
            is_identifying,
            is_idle_suspended,
            state.live.window_connected,
            state.live.monitoring,
            state.dat_mapped_skill_count > 0,
            state.live.cosmic_steady_hand_charges > 0,
            state.live.material_miracle_charges > 0,
            state.is_manual_stats_override()
                || state.config.current_good_multiplier_override().is_manual(),
            state
                .config
                .synced_jobs
                .contains(&state.config.selected_job),
        ],
    ));
    let default_zone3_h = if on_live_page {
        if show_full_live_card || is_identifying {
            196.0
        } else {
            116.0
        }
    } else {
        98.0
    };
    let est_zone3_h = ui
        .ctx()
        .data(|d| d.get_temp::<f32>(zone3_mem_id))
        .unwrap_or(default_zone3_h);

    let avail_for_mid_and_bot = ui.available_height();
    let scroll_h = (avail_for_mid_and_bot - est_zone3_h - 6.0).max(56.0);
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
    let show_cosmic_mission_tree = state.config.experimental_cosmic_mission_mode
        && (state.live.cosmic_mission.state.active().is_some()
            || !state.live.cosmic_mission.history.is_empty());
    let active_cosmic_mission = state.live.cosmic_mission.state.active().cloned();
    let completed_cosmic_missions = state.live.cosmic_mission.history.clone();
    let expanded_missions = state.cosmic_mission_expanded.clone();
    let collapsed_active = state.cosmic_mission_collapsed_active.clone();
    let icon_cache = &mut state.icon_cache;
    egui::ScrollArea::vertical()
        .id_salt("sidebar_recent_history_scroll")
        .scroll_source(DESKTOP_SCROLL_SOURCE)
        .max_width(nav_w)
        .max_height(scroll_h)
        .min_scrolled_height(scroll_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Strictly cap inner content width to min(available_width, nav_w).floor() so neither
            // scrollbar gutter allocation nor fractional-DPI pixel rounding can ever expand the
            // resizable SidePanel's min_rect beyond its current width.
            let list_w = ui.available_width().min(nav_w).floor().max(1.0);
            ui.set_width(list_w);

            if show_cosmic_mission_tree {
                if let Some(ref m) = active_cosmic_mission {
                    let expanded = !collapsed_active.contains(&m.instance_id);
                    render_sidebar_active_cosmic_mission(ui, list_w, m, expanded, p, actions);
                    ui.add_space(4.0);
                }
                for cm in &completed_cosmic_missions {
                    let expanded = expanded_missions.contains(&cm.instance_id);
                    render_sidebar_completed_cosmic_mission(ui, list_w, cm, expanded, p, actions);
                    ui.add_space(4.0);
                }
                if !filtered_rows.is_empty() {
                    let (sep, _) =
                        ui.allocate_exact_size(egui::vec2(list_w, 5.0), egui::Sense::hover());
                    if ui.is_rect_visible(sep) {
                        ui.painter().hline(
                            sep.x_range(),
                            sep.center().y,
                            egui::Stroke::new(1.0_f32, p.border),
                        );
                    }
                    ui.add_space(3.0);
                }
            }

            if filtered_rows.is_empty() && !show_cosmic_mission_tree {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    let empty_msg = if loaded_count == 0 {
                        "暂无制作记录"
                    } else {
                        "当前筛选下无记录"
                    };
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(empty_msg)
                                .size(12.0)
                                .color(p.text_muted),
                        )
                        .truncate(),
                    );
                });
            } else {
                for row in filtered_rows {
                    let is_selected = current_page == NavPage::Live
                        && current_chart_mode == ChartSourceMode::Replay
                        && selected_replay_id == Some(row.id.as_str());
                    if sidebar_history_item(ui, list_w, row, is_selected, icon_cache, p).clicked() {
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
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "已显示 {loaded_count} / 共 {total_sessions} 炉"
                            ))
                            .size(10.6)
                            .color(p.text_muted),
                        )
                        .truncate(),
                    );
                });
            }
        });

    // Zone 2 (Bottom Anchored): Merged Clickable Live Status Card + Compact Character Profile Summary
    let zone3_start_y = ui.cursor().min.y;
    render_sidebar_bottom_panel(ui, state, nav_w, on_live_page, p, actions);
    let actual_zone3_h = (ui.min_rect().max.y - zone3_start_y).ceil().max(40.0);
    ui.ctx()
        .data_mut(|d| d.insert_temp(zone3_mem_id, actual_zone3_h));
    if (actual_zone3_h - est_zone3_h).abs() > 0.5 {
        ui.ctx().request_repaint();
    }
}

fn live_session_dot_color(state: &AppState, p: Palette) -> egui::Color32 {
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    if state.live.is_crafting {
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
    ui.scope(|ui| {
        // Tight vertical rhythm inside the compact bottom panel (avoids default 6px double-spacing).
        ui.spacing_mut().item_spacing.y = 3.0;

        // Clean top divider separating scrollable history from anchored live status + profile footer
        let (sep_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 1.0), egui::Sense::hover());
        ui.painter().rect_filled(sep_rect, 0, p.border);
        ui.add_space(2.0);

        // Merged Clickable「当前实时」Live Status Card
        if on_live_page {
            let is_suspended = !state.live.is_crafting
                && state.live.session_phase == craft_session::SessionPhase::Suspended;
            let show_suspended_card = state.live.has_suspended_craft_data();
            let (card_fill, card_stroke) = if is_suspended {
                (
                    p.winrate_soft
                        .gamma_multiply(if p.dark { 0.45 } else { 0.65 }),
                    egui::Stroke::new(
                        1.0_f32,
                        p.winrate.gamma_multiply(if p.dark { 0.50 } else { 0.45 }),
                    ),
                )
            } else {
                (
                    p.accent_soft
                        .gamma_multiply(if p.dark { 0.45 } else { 0.55 }),
                    egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.45)),
                )
            };
            egui::Frame::new()
                .fill(card_fill)
                .stroke(card_stroke)
                .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    // Use Frame's exact post-margin+stroke available_width (which subtracts BOTH
                    // inner_margin (16px) AND 2 * stroke.width (2px) = 18px). Hardcoding nav_w - 16
                    // overshoots by +2px on every frame, causing SidePanel::resizable(true) to
                    // ratchet wider on every repaint!
                    let card_w = ui.available_width().max(1.0);
                    ui.set_width(card_w);
                    if (state.live.is_crafting && state.live.recipe_identified)
                        || show_suspended_card
                    {
                        render_sidebar_active_craft(ui, state, card_w, p);
                    } else if state.live.is_crafting {
                        render_sidebar_identifying_craft(ui, state, card_w, p);
                    } else {
                        render_sidebar_idle_status(ui, state, card_w, p);
                    }
                });
        } else {
            render_sidebar_collapsed_live_pill(ui, state, nav_w, p, actions);
        }

        ui.add_space(2.0);
        render_sidebar_profile_summary(ui, state, nav_w, p, actions);
    });
}

fn render_sidebar_active_craft(ui: &mut egui::Ui, state: &mut AppState, card_w: f32, p: Palette) {
    let is_suspended = !state.live.is_crafting
        && state.live.session_phase == craft_session::SessionPhase::Suspended;
    let (badge_bg, badge_fg, badge_stroke, badge_txt) = if is_suspended {
        (
            if p.dark { p.winrate_soft } else { p.warning_bg },
            p.winrate,
            Some(egui::Stroke::new(
                1.0_f32,
                p.winrate.gamma_multiply(if p.dark { 0.48 } else { 0.38 }),
            )),
            "挂起",
        )
    } else {
        let (cond_bg, cond_fg) = condition_colors(state.live.condition, p.dark);
        (
            cond_bg,
            cond_fg,
            None,
            condition_label_cn(state.live.condition),
        )
    };
    let dot_col = live_session_dot_color(state, p);
    let live_icon_id = state
        .live
        .item_icon_id
        .or_else(|| resolve_recipe_icon_id(state.live.recipe_id, &state.live.recipe_name));

    // Row 1 (18px): ● live dot + 16px icon + elided recipe name + right-aligned #step & condition/suspended pill
    let step_txt = format!("#{}", state.live.step);
    let step_galley =
        ui.fonts_mut(|f| f.layout_no_wrap(step_txt.clone(), egui::FontId::monospace(10.0), p.text));
    let badge_galley = ui.fonts_mut(|f| {
        f.layout_no_wrap(
            badge_txt.to_string(),
            egui::FontId::proportional(10.0),
            badge_fg,
        )
    });
    let step_w = (step_galley.size().x + 8.0).ceil();
    let badge_w = (badge_galley.size().x + 8.0).ceil();
    let pill_h = 16.0_f32;

    let (title_rect, title_resp) =
        ui.allocate_exact_size(egui::vec2(card_w, 18.0), egui::Sense::hover());
    let cy = title_rect.center().y;
    let badge_rect = egui::Rect::from_min_size(
        egui::pos2(title_rect.max.x - badge_w, cy - pill_h * 0.5),
        egui::vec2(badge_w, pill_h),
    );
    if ui.is_rect_visible(title_rect) {
        // Status dot
        let dot_c = egui::pos2(title_rect.min.x + 3.5, cy);
        ui.painter().circle_filled(dot_c, 3.0, dot_col);

        // Item icon
        let icon_sz = 16.0;
        let icon_rect = egui::Rect::from_min_size(
            egui::pos2(dot_c.x + 6.5, cy - icon_sz * 0.5),
            egui::vec2(icon_sz, icon_sz),
        );
        paint_item_icon_in_rect(ui, &mut state.icon_cache, live_icon_id, icon_rect, p);

        // Right-aligned condition/suspended pill + #step pill
        let step_rect = egui::Rect::from_min_size(
            egui::pos2(badge_rect.min.x - 3.0 - step_w, cy - pill_h * 0.5),
            egui::vec2(step_w, pill_h),
        );

        let painter = ui.painter();
        if let Some(stroke) = badge_stroke {
            painter.rect(
                badge_rect,
                egui::CornerRadius::same(4),
                badge_bg,
                stroke,
                egui::StrokeKind::Inside,
            );
        } else {
            painter.rect_filled(badge_rect, egui::CornerRadius::same(4), badge_bg);
        }
        painter.galley(
            egui::pos2(
                badge_rect.center().x - badge_galley.size().x * 0.5,
                badge_rect.center().y - badge_galley.size().y * 0.5,
            ),
            badge_galley,
            badge_fg,
        );
        painter.rect_filled(step_rect, egui::CornerRadius::same(4), p.surface);
        painter.galley(
            egui::pos2(
                step_rect.center().x - step_galley.size().x * 0.5,
                step_rect.center().y - step_galley.size().y * 0.5,
            ),
            step_galley,
            p.text,
        );

        // Elided recipe name
        let text_left = icon_rect.max.x + 5.0;
        let max_name_w = (step_rect.min.x - text_left - 4.0).max(20.0);
        let name_galley = layout_truncated_single_line(
            ui,
            &state.live.recipe_name,
            egui::FontId::proportional(11.8),
            p.text,
            max_name_w,
        );
        ui.painter().galley(
            egui::pos2(text_left, (cy - name_galley.size().y * 0.5).round()),
            name_galley,
            p.text,
        );
    }
    let title_tip = if is_suspended {
        if title_resp
            .hover_pos()
            .is_some_and(|pos| badge_rect.contains(pos))
        {
            "制作窗暂时被遮挡，等待恢复".to_string()
        } else {
            format!(
                "当前实时 · {} (#{})\n挂起：制作窗暂时被遮挡，等待恢复",
                state.live.recipe_name, state.live.step
            )
        }
    } else {
        format!(
            "当前实时 · {} (#{})\n{}：{}",
            state.live.recipe_name,
            state.live.step,
            badge_txt,
            condition_effect_cn(state.live.condition)
        )
    };
    title_resp.on_hover_text(title_tip);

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

    sidebar_slim_progress_bar(ui, card_w, "进展", &prog_val, prog_pct, None, p.progress, p);
    sidebar_slim_progress_bar(
        ui,
        card_w,
        "品质",
        &qual_val,
        qual_pct,
        (state.live.quality.max > 0).then_some(target_ratio),
        p.quality,
        p,
    );

    // Compact Durability + CP row (strictly bounded to card_w so it never expands SidePanel)
    let res_text = format!(
        "耐 {}/{} · CP {}/{}",
        state.live.durability.current,
        state.live.durability.max,
        state.live.cp.current,
        state.live.cp.max
    );
    let (res_rect, _) = ui.allocate_exact_size(egui::vec2(card_w, 14.0), egui::Sense::hover());
    if ui.is_rect_visible(res_rect) {
        let galley = layout_truncated_single_line(
            ui,
            &res_text,
            egui::FontId::monospace(10.5),
            p.text_secondary,
            card_w,
        );
        ui.painter().galley(
            egui::pos2(
                res_rect.min.x,
                (res_rect.center().y - galley.size().y * 0.5).round(),
            ),
            galley,
            p.text_secondary,
        );
    }

    // Compact wrapped row: recipe category badge (preserving Item 822!) + buff chips
    let active_cosmic_duty = state.live.cosmic_duty_state.action_kind;
    let has_cosmic_sh = active_cosmic_duty.is_none()
        && state.live.cosmic_steady_hand_charges > 0
        && state
            .active_model
            .capabilities
            .supports_cosmic_steady_hand();
    let has_material_miracle =
        active_cosmic_duty.is_none() && state.live.material_miracle_charges > 0;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.5, 3.0);
        sidebar_compact_badge(
            ui,
            state.live.recipe_category.label().as_ref(),
            p.text_muted,
            p.surface,
            false,
        );
        if let Some(kind) = active_cosmic_duty {
            let mut duty_st = state.live.cosmic_duty_state;
            let _ = duty_st.sync_limit_config(
                state.config.cosmic_duty_limit_enabled,
                state.config.cosmic_duty_per_craft_limit,
            );
            let mission_active = state.config.experimental_cosmic_mission_mode
                && state.live.cosmic_mission.state.is_active();
            let (obs_rem, obs_max) = duty_st.pool_display();
            let (pool_obs, pool_max, usable_now, mode_desc) = if mission_active {
                let active_m = state.live.cosmic_mission.state.active();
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
                let mode_desc = if allow_now {
                    "任务模式自动调度"
                } else {
                    "任务模式留备"
                };
                (pool_obs, pool_max, allow_now, mode_desc.to_string())
            } else {
                let limit_desc = if duty_st.limit_enabled {
                    format!(
                        "每炉限制 {} 次（本炉余量 {}）",
                        duty_st.per_craft_limit,
                        duty_st.budget_remaining()
                    )
                } else {
                    "每炉不限次".to_string()
                };
                (obs_rem, obs_max, duty_st.effective_usable(), limit_desc)
            };
            let badge_text = match pool_obs {
                Some(rem) => format!("{} {rem}/{pool_max}", kind.name_cn()),
                None => format!("{} —/{pool_max}", kind.name_cn()),
            };
            let (fg, bg) = match pool_obs {
                Some(0) => (p.winrate, p.winrate_soft),
                Some(_) if usable_now => (p.accent_text, p.accent_soft),
                _ => (p.text_muted, p.surface),
            };
            let pool_desc = match pool_obs {
                Some(0) => format!("游戏内实际充能 0/{pool_max}（已耗尽）"),
                Some(rem) => format!("游戏内实际充能 {rem}/{pool_max}"),
                None => format!("游戏内实际充能 —/{pool_max}（未读到任务指令栏）"),
            };
            let tip = format!(
                "{}：本炉已用 {} 次 · {mode_desc} · {pool_desc}",
                kind.name_cn(),
                duty_st.used_this_craft,
            );
            sidebar_compact_badge(ui, &badge_text, fg, bg, false).on_hover_text(tip);
        }
        if has_cosmic_sh {
            sidebar_compact_badge(
                ui,
                &format!("宇宙稳手 {}次", state.live.cosmic_steady_hand_charges),
                p.accent_text,
                p.accent_soft,
                false,
            );
        }
        if has_material_miracle {
            sidebar_compact_badge(
                ui,
                &format!("奇迹之材 {}次", state.live.material_miracle_charges),
                p.accent_text,
                p.accent_soft,
                false,
            );
        }
        for buff in &state.live.active_buffs {
            sidebar_compact_badge(ui, buff, p.quality, p.quality_soft, false);
        }
        if active_cosmic_duty.is_none()
            && !has_cosmic_sh
            && !has_material_miracle
            && state.live.active_buffs.is_empty()
        {
            ui.add(
                egui::Label::new(egui::RichText::new("无增益").size(10.6).color(p.text_muted))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
        }
    });
}

fn render_sidebar_identifying_craft(ui: &mut egui::Ui, state: &AppState, card_w: f32, p: Palette) {
    let (cond_bg, cond_fg) = condition_colors(state.live.condition, p.dark);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 2.5);
        ui.add(
            egui::Label::new(bold_text("正在识别配方…", 12.2, p.text))
                .wrap_mode(egui::TextWrapMode::Extend),
        );
        sidebar_compact_badge(ui, "识别中", p.accent_text, p.surface, false);
        if state.live.step > 0 {
            sidebar_compact_badge(
                ui,
                &format!("#{}", state.live.step),
                p.text,
                p.surface,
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

    sidebar_slim_progress_bar(ui, card_w, "进展", &prog_val, prog_pct, None, p.progress, p);
    ui.add_space(3.0);
    sidebar_slim_progress_bar(ui, card_w, "品质", &qual_val, qual_pct, None, p.quality, p);
    ui.add_space(4.0);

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
    let (dur_rect, _) = ui.allocate_exact_size(egui::vec2(card_w, 14.0), egui::Sense::hover());
    if ui.is_rect_visible(dur_rect) {
        let galley = layout_truncated_single_line(
            ui,
            &dur_txt,
            egui::FontId::monospace(10.5),
            p.text_muted,
            card_w,
        );
        ui.painter().galley(
            egui::pos2(
                dur_rect.min.x,
                (dur_rect.center().y - galley.size().y * 0.5).round(),
            ),
            galley,
            p.text_muted,
        );
    }
}

fn render_sidebar_idle_status(ui: &mut egui::Ui, state: &AppState, card_w: f32, p: Palette) {
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    let dot_col = live_session_dot_color(state, p);
    let (status_tag, subtitle) = if is_suspended {
        (
            format!("挂起 #{}", state.live.step),
            "等待制作窗恢复".to_string(),
        )
    } else if state.live.window_connected {
        let sub = if state.dat_mapped_skill_count > 0 {
            format!("等待进入制作 · 快捷栏 {}", state.dat_mapped_skill_count)
        } else {
            "等待进入制作".to_string()
        };
        ("待机".to_string(), sub)
    } else if state.live.monitoring {
        ("等待游戏".to_string(), "等待 FF14 窗口".to_string())
    } else {
        ("已暂停".to_string(), "监控已暂停".to_string())
    };

    let (hdr_rect, _) = ui.allocate_exact_size(egui::vec2(card_w, 16.0), egui::Sense::hover());
    if ui.is_rect_visible(hdr_rect) {
        let cy = hdr_rect.center().y;
        let dot_c = egui::pos2(hdr_rect.min.x + 4.0, cy);
        ui.painter().circle_filled(dot_c, 3.2, dot_col);

        let tag_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                status_tag.clone(),
                egui::FontId::proportional(10.2),
                p.text_muted,
            )
        });
        let tag_x = (hdr_rect.max.x - tag_galley.size().x).max(dot_c.x + 28.0);
        let title_x = dot_c.x + 10.0;
        let title_max_w = (tag_x - title_x - 6.0).max(20.0);
        let title_galley = layout_truncated_single_line(
            ui,
            "当前实时",
            egui::FontId::proportional(11.8),
            p.accent_text,
            title_max_w,
        );
        ui.painter().galley(
            egui::pos2(title_x, (cy - title_galley.size().y * 0.5).round()),
            title_galley,
            p.accent_text,
        );
        ui.painter().galley(
            egui::pos2(tag_x, (cy - tag_galley.size().y * 0.5).round()),
            tag_galley,
            p.text_muted,
        );
    }
    ui.add_space(2.0);
    let (sub_rect, sub_resp) =
        ui.allocate_exact_size(egui::vec2(card_w, 14.0), egui::Sense::hover());
    if ui.is_rect_visible(sub_rect) {
        let sub_left = sub_rect.min.x + 14.0;
        let sub_max_w = (sub_rect.max.x - sub_left).max(20.0);
        let sub_galley = layout_truncated_single_line(
            ui,
            &subtitle,
            egui::FontId::proportional(10.4),
            p.text_secondary,
            sub_max_w,
        );
        ui.painter().galley(
            egui::pos2(
                sub_left,
                (sub_rect.center().y - sub_galley.size().y * 0.5).round(),
            ),
            sub_galley,
            p.text_secondary,
        );
    }
    sub_resp.on_hover_text(&subtitle);
}

fn render_sidebar_collapsed_live_pill(
    ui: &mut egui::Ui,
    state: &AppState,
    nav_w: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let dot_col = live_session_dot_color(state, p);
    let is_suspended = state.live.session_phase == craft_session::SessionPhase::Suspended;
    let (bg, border, fg, pill_text, tip) = if state.live.is_crafting {
        let (bg, border, fg, prefix) = if !state.live.recipe_identified {
            (
                p.accent_soft,
                p.accent.gamma_multiply(0.45),
                p.accent_text,
                "识别中",
            )
        } else if let Some(term) = state.live.terminal_outcome {
            if !term.completed {
                (
                    p.danger_soft,
                    p.danger.gamma_multiply(0.45),
                    p.danger,
                    "炸炉",
                )
            } else {
                (
                    p.progress_soft,
                    p.progress.gamma_multiply(0.45),
                    p.progress,
                    "已完工",
                )
            }
        } else {
            (
                p.progress_soft,
                p.progress.gamma_multiply(0.45),
                p.progress,
                "制作中",
            )
        };
        let txt = if state.live.recipe_identified && !state.live.recipe_name.is_empty() {
            format!("{prefix} · {} #{}", state.live.recipe_name, state.live.step)
        } else {
            format!("{prefix} · #{}", state.live.step)
        };
        (bg, border, fg, txt, "点击返回当前实时制作")
    } else if state.live.has_suspended_craft_data() {
        let txt = if !state.live.recipe_name.is_empty() {
            format!("挂起 · {} #{}", state.live.recipe_name, state.live.step)
        } else {
            format!("挂起 · #{}", state.live.step)
        };
        (
            p.winrate_soft,
            p.winrate.gamma_multiply(0.45),
            p.winrate,
            txt,
            "制作已挂起，点击返回当前实时制作",
        )
    } else {
        let sub = if is_suspended {
            format!("挂起 #{}", state.live.step)
        } else if state.live.window_connected {
            "待机".to_string()
        } else if state.live.monitoring {
            "等待游戏".to_string()
        } else {
            "已暂停".to_string()
        };
        (
            p.surface_alt,
            p.border,
            p.text,
            format!("当前实时 · {sub}"),
            "点击返回当前实时",
        )
    };

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(nav_w, 28.0), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let fill = if resp.hovered() {
            bg.gamma_multiply(0.92)
        } else {
            bg
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            fill,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );
        let pad_x = 8.0;
        let dot_c = egui::pos2(rect.min.x + pad_x + 3.5, rect.center().y);
        ui.painter().circle_filled(dot_c, 3.2, dot_col);

        let text_left = dot_c.x + 8.0;
        let max_w = (rect.max.x - pad_x - text_left).max(20.0);
        let galley = layout_truncated_single_line(
            ui,
            &pill_text,
            egui::FontId::proportional(11.2),
            fg,
            max_w,
        );
        ui.painter().galley(
            egui::pos2(text_left, (rect.center().y - galley.size().y * 0.5).round()),
            galley,
            fg,
        );
    }
    if resp.on_hover_text(tip).clicked() {
        actions.push(Message::SelectLiveSession);
    }
}

fn render_sidebar_profile_summary(
    ui: &mut egui::Ui,
    state: &mut AppState,
    nav_w: f32,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let job = state.config.selected_job;
    let prof = state.effective_profile();
    let mh = state.resolve_main_hand();
    let is_stats_override = state.is_manual_stats_override();
    let is_mult_override = mh.manual_override.is_manual();
    let is_any_override = is_stats_override || is_mult_override;
    let is_synced = state.config.synced_jobs.contains(&job);
    let sync_pulse = state.stats_sync_flash_at.is_some_and(|(j, _)| j == job);

    // Line 1: `裁衣匠 Lv.100` + crisp `[修正]` button
    // Strictly allocated at exact `nav_w` so long job names (e.g. `炼金术士 Lv.100`) + `修正`
    // can never push SidePanel wider than `SIDEBAR_MIN_WIDTH` or overlap each other.
    let (row_rect, _) = ui.allocate_exact_size(egui::vec2(nav_w, 20.0), egui::Sense::hover());
    let cy = row_rect.center().y;

    let (btn_bg, btn_border, btn_fg, btn_tip) = if is_any_override {
        (
            p.winrate_soft,
            p.winrate.gamma_multiply(0.65),
            p.winrate,
            "当前职业手动修正/覆盖生效中，点击编辑职业、三围与高品质倍率",
        )
    } else {
        (
            p.surface,
            p.border,
            p.text_secondary,
            "点击修改生产职业、三围与高品质倍率",
        )
    };
    let btn_galley = ui.fonts_mut(|f| {
        f.layout_no_wrap("修正".to_string(), egui::FontId::proportional(10.5), btn_fg)
    });
    let btn_pad_x = 6.5_f32;
    let btn_w = (btn_galley.size().x + btn_pad_x * 2.0).ceil();
    let btn_h = 19.0_f32;
    let btn_rect = egui::Rect::from_min_size(
        egui::pos2(row_rect.max.x - btn_w, (cy - btn_h * 0.5).round()),
        egui::vec2(btn_w, btn_h),
    );
    let btn_resp = ui.interact(
        btn_rect,
        ui.make_persistent_id("sidebar_profile_fix_btn"),
        egui::Sense::click(),
    );
    if btn_resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(btn_rect) {
        let fill = if btn_resp.hovered() {
            egui::Color32::from_rgb(
                btn_bg.r().saturating_sub(10),
                btn_bg.g().saturating_sub(10),
                btn_bg.b().saturating_sub(8),
            )
        } else {
            btn_bg
        };
        ui.painter().rect(
            btn_rect,
            egui::CornerRadius::same(RADIUS_PILL),
            fill,
            egui::Stroke::new(1.0_f32, btn_border),
            egui::StrokeKind::Inside,
        );
        ui.painter().galley(
            egui::pos2(
                btn_rect.center().x - btn_galley.size().x * 0.5,
                btn_rect.center().y - btn_galley.size().y * 0.5,
            ),
            btn_galley,
            btn_fg,
        );
    }
    if btn_resp.on_hover_text(btn_tip).clicked() {
        actions.push(Message::EnterManualStatsOverride);
    }

    let job_text = format!("{} Lv.{}", job.full_name_cn(), prof.level);
    let max_job_w = (btn_rect.min.x - row_rect.min.x - 4.0).max(24.0);
    let job_galley = layout_truncated_single_line(
        ui,
        &job_text,
        egui::FontId::proportional(11.5),
        p.text,
        max_job_w,
    );
    if ui.is_rect_visible(row_rect) {
        ui.painter().galley(
            egui::pos2(row_rect.min.x, (cy - job_galley.size().y * 0.5).round()),
            job_galley,
            p.text,
        );
    }

    ui.add_space(2.0);

    // Line 2: Compact read-only stats summary (elided cleanly if resized narrow)
    let stats_text = format!(
        "作业 {} · 加工 {} · CP {}",
        prof.craftsmanship, prof.control, prof.cp
    );
    let stats_tip = state.stats_sync_status.as_deref().unwrap_or(
        "游戏中按 C 打开角色「状态参数」页可自动同步职业、等级与三围，或点「修正」手动设置",
    );
    let (stats_rect, stats_resp) =
        ui.allocate_exact_size(egui::vec2(nav_w, 14.0), egui::Sense::hover());
    if ui.is_rect_visible(stats_rect) {
        let galley = layout_truncated_single_line(
            ui,
            &stats_text,
            egui::FontId::monospace(10.2),
            p.text_secondary,
            nav_w,
        );
        ui.painter().galley(
            egui::pos2(
                stats_rect.min.x,
                (stats_rect.center().y - galley.size().y * 0.5).round(),
            ),
            galley,
            p.text_secondary,
        );
    }
    stats_resp.on_hover_text(stats_tip);

    ui.add_space(2.0);

    // Line 3 (Fixed 18px height -> strictly 0px layout shift across all states):
    // MainHand weapon icon + elided weapon/status name | source badge + active Good multiplier (1.75× / 1.50×)
    let (mh_rect, mh_resp) = ui.allocate_exact_size(egui::vec2(nav_w, 18.0), egui::Sense::hover());
    let mh_cy = mh_rect.center().y;
    let badge_h = 15.0_f32;
    let badge_pad_x = 4.0_f32;

    let mult_text = mh.multiplier_label();
    let (mult_fg, mult_bg, mult_stroke) = match (mh.effective_175, mh.source) {
        (true, GoodMultiplierSource::ManualOverride) => (
            p.accent_text,
            p.accent_soft,
            egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.35)),
        ),
        (true, _) => (p.progress, p.progress_soft, egui::Stroke::NONE),
        (false, GoodMultiplierSource::ManualOverride) => (
            p.winrate,
            p.winrate_soft,
            egui::Stroke::new(1.0_f32, p.winrate.gamma_multiply(0.35)),
        ),
        (false, _) => (
            p.text_secondary,
            p.surface_alt,
            egui::Stroke::new(1.0_f32, p.border),
        ),
    };
    let mult_galley = ui.fonts_mut(|f| {
        f.layout_no_wrap(mult_text.to_string(), egui::FontId::monospace(9.5), mult_fg)
    });
    let mult_w = (mult_galley.size().x + badge_pad_x * 2.0).ceil();
    let mult_rect = egui::Rect::from_min_size(
        egui::pos2(mh_rect.max.x - mult_w, (mh_cy - badge_h * 0.5).round()),
        egui::vec2(mult_w, badge_h),
    );

    let source_pill: Option<(&'static str, egui::Color32, egui::Color32)> = match mh.source {
        GoodMultiplierSource::ManualOverride => Some(("手动覆盖", p.winrate, p.winrate_soft)),
        GoodMultiplierSource::GearsetAuto => {
            if mh.effective_175 {
                Some(("自动识别", p.progress, p.progress_soft))
            } else {
                Some(("自动识别", p.text_secondary, p.surface_alt))
            }
        }
        GoodMultiplierSource::InCraftDetected => Some(("局内检测", p.progress, p.progress_soft)),
        GoodMultiplierSource::GearsetUnsynced | GoodMultiplierSource::Default => None,
    };

    let mut right_edge = mult_rect.min.x;
    let source_layout = source_pill.map(|(lbl, fg, bg)| {
        let galley = ui
            .fonts_mut(|f| f.layout_no_wrap(lbl.to_string(), egui::FontId::proportional(9.2), fg));
        let pad = 3.5_f32;
        let w = (galley.size().x + pad * 2.0).ceil();
        let rect = egui::Rect::from_min_size(
            egui::pos2(right_edge - 3.0 - w, (mh_cy - badge_h * 0.5).round()),
            egui::vec2(w, badge_h),
        );
        right_edge = rect.min.x;
        (galley, rect, pad, fg, bg)
    });

    if ui.is_rect_visible(mh_rect) {
        // Right-aligned multiplier pill
        ui.painter().rect(
            mult_rect,
            egui::CornerRadius::same(4),
            mult_bg,
            mult_stroke,
            egui::StrokeKind::Inside,
        );
        ui.painter().galley(
            egui::pos2(
                mult_rect.center().x - mult_galley.size().x * 0.5,
                mult_rect.center().y - mult_galley.size().y * 0.5,
            ),
            mult_galley,
            mult_fg,
        );

        // Source micro-tag (when applicable)
        if let Some((galley, rect, pad, fg, bg)) = source_layout {
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(4), bg);
            ui.painter().galley(
                egui::pos2(rect.min.x + pad, rect.center().y - galley.size().y * 0.5),
                galley,
                fg,
            );
        }

        // Left side: synced weapon icon + elided name, OR unsynced warning, OR clean text fallback
        let left_limit = (right_edge - 4.0).max(mh_rect.min.x + 16.0);
        if let Some(ref weapon_name) = mh.weapon_name {
            let icon_sz = 16.0_f32;
            let icon_rect = egui::Rect::from_min_size(
                egui::pos2(mh_rect.min.x, (mh_cy - icon_sz * 0.5).round()),
                egui::vec2(icon_sz, icon_sz),
            );
            paint_item_icon_in_rect(ui, &mut state.icon_cache, mh.icon_id, icon_rect, p);

            let text_left = icon_rect.max.x + 4.5;
            let max_text_w = (left_limit - text_left).max(16.0);
            let name_galley = layout_truncated_single_line(
                ui,
                weapon_name,
                egui::FontId::proportional(10.5),
                p.text,
                max_text_w,
            );
            ui.painter().galley(
                egui::pos2(text_left, (mh_cy - name_galley.size().y * 0.5).round()),
                name_galley,
                p.text,
            );
        } else if let Some(reason) = mh.gearset_unsynced {
            let dot_c = egui::pos2(mh_rect.min.x + 3.5, mh_cy);
            ui.painter().circle_filled(dot_c, 3.0, p.winrate);
            let text_left = dot_c.x + 6.5;
            let max_text_w = (left_limit - text_left).max(16.0);
            let unsync_galley = layout_truncated_single_line(
                ui,
                reason.sidebar_label_cn(),
                egui::FontId::proportional(10.4),
                p.winrate,
                max_text_w,
            );
            ui.painter().galley(
                egui::pos2(text_left, (mh_cy - unsync_galley.size().y * 0.5).round()),
                unsync_galley,
                p.winrate,
            );
        } else {
            let (lbl, col) = match mh.source {
                GoodMultiplierSource::ManualOverride | GoodMultiplierSource::InCraftDetected => {
                    ("主手倍率", p.text_secondary)
                }
                _ => ("主手倍率", p.text_muted),
            };
            let max_text_w = (left_limit - mh_rect.min.x).max(16.0);
            let lbl_galley = layout_truncated_single_line(
                ui,
                lbl,
                egui::FontId::proportional(10.4),
                col,
                max_text_w,
            );
            ui.painter().galley(
                egui::pos2(mh_rect.min.x, (mh_cy - lbl_galley.size().y * 0.5).round()),
                lbl_galley,
                col,
            );
        }
    }

    let mh_tooltip = build_main_hand_tooltip(&mh, job, prof.is_specialist());
    mh_resp.on_hover_text(mh_tooltip);

    // Optional quiet 4th line only for transient sync pulse, active manual override, or unsynced stats hint
    if sync_pulse {
        ui.add_space(1.5);
        ui.add(
            egui::Label::new(egui::RichText::new("✓ 已同步").size(10.5).color(p.progress))
                .truncate(),
        );
    } else if is_stats_override {
        ui.add_space(1.5);
        ui.add(
            egui::Label::new(
                egui::RichText::new("手动修正生效中")
                    .size(10.5)
                    .color(p.winrate),
            )
            .truncate(),
        );
    } else if !is_synced && !state.sim_mode {
        ui.add_space(1.5);
        ui.add(
            egui::Label::new(
                egui::RichText::new("未同步 · 按 C 同步")
                    .size(10.5)
                    .color(p.winrate),
            )
            .truncate(),
        )
        .on_hover_text(stats_tip);
    }
}

fn build_main_hand_tooltip(
    mh: &crate::state::MainHandResolution,
    job: DoHJob,
    active_specialist: bool,
) -> String {
    let mut lines = Vec::new();
    lines.push(format!("高品质品质倍率：{}", mh.multiplier_label()));
    if let Some(ref weapon) = mh.weapon_name {
        if let Some(ref gs_name) = mh.gearset_name {
            lines.push(format!("当前主手：{weapon}（套装：{gs_name}）"));
        } else {
            lines.push(format!("当前主手：{weapon}"));
        }
    }
    if let Some(gs_spec) = mh.gearset_detected_specialist {
        let gs_txt = if gs_spec { "已装备" } else { "未装备" };
        if gs_spec == active_specialist {
            lines.push(format!("专家之证：{gs_txt}（GEARSET.DAT 自动识别）"));
        } else {
            let cur_txt = if active_specialist {
                "开启"
            } else {
                "关闭"
            };
            lines.push(format!(
                "专家之证：套装识别为{gs_txt}（当前已手动临时{cur_txt}专家技能）"
            ));
        }
    }
    match mh.source {
        GoodMultiplierSource::ManualOverride => {
            lines.push("来源：手动覆盖（优先于套装自动识别与局内检测）".to_string());
            if let Some(gs_175) = mh.gearset_detected_175 {
                let gs_lbl = if gs_175 { "1.75×" } else { "1.50×" };
                lines.push(format!("套装自动识别值：{gs_lbl}"));
            } else if let Some(reason) = mh.gearset_unsynced {
                lines.push(format!("套装状态：{}", reason.detail_cn(job)));
            }
        }
        GoodMultiplierSource::GearsetAuto => {
            if mh.effective_175 {
                lines.push(
                    "来源：GEARSET.DAT 套装自动识别（卓越/宇宙肝武主手 1.75× 加成）".to_string(),
                );
            } else {
                lines.push("来源：GEARSET.DAT 套装自动识别（常规主手 1.50×）".to_string());
            }
        }
        GoodMultiplierSource::InCraftDetected => {
            lines.push("来源：局内高品质工次数值反推检出 1.75× 加成".to_string());
            if let Some(reason) = mh.gearset_unsynced {
                lines.push(format!("套装状态：{}", reason.detail_cn(job)));
            }
        }
        GoodMultiplierSource::GearsetUnsynced => {
            if let Some(reason) = mh.gearset_unsynced {
                lines.push(format!("套装未同步：{}", reason.detail_cn(job)));
            }
            lines.push(
                "暂保留当前倍率不强制覆写；制作中遇到高品质球将自动校核，也可点「修正」手动覆盖"
                    .to_string(),
            );
        }
        GoodMultiplierSource::Default => {
            lines.push(
                "未读取到 GEARSET.DAT，默认按 1.50×（局内遇高品质自动校核，或点「修正」手动覆盖）"
                    .to_string(),
            );
        }
    }
    lines.join("\n")
}

fn sidebar_compact_badge(
    ui: &mut egui::Ui,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
    mono: bool,
) -> egui::Response {
    let font_id = if mono {
        egui::FontId::monospace(10.0)
    } else {
        egui::FontId::proportional(10.0)
    };
    let pad_x = 5.0;
    let max_badge_w = ui.max_rect().width().max(24.0);
    let max_text_w = (max_badge_w - pad_x * 2.0).max(12.0);
    let galley = layout_truncated_single_line(ui, text, font_id, fg, max_text_w);
    let desired = egui::vec2(
        (galley.size().x + pad_x * 2.0).ceil().min(max_badge_w),
        16.0,
    );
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
    let font_id = egui::FontId::proportional(10.5);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, fg));
    let pad_x = 6.5;
    let desired = egui::vec2((galley.size().x + pad_x * 2.0).ceil(), 19.0);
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
    p: Palette,
) {
    let frac = ratio.clamp(0.0, 1.0);
    let bar_h = 4.0;
    let total_h = 13.0 + 2.0 + bar_h;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, total_h), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let hdr_rect = egui::Rect::from_min_size(rect.min, egui::vec2(width, 13.0));
        let bar_rect = egui::Rect::from_min_size(
            egui::pos2(rect.min.x, rect.max.y - bar_h),
            egui::vec2(width, bar_h),
        );
        let l_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                label.to_string(),
                egui::FontId::proportional(10.4),
                p.text_muted,
            )
        });
        let r_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                value_text.to_string(),
                egui::FontId::monospace(10.0),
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
                (hdr_rect.max.x - r_galley.size().x).max(hdr_rect.min.x + 26.0),
                hdr_rect.center().y - r_galley.size().y * 0.5,
            ),
            r_galley,
            p.text,
        );

        let radius = egui::CornerRadius::same(2);
        painter.rect_filled(bar_rect, radius, p.track_bg);
        if frac > 0.001 {
            let fill_w = (bar_rect.width() * frac).max(4.0).min(bar_rect.width());
            let fill_rect = egui::Rect::from_min_size(bar_rect.min, egui::vec2(fill_w, bar_h));
            painter.rect_filled(fill_rect, radius, fill_color);
        }
        if let Some(tr) = target_ratio.filter(|&r| r > 0.0 && r < 0.999) {
            let tx = bar_rect.left() + bar_rect.width() * tr.clamp(0.0, 1.0);
            painter.line_segment(
                [
                    egui::pos2(tx, bar_rect.top() - 1.0),
                    egui::pos2(tx, bar_rect.bottom() + 1.0),
                ],
                egui::Stroke::new(1.5_f32, p.winrate),
            );
        }
    }
}

/// Modal dialog opened by clicking the sidebar「修正」button, consolidating ALL character profile
/// controls (job selector, level, craftsmanship, control, CP, Good multiplier override).
fn render_profile_editor_modal(
    ctx: &egui::Context,
    state: &mut AppState,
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
    let mh = state.resolve_main_hand();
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
                            egui::Label::new(bold_text("角色属性与职业设置", 15.0, p.text))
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
                            egui::Label::new(bold_text("生产职业", 13.0, p.text_secondary))
                                .wrap_mode(egui::TextWrapMode::Extend),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let mut selected_job = job;
                            egui::ComboBox::from_id_salt("live_doh_job_selector")
                                .width(156.0)
                                .selected_text(bold_text(job.full_name_cn(), 13.0, p.text))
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
                                    .size(12.0)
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
                                    .size(12.0)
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
                                    .size(12.0)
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
                                    .size(12.0)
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

                    // Good multiplier override block
                    alt_frame(p)
                        .inner_margin(egui::Margin::symmetric(12, 10))
                        .show(ui, |ui| {
                            let block_w = ui.available_width();
                            ui.set_width(block_w);

                            // Good multiplier override: Auto / 1.75× / 1.50×
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Label::new(bold_text("高品质倍率", 13.0, p.text))
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                )
                                .on_hover_text(
                                    "选择高品质球品质倍率：自动模式读取 GEARSET.DAT 同步主手（卓越/宇宙肝武为 1.75×，常规工具为 1.50×），手动覆盖始终优先",
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if let Some(idx) = segmented_toggle_3(
                                            ui,
                                            "profile_good_multiplier_override",
                                            ["自动", "1.75×", "1.50×"],
                                            mh.manual_override.index(),
                                            24.0,
                                            p,
                                        ) {
                                            actions.push(Message::SetGoodMultiplierOverride(
                                                GoodMultiplierOverride::from_index(idx),
                                            ));
                                        }
                                    },
                                );
                            });

                            ui.add_space(5.0);

                            // Quiet fixed-height live MainHand detection readout
                            let (det_rect, det_resp) = ui.allocate_exact_size(
                                egui::vec2(block_w, 18.0),
                                egui::Sense::hover(),
                            );
                            if ui.is_rect_visible(det_rect) {
                                let dcy = det_rect.center().y;
                                let mut text_x = det_rect.min.x;
                                if mh.weapon_name.is_some() {
                                    let icon_sz = 16.0_f32;
                                    let icon_rect = egui::Rect::from_min_size(
                                        egui::pos2(det_rect.min.x, (dcy - icon_sz * 0.5).round()),
                                        egui::vec2(icon_sz, icon_sz),
                                    );
                                    paint_item_icon_in_rect(
                                        ui,
                                        &mut state.icon_cache,
                                        mh.icon_id,
                                        icon_rect,
                                        p,
                                    );
                                    text_x = icon_rect.max.x + 5.0;
                                } else if mh.gearset_unsynced.is_some() {
                                    let dot_c = egui::pos2(det_rect.min.x + 4.0, dcy);
                                    ui.painter().circle_filled(dot_c, 3.0, p.winrate);
                                    text_x = dot_c.x + 7.0;
                                }

                                let (summary_txt, summary_col) =
                                    if let Some(ref weapon) = mh.weapon_name {
                                        let gs_mult = if mh.gearset_detected_175 == Some(true) {
                                            "1.75×"
                                        } else {
                                            "1.50×"
                                        };
                                        if mh.manual_override.is_manual() {
                                            (
                                                format!(
                                                    "{weapon}（套装 {gs_mult} · 已手动覆盖为 {}）",
                                                    mh.multiplier_label()
                                                ),
                                                p.winrate,
                                            )
                                        } else {
                                            (
                                                format!("{weapon} · 套装自动识别 {gs_mult}"),
                                                if mh.effective_175 {
                                                    p.progress
                                                } else {
                                                    p.text_secondary
                                                },
                                            )
                                        }
                                    } else if let Some(reason) = mh.gearset_unsynced {
                                        if mh.manual_override.is_manual() {
                                            (
                                                format!(
                                                    "{} · 已手动覆盖为 {}",
                                                    reason.sidebar_label_cn(),
                                                    mh.multiplier_label()
                                                ),
                                                p.winrate,
                                            )
                                        } else if mh.in_craft_detected_175 {
                                            (
                                                format!(
                                                    "{} · 局内检测 1.75×（卓越/宇宙肝武）",
                                                    reason.sidebar_label_cn()
                                                ),
                                                p.progress,
                                            )
                                        } else {
                                            (reason.modal_hint_cn().to_string(), p.winrate)
                                        }
                                    } else if mh.manual_override.is_manual() {
                                        (
                                            format!(
                                                "已手动覆盖为 {}（优先于自动识别）",
                                                mh.multiplier_label()
                                            ),
                                            p.winrate,
                                        )
                                    } else if mh.in_craft_detected_175 {
                                        (
                                            "局内检测：已检出 1.75× 高品质加成（卓越/宇宙肝武）"
                                                .to_string(),
                                            p.progress,
                                        )
                                    } else {
                                        (
                                            "未读取到 GEARSET.DAT（默认 1.50×，局内遇高品质自动校核）"
                                                .to_string(),
                                            p.text_muted,
                                        )
                                    };
                                let max_w = (det_rect.max.x - text_x).max(24.0);
                                let galley = layout_truncated_single_line(
                                    ui,
                                    &summary_txt,
                                    egui::FontId::proportional(10.8),
                                    summary_col,
                                    max_w,
                                );
                                ui.painter().galley(
                                    egui::pos2(text_x, (dcy - galley.size().y * 0.5).round()),
                                    galley,
                                    summary_col,
                                );
                            }
                            det_resp.on_hover_text(build_main_hand_tooltip(
                                &mh,
                                job,
                                state.active_profile().is_specialist(),
                            ));
                        });

                    ui.add_space(14.0);
                    let (sep2, _) =
                        ui.allocate_exact_size(egui::vec2(inner_w, 1.0), egui::Sense::hover());
                    ui.painter().rect_filled(sep2, 0, p.border);
                    ui.add_space(12.0);

                    // Footer actions: 恢复自动 (left) | 取消 / 保存 (right)
                    ui.horizontal(|ui| {
                        if secondary_button(ui, "恢复自动", p)
                            .on_hover_text("清空当前职业手动修正与倍率覆盖，恢复自动同步")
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
            HistoryOutcome::OcrLost => ("断开", p.text_muted, p.surface_alt),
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

        // Compact Cosmic mission experimental presets dropdown
        let cosmic_selected_lbl = if active_scene.is_cosmic_mission_preset() {
            active_scene.label()
        } else {
            "宇宙任务演练"
        };
        egui::ComboBox::from_id_salt("sim_cosmic_mission_preset_combo")
            .width(104.0)
            .selected_text(egui::RichText::new(cosmic_selected_lbl).size(11.0).color(
                if active_scene.is_cosmic_mission_preset() {
                    p.accent_text
                } else {
                    p.text_secondary
                },
            ))
            .show_ui(ui, |ui| {
                for preset in SimScene::COSMIC_MISSION_PRESETS {
                    if ui
                        .selectable_label(active_scene == preset, preset.label())
                        .clicked()
                    {
                        actions.push(Message::SimSelectScene(preset));
                    }
                }
            });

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
        if chip_button(ui, "新炉(宇宙)", p.surface_alt, p.border, p.text, false).clicked() {
            actions.push(Message::SimNewCraft(SimRecipeKind::CosmicSteadyHand));
        }

        v_sep(ui);

        // Instant condition orb selector
        ui.add(
            egui::Label::new(egui::RichText::new("球色").size(12.0).color(p.text_muted))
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
                        .size(12.0)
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

        v_sep(ui);

        // Synthetic GEARSET.DAT preset selector (exercise synced 1.75× / 1.50× / unsynced / none)
        let mut gs_preset = state.sim_gearset_preset;
        egui::ComboBox::from_id_salt("sim_gearset_combo")
            .width(82.0)
            .selected_text(
                egui::RichText::new(gs_preset.label())
                    .size(12.0)
                    .color(p.text),
            )
            .show_ui(ui, |ui| {
                for preset in SimGearsetPreset::ALL {
                    ui.selectable_value(&mut gs_preset, preset, preset.label());
                }
            });
        if gs_preset != state.sim_gearset_preset {
            actions.push(Message::SimSetGearsetPreset(gs_preset));
        }
    });
}

fn render_sidebar_active_cosmic_mission(
    ui: &mut egui::Ui,
    list_w: f32,
    m: &ActiveCosmicMission,
    expanded: bool,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let target = m.display_target_score();
    let total_crafts = m.crafts.len() + usize::from(m.active_craft.is_some());
    let meta = if target > 0 {
        format!("{total_crafts} 炉 · 预计 {}/{target}", m.estimated_score)
    } else {
        format!("{total_crafts} 炉 · 预计 {} 分", m.estimated_score)
    };
    let clicked = render_sidebar_cosmic_parent_row(
        ui,
        list_w,
        m.instance_id,
        &m.mission_name,
        &meta,
        "进行中",
        p.accent_text,
        p.accent_soft,
        true,
        expanded,
        p,
    );
    if clicked {
        actions.push(Message::ToggleCosmicMissionExpand(m.instance_id));
    }
    if expanded {
        render_sidebar_cosmic_children(ui, list_w, &m.crafts, m.active_craft.as_ref(), p);
    }
}

fn render_sidebar_completed_cosmic_mission(
    ui: &mut egui::Ui,
    list_w: f32,
    cm: &CompletedCosmicMission,
    expanded: bool,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let (badge_lbl, badge_fg, badge_bg) = match cm.star_tier {
        CosmicStarTier::Gold => ("金星", p.winrate, p.winrate_soft),
        CosmicStarTier::Silver => ("银星", p.accent_text, p.accent_soft),
        CosmicStarTier::Bronze => ("铜星", p.progress, p.progress_soft),
        CosmicStarTier::None => ("已结束", p.text_muted, p.surface_alt),
    };
    let meta = if cm.target_score > 0 {
        format!(
            "{} 炉 · {}/{}",
            cm.crafts.len(),
            cm.estimated_score,
            cm.target_score
        )
    } else {
        format!("{} 炉 · {} 分", cm.crafts.len(), cm.estimated_score)
    };
    let clicked = render_sidebar_cosmic_parent_row(
        ui,
        list_w,
        cm.instance_id,
        &cm.mission_name,
        &meta,
        badge_lbl,
        badge_fg,
        badge_bg,
        false,
        expanded,
        p,
    );
    if clicked {
        actions.push(Message::ToggleCosmicMissionExpand(cm.instance_id));
    }
    if expanded {
        render_sidebar_cosmic_children(ui, list_w, &cm.crafts, None, p);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_sidebar_cosmic_parent_row(
    ui: &mut egui::Ui,
    list_w: f32,
    instance_id: u64,
    title: &str,
    meta: &str,
    badge_text: &str,
    badge_fg: egui::Color32,
    badge_bg: egui::Color32,
    is_live: bool,
    expanded: bool,
    p: Palette,
) -> bool {
    let row_h = 38.0_f32;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(list_w, row_h), egui::Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if ui.is_rect_visible(rect) {
        let fill = if resp.hovered() {
            p.surface_hover
        } else if is_live {
            p.surface_alt
        } else {
            p.surface
        };
        let border = if is_live {
            p.accent.gamma_multiply(0.55)
        } else {
            p.border
        };
        ui.painter().rect(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            fill,
            egui::Stroke::new(1.0_f32, border),
            egui::StrokeKind::Inside,
        );

        let pad_x = 7.0_f32;
        let line1_cy = rect.min.y + 12.0;
        let line2_cy = rect.min.y + 27.5;

        // Right-aligned compact badge
        let badge_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                badge_text.to_string(),
                egui::FontId::proportional(9.8),
                badge_fg,
            )
        });
        let badge_w = (badge_galley.size().x + 10.0).ceil();
        let badge_h = 15.0_f32;
        let badge_rect = egui::Rect::from_min_size(
            egui::pos2(
                rect.max.x - pad_x - badge_w,
                (line1_cy - badge_h * 0.5).round(),
            ),
            egui::vec2(badge_w, badge_h),
        );
        ui.painter()
            .rect_filled(badge_rect, egui::CornerRadius::same(4), badge_bg);
        ui.painter().galley(
            egui::pos2(
                badge_rect.center().x - badge_galley.size().x * 0.5,
                (badge_rect.center().y - badge_galley.size().y * 0.5).round(),
            ),
            badge_galley,
            badge_fg,
        );

        // Pure-vector disclosure chevron (font-independent, zero missing-glyph boxes)
        let mut cursor_x = rect.min.x + pad_x;
        let chev_cx = cursor_x + 4.0;
        let chev_pts = if expanded {
            vec![
                egui::pos2(chev_cx - 3.2, line1_cy - 1.6),
                egui::pos2(chev_cx + 3.2, line1_cy - 1.6),
                egui::pos2(chev_cx, line1_cy + 2.4),
            ]
        } else {
            vec![
                egui::pos2(chev_cx - 1.6, line1_cy - 3.2),
                egui::pos2(chev_cx + 2.4, line1_cy),
                egui::pos2(chev_cx - 1.6, line1_cy + 3.2),
            ]
        };
        ui.painter().add(egui::Shape::convex_polygon(
            chev_pts,
            p.text_muted,
            egui::Stroke::NONE,
        ));
        cursor_x += 11.0;

        if is_live {
            ui.painter()
                .circle_filled(egui::pos2(cursor_x + 3.0, line1_cy), 3.0, p.progress);
            cursor_x += 9.0;
        }

        let title_max_w = (badge_rect.min.x - cursor_x - 5.0).max(24.0);
        let title_galley = layout_truncated_single_line(
            ui,
            title,
            egui::FontId::proportional(11.5),
            p.text,
            title_max_w,
        );
        ui.painter().galley(
            egui::pos2(cursor_x, (line1_cy - title_galley.size().y * 0.5).round()),
            title_galley,
            p.text,
        );

        // Line 2: indented compact craft count & estimated score
        let meta_x = rect.min.x + pad_x + 11.0;
        let meta_max_w = (rect.max.x - pad_x - meta_x).max(24.0);
        let meta_galley = layout_truncated_single_line(
            ui,
            meta,
            egui::FontId::proportional(10.2),
            p.text_muted,
            meta_max_w,
        );
        ui.painter().galley(
            egui::pos2(meta_x, (line2_cy - meta_galley.size().y * 0.5).round()),
            meta_galley,
            p.text_muted,
        );
    }

    let tip = format!("{title}（点击展开/收起子炉明细 · #{instance_id}）");
    resp.on_hover_text(tip).clicked()
}

fn render_sidebar_cosmic_children(
    ui: &mut egui::Ui,
    list_w: f32,
    crafts: &[CosmicMissionCraftRecord],
    active_stub: Option<&craft_session::CosmicActiveCraftStub>,
    p: Palette,
) {
    if crafts.is_empty() && active_stub.is_none() {
        return;
    }
    let indent_x = 12.0_f32;
    let rail_x = ui.cursor().min.x + indent_x;
    let start_y = ui.cursor().min.y + 2.0;

    ui.add_space(2.0);
    for rec in crafts {
        let reached_full = rec.max_quality > 0 && rec.final_quality >= rec.max_quality;
        let badge_txt = rec.outcome.badge_cn(reached_full, rec.is_hq);
        let (badge_fg, badge_bg) = match rec.outcome {
            CosmicCraftOutcome::Completed if reached_full || rec.is_hq == Some(true) => {
                (p.progress, p.progress_soft)
            }
            CosmicCraftOutcome::Completed => (p.winrate, p.winrate_soft),
            CosmicCraftOutcome::Failed => (p.danger, p.danger_soft),
            CosmicCraftOutcome::Aborted => (p.text_muted, p.surface_alt),
        };
        let tip = format!(
            "#{} {} · {}步 · 品质 {}/{} · +{}分 · 任务技 {}次",
            rec.seq,
            rec.recipe_name,
            rec.steps,
            rec.final_quality,
            rec.max_quality,
            rec.score_delta,
            rec.duty_uses
        );
        render_sidebar_cosmic_child_row(
            ui,
            list_w,
            indent_x + 8.0,
            &format!("#{}", rec.seq),
            &rec.recipe_name,
            badge_txt,
            badge_fg,
            badge_bg,
            false,
            &tip,
            p,
        );
    }

    if let Some(stub) = active_stub {
        let tip = format!(
            "#{} {} · 正在制作 · 本炉已用任务技 {}次",
            stub.seq, stub.recipe_name, stub.duty_uses_in_craft
        );
        render_sidebar_cosmic_child_row(
            ui,
            list_w,
            indent_x + 8.0,
            &format!("#{}", stub.seq),
            &stub.recipe_name,
            "制作中",
            p.accent_text,
            p.accent_soft,
            true,
            &tip,
            p,
        );
    }

    let end_y = ui.cursor().min.y - 2.0;
    if end_y > start_y {
        ui.painter().vline(
            rail_x,
            egui::Rangef::new(start_y, end_y),
            egui::Stroke::new(1.5_f32, p.border_strong),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_sidebar_cosmic_child_row(
    ui: &mut egui::Ui,
    list_w: f32,
    left_pad: f32,
    idx_txt: &str,
    name: &str,
    badge_txt: &str,
    badge_fg: egui::Color32,
    badge_bg: egui::Color32,
    highlighted: bool,
    tooltip: &str,
    p: Palette,
) {
    let row_h = 22.0_f32;
    let (full_rect, resp) = ui.allocate_exact_size(egui::vec2(list_w, row_h), egui::Sense::hover());
    let rect = egui::Rect::from_min_max(
        egui::pos2(full_rect.min.x + left_pad, full_rect.min.y + 1.0),
        egui::pos2(full_rect.max.x, full_rect.max.y - 1.0),
    );
    if ui.is_rect_visible(rect) {
        if highlighted {
            ui.painter().rect(
                rect,
                egui::CornerRadius::same(4),
                p.accent_soft.gamma_multiply(0.55),
                egui::Stroke::new(1.0_f32, p.accent.gamma_multiply(0.45)),
                egui::StrokeKind::Inside,
            );
        } else if resp.hovered() {
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::same(4), p.surface_hover);
        }

        let cy = rect.center().y;
        let badge_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                badge_txt.to_string(),
                egui::FontId::proportional(9.5),
                badge_fg,
            )
        });
        let bw = (badge_galley.size().x + 8.0).ceil();
        let bh = 14.0_f32;
        let brect = egui::Rect::from_min_size(
            egui::pos2(rect.max.x - 4.0 - bw, (cy - bh * 0.5).round()),
            egui::vec2(bw, bh),
        );
        ui.painter()
            .rect_filled(brect, egui::CornerRadius::same(3), badge_bg);
        ui.painter().galley(
            egui::pos2(
                brect.center().x - badge_galley.size().x * 0.5,
                (brect.center().y - badge_galley.size().y * 0.5).round(),
            ),
            badge_galley,
            badge_fg,
        );

        let idx_galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                idx_txt.to_string(),
                egui::FontId::monospace(9.8),
                p.text_muted,
            )
        });
        let idx_x = rect.min.x + 5.0;
        let name_x = idx_x + idx_galley.size().x + 4.0;
        ui.painter().galley(
            egui::pos2(idx_x, (cy - idx_galley.size().y * 0.5).round()),
            idx_galley,
            p.text_muted,
        );

        let name_max_w = (brect.min.x - name_x - 4.0).max(16.0);
        let name_galley = layout_truncated_single_line(
            ui,
            name,
            egui::FontId::proportional(10.8),
            if highlighted {
                p.text
            } else {
                p.text_secondary
            },
            name_max_w,
        );
        ui.painter().galley(
            egui::pos2(name_x, (cy - name_galley.size().y * 0.5).round()),
            name_galley,
            if highlighted {
                p.text
            } else {
                p.text_secondary
            },
        );
    }
    resp.on_hover_text(tooltip);
}
