use craft_sim::DoHJob;
use eframe::egui;
use rl_models::{APP_MAX_ABI, CompatibilityStatus, ModelCapabilities};
use updater::{UpdateChannel, current_platform_key};

use crate::config::{MirrorPreference, OverlayAnchor, OverlayPresetMode, ThemeMode};
use crate::state::{AppState, Message, PendingRetentionChange, UpdaterUiState};
use crate::theme::{
    Palette, accent_frame, alt_frame, card_frame, chip_button, danger_button, danger_frame,
    danger_outline_button, disabled_button, disabled_frame, metric_progress_bar, pill_badge,
    primary_button, secondary_button, segmented_toggle_2, segmented_toggle_2_ex,
    segmented_toggle_3, segmented_toggle_4, toggle_switch,
};
use crate::ui::DESKTOP_SCROLL_SOURCE;

pub fn show(ui: &mut egui::Ui, state: &mut AppState, p: Palette, actions: &mut Vec<Message>) {
    appearance_card(ui, state, p, actions);
    ui.add_space(10.0);

    history_storage_card(ui, state, p, actions);
    ui.add_space(10.0);

    telemetry_card(ui, state, p, actions);
    ui.add_space(10.0);

    models_card(ui, state, p, actions);
    ui.add_space(10.0);

    updater_card(ui, state, p, actions);
    ui.add_space(10.0);

    overlay_and_api_card(ui, state, p, actions);
    ui.add_space(10.0);

    ffxiv_paths_and_dat_card(ui, state, p, actions);
}

fn appearance_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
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
        });
        ui.add_space(4.0);
        let cfg_hint = if state.sim_mode {
            "SIM 沙盒模式：主题与所有设置修改仅保留在内存，绝不写回配置文件".to_string()
        } else {
            format!(
                "默认浅色主题，设置自动持久化至 {}",
                state.config_path.display()
            )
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

fn models_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let active = &state.active_model;
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("RL 模型管理")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            if active.loaded_in_memory {
                pill_badge(
                    ui,
                    &format!("已加载 · EXPV v{}", active.abi_version),
                    p.progress,
                    p.progress_soft,
                );
            } else {
                pill_badge(ui, "未加载权重（启发式回退）", p.winrate, p.winrate_soft);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if state.manifest_refreshing {
                    let _ = disabled_button(ui, "刷新中…", p);
                } else if secondary_button(ui, "刷新清单", p).clicked() {
                    actions.push(Message::RefreshModelManifest);
                }
            });
        });

        ui.add_space(6.0);
        alt_frame(p).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(&active.display_name)
                    .size(13.5)
                    .strong()
                    .color(p.text),
            );
            ui.add_space(3.0);
            ui.label(
                egui::RichText::new(format!(
                    "结构：{}d/{}a/{}h · H={} · {}×ResBlock · {:.1} KB · 客户端上限 ABI v{}",
                    active.feature_dim,
                    active.action_dim,
                    active.value_heads,
                    active.hidden_dim,
                    active.num_res_blocks,
                    active.size_bytes as f64 / 1024.0,
                    APP_MAX_ABI
                ))
                .size(11.5)
                .monospace()
                .color(p.text_muted),
            );
            ui.add_space(5.0);
            capability_pills(ui, &active.capabilities, p);
        });

        ui.add_space(7.0);
        ui.horizontal(|ui| {
            let mut import_path = state.local_import_input.clone();
            let edit_w = (ui.available_width() - 120.0).max(160.0);
            if ui
                .add(
                    egui::TextEdit::singleline(&mut import_path)
                        .desired_width(edit_w)
                        .hint_text(
                            egui::RichText::new("本地 .bin 权重路径（导入并零重启热切）…")
                                .color(p.text_muted),
                        ),
                )
                .changed()
            {
                actions.push(Message::SetLocalImportPath(import_path));
            }
            if secondary_button(ui, "导入本地权重", p).clicked() {
                actions.push(Message::ImportLocalModel);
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
                    &format!("正在下载 {}（{}）", dl.display_name, dl.source_label),
                    &format!("{dl_mb:.2} / {total_mb:.2} MB ({}%)", dl.progress_pct()),
                    dl.progress_ratio(),
                    None,
                    p.accent_solid,
                    p,
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if secondary_button(ui, "取消下载", p).clicked() {
                        actions.push(Message::CancelModelDownload);
                    }
                });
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
                        egui::RichText::new("尚未下载 AI 决策模型，点击获取推荐模型以启用完整求解")
                            .size(12.0)
                            .color(p.accent_text),
                    );
                    if state.manifest_refreshing {
                        let _ = disabled_button(ui, "正在获取…", p);
                    } else if primary_button(ui, "获取推荐模型", p).clicked() {
                        actions.push(Message::RefreshModelManifest);
                    }
                });
            });
        }

        if let Some(ref manifest) = state.model_manifest {
            ui.add_space(8.0);
            let download_busy = state.model_download.is_some();
            for entry in manifest.models_by_released_at_desc() {
                let is_active = entry.id == active.id;
                let compat = entry.compatibility();
                let is_local = state.local_model_paths.contains_key(&entry.id);

                match compat {
                    CompatibilityStatus::IncompatibleAppTooOld {
                        required_app_version,
                        abi_version,
                        ..
                    } => {
                        disabled_frame(p).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(7.0, 4.0);
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(&entry.display_name)
                                            .size(13.0)
                                            .strong()
                                            .color(p.disabled_text),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                                pill_badge(
                                    ui,
                                    &format!("ABI v{abi_version}"),
                                    p.disabled_text,
                                    p.surface_alt,
                                );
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
                                        egui::RichText::new(&entry.display_name)
                                            .size(13.0)
                                            .strong()
                                            .color(p.text),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                                pill_badge(
                                    ui,
                                    &format!(
                                        "EXPV v{} · {:.1} KB",
                                        entry.abi_version,
                                        entry.size_bytes as f64 / 1024.0
                                    ),
                                    p.text_muted,
                                    p.surface,
                                );
                                if is_active && active.loaded_in_memory {
                                    pill_badge(ui, "当前使用", p.progress, p.progress_soft);
                                } else if is_local {
                                    if secondary_button(ui, "切换使用", p).clicked() {
                                        actions.push(Message::ActivateModel(entry.id.clone()));
                                    }
                                } else if download_busy {
                                    let _ = disabled_button(ui, "下载中…", p);
                                } else if primary_button(ui, "下载并启用", p).clicked() {
                                    actions.push(Message::DownloadModel(entry.id.clone()));
                                }
                            });
                        });
                    }
                }
                ui.add_space(5.0);
            }
        }
    });
}

fn updater_card(ui: &mut egui::Ui, state: &AppState, p: Palette, actions: &mut Vec<Message>) {
    let platform = current_platform_key().unwrap_or("unknown");
    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new("应用自动更新")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(format!(
                    "v{} · {} · {}",
                    state.identity.version,
                    platform,
                    state.install_update_mode_label()
                ))
                .size(11.5)
                .monospace()
                .color(p.text_muted),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let busy = matches!(
                    state.updater_state,
                    UpdaterUiState::Checking | UpdaterUiState::Downloading { .. }
                );
                if busy {
                    let _ = disabled_button(ui, "检查更新", p);
                } else if secondary_button(ui, "检查更新", p).clicked() {
                    actions.push(Message::CheckForUpdates);
                }
            });
        });

        ui.add_space(7.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.label(egui::RichText::new("通道").size(12.0).color(p.text_muted));
            let (stable_r, dev_r) = segmented_toggle_2(
                ui,
                "updater_channel_toggle",
                "Stable 稳定版",
                "Dev 开发版",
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

            ui.label(egui::RichText::new("镜像").size(12.0).color(p.text_muted));
            let (cn_r, gh_r) = segmented_toggle_2(
                ui,
                "updater_mirror_toggle",
                "cdn.icexiv.top",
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
                    egui::RichText::new(
                        "清单端点：https://icexiv.top/downloads/icexiv-craft-helper.json（国内 CDN 优先，异常自动回退 GitHub Release，全链路 SHA-256 校验）",
                    )
                    .size(11.5)
                    .color(p.text_muted),
                );
            }
            UpdaterUiState::Checking => {
                ui.label(
                    egui::RichText::new("正在检查上游更新清单…")
                        .size(12.0)
                        .color(p.accent_text),
                );
            }
            UpdaterUiState::UpToDate => {
                pill_badge(
                    ui,
                    &format!("当前 v{} 已是最新版本", state.identity.version),
                    p.progress,
                    p.progress_soft,
                );
            }
            UpdaterUiState::Available {
                version,
                notes,
                filename,
                size_bytes,
                source_label,
                ..
            } => {
                accent_frame(p).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(7.0, 4.0);
                        pill_badge(ui, &format!("发现新版本 v{version}"), p.winrate, p.winrate_soft);
                        pill_badge(ui, source_label, p.accent_text, p.surface);
                        ui.label(
                            egui::RichText::new(format!(
                                "{filename} · {:.2} MB",
                                *size_bytes as f64 / (1024.0 * 1024.0)
                            ))
                            .size(11.5)
                            .monospace()
                            .color(p.text_muted),
                        );
                        if primary_button(ui, "下载并校验", p).clicked() {
                            actions.push(Message::StartDownloadUpdate);
                        }
                    });
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(notes).size(12.0).color(p.text));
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
                    &format!("正在从 {source_label} 下载 v{version}"),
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
                            "v{version} 已就绪{}",
                            if *sha256_verified { " · 校验通过" } else { "" }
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
                    &format!("发现新版本 v{version}（仅检查提示）"),
                    p.winrate,
                    p.winrate_soft,
                );
                ui.add_space(4.0);
                ui.label(egui::RichText::new(reason).size(12.0).color(p.text));
            }
            UpdaterUiState::Error(err) => {
                ui.label(
                    egui::RichText::new(format!("更新检查失败：{err}"))
                        .size(12.0)
                        .color(p.danger),
                );
            }
        }
    });
}

fn overlay_and_api_card(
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
                    egui::RichText::new("悬浮浮层与抓帧")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            pill_badge(ui, status.backend, p.text_muted, p.surface_alt);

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
            if clean_r.clicked() {
                actions.push(Message::SetOverlayPreset(OverlayPresetMode::Clean));
            }
            if debug_r.clicked() {
                actions.push(Message::SetOverlayPreset(OverlayPresetMode::Debug));
            }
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

            if toggle_switch(
                ui,
                "overlay_hide_when_idle",
                state.config.overlay_hide_when_idle,
                "仅在制作中显示（待机自动隐藏）",
                p,
            )
            .clicked()
            {
                actions.push(Message::SetOverlayHideWhenIdle(
                    !state.config.overlay_hide_when_idle,
                ));
            }
        });

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(12.0, 6.0);
            if toggle_switch(
                ui,
                "overlay_compact_mode",
                state.config.overlay_compact_mode,
                "紧凑模式（精简高度）",
                p,
            )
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

        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(14.0, 6.0);
            if toggle_switch(
                ui,
                "overlay_layer_craft_hud",
                layers.craft_hud,
                "实时决策 HUD",
                p,
            )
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
            .clicked()
            {
                actions.push(Message::ToggleOverlayLayer {
                    layer: "hotbar_highlight",
                    enabled: !layers.hotbar_highlight,
                });
            }
            if toggle_switch(
                ui,
                "overlay_layer_addon_layout",
                layers.addon_layout,
                "ADDON.DAT 布局框",
                p,
            )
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
                "视觉 OCR ROI",
                p,
            )
            .clicked()
            {
                actions.push(Message::ToggleOverlayLayer {
                    layer: "vision_roi",
                    enabled: !layers.vision_roi,
                });
            }

            ui.label(
                egui::RichText::new(format!(
                    "不透明度 {:.0}%",
                    state.config.overlay_opacity * 100.0
                ))
                .size(11.5)
                .monospace()
                .color(p.text_muted),
            );
            let mut opacity = state.config.overlay_opacity;
            ui.spacing_mut().slider_width = 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut opacity, 0.25..=1.0)
                        .step_by(0.05)
                        .show_value(false),
                )
                .changed()
            {
                actions.push(Message::SetOverlayOpacity(opacity));
            }
        });

        ui.add_space(7.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 5.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("抓帧方案")
                        .size(12.0)
                        .strong()
                        .color(p.text_secondary),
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

            pill_badge(
                ui,
                &format!(
                    "当前生效：{} · 缓冲缩放 {:.2}x",
                    state.live.capture_backend_label, state.live.buffer_to_game_scale
                ),
                p.text_muted,
                p.surface_alt,
            );
        });

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
            ui.label(
                egui::RichText::new(format!(
                    "ROI 校准偏移 X={:+.1}px Y={:+.1}px",
                    state.config.roi_calibration.dx, state.config.roi_calibration.dy
                ))
                .size(11.5)
                .monospace()
                .color(p.text_muted),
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

        ui.add_space(8.0);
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
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
            let mut api_enabled = state.config.local_api_enabled;
            if ui
                .checkbox(
                    &mut api_enabled,
                    format!(
                        "启用本地只读 WS/HTTP API（127.0.0.1:{}）",
                        state.config.local_api_port
                    ),
                )
                .changed()
            {
                actions.push(Message::ToggleLocalApi(api_enabled));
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
    });
}

fn ffxiv_paths_and_dat_card(
    ui: &mut egui::Ui,
    state: &mut AppState,
    p: Palette,
    actions: &mut Vec<Message>,
) {
    let detected_cfg_text = state
        .detected_config_dirs
        .first()
        .map(|d| format!("{}（{}）", d.path.display(), d.source.label_cn()))
        .unwrap_or_else(|| "尚未检测到角色配置目录".to_string());
    let detected_game_text = state
        .detected_game_dirs
        .first()
        .map(|d| format!("{}（{}）", d.path.display(), d.source.label_cn()))
        .unwrap_or_else(|| "未检测到（可选）".to_string());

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
            let (badge_fg, badge_bg) = if state.dat_snapshot.is_some() {
                (p.progress, p.progress_soft)
            } else if state.dat_load_error.is_some() {
                (p.danger, p.danger_soft)
            } else {
                (p.warning_text, p.warning_bg)
            };
            pill_badge(ui, &state.dat_status_summary, badge_fg, badge_bg);
        });

        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(format!("当前配置目录：{detected_cfg_text}"))
                .size(11.5)
                .monospace()
                .color(p.text_muted),
        );
        ui.label(
            egui::RichText::new(format!("当前游戏目录：{detected_game_text}"))
                .size(11.5)
                .monospace()
                .color(p.text_muted),
        );

        if let Some(ref err) = state.dat_load_error {
            ui.add_space(7.0);
            danger_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add(
                    egui::Label::new(egui::RichText::new(format!("⚠ {err}")).size(12.0).color(p.danger))
                        .wrap(),
                );
            });
        }

        if !state.characters.is_empty() {
            ui.add_space(7.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.label(
                    egui::RichText::new("角色档案")
                        .size(12.0)
                        .color(p.text_muted),
                );
                for ch in &state.characters {
                    let active = state.active_character_id.as_deref() == Some(ch.id.as_str());
                    if chip_button(
                        ui,
                        &ch.id,
                        if active { p.accent_solid } else { p.surface },
                        if active { p.accent_solid } else { p.border },
                        if active {
                            egui::Color32::WHITE
                        } else {
                            p.text_secondary
                        },
                        true,
                    )
                    .clicked()
                    {
                        actions.push(Message::SelectCharacter(ch.id.clone()));
                    }
                }
            });
        }

        if !state.dat_diagnostics.is_empty() {
            ui.add_space(7.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.label(
                    egui::RichText::new("预览职业热键栏")
                        .size(12.0)
                        .color(p.text_muted),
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
            });
            ui.add_space(4.0);
            alt_frame(p).show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::Grid::new("settings_dat_diag_grid")
                    .num_columns(4)
                    .spacing([14.0, 4.0])
                    .striped(true)
                    .show(ui, |ui| {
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

        ui.add_space(10.0);
        let sep = ui
            .allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover())
            .0;
        ui.painter().hline(
            sep.x_range(),
            sep.center().y,
            egui::Stroke::new(1.0_f32, p.border),
        );
        ui.add_space(9.0);

        let full_edit_w = (ui.available_width() - 4.0).max(200.0);

        // Input 1: 角色配置目录
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("角色配置目录")
                        .size(12.5)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            ui.label(
                egui::RichText::new(
                    "填游戏目录、game 目录、配置根目录或具体 FFXIV_CHR* 角色文件夹都会自动识别",
                )
                .size(11.5)
                .color(p.text_muted),
            );
        });
        ui.add_space(3.0);
        let mut cfg_in = state.config_dir_input.clone();
        let cfg_resp = ui.add(
            egui::TextEdit::singleline(&mut cfg_in)
                .desired_width(full_edit_w)
                .hint_text(
                    egui::RichText::new(
                        r"如 最终幻想XIV\game\My Games\FINAL FANTASY XIV - A Realm Reborn（留空自动探测）",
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

        ui.add_space(8.0);

        // Input 2: 游戏安装目录（可选）
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new("游戏安装目录（可选）")
                        .size(12.5)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            ui.label(
                egui::RichText::new("用于辅助定位国服配置，留空自动探测")
                    .size(11.5)
                    .color(p.text_muted),
            );
        });
        ui.add_space(3.0);
        let mut game_in = state.game_dir_input.clone();
        let game_resp = ui.add(
            egui::TextEdit::singleline(&mut game_in)
                .desired_width(full_edit_w)
                .hint_text(
                    egui::RichText::new(r"如 D:\最终幻想XIV（留空自动探测）")
                        .color(p.text_muted),
                ),
        );
        if game_resp.changed() {
            actions.push(Message::SetGameDirOverride(game_in));
        }
        if game_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            actions.push(Message::ApplyDataPaths);
        }

        // Dedicated bottom action bar clearly scoped to the entire path card
        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
            if primary_button(ui, "保存路径并重新扫描", p).clicked() {
                actions.push(Message::ApplyDataPaths);
            }
            if secondary_button(ui, "恢复自动探测", p).clicked() {
                actions.push(Message::ResetDataPathsToAuto);
            }
            ui.label(
                egui::RichText::new("支持粘贴带引号路径，按 Enter 也可直接保存")
                    .size(11.5)
                    .color(p.text_muted),
            );
        });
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
                    egui::RichText::new("本地制作记录（SQLite）")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            if state.config.history_enabled {
                pill_badge(ui, "已启用 · WAL", p.progress, p.progress_soft);
            } else {
                pill_badge(ui, "已暂停写入", p.text_muted, p.surface_alt);
            }
        });

        ui.add_space(5.0);
        let mut enabled = state.config.history_enabled;
        if ui.checkbox(&mut enabled, "保存本地制作记录").changed() {
            actions.push(Message::SetHistoryEnabled(enabled));
        }

        ui.add_space(6.0);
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

        ui.add_space(7.0);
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
            let db_label = state.history_db_display_path();
            ui.label(
                egui::RichText::new(db_label)
                    .size(11.0)
                    .monospace()
                    .color(p.text_muted),
            );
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
                    egui::RichText::new("匿名制作遥测（可选）")
                        .size(14.0)
                        .strong()
                        .color(p.text),
                )
                .wrap_mode(egui::TextWrapMode::Extend),
            );
            if telemetry_status.opt_in {
                if state.sim_mode {
                    pill_badge(ui, "SIM 沙盒 · 已禁用真实上传", p.winrate, p.winrate_soft);
                } else {
                    pill_badge(ui, "已启用 · 仅匿名数值", p.progress, p.progress_soft);
                }
            } else {
                pill_badge(ui, "默认关闭", p.text_muted, p.surface_alt);
            }
        });

        ui.add_space(5.0);
        let mut opt_in = state.config.telemetry_opt_in;
        if ui
            .checkbox(
                &mut opt_in,
                "启用匿名制作数据上报（默认关闭，从 history.db 增量去重同步，绝不收集角色名/聊天/截图）",
            )
            .changed()
        {
            actions.push(Message::SetTelemetryOptIn(opt_in));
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
                "收起 JSON 示例"
            } else {
                "查看 JSON 示例"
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

fn capability_pills(ui: &mut egui::Ui, caps: &ModelCapabilities, p: Palette) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 4.0);
        if caps.supports_unified_utility() {
            pill_badge(ui, "统一效用", p.text_muted, p.surface);
        }
        if caps.supports_splendorous_175() {
            pill_badge(ui, "肝武 1.75×", p.quality, p.quality_soft);
        }
        if caps.supports_cosmic_steady_hand() {
            pill_badge(ui, "宇宙稳手", p.accent_text, p.accent_soft);
        }
        if caps.supports_step_penalty_slider() {
            pill_badge(ui, "步数滑块", p.progress, p.progress_soft);
        }
        if caps.supports_expected_steps() {
            pill_badge(ui, "预计剩余步数", p.winrate, p.winrate_soft);
        }
        if caps.supports_auto_speed_mode() {
            pill_badge(ui, "自动提速", p.accent_text, p.accent_soft);
        }
    });
}
