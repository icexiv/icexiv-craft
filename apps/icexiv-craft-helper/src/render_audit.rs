use std::collections::HashMap;
use std::path::{Path, PathBuf};

use eframe::egui;
use image::RgbaImage;

use crate::config::{OverlayAnchor, ThemeMode};
use crate::overlay_builders::build_expert_copilot_scene;
use crate::sim_sandbox::SimScene;
use crate::state::{AppState, SettingsTab};
use crate::theme::{apply_theme, overlay_cjk_font_bytes, setup_fonts};
use crate::ui;

#[cfg(test)]
#[derive(Debug, Clone)]
pub struct CollectedText {
    pub text: String,
    pub rect: egui::Rect,
}

#[cfg(test)]
pub fn collect_text_shapes(out: &egui::FullOutput) -> Vec<CollectedText> {
    fn walk(shape: &egui::Shape, texts: &mut Vec<CollectedText>) {
        match shape {
            egui::Shape::Text(ts) => {
                let local = if ts.galley.mesh_bounds.is_positive() {
                    ts.galley.mesh_bounds
                } else {
                    ts.galley.rect
                };
                let r = local.translate(ts.pos.to_vec2());
                let t = ts.galley.text().trim().to_string();
                if !t.is_empty() && r.width() > 0.0 && r.height() > 0.0 {
                    texts.push(CollectedText { text: t, rect: r });
                }
            }
            egui::Shape::Vec(list) => {
                for s in list {
                    walk(s, texts);
                }
            }
            _ => {}
        }
    }

    let mut texts = Vec::new();
    for clipped in &out.shapes {
        walk(&clipped.shape, &mut texts);
    }
    texts
}

fn make_raw_input(width: u32, height: u32, time: f64) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(width as f32, height as f32),
        )),
        time: Some(time),
        ..Default::default()
    }
}

fn apply_texture_deltas(
    deltas: &egui::TexturesDelta,
    textures: &mut HashMap<egui::TextureId, RgbaImage>,
) {
    for (id, delta) in &deltas.set {
        let (dw, dh) = (delta.image.width() as u32, delta.image.height() as u32);
        let pixels: Vec<[u8; 4]> = match &delta.image {
            egui::ImageData::Color(c) => c.pixels.iter().map(|px| px.to_array()).collect(),
        };
        if let Some([px, py]) = delta.pos {
            if let Some(tex) = textures.get_mut(id) {
                for y in 0..dh {
                    for x in 0..dw {
                        let tx = px as u32 + x;
                        let ty = py as u32 + y;
                        if tx < tex.width() && ty < tex.height() {
                            tex.put_pixel(tx, ty, image::Rgba(pixels[(y * dw + x) as usize]));
                        }
                    }
                }
            }
        } else {
            let mut tex = RgbaImage::new(dw, dh);
            for y in 0..dh {
                for x in 0..dw {
                    tex.put_pixel(x, y, image::Rgba(pixels[(y * dw + x) as usize]));
                }
            }
            textures.insert(*id, tex);
        }
    }
    for id in &deltas.free {
        textures.remove(id);
    }
}

#[inline]
fn sample_bilinear(tex: &RgbaImage, u: f32, v: f32) -> [f32; 4] {
    let w = tex.width();
    let h = tex.height();
    if w == 0 || h == 0 {
        return [255.0, 255.0, 255.0, 255.0];
    }
    let fx = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);

    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let p00 = tex.get_pixel(x0, y0).0;
    let p10 = tex.get_pixel(x1, y0).0;
    let p01 = tex.get_pixel(x0, y1).0;
    let p11 = tex.get_pixel(x1, y1).0;

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    [
        w00 * f32::from(p00[0])
            + w10 * f32::from(p10[0])
            + w01 * f32::from(p01[0])
            + w11 * f32::from(p11[0]),
        w00 * f32::from(p00[1])
            + w10 * f32::from(p10[1])
            + w01 * f32::from(p01[1])
            + w11 * f32::from(p11[1]),
        w00 * f32::from(p00[2])
            + w10 * f32::from(p10[2])
            + w01 * f32::from(p01[2])
            + w11 * f32::from(p11[2]),
        w00 * f32::from(p00[3])
            + w10 * f32::from(p10[3])
            + w01 * f32::from(p01[3])
            + w11 * f32::from(p11[3]),
    ]
}

/// Render an `AppState` completely headlessly via `egui::Context::run` and faithful software
/// triangle + texture-atlas rasterization (zero window, zero GPU, zero Xvfb).
pub fn render_state_to_image(
    state: &mut AppState,
    width: u32,
    height: u32,
) -> (RgbaImage, egui::FullOutput) {
    let ctx = egui::Context::default();
    setup_fonts(&ctx);
    apply_theme(&ctx, state.config.theme_mode);

    let mut textures: HashMap<egui::TextureId, RgbaImage> = HashMap::new();
    let mut last_output: Option<egui::FullOutput> = None;

    // 2-frame warmup so egui layout sizing caches settle cleanly.
    for frame_idx in 0..2 {
        let out = ctx.run(
            make_raw_input(width, height, (frame_idx + 1) as f64 * 0.016),
            |ctx| {
                ui::show(ctx, state);
            },
        );
        apply_texture_deltas(&out.textures_delta, &mut textures);
        last_output = Some(out);
    }

    let out = last_output.expect("frame output");
    let bg = state.palette().bg;
    let bg_rgba = [bg.r(), bg.g(), bg.b(), 255];
    let img = rasterize_full_output(&ctx, &out, &textures, width, height, bg_rgba);
    (img, out)
}

fn rasterize_full_output(
    ctx: &egui::Context,
    out: &egui::FullOutput,
    textures: &HashMap<egui::TextureId, RgbaImage>,
    width: u32,
    height: u32,
    bg_color: [u8; 4],
) -> RgbaImage {
    let primitives = ctx.tessellate(out.shapes.clone(), out.pixels_per_point);
    let mut img = RgbaImage::from_pixel(width, height, image::Rgba(bg_color));

    #[inline]
    fn edge(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
        (cx - ax) * (by - ay) - (cy - ay) * (bx - ax)
    }

    for prim in primitives {
        let clip = prim.clip_rect;
        let egui::epaint::Primitive::Mesh(mesh) = prim.primitive else {
            continue;
        };
        let tex_ref = textures.get(&mesh.texture_id);

        let clip_x0 = clip.min.x.floor().max(0.0) as i32;
        let clip_y0 = clip.min.y.floor().max(0.0) as i32;
        let clip_x1 = clip.max.x.ceil().min(width as f32) as i32;
        let clip_y1 = clip.max.y.ceil().min(height as f32) as i32;
        if clip_x0 >= clip_x1 || clip_y0 >= clip_y1 {
            continue;
        }

        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = mesh.vertices[tri[0] as usize];
            let mut v1 = mesh.vertices[tri[1] as usize];
            let mut v2 = mesh.vertices[tri[2] as usize];

            let mut area = edge(v0.pos.x, v0.pos.y, v1.pos.x, v1.pos.y, v2.pos.x, v2.pos.y);
            if area.abs() < 1e-5 {
                continue;
            }
            // Normalize to positive-area winding so top-left edge tie-breaking rasterizes
            // shared triangle edges strictly once (preventing double-blended seams on translucent meshes).
            if area < 0.0 {
                std::mem::swap(&mut v1, &mut v2);
                area = -area;
            }
            let inv_area = 1.0 / area;

            #[inline]
            fn is_top_left(a: egui::Pos2, b: egui::Pos2) -> bool {
                b.y > a.y || (b.y == a.y && b.x < a.x)
            }
            let tl0 = is_top_left(v1.pos, v2.pos);
            let tl1 = is_top_left(v2.pos, v0.pos);
            let tl2 = is_top_left(v0.pos, v1.pos);

            let min_x = v0.pos.x.min(v1.pos.x).min(v2.pos.x).floor() as i32;
            let max_x = v0.pos.x.max(v1.pos.x).max(v2.pos.x).ceil() as i32;
            let min_y = v0.pos.y.min(v1.pos.y).min(v2.pos.y).floor() as i32;
            let max_y = v0.pos.y.max(v1.pos.y).max(v2.pos.y).ceil() as i32;

            let x0 = min_x.max(clip_x0);
            let x1 = max_x.min(clip_x1);
            let y0 = min_y.max(clip_y0);
            let y1 = max_y.min(clip_y1);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }

            let c0 = v0.color.to_array();
            let c1 = v1.color.to_array();
            let c2 = v2.color.to_array();
            let uniform_color = c0 == c1 && c1 == c2;
            // Solid-color white-texel optimization when all UVs point to (0, 0) font white pixel
            let uv_is_zero =
                v0.uv == egui::Pos2::ZERO && v1.uv == egui::Pos2::ZERO && v2.uv == egui::Pos2::ZERO;

            for py in y0..y1 {
                let fy = py as f32 + 0.5;
                for px in x0..x1 {
                    let fx = px as f32 + 0.5;
                    let e0 = edge(v1.pos.x, v1.pos.y, v2.pos.x, v2.pos.y, fx, fy);
                    let e1 = edge(v2.pos.x, v2.pos.y, v0.pos.x, v0.pos.y, fx, fy);
                    let e2 = edge(v0.pos.x, v0.pos.y, v1.pos.x, v1.pos.y, fx, fy);
                    if (e0 < 0.0 || (e0 == 0.0 && !tl0))
                        || (e1 < 0.0 || (e1 == 0.0 && !tl1))
                        || (e2 < 0.0 || (e2 == 0.0 && !tl2))
                    {
                        continue;
                    }
                    let w0 = e0 * inv_area;
                    let w1 = e1 * inv_area;
                    let w2 = (1.0 - w0 - w1).clamp(0.0, 1.0);

                    let (mut sr, mut sg, mut sb, mut sa) = if uniform_color {
                        (
                            f32::from(c0[0]),
                            f32::from(c0[1]),
                            f32::from(c0[2]),
                            f32::from(c0[3]),
                        )
                    } else {
                        (
                            w0 * f32::from(c0[0]) + w1 * f32::from(c1[0]) + w2 * f32::from(c2[0]),
                            w0 * f32::from(c0[1]) + w1 * f32::from(c1[1]) + w2 * f32::from(c2[1]),
                            w0 * f32::from(c0[2]) + w1 * f32::from(c1[2]) + w2 * f32::from(c2[2]),
                            w0 * f32::from(c0[3]) + w1 * f32::from(c1[3]) + w2 * f32::from(c2[3]),
                        )
                    };

                    if !uv_is_zero && let Some(tex) = tex_ref {
                        let u = w0 * v0.uv.x + w1 * v1.uv.x + w2 * v2.uv.x;
                        let v = w0 * v0.uv.y + w1 * v1.uv.y + w2 * v2.uv.y;
                        let tp = sample_bilinear(tex, u, v);
                        sr = sr * tp[0] / 255.0;
                        sg = sg * tp[1] / 255.0;
                        sb = sb * tp[2] / 255.0;
                        sa = sa * tp[3] / 255.0;
                    }

                    let a = (sa / 255.0).clamp(0.0, 1.0);
                    if a <= 0.002 {
                        continue;
                    }
                    let dst = img.get_pixel_mut(px as u32, py as u32);
                    // egui vertex colors & textures are premultiplied RGBA
                    dst[0] = (sr + f32::from(dst[0]) * (1.0 - a))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    dst[1] = (sg + f32::from(dst[1]) * (1.0 - a))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    dst[2] = (sb + f32::from(dst[2]) * (1.0 - a))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    dst[3] = 255;
                }
            }
        }
    }

    img
}

fn crop_and_zoom_nearest(src: &RgbaImage, x: u32, y: u32, w: u32, h: u32, scale: u32) -> RgbaImage {
    let cw = w.min(src.width().saturating_sub(x));
    let ch = h.min(src.height().saturating_sub(y));
    let mut out = RgbaImage::new(cw * scale, ch * scale);
    for py in 0..ch {
        for px in 0..cw {
            let pix = *src.get_pixel(x + px, y + py);
            for dy in 0..scale {
                for dx in 0..scale {
                    out.put_pixel(px * scale + dx, py * scale + dy, pix);
                }
            }
        }
    }
    out
}

/// Generate comprehensive headless QA PNGs into `out_dir` (including prefetched real CDN icons
/// into an isolated temp cache and 4x zoomed header alignment verification crops):
/// 1. `ui-verify-live-light.png`
/// 2. `ui-verify-live-dark.png`
/// 3. `ui-verify-idle-light.png`
/// 4. `ui-verify-override-light.png`
/// 5. `ui-verify-history-light.png`
/// 6. `ui-verify-settings-light.png`
/// 7. `ui-verify-sim-history-light.png`
/// 8. `ui-verify-header-zoom-light.png` (4x crop of top-left sidebar header)
/// 9. `ui-verify-header-zoom-dark.png` (4x crop of top-left sidebar header)
pub fn run_render_audit(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let mut live_light = AppState::audit_live_state(false, false);
    live_light.overlay_enabled = true;

    let mut live_dark = AppState::audit_live_state(true, false);
    live_dark.overlay_enabled = false;

    let mut idle_light = AppState::audit_live_idle_state(false);
    idle_light.overlay_enabled = false;

    let mut override_light = AppState::audit_live_override_state(false);
    override_light.overlay_enabled = true;

    let mut history_light = AppState::audit_live_replay_state(false);
    history_light.config.chart_show_durability = true;
    history_light.config.chart_show_cp = true;

    let mut settings_light = AppState::audit_settings_state(false);
    settings_light.overlay_enabled = true;

    let mut sim_history = AppState::new_for_sim(SimScene::Live);
    sim_history.config.theme_mode = ThemeMode::Light;
    if let Some(first_id) = sim_history.history_recent.first().map(|r| r.id.clone()) {
        sim_history.select_replay_session(&first_id);
    }

    let mut home_nodat = AppState::audit_live_idle_state(false);
    home_nodat.dat_snapshot = None;
    home_nodat.detected_config_dirs.clear();
    home_nodat.detected_game_dirs.clear();
    home_nodat.characters.clear();
    home_nodat.dat_diagnostics.clear();
    home_nodat.dat_mapped_skill_count = 0;
    home_nodat.dat_status_summary = "未检测到角色配置目录".to_string();
    home_nodat.dat_load_error = None;
    home_nodat.overlay_enabled = false;

    let mut winfix_settings = AppState::audit_settings_state(false);
    winfix_settings.overlay_enabled = true;
    winfix_settings.dat_snapshot = None;
    winfix_settings.detected_config_dirs.clear();
    winfix_settings.detected_game_dirs.clear();
    winfix_settings.characters.clear();
    winfix_settings.dat_diagnostics.clear();
    winfix_settings.dat_mapped_skill_count = 0;
    winfix_settings.dat_status_summary = "未检测到角色配置目录".to_string();
    winfix_settings.dat_load_error = None;
    winfix_settings.scroll_to_ffxiv_paths = true;

    let mut ui_cases: Vec<(&str, AppState, u32, u32)> = vec![
        ("ui-verify-live-light.png", live_light, 1180, 820),
        ("ui-verify-live-dark.png", live_dark, 1180, 820),
        ("ui-verify-idle-light.png", idle_light, 1180, 820),
        ("ui-verify-override-light.png", override_light, 1180, 820),
        ("ui-verify-history-light.png", history_light, 1180, 820),
        ("ui-verify-settings-light.png", settings_light, 1180, 1280),
        ("ui-verify-sim-history-light.png", sim_history, 1180, 820),
        ("ui-winfix-home-nodat.png", home_nodat, 1180, 820),
        ("ui-winfix-settings.png", winfix_settings, 1180, 960),
    ];

    for (name, state, w, h) in &mut ui_cases {
        state.prefetch_visible_icons_blocking(std::time::Duration::from_secs(6));
        let (img, _) = render_state_to_image(state, *w, *h);
        let path = out_dir.join(*name);
        img.save(&path).map_err(|e| e.to_string())?;
        written.push(path);

        if *name == "ui-verify-live-light.png" {
            let zoom = crop_and_zoom_nearest(&img, 0, 0, 224, 62, 4);
            let zpath = out_dir.join("ui-verify-header-zoom-light.png");
            zoom.save(&zpath).map_err(|e| e.to_string())?;
            written.push(zpath);
        } else if *name == "ui-verify-live-dark.png" {
            let zoom = crop_and_zoom_nearest(&img, 0, 0, 224, 62, 4);
            let zpath = out_dir.join("ui-verify-header-zoom-dark.png");
            zoom.save(&zpath).map_err(|e| e.to_string())?;
            written.push(zpath);
        }
    }

    Ok(written)
}

/// Generate the 4 `--sim` vs production headless QA PNGs completely headlessly into `out_dir`:
/// 1. `sim_live_light_1180x820.png`
/// 2. `sim_live_dark_1180x820.png`
/// 3. `sim_missing_hotbar_light_1180x820.png`
/// 4. `normal_live_light_1180x820.png`
pub fn run_sim_qa(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let mut sim_light = AppState::new_for_sim(SimScene::Live);
    sim_light.config.theme_mode = ThemeMode::Light;
    sim_light.config.chart_show_durability = false;
    sim_light.config.chart_show_cp = false;

    let mut sim_dark = AppState::new_for_sim(SimScene::Live);
    sim_dark.config.theme_mode = ThemeMode::Dark;
    sim_dark.config.chart_show_durability = false;
    sim_dark.config.chart_show_cp = false;

    let mut sim_missing = AppState::new_for_sim(SimScene::MissingHotbar);
    sim_missing.config.theme_mode = ThemeMode::Light;
    sim_missing.config.chart_show_durability = false;
    sim_missing.config.chart_show_cp = false;

    let mut normal_light = AppState::audit_live_state(false, false);
    normal_light.config.theme_mode = ThemeMode::Light;

    let mut cases: Vec<(&str, AppState, u32, u32)> = vec![
        ("sim_live_light_1180x820.png", sim_light, 1180, 820),
        ("sim_live_dark_1180x820.png", sim_dark, 1180, 820),
        (
            "sim_missing_hotbar_light_1180x820.png",
            sim_missing,
            1180,
            820,
        ),
        ("normal_live_light_1180x820.png", normal_light, 1180, 820),
    ];

    for (name, state, w, h) in &mut cases {
        let (img, _) = render_state_to_image(state, *w, *h);
        let path = out_dir.join(*name);
        img.save(&path).map_err(|e| e.to_string())?;
        written.push(path);
    }

    Ok(written)
}

/// Generate all 10 UX QA verification PNGs completely headlessly into `out_dir`:
/// 1. `ux-qa-home-live-light.png`
/// 2. `ux-qa-home-live-dark.png`
/// 3. `ux-qa-home-idle-light.png`
/// 4. `ux-qa-history-replay-light.png`
/// 5. `ux-qa-settings-general.png`
/// 6. `ux-qa-settings-game.png`
/// 7. `ux-qa-settings-model.png`
/// 8. `ux-qa-settings-advanced.png`
/// 9. `ux-qa-header-icons-dark-4x.png`
/// 10. `ux-qa-overlay-hud.png`
pub fn run_ux_qa_screenshots(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let mut home_live_light = AppState::audit_live_state(false, false);
    home_live_light.overlay_enabled = true;

    let mut home_live_dark = AppState::audit_live_state(true, false);
    home_live_dark.overlay_enabled = true;

    let mut home_idle_light = AppState::audit_live_idle_state(false);
    home_idle_light.overlay_enabled = false;
    home_idle_light.config.synced_jobs.clear();

    let mut history_replay_light = AppState::audit_live_replay_state(false);
    history_replay_light.config.chart_show_durability = true;
    history_replay_light.config.chart_show_cp = true;

    let mut settings_general = AppState::audit_settings_state(false);
    settings_general.settings_tab = SettingsTab::General;
    settings_general.overlay_enabled = true;

    let mut settings_game = AppState::audit_settings_state(false);
    settings_game.settings_tab = SettingsTab::Game;
    settings_game.overlay_enabled = true;

    let mut settings_model = AppState::audit_settings_state(false);
    settings_model.settings_tab = SettingsTab::Model;
    settings_model.overlay_enabled = true;

    let mut settings_advanced = AppState::audit_settings_state(false);
    settings_advanced.settings_tab = SettingsTab::Advanced;
    settings_advanced.overlay_enabled = true;

    let mut ui_cases: Vec<(&str, AppState, u32, u32)> = vec![
        ("ux-qa-home-live-light.png", home_live_light, 1180, 820),
        ("ux-qa-home-live-dark.png", home_live_dark, 1180, 820),
        ("ux-qa-home-idle-light.png", home_idle_light, 1180, 820),
        (
            "ux-qa-history-replay-light.png",
            history_replay_light,
            1180,
            960,
        ),
        ("ux-qa-settings-general.png", settings_general, 1180, 820),
        ("ux-qa-settings-game.png", settings_game, 1180, 860),
        ("ux-qa-settings-model.png", settings_model, 1180, 860),
        ("ux-qa-settings-advanced.png", settings_advanced, 1180, 860),
    ];

    for (name, state, w, h) in &mut ui_cases {
        state.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
        let (img, _) = render_state_to_image(state, *w, *h);
        let path = out_dir.join(*name);
        img.save(&path).map_err(|e| e.to_string())?;
        written.push(path);

        if *name == "ux-qa-home-live-dark.png" {
            // 4x zoom of sidebar top-right Sun + SettingsGear icons (x=140..224, y=0..62)
            let zoom = crop_and_zoom_nearest(&img, 140, 0, 84, 62, 4);
            let zpath = out_dir.join("ux-qa-header-icons-dark-4x.png");
            zoom.save(&zpath).map_err(|e| e.to_string())?;
            written.push(zpath);
        }
    }

    // 10. Composite headless Overlay HUD render verifying fixed width wrapping, missing-hotbar,
    //     full mode with sparkline (left) and compact mode with long warning (right).
    let overlay_img = render_overlay_hud_qa_composite();
    let ovl_path = out_dir.join("ux-qa-overlay-hud.png");
    overlay_img.save(&ovl_path).map_err(|e| e.to_string())?;
    written.push(ovl_path);

    Ok(written)
}

fn render_overlay_hud_qa_composite() -> RgbaImage {
    let renderer = match overlay_cjk_font_bytes() {
        Some(bytes) => overlay::OverlayRenderer::with_font_bytes(bytes),
        None => overlay::OverlayRenderer::new_with_system_fonts(),
    };
    let canvas_w = 900u32;
    let canvas_h = 540u32;
    let vp = overlay::OverlayViewport::new(
        (0.0, 0.0, canvas_w as f64, canvas_h as f64),
        (0.0, 0.0, canvas_w as f64, canvas_h as f64),
        1.0,
        (canvas_w, canvas_h),
        true,
    );

    // Left panel: Full mode + Sparkline + Missing-from-hotbar + long wrapping alert
    let mut full_state = AppState::audit_live_state(true, false);
    full_state.config.overlay_anchor = OverlayAnchor::TopLeft;
    full_state.config.overlay_margin_x = 24.0;
    full_state.config.overlay_margin_y = 24.0;
    full_state.config.overlay_compact_mode = false;
    full_state.config.overlay_show_sparkline = true;
    if let Some(top1) = full_state.live.recommendations.first_mut() {
        top1.missing_from_hotbar = true;
        top1.keybind = None;
    }
    let full_scene = build_expert_copilot_scene(&full_state.build_overlay_hud_snapshot());

    // Right panel: Compact mode + break risk + long warning text wrapping inside fixed width
    let mut compact_state = AppState::audit_live_state(true, false);
    compact_state.config.overlay_anchor = OverlayAnchor::TopRight;
    compact_state.config.overlay_margin_x = 24.0;
    compact_state.config.overlay_margin_y = 24.0;
    compact_state.config.overlay_compact_mode = true;
    compact_state.live.durability.current = 10;
    if let Some(top1) = compact_state.live.recommendations.first_mut() {
        top1.completion_prob = 0.72;
        top1.keybind = Some("Alt+2".to_string());
    }
    compact_state.live.low_winrate_warning =
        Some("开局满品率偏低，请检查职业三围、食药状态及 1.75x 肝武设置。".to_string());
    let compact_scene = build_expert_copilot_scene(&compact_state.build_overlay_hud_snapshot());

    let mut combined = overlay::OverlayScene::new().with_opacity(0.96);
    combined.extend_from(full_scene);
    combined.extend_from(compact_scene);

    let frame = renderer.render_to_size(
        &combined,
        overlay::LayerMask::all(),
        &vp,
        (canvas_w, canvas_h),
    );
    // Composite premultiplied RGBA over a subtle neutral dark-slate backdrop so edges & opacity read cleanly
    let bg = [26u8, 32, 44];
    let mut out = RgbaImage::new(canvas_w, canvas_h);
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            let [sr, sg, sb, sa] = frame.pixel(x, y).unwrap_or([0, 0, 0, 0]);
            let a = f32::from(sa) / 255.0;
            let r = (f32::from(sr) + f32::from(bg[0]) * (1.0 - a))
                .round()
                .clamp(0.0, 255.0) as u8;
            let g = (f32::from(sg) + f32::from(bg[1]) * (1.0 - a))
                .round()
                .clamp(0.0, 255.0) as u8;
            let b = (f32::from(sb) + f32::from(bg[2]) * (1.0 - a))
                .round()
                .clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, image::Rgba([r, g, b, 255]));
        }
    }
    out
}
