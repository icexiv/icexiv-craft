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
#[derive(Debug, Clone)]
pub struct CollectedRect {
    pub rect: egui::Rect,
    pub fill: egui::Color32,
    pub stroke_color: egui::Color32,
    pub corner_radius: egui::CornerRadius,
}

#[cfg(test)]
pub fn collect_rect_shapes(out: &egui::FullOutput) -> Vec<CollectedRect> {
    fn walk(shape: &egui::Shape, rects: &mut Vec<CollectedRect>) {
        match shape {
            egui::Shape::Rect(rs) => {
                if rs.rect.width() > 0.0 && rs.rect.height() > 0.0 {
                    rects.push(CollectedRect {
                        rect: rs.rect,
                        fill: rs.fill,
                        stroke_color: rs.stroke.color,
                        corner_radius: rs.corner_radius,
                    });
                }
            }
            egui::Shape::Vec(list) => {
                for s in list {
                    walk(s, rects);
                }
            }
            _ => {}
        }
    }

    let mut rects = Vec::new();
    for clipped in &out.shapes {
        walk(&clipped.shape, &mut rects);
    }
    rects
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub struct CollectedCircle {
    pub center: egui::Pos2,
    pub radius: f32,
    pub fill: egui::Color32,
}

#[cfg(test)]
pub fn collect_circle_shapes(out: &egui::FullOutput) -> Vec<CollectedCircle> {
    fn walk(shape: &egui::Shape, clip_rect: egui::Rect, circles: &mut Vec<CollectedCircle>) {
        match shape {
            egui::Shape::Circle(cs) => {
                if cs.radius > 0.0 && clip_rect.expand(1.0).contains(cs.center) {
                    circles.push(CollectedCircle {
                        center: cs.center,
                        radius: cs.radius,
                        fill: cs.fill,
                    });
                }
            }
            egui::Shape::Vec(list) => {
                for s in list {
                    walk(s, clip_rect, circles);
                }
            }
            _ => {}
        }
    }

    let mut circles = Vec::new();
    for clipped in &out.shapes {
        walk(&clipped.shape, clipped.clip_rect, &mut circles);
    }
    circles
}

#[cfg(test)]
pub fn collect_text_shapes(out: &egui::FullOutput) -> Vec<CollectedText> {
    fn walk(shape: &egui::Shape, clip_rect: egui::Rect, texts: &mut Vec<CollectedText>) {
        match shape {
            egui::Shape::Text(ts) => {
                let local = if ts.galley.mesh_bounds.is_positive() {
                    ts.galley.mesh_bounds
                } else {
                    ts.galley.rect
                };
                let r = local.translate(ts.pos.to_vec2());
                let visible = r.intersect(clip_rect);
                let t = ts.galley.text().trim().to_string();
                if !t.is_empty()
                    && visible.is_positive()
                    && visible.width() > 0.5
                    && visible.height() > 0.5
                {
                    texts.push(CollectedText {
                        text: t,
                        rect: visible,
                    });
                }
            }
            egui::Shape::Vec(list) => {
                for s in list {
                    walk(s, clip_rect, texts);
                }
            }
            _ => {}
        }
    }

    let mut texts = Vec::new();
    for clipped in &out.shapes {
        walk(&clipped.shape, clipped.clip_rect, &mut texts);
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

    // 3-frame warmup so egui layout & shared equal-height card caches converge cleanly.
    for frame_idx in 0..3 {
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

/// Render an `AppState` headlessly before and after applying a vertical mouse-wheel scroll delta
/// at `pointer_pos`, returning `(before_output, after_output)` for sticky-header scroll assertions.
#[cfg(test)]
pub fn render_state_before_and_after_scroll(
    state: &mut AppState,
    width: u32,
    height: u32,
    pointer_pos: egui::Pos2,
    scroll_delta_y: f32,
) -> (egui::FullOutput, egui::FullOutput) {
    let ctx = egui::Context::default();
    setup_fonts(&ctx);
    apply_theme(&ctx, state.config.theme_mode);

    let mut before_out: Option<egui::FullOutput> = None;
    for frame_idx in 0..3 {
        let mut raw = make_raw_input(width, height, (frame_idx + 1) as f64 * 0.016);
        raw.events.push(egui::Event::PointerMoved(pointer_pos));
        let out = ctx.run(raw, |ctx| {
            ui::show(ctx, state);
        });
        before_out = Some(out);
    }

    let mut after_out: Option<egui::FullOutput> = None;
    for frame_idx in 3..8 {
        let mut raw = make_raw_input(width, height, (frame_idx + 1) as f64 * 0.016);
        raw.events.push(egui::Event::PointerMoved(pointer_pos));
        if frame_idx == 3 {
            raw.events.push(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, scroll_delta_y),
                modifiers: egui::Modifiers::NONE,
            });
        }
        let out = ctx.run(raw, |ctx| {
            ui::show(ctx, state);
        });
        after_out = Some(out);
    }

    (
        before_out.expect("before scroll output"),
        after_out.expect("after scroll output"),
    )
}

/// Render an `AppState` headlessly after performing a synthetic primary mouse click at `click_pos`,
/// useful for verifying open popups such as topbar `ComboBox` dropdown menus without any window.
#[cfg(test)]
pub fn render_state_with_click_to_image(
    state: &mut AppState,
    width: u32,
    height: u32,
    click_pos: egui::Pos2,
) -> (RgbaImage, egui::FullOutput) {
    let ctx = egui::Context::default();
    setup_fonts(&ctx);
    apply_theme(&ctx, state.config.theme_mode);

    let mut textures: HashMap<egui::TextureId, RgbaImage> = HashMap::new();
    let mut last_output: Option<egui::FullOutput> = None;

    // Run frames 0..=6: click on frames 2-3, then settle popup fade-in animation to 100% opacity
    // (staying under egui's ~0.5s hover tooltip delay so the opened popup isn't covered by tooltips).
    let frame_times = [0.016, 0.032, 0.048, 0.064, 0.140, 0.260, 0.340];
    for (frame_idx, &t) in frame_times.iter().enumerate() {
        let mut raw = make_raw_input(width, height, t);
        match frame_idx {
            2 => {
                raw.events.push(egui::Event::PointerMoved(click_pos));
                raw.events.push(egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            3 => {
                raw.events.push(egui::Event::PointerMoved(click_pos));
                raw.events.push(egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            4..=6 => {
                raw.events.push(egui::Event::PointerMoved(click_pos));
            }
            _ => {}
        }
        let out = ctx.run(raw, |ctx| {
            ui::show(ctx, state);
        });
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
    winfix_settings.settings_tab = crate::state::SettingsTab::Game;
    winfix_settings.overlay_enabled = true;
    winfix_settings.dat_snapshot = None;
    winfix_settings.detected_config_dirs.clear();
    winfix_settings.detected_game_dirs.clear();
    winfix_settings.characters.clear();
    winfix_settings.dat_diagnostics.clear();
    winfix_settings.dat_mapped_skill_count = 0;
    winfix_settings.dat_status_summary = "未检测到角色配置目录".to_string();
    winfix_settings.dat_load_error = None;
    winfix_settings.sync_detected_path_inputs();
    winfix_settings.scroll_to_ffxiv_paths = true;

    let mut winfix2_settings = AppState::audit_settings_state(false);
    winfix2_settings.settings_tab = crate::state::SettingsTab::Game;
    winfix2_settings.overlay_enabled = true;
    winfix2_settings.config.ffxiv_config_dir_override = None;
    winfix2_settings.config.ffxiv_game_dir_override = None;
    let sample_cfg_root = PathBuf::from(
        r"D:\WeGameApps\最终幻想XIV\game\My Games\FINAL FANTASY XIV - A Realm Reborn",
    );
    winfix2_settings.active_config_dir = Some(sample_cfg_root.clone());
    winfix2_settings.detected_config_dirs = vec![ffprofile::LocatedPath {
        path: sample_cfg_root.clone(),
        source: ffprofile::LocationSource::RunningProcess,
    }];
    winfix2_settings.detected_game_dirs = vec![ffprofile::LocatedPath {
        path: PathBuf::from(r"D:\WeGameApps\最终幻想XIV"),
        source: ffprofile::LocationSource::RunningProcess,
    }];
    winfix2_settings.characters = vec![
        ffprofile::CharacterDir {
            id: "FFXIV_CHR0040000001".to_string(),
            path: sample_cfg_root.join("FFXIV_CHR0040000001"),
            modified: Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_798_218_600)),
        },
        ffprofile::CharacterDir {
            id: "FFXIV_CHR0040000002".to_string(),
            path: sample_cfg_root.join("FFXIV_CHR0040000002"),
            modified: Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_797_850_000)),
        },
    ];
    winfix2_settings.active_character_id = Some("FFXIV_CHR0040000001".to_string());
    winfix2_settings.sync_detected_path_inputs();
    winfix2_settings.dat_status_summary =
        "已加载 角色 1 (…00001) · 裁衣匠 已映射 31 技能 · 1626×828".to_string();

    let mut live_robust = AppState::audit_live_state(false, false);
    live_robust.overlay_enabled = true;
    live_robust.live.condition = craft_sim::CraftCondition::Robust;
    if let Some(first_rec) = live_robust.live.recommendations.first_mut() {
        first_rec.reason_tag = "强韧省耐 · 下工次必结实".to_string();
    }
    if let Some(last_pt) = live_robust.live_points.last_mut() {
        last_pt.condition = craft_sim::CraftCondition::Robust;
    }

    let mut ui_cases: Vec<(&str, AppState, u32, u32)> = vec![
        ("ui-verify-live-light.png", live_light, 1180, 820),
        ("ui-verify-live-dark.png", live_dark, 1180, 820),
        ("ui-verify-robust-light.png", live_robust, 1180, 820),
        ("ui-verify-idle-light.png", idle_light, 1180, 820),
        ("ui-verify-override-light.png", override_light, 1180, 820),
        ("ui-verify-history-light.png", history_light, 1180, 820),
        ("ui-verify-settings-light.png", settings_light, 1180, 1280),
        ("ui-verify-sim-history-light.png", sim_history, 1180, 820),
        ("ui-winfix-home-nodat.png", home_nodat, 1180, 820),
        ("ui-winfix-settings.png", winfix_settings, 1180, 960),
        ("winfix2-settings-merged.png", winfix2_settings, 1180, 960),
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

    let overlay_path = out_dir.join("winfix2-debug-overlay-merged.png");
    render_winfix2_debug_overlay_png(&overlay_path)?;
    written.push(overlay_path);

    let hud_wrap_path = out_dir.join("winfix3-hud-wrap.png");
    render_winfix3_hud_wrap_png(&hud_wrap_path)?;
    written.push(hud_wrap_path);

    let fullscreen_tip_path = out_dir.join("winfix3-fullscreen-tip.png");
    render_winfix3_fullscreen_tip_png(&fullscreen_tip_path)?;
    written.push(fullscreen_tip_path);

    let refactor_duty_path = out_dir.join("refactor-duty-overlay.png");
    render_refactor_duty_overlay_png(&refactor_duty_path)?;
    written.push(refactor_duty_path);

    let refactor_suspended_path = out_dir.join("refactor-suspended-ui.png");
    render_refactor_suspended_ui_png(&refactor_suspended_path)?;
    written.push(refactor_suspended_path);

    let refactor_suspended_dark_path = out_dir.join("refactor-suspended-ui-dark.png");
    render_suspended_ui_png(&refactor_suspended_dark_path, true)?;
    written.push(refactor_suspended_dark_path);

    let fix821_clean_path = out_dir.join("fix821-overlay-clean.png");
    let fix821_debug_path = out_dir.join("fix821-overlay-debug.png");
    render_fix821_overlay_comparison_pair(&fix821_clean_path, &fix821_debug_path)?;
    written.push(fix821_clean_path);
    written.push(fix821_debug_path);

    let fix825_written = render_fix825_qa_suite(out_dir)?;
    written.extend(fix825_written);

    let gearset_written = render_gearset_mainhand_audit_suite(out_dir)?;
    written.extend(gearset_written);

    Ok(written)
}

/// Headless QA suite for `icexiv/icexiv-craft#1` (`GEARSET.DAT` MainHand auto-detection &
/// Good multiplier display across Light and Dark themes).
pub fn render_gearset_mainhand_audit_suite(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    for (theme_slug, dark) in [("light", false), ("dark", true)] {
        // 1. Auto-detected 1.75× (Cosmic Stage 17 WVR `超空间缝针`, real weapon icon prefetched)
        let mut s_175 = AppState::audit_live_state(dark, false);
        s_175.overlay_enabled = true;
        s_175.auto_splendorous_jobs.clear();
        s_175.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        s_175.prefetch_visible_icons_blocking(std::time::Duration::from_secs(6));
        let (img_175, _) = render_state_to_image(&mut s_175, 1180, 820);
        let p_175 = out_dir.join(format!("gearset-auto-175-{theme_slug}.png"));
        img_175.save(&p_175).map_err(|e| e.to_string())?;
        written.push(p_175);

        // 2. Auto-detected 1.50× (Splendorous Stage 1 WVR `卓越缝针`, real weapon icon prefetched)
        let mut s_150 = AppState::audit_live_state(dark, false);
        s_150.overlay_enabled = false;
        s_150.auto_splendorous_jobs.clear();
        s_150.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 38_720, false, false);
        s_150.prefetch_visible_icons_blocking(std::time::Duration::from_secs(6));
        let (img_150, _) = render_state_to_image(&mut s_150, 1180, 820);
        let p_150 = out_dir.join(format!("gearset-auto-150-{theme_slug}.png"));
        img_150.save(&p_150).map_err(|e| e.to_string())?;
        written.push(p_150);

        // 3. Unsynced gearset (`has_unsaved_changes = true` -> explicit「套装未同步」)
        let mut s_unsynced = AppState::audit_live_state(dark, false);
        s_unsynced.overlay_enabled = false;
        s_unsynced.auto_splendorous_jobs.clear();
        s_unsynced
            .config
            .active_profile_mut()
            .splendorous_good_bonus = false;
        s_unsynced.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, true, false);
        s_unsynced.prefetch_visible_icons_blocking(std::time::Duration::from_secs(6));
        let (img_unsynced, _) = render_state_to_image(&mut s_unsynced, 1180, 820);
        let p_unsynced = out_dir.join(format!("gearset-unsynced-{theme_slug}.png"));
        img_unsynced.save(&p_unsynced).map_err(|e| e.to_string())?;
        written.push(p_unsynced);

        // 4. Manual override modal expanded (synced 1.75× weapon overridden to 1.50× in「修正」modal)
        let mut s_modal = AppState::audit_live_state(dark, false);
        s_modal.auto_splendorous_jobs.clear();
        s_modal.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        s_modal.update(crate::state::Message::EnterManualStatsOverride);
        s_modal.update(crate::state::Message::SetGoodMultiplierOverride(
            crate::config::GoodMultiplierOverride::Force150,
        ));
        s_modal.prefetch_visible_icons_blocking(std::time::Duration::from_secs(6));
        let (img_modal, _) = render_state_to_image(&mut s_modal, 1180, 820);
        let p_modal = out_dir.join(format!("gearset-override-modal-{theme_slug}.png"));
        img_modal.save(&p_modal).map_err(|e| e.to_string())?;
        written.push(p_modal);

        // 5. Manual override active on main card (saved 1.50× override over synced 1.75× weapon)
        s_modal.update(crate::state::Message::ApplyManualStatsEdit);
        let (img_active_ov, _) = render_state_to_image(&mut s_modal, 1180, 820);
        let p_active_ov = out_dir.join(format!("gearset-override-active-{theme_slug}.png"));
        img_active_ov
            .save(&p_active_ov)
            .map_err(|e| e.to_string())?;
        written.push(p_active_ov);

        // 6. Offline / no-icon fallback (empty offline ItemIconCache -> crisp minimal placeholder)
        let mut s_offline = AppState::audit_live_state(dark, false);
        s_offline.auto_splendorous_jobs.clear();
        s_offline.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        let empty_cache_dir = std::env::temp_dir().join(format!(
            "icexiv-audit-offline-icons-{}-{theme_slug}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&empty_cache_dir);
        s_offline.icon_cache = crate::icon_cache::ItemIconCache::with_dir(empty_cache_dir, false);
        let (img_offline, _) = render_state_to_image(&mut s_offline, 1180, 820);
        let p_offline = out_dir.join(format!("gearset-offline-noicon-{theme_slug}.png"));
        img_offline.save(&p_offline).map_err(|e| e.to_string())?;
        written.push(p_offline);

        // 7. Mid-craft Good-orb numerical fallback (`局内检测` + `1.75×`, no synced GEARSET.DAT)
        let mut s_incraft = AppState::audit_live_state(dark, false);
        s_incraft.overlay_enabled = false;
        if let Some(ref mut snap) = s_incraft.dat_snapshot {
            snap.gearset = None;
        }
        s_incraft
            .auto_splendorous_jobs
            .insert(craft_sim::DoHJob::Wvr);
        s_incraft.prefetch_visible_icons_blocking(std::time::Duration::from_secs(6));
        let (img_incraft, _) = render_state_to_image(&mut s_incraft, 1180, 820);
        let p_incraft = out_dir.join(format!("gearset-incraft-fallback-{theme_slug}.png"));
        img_incraft.save(&p_incraft).map_err(|e| e.to_string())?;
        written.push(p_incraft);
    }

    Ok(written)
}

/// Headless render of Debug Overlay (`1626×828` Windows 11 windowed client frame) verifying:
/// - `Synthesis` live-followed box after in-game drag + Normal HQ ROIs
/// - `Character` outer frame + 作业精度/加工精度/制作力/CP条/状态页角标 ROIs
/// - `_ParameterWidget` outer frame + CP条/CP数值 ROIs
/// - `_Exp` outer frame + 职业/等级 ROI
/// - Expert Copilot HUD Card on TopRight
fn render_winfix2_debug_overlay_png(out_path: &Path) -> Result<(), String> {
    let mk_entry = |name: &str, x_pct: f32, y_pct: f32, w: u16, h: u16, scale: f32| {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&icexiv_data::dat::addon::addon_name_crc(name).to_le_bytes());
        b[4..8].copy_from_slice(&x_pct.to_le_bytes());
        b[8..12].copy_from_slice(&y_pct.to_le_bytes());
        b[12..16].copy_from_slice(&scale.to_le_bytes());
        b[16..20].copy_from_slice(&0u32.to_le_bytes());
        b[20..22].copy_from_slice(&w.to_le_bytes());
        b[22..24].copy_from_slice(&h.to_le_bytes());
        b[24] = icexiv_data::dat::AddonAnchor::Center as u8;
        b[25] = 0;
        b[27] = 255;
        b
    };
    let entries = [
        mk_entry("Synthesis", 50.0, 42.0, 476, 379, 1.0),
        mk_entry("Character", 22.0, 46.0, 736, 622, 0.85),
        mk_entry("_ParameterWidget", 50.0, 86.0, 512, 44, 1.0),
        mk_entry("_Exp", 50.0, 95.0, 486, 44, 1.0),
    ];
    let mut raw_addon = vec![0u8; 0x70];
    raw_addon[16..20].copy_from_slice(b"ADDN");
    raw_addon[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for eb in &entries {
        raw_addon.extend_from_slice(eb);
    }
    raw_addon.extend_from_slice(&16u32.to_le_bytes());
    raw_addon.extend_from_slice(&1u32.to_le_bytes());
    raw_addon.extend_from_slice(&2u16.to_le_bytes());
    raw_addon.extend_from_slice(&4u16.to_le_bytes());
    raw_addon.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..4 {
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
    }
    let addon = icexiv_data::dat::AddonData::parse(&raw_addon).map_err(|e| e.to_string())?;
    let cfg = icexiv_data::dat::FfxivCfg {
        screen_width: 1626,
        screen_height: 828,
        ..Default::default()
    };
    let snap = ffprofile::FfxivProfileSnapshot {
        config_dir: PathBuf::from("mock"),
        character_dir: PathBuf::from("mock/FFXIV_CHR_WINFIX2"),
        character_id: "FFXIV_CHR_WINFIX2".to_string(),
        cfg,
        addon,
        hotbar: icexiv_data::dat::HotbarData::default(),
        common: icexiv_data::dat::CommonDat::default(),
        keybind: icexiv_data::dat::KeybindData::default(),
        control_mode: ffprofile::ControlMode::KeyboardMouse,
        control0: None,
        control1: None,
        gearset: None,
        file_timestamps: Default::default(),
        loaded_at: std::time::SystemTime::now(),
    };

    let mut state = AppState::audit_live_state(false, false);
    state.config.overlay_anchor = crate::config::OverlayAnchor::TopRight;
    state.config.overlay_preset = crate::config::OverlayPresetMode::Debug;
    state.config.overlay_layers =
        crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Debug);
    state.dat_snapshot = Some(snap);
    state.live.frame_size = Some((1626, 828));
    state.live.recipe_id = Some(38124);
    state.live.recipe_name = "统一规格的强化绳索".to_string();
    state.live.recipe_category = crate::state::RecipeCategory::Cosmic;
    state.live.step = 21;
    state.live.progress = vision::ValuePair::new(2430, 4500);
    state.live.quality = vision::ValuePair::new(10500, 10500);
    state.live.target_quality = 10500;
    state.live.durability = vision::ValuePair::new(30, 80);
    state.live.cp = vision::ValuePair::new(210, 664);
    state.live.synthesis_window_rect = Some(ffprofile::PixelRect::new(695.0, 225.0, 476.0, 379.0));
    state.live.synthesis_relocation_offset = (120.0, 65.0);
    state.live.character_panel_open = true;
    state.live.synthesis_rois = vision::SynthesisWindowRois::default().with_normal_hq_offset();
    state.live.last_observation = Some(vision::SynthesisObservation {
        window_open: true,
        step: Some(21),
        durability: Some(vision::ValuePair::new(30, 80)),
        progress: Some(vision::ValuePair::new(2430, 4500)),
        quality: Some(vision::ValuePair::new(10500, 10500)),
        cp: Some(vision::ValuePair::new(210, 664)),
        condition: Some(craft_sim::CraftCondition::Normal),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.98,
    });
    state.live.last_exp_bar = Some(vision::ExpBarReading {
        job: Some(craft_sim::DoHJob::Wvr),
        level: Some(100),
        job_score: 0.97,
        level_confidence: 0.96,
        ..Default::default()
    });

    let scene = state.build_live_overlay_scene();
    let renderer = match crate::theme::overlay_cjk_font_bytes() {
        Some(bytes) => overlay::OverlayRenderer::with_font_bytes(bytes),
        None => overlay::OverlayRenderer::new_with_system_fonts(),
    };
    let viewport = overlay::OverlayViewport::for_offline_preview(1626, 828, 1626, 828);
    let rendered =
        renderer.render_to_size(&scene, overlay::LayerMask::all(), &viewport, (1626, 828));

    // Composite premultiplied RGBA overlay onto a dark game-like backdrop so every stroke & label is crisp.
    let mut canvas = RgbaImage::from_pixel(1626, 828, image::Rgba([22, 27, 36, 255]));
    for y in 0..828u32 {
        for x in 0..1626u32 {
            let idx = ((y * 1626 + x) * 4) as usize;
            let sr = rendered.rgba_premul[idx] as f32;
            let sg = rendered.rgba_premul[idx + 1] as f32;
            let sb = rendered.rgba_premul[idx + 2] as f32;
            let sa = rendered.rgba_premul[idx + 3] as f32 / 255.0;
            let bg = canvas.get_pixel(x, y).0;
            let inv = 1.0 - sa;
            let or = (sr + bg[0] as f32 * inv).clamp(0.0, 255.0) as u8;
            let og = (sg + bg[1] as f32 * inv).clamp(0.0, 255.0) as u8;
            let ob = (sb + bg[2] as f32 * inv).clamp(0.0, 255.0) as u8;
            canvas.put_pixel(x, y, image::Rgba([or, og, ob, 255]));
        }
    }
    canvas.save(out_path).map_err(|e| e.to_string())
}

/// Headless render (`1440×820`) verifying Winfix-3 items #3 & #5 together:
/// - TopRight: compact HUD card with long estimate line (`满品100% · 均品10500 · 完工100% · CP+0 耐-5 · 剩14步`)
///   cleanly on 1 line (zero orphan「步」wrap or bottom border collision)
/// - TopLeft: full HUD card with the exact same long estimate line + sparkline
/// - Center/Bottom: Debug Overlay with Synthesis open, `_ParameterWidget`/`_Exp` persistent HUD visible,
///   and unopened `Character`/`RecipeNote`/`WKSRecipeNotebook` completely hidden (clutter-free!)
pub fn render_winfix3_hud_wrap_png(out_path: &Path) -> Result<(), String> {
    let mk_entry = |name: &str, x_pct: f32, y_pct: f32, w: u16, h: u16, scale: f32| {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&icexiv_data::dat::addon::addon_name_crc(name).to_le_bytes());
        b[4..8].copy_from_slice(&x_pct.to_le_bytes());
        b[8..12].copy_from_slice(&y_pct.to_le_bytes());
        b[12..16].copy_from_slice(&scale.to_le_bytes());
        b[16..20].copy_from_slice(&0u32.to_le_bytes());
        b[20..22].copy_from_slice(&w.to_le_bytes());
        b[22..24].copy_from_slice(&h.to_le_bytes());
        b[24] = icexiv_data::dat::AddonAnchor::Center as u8;
        b[25] = 0;
        b[27] = 255;
        b
    };
    let entries = [
        mk_entry("Synthesis", 50.0, 44.0, 476, 379, 1.0),
        mk_entry("Character", 35.0, 46.0, 736, 622, 0.9),
        mk_entry("RecipeNote", 50.0, 48.0, 680, 560, 1.0),
        mk_entry("WKSRecipeNotebook", 50.0, 50.0, 660, 540, 1.0),
        mk_entry("_ParameterWidget", 56.0, 86.0, 512, 44, 1.0),
        mk_entry("_Exp", 50.0, 95.0, 486, 44, 1.0),
    ];
    let mut raw_addon = vec![0u8; 0x70];
    raw_addon[16..20].copy_from_slice(b"ADDN");
    raw_addon[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for eb in &entries {
        raw_addon.extend_from_slice(eb);
    }
    raw_addon.extend_from_slice(&16u32.to_le_bytes());
    raw_addon.extend_from_slice(&1u32.to_le_bytes());
    raw_addon.extend_from_slice(&2u16.to_le_bytes());
    raw_addon.extend_from_slice(&4u16.to_le_bytes());
    raw_addon.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..4 {
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
    }
    let addon = icexiv_data::dat::AddonData::parse(&raw_addon).map_err(|e| e.to_string())?;
    let cfg = icexiv_data::dat::FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\nScreenMode\t2\n")
        .map_err(|e| e.to_string())?;
    let snap = ffprofile::FfxivProfileSnapshot {
        config_dir: PathBuf::from("mock"),
        character_dir: PathBuf::from("mock/FFXIV_CHR_WINFIX3"),
        character_id: "FFXIV_CHR_WINFIX3".to_string(),
        cfg,
        addon,
        hotbar: icexiv_data::dat::HotbarData::default(),
        common: icexiv_data::dat::CommonDat::default(),
        keybind: icexiv_data::dat::KeybindData::default(),
        control_mode: ffprofile::ControlMode::KeyboardMouse,
        control0: None,
        control1: None,
        gearset: None,
        file_timestamps: Default::default(),
        loaded_at: std::time::SystemTime::now(),
    };

    let make_hud_state = |compact: bool, anchor: OverlayAnchor| {
        let mut s = AppState::audit_live_state(false, false);
        s.config.overlay_anchor = anchor;
        s.config.overlay_preset = crate::config::OverlayPresetMode::Debug;
        s.config.overlay_layers =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Debug);
        s.config.overlay_compact_mode = compact;
        s.config.overlay_show_sparkline = !compact;
        s.dat_snapshot = Some(snap.clone());
        s.live.frame_size = Some((1440, 820));
        s.live.recipe_name = "统一规格的强化绳索 等 3 个同参配方".to_string();
        s.live.step = 6;
        s.live.progress = vision::ValuePair::new(0, 4500);
        s.live.quality = vision::ValuePair::new(903, 10500);
        s.live.target_quality = 10500;
        s.live.durability = vision::ValuePair::new(60, 80);
        s.live.cp = vision::ValuePair::new(564, 664);
        s.live.expected_remaining_steps = Some(14.0);
        s.live.in_deterministic_kill_zone = false;
        s.live.character_panel_open = false;
        s.live.synthesis_window_rect = Some(ffprofile::PixelRect::new(482.0, 171.0, 476.0, 379.0));
        s.live.synthesis_relocation_offset = (0.0, 0.0);
        s.live.synthesis_rois = vision::SynthesisWindowRois::default().with_normal_hq_offset();
        s.live.last_observation = Some(vision::SynthesisObservation {
            window_open: true,
            step: Some(6),
            durability: Some(vision::ValuePair::new(60, 80)),
            progress: Some(vision::ValuePair::new(0, 4500)),
            quality: Some(vision::ValuePair::new(903, 10500)),
            cp: Some(vision::ValuePair::new(564, 664)),
            condition: Some(craft_sim::CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.98,
        });
        s.live.last_exp_bar = Some(vision::ExpBarReading {
            job: Some(craft_sim::DoHJob::Wvr),
            level: Some(100),
            job_score: 0.97,
            level_confidence: 0.96,
            ..Default::default()
        });
        if let Some(top1) = s.live.recommendations.first_mut() {
            top1.name_cn = "高速制作".to_string();
            top1.keybind = Some("Mouse4".to_string());
            top1.reason_tag = "稳健推进".to_string();
            top1.expected_quality = 10500;
            top1.win_prob = 1.0;
            top1.completion_prob = 1.0;
            top1.delta_cp = 0;
            top1.delta_durability = -5;
        }
        s
    };

    let compact_state = make_hud_state(true, OverlayAnchor::TopRight);
    let full_state = make_hud_state(false, OverlayAnchor::TopLeft);

    // Combine Debug Overlay (with unopened Character/RecipeNote/WKS hidden) + compact HUD (TopRight) + full HUD (TopLeft)
    let mut scene = compact_state.build_live_overlay_scene();
    scene.extend_from(build_expert_copilot_scene(
        &full_state.build_overlay_hud_snapshot(),
    ));

    let renderer = match overlay_cjk_font_bytes() {
        Some(bytes) => overlay::OverlayRenderer::with_font_bytes(bytes),
        None => overlay::OverlayRenderer::new_with_system_fonts(),
    };
    let viewport = overlay::OverlayViewport::for_offline_preview(1440, 820, 1440, 820);
    let rendered =
        renderer.render_to_size(&scene, overlay::LayerMask::all(), &viewport, (1440, 820));

    let mut canvas = RgbaImage::from_pixel(1440, 820, image::Rgba([22, 27, 36, 255]));
    for y in 0..820u32 {
        for x in 0..1440u32 {
            let idx = ((y * 1440 + x) * 4) as usize;
            let sr = rendered.rgba_premul[idx] as f32;
            let sg = rendered.rgba_premul[idx + 1] as f32;
            let sb = rendered.rgba_premul[idx + 2] as f32;
            let sa = rendered.rgba_premul[idx + 3] as f32 / 255.0;
            let bg = canvas.get_pixel(x, y).0;
            let inv = 1.0 - sa;
            canvas.put_pixel(
                x,
                y,
                image::Rgba([
                    (sr + bg[0] as f32 * inv).clamp(0.0, 255.0) as u8,
                    (sg + bg[1] as f32 * inv).clamp(0.0, 255.0) as u8,
                    (sb + bg[2] as f32 * inv).clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    canvas.save(out_path).map_err(|e| e.to_string())
}

/// Headless side-by-side render (`2200×900`) verifying Winfix-3 item #4 (`ScreenMode=1` exclusive fullscreen;
/// in `FFXIV.cfg`, `0`=普通窗口, `1`=全屏模式/独占全屏, `2`=窗口全屏模式/无边框):
/// - Left: Homepage idle area showing the friendly yellow exclusive-fullscreen guidance banner
/// - Right: Settings Tab 2「游戏与目录」showing the exclusive-fullscreen banner + updated capture card note
pub fn render_winfix3_fullscreen_tip_png(out_path: &Path) -> Result<(), String> {
    let cfg = icexiv_data::dat::FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\nScreenMode\t1\n")
        .map_err(|e| e.to_string())?;
    let snap = ffprofile::FfxivProfileSnapshot {
        config_dir: PathBuf::from("mock"),
        character_dir: PathBuf::from("mock/FFXIV_CHR_SCREENMODE1"),
        character_id: "FFXIV_CHR_SCREENMODE1".to_string(),
        cfg,
        addon: icexiv_data::dat::AddonData::default(),
        hotbar: icexiv_data::dat::HotbarData::default(),
        common: icexiv_data::dat::CommonDat::default(),
        keybind: icexiv_data::dat::KeybindData::default(),
        control_mode: ffprofile::ControlMode::KeyboardMouse,
        control0: None,
        control1: None,
        gearset: None,
        file_timestamps: Default::default(),
        loaded_at: std::time::SystemTime::now(),
    };

    let mut home_idle = AppState::audit_live_idle_state(false);
    home_idle.dat_snapshot = Some(snap.clone());
    home_idle.dat_status_summary = "已加载".to_string();
    home_idle.live.window_connected = false;
    home_idle.live.monitoring = true;

    let mut settings_game = AppState::audit_settings_state(false);
    settings_game.settings_tab = SettingsTab::Game;
    settings_game.dat_snapshot = Some(snap);
    settings_game.dat_status_summary = "已加载".to_string();

    let panel_w = 1080u32;
    let panel_h = 900u32;
    let (left_img, _) = render_state_to_image(&mut home_idle, panel_w, panel_h);
    let (right_img, _) = render_state_to_image(&mut settings_game, panel_w, panel_h);

    let gap = 20u32;
    let total_w = panel_w * 2 + gap;
    let mut composite = RgbaImage::from_pixel(total_w, panel_h, image::Rgba([226, 232, 240, 255]));
    for y in 0..panel_h {
        for x in 0..panel_w {
            composite.put_pixel(x, y, *left_img.get_pixel(x, y));
            composite.put_pixel(panel_w + gap + x, y, *right_img.get_pixel(x, y));
        }
    }
    composite.save(out_path).map_err(|e| e.to_string())
}

/// Headless render (`1440×820`) verifying:
/// - Dual-slot `_ActionContents` debug box + exact ULD left/right button boxes (`y=26..74` in 180×120)
/// - Recommended `StellarSteadyHand` highlighting left slot (Duty Action 1) with friendly `特殊1` label
/// - Compact HUD card (`424px`, TopRight) and full HUD card (`424px`, TopLeft) with single-line estimate across Linux/Windows/macOS CJK fonts
pub fn render_refactor_duty_overlay_png(out_path: &Path) -> Result<(), String> {
    let mk_entry = |name: &str, x_pct: f32, y_pct: f32, w: u16, h: u16, scale: f32| {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&icexiv_data::dat::addon::addon_name_crc(name).to_le_bytes());
        b[4..8].copy_from_slice(&x_pct.to_le_bytes());
        b[8..12].copy_from_slice(&y_pct.to_le_bytes());
        b[12..16].copy_from_slice(&scale.to_le_bytes());
        b[16..20].copy_from_slice(&0u32.to_le_bytes());
        b[20..22].copy_from_slice(&w.to_le_bytes());
        b[22..24].copy_from_slice(&h.to_le_bytes());
        b[24] = icexiv_data::dat::AddonAnchor::Center as u8;
        b[25] = 3;
        b[27] = 255;
        b
    };
    let entries = [
        mk_entry("Synthesis", 50.0, 38.0, 476, 379, 1.0),
        mk_entry("_ActionContents", 50.0, 74.0, 180, 120, 1.3),
        mk_entry("_ParameterWidget", 50.0, 88.0, 512, 44, 1.0),
        mk_entry("_Exp", 50.0, 96.0, 486, 44, 1.0),
    ];
    let mut raw_addon = vec![0u8; 0x70];
    raw_addon[16..20].copy_from_slice(b"ADDN");
    raw_addon[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for eb in &entries {
        raw_addon.extend_from_slice(eb);
    }
    raw_addon.extend_from_slice(&16u32.to_le_bytes());
    raw_addon.extend_from_slice(&1u32.to_le_bytes());
    raw_addon.extend_from_slice(&2u16.to_le_bytes());
    raw_addon.extend_from_slice(&4u16.to_le_bytes());
    raw_addon.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..4 {
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
    }
    let addon = icexiv_data::dat::AddonData::parse(&raw_addon).map_err(|e| e.to_string())?;
    let cfg = icexiv_data::dat::FfxivCfg {
        screen_width: 1440,
        screen_height: 820,
        ..Default::default()
    };
    let snap = ffprofile::FfxivProfileSnapshot {
        config_dir: PathBuf::from("mock"),
        character_dir: PathBuf::from("mock/SYNTHETIC_DUTY"),
        character_id: "SYNTHETIC_DUTY".to_string(),
        cfg,
        addon,
        hotbar: icexiv_data::dat::HotbarData::default(),
        common: icexiv_data::dat::CommonDat::default(),
        keybind: icexiv_data::dat::KeybindData::default(),
        control_mode: ffprofile::ControlMode::KeyboardMouse,
        control0: None,
        control1: None,
        gearset: None,
        file_timestamps: Default::default(),
        loaded_at: std::time::SystemTime::now(),
    };
    let proj = ffprofile::AddonGeometryProjector::new(
        &snap.addon,
        &snap.cfg,
        (1440, 820),
        ffprofile::GeometryCalibration::default(),
    );
    let duty_slot_0 = proj
        .project_duty_action_slot(ffprofile::DutyActionLayoutMode::Dual, 0)
        .expect("dual slot 0");

    let make_hud_state = |compact: bool, anchor: OverlayAnchor| {
        let mut s = AppState::audit_live_state(false, false);
        s.config.overlay_anchor = anchor;
        s.config.overlay_preset = crate::config::OverlayPresetMode::Debug;
        s.config.overlay_layers =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Debug);
        s.config.overlay_compact_mode = compact;
        s.dat_snapshot = Some(snap.clone());
        s.live.frame_size = Some((1440, 820));
        s.live.recipe_id = Some(38124);
        s.live.recipe_name = "统一规格的强化纤维".to_string();
        s.live.recipe_category = crate::state::RecipeCategory::Cosmic;
        s.live.cosmic_steady_hand_charges = 1;
        s.live.cosmic_steady_hand_max_charges = 2;
        s.live.duty_action_layout_mode = ffprofile::DutyActionLayoutMode::Dual;
        s.live.step = 9;
        s.live.progress = vision::ValuePair::new(5400, 12300);
        s.live.quality = vision::ValuePair::new(1650, 2500);
        s.live.target_quality = 2500;
        s.live.durability = vision::ValuePair::new(40, 60);
        s.live.cp = vision::ValuePair::new(480, 664);
        s.live.synthesis_window_rect = Some(ffprofile::PixelRect::new(482.0, 122.0, 476.0, 379.0));
        s.live.synthesis_rois = vision::SynthesisWindowRois::default().with_normal_hq_offset();
        s.live.last_observation = Some(vision::SynthesisObservation {
            window_open: true,
            step: Some(9),
            durability: Some(vision::ValuePair::new(40, 60)),
            progress: Some(vision::ValuePair::new(5400, 12300)),
            quality: Some(vision::ValuePair::new(1650, 2500)),
            cp: Some(vision::ValuePair::new(480, 664)),
            condition: Some(craft_sim::CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.98,
        });
        s.live.last_exp_bar = Some(vision::ExpBarReading {
            job: Some(craft_sim::DoHJob::Wvr),
            level: Some(100),
            job_score: 0.97,
            level_confidence: 0.96,
            ..Default::default()
        });
        if let Some(top1) = s.live.recommendations.first_mut() {
            top1.action = craft_sim::ExpertAction::StellarSteadyHand;
            top1.name_cn = "宇宙稳手".to_string();
            top1.keybind = Some("特殊1".to_string());
            top1.hotbar_slot_rect = Some(duty_slot_0);
            top1.missing_from_hotbar = false;
            top1.reason_tag = "稳手必中".to_string();
            top1.expected_quality = 10500;
            top1.win_prob = 1.0;
            top1.completion_prob = 1.0;
            top1.delta_cp = 0;
            top1.delta_durability = -5;
        }
        s
    };

    let compact_state = make_hud_state(true, OverlayAnchor::TopRight);
    let full_state = make_hud_state(false, OverlayAnchor::TopLeft);

    let mut scene = compact_state.build_live_overlay_scene();
    scene.extend_from(build_expert_copilot_scene(
        &full_state.build_overlay_hud_snapshot(),
    ));

    let renderer = match overlay_cjk_font_bytes() {
        Some(bytes) => overlay::OverlayRenderer::with_font_bytes(bytes),
        None => overlay::OverlayRenderer::new_with_system_fonts(),
    };
    let viewport = overlay::OverlayViewport::for_offline_preview(1440, 820, 1440, 820);
    let rendered =
        renderer.render_to_size(&scene, overlay::LayerMask::all(), &viewport, (1440, 820));

    let mut canvas = RgbaImage::from_pixel(1440, 820, image::Rgba([22, 27, 36, 255]));
    for y in 0..820u32 {
        for x in 0..1440u32 {
            let idx = ((y * 1440 + x) * 4) as usize;
            let sr = rendered.rgba_premul[idx] as f32;
            let sg = rendered.rgba_premul[idx + 1] as f32;
            let sb = rendered.rgba_premul[idx + 2] as f32;
            let sa = rendered.rgba_premul[idx + 3] as f32 / 255.0;
            let bg = canvas.get_pixel(x, y).0;
            let inv = 1.0 - sa;
            canvas.put_pixel(
                x,
                y,
                image::Rgba([
                    (sr + bg[0] as f32 * inv).clamp(0.0, 255.0) as u8,
                    (sg + bg[1] as f32 * inv).clamp(0.0, 255.0) as u8,
                    (sb + bg[2] as f32 * inv).clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    canvas.save(out_path).map_err(|e| e.to_string())
}

/// Headless render (`1180×820`) verifying `SessionPhase::Suspended` consistency between
/// sidebar bottom unified live card (full preserved craft telemetry with amber dot + `挂起` pill),
/// top status badge (`挂起中`), and sidebar「最近记录」top row (`统一规格的强化纤维 · 21步 · 制作中`).
pub fn render_refactor_suspended_ui_png(out_path: &Path) -> Result<(), String> {
    render_suspended_ui_png(out_path, false)
}

/// Theme-parameterized headless render (`1180×820`) of the `Suspended` UI state (light or dark).
pub fn render_suspended_ui_png(out_path: &Path, dark: bool) -> Result<(), String> {
    let mut state = AppState::audit_live_state(dark, false);
    if let Some(ref mut snap) = state.dat_snapshot {
        snap.cfg =
            icexiv_data::dat::FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\nScreenMode\t2\n")
                .unwrap_or_default();
    }
    state.live.monitoring = true;
    state.live.window_connected = true;
    state.live.session_phase = craft_session::SessionPhase::Suspended;
    state.live.is_crafting = false;
    state.live.recipe_identified = true;
    state.live.is_settling = false;
    state.live.terminal_outcome = None;
    state.live.recipe_id = Some(38124);
    state.live.item_icon_id =
        crate::icon_cache::resolve_recipe_icon_id(Some(38124), "统一规格的强化纤维");
    state.live.recipe_name = "统一规格的强化纤维".to_string();
    state.live.recipe_category = crate::state::RecipeCategory::Expert;
    state.live.cosmic_steady_hand_charges = 2;
    state.live.cosmic_steady_hand_max_charges = 2;
    state.live.step = 21;
    state.live.progress = vision::ValuePair::new(9200, 12300);
    state.live.quality = vision::ValuePair::new(2500, 2500);
    state.live.target_quality = 2500;
    state.live.durability = vision::ValuePair::new(30, 60);
    state.live.cp = vision::ValuePair::new(240, 664);
    state.live.active_buffs = vec![
        "内静 10".to_string(),
        "改革 2".to_string(),
        "掌握 4".to_string(),
    ];
    state.live.window_status_text = "制作挂起 · 等待制作窗恢复 (#21)".to_string();
    state.live.recommendations.clear();

    // Insert matching active `in_progress` row at the top of isolated `history_db`
    let now_s = telemetry::unix_now_secs();
    let new_sess = telemetry::NewHistorySession {
        id: "craft_suspended_audit_001".to_string(),
        report_uuid: None,
        started_at: now_s,
        recipe_id: Some(38124),
        recipe_name: "统一规格的强化纤维".to_string(),
        conditions_flag: craft_sim::STANDARD_CONDITIONS_FLAG,
        rlvl: 750,
        is_expert: false,
        is_collectable: false,
        splendorous_175: false,
        cosmic_steady_hand_charges: 2,
        material_miracle_charges: 0,
        initial_quality: 0,
        max_progress: 12300,
        max_quality: 2500,
        target_quality: None,
        max_durability: 60,
        goal_mode: telemetry::TelemetryGoalMode::StandardHq,
        collectible_thresholds: [2500, 2500, 2500],
        job_id: 13,
        job_level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 664,
        specialist: true,
        available_actions_mask: 0x3F_FFFF_FFFF,
        model_id: "craft-rl-v1".to_string(),
        model_abi: 5,
        model_sha256: "abcdef012345".to_string(),
        engine: "RL-SH".to_string(),
        solver_mode: telemetry::TelemetrySolverMode::RlPuct,
        solver_strategy: telemetry::TelemetrySolverStrategy::Auto,
        speed_pref: 0.5,
        budget_ms: crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS as u32,
        solver_threads: crate::runtime::DEFAULT_SOLVER_THREADS as u8,
        cpu_isa: crate::state::current_telemetry_cpu_isa(),
        app_version: state.identity.version.clone(),
        platform: telemetry::current_platform_slug(),
    };
    let _ = state.history_db.begin_session(&new_sess);
    let step21 = telemetry::HistoryStep {
        seq: 1,
        step: 21,
        dt: 42_000,
        condition: craft_sim::CraftCondition::Normal,
        progress: 9200,
        quality: 2500,
        durability: 30,
        cp: 240,
        buffs_mask: 0,
        physics_residual_ok: true,
        inferred_action: None,
        inferred_action_confidence: None,
        action_succeeded: None,
        is_terminal: false,
        terminal_inferred: false,
        mode: Some("auto".to_string()),
        speed_pref: Some(0.5),
        top3: Vec::new(),
        winrate: Some(0.98),
        root_u: Some(0.98),
        root_est_steps: Some(2.0),
        solve_ms: Some(19.6),
        solve_sims: Some(4260),
    };
    let _ = state.history_db.update_session_progress(
        &new_sess.id,
        &telemetry::HistoryProgressUpdate {
            steps: &[step21],
            final_progress: 9200,
            final_quality: 2500,
            total_steps: 21,
        },
    );
    state.refresh_history_cache();
    state.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));

    let (img, _) = render_state_to_image(&mut state, 1180, 820);
    img.save(out_path).map_err(|e| e.to_string())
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

/// Construct the shared rich scenario used for Clean vs Debug overlay verification & comparison renders
/// (`1600×900` frame):
/// - `Synthesis` open (`#1`, `进展 0/5622`, `品质 0/14204`, `耐久 35/35`, `高品质`)
/// - `Character` open with recognized 3-stats (`作业 5634`, `加工 5629`, `CP 764`)
/// - `_ParameterWidget` (`CP 664/664`)
/// - `_ActionContents` (`特殊1 · 1/2`)
/// - `_Exp` (`裁衣匠 Lv.100`)
/// - Visible hotbars (`_ActionBar`, `_ActionBar01`, `_ActionBar02`) with Top-1 skill highlight
/// - TopRight Recommendation HUD Card
pub fn build_fix821_overlay_comparison_state() -> AppState {
    let mk_entry = |name: &str,
                    x_pct: f32,
                    y_pct: f32,
                    w: u16,
                    h: u16,
                    scale: f32,
                    flags: u32,
                    visible: u8| {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&icexiv_data::dat::addon::addon_name_crc(name).to_le_bytes());
        b[4..8].copy_from_slice(&x_pct.to_le_bytes());
        b[8..12].copy_from_slice(&y_pct.to_le_bytes());
        b[12..16].copy_from_slice(&scale.to_le_bytes());
        b[16..20].copy_from_slice(&flags.to_le_bytes());
        b[20..22].copy_from_slice(&w.to_le_bytes());
        b[22..24].copy_from_slice(&h.to_le_bytes());
        b[24] = icexiv_data::dat::AddonAnchor::Center as u8;
        b[25] = visible;
        b[27] = 255;
        b
    };

    let entries = [
        mk_entry("Synthesis", 52.0, 29.0, 476, 379, 1.0, 0, 1),
        mk_entry("Character", 17.5, 44.0, 736, 622, 0.70, 0, 1),
        mk_entry("_ActionContents", 52.0, 58.0, 180, 120, 1.0, 0, 1),
        mk_entry("_ParameterWidget", 52.0, 71.0, 512, 44, 1.0, 0, 1),
        mk_entry("_ActionBar", 52.0, 81.0, 624, 72, 0.85, 0x0100, 1),
        mk_entry("_ActionBar01", 52.0, 88.5, 624, 72, 0.85, 0x0100, 1),
        mk_entry("_ActionBar02", 84.5, 74.0, 331, 121, 0.85, 0x0201, 1),
        mk_entry("_Exp", 52.0, 96.0, 486, 44, 1.0, 0, 1),
    ];

    let mut raw_addon = vec![0u8; 0x70];
    raw_addon[16..20].copy_from_slice(b"ADDN");
    raw_addon[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for eb in &entries {
        raw_addon.extend_from_slice(eb);
    }
    raw_addon.extend_from_slice(&16u32.to_le_bytes());
    raw_addon.extend_from_slice(&1u32.to_le_bytes());
    raw_addon.extend_from_slice(&2u16.to_le_bytes());
    raw_addon.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    raw_addon.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..entries.len() {
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
    }
    let addon = icexiv_data::dat::AddonData::parse(&raw_addon).expect("parse synthetic addon");
    let cfg = icexiv_data::dat::FfxivCfg {
        screen_width: 1600,
        screen_height: 900,
        ..Default::default()
    };
    let snap = ffprofile::FfxivProfileSnapshot {
        config_dir: PathBuf::from("mock"),
        character_dir: PathBuf::from("mock/FFXIV_CHR_FIX821"),
        character_id: "FFXIV_CHR_FIX821".to_string(),
        cfg,
        addon,
        hotbar: icexiv_data::dat::HotbarData::default(),
        common: icexiv_data::dat::CommonDat::default(),
        keybind: icexiv_data::dat::KeybindData::default(),
        control_mode: ffprofile::ControlMode::KeyboardMouse,
        control0: Some(ffprofile::ControlDat::with_hotbar_disp(0b111)),
        control1: None,
        gearset: None,
        file_timestamps: Default::default(),
        loaded_at: std::time::SystemTime::now(),
    };

    let proj = ffprofile::AddonGeometryProjector::new(
        &snap.addon,
        &snap.cfg,
        (1600, 900),
        ffprofile::GeometryCalibration::default(),
    );
    let syn_rect = proj.project_addon("Synthesis").expect("Synthesis rect");
    let hb0_slot2 = proj.project_hotbar_slot(0, 2).expect("HB1 slot 3 rect");
    let hb0_slot5 = proj.project_hotbar_slot(0, 5).expect("HB1 slot 6 rect");

    let mut state = AppState::audit_live_state(false, false);
    state.config.overlay_anchor = OverlayAnchor::TopRight;
    state.config.overlay_preset = crate::config::OverlayPresetMode::Debug;
    state.config.overlay_layers =
        crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Debug);
    state.config.overlay_margin_x = 20.0;
    state.config.overlay_margin_y = 20.0;
    state.config.overlay_compact_mode = false;
    state.config.overlay_show_sparkline = true;
    state.dat_snapshot = Some(snap);
    state.live.frame_size = Some((1600, 900));
    state.live.recipe_id = Some(38124);
    state.live.recipe_name = "统一规格的强化纤维".to_string();
    state.live.recipe_category = crate::state::RecipeCategory::Cosmic;
    state.live.cosmic_steady_hand_charges = 1;
    state.live.cosmic_steady_hand_max_charges = 2;
    state.live.duty_action_layout_mode = ffprofile::DutyActionLayoutMode::Dual;
    state.live.step = 1;
    state.live.progress = vision::ValuePair::new(0, 5622);
    state.live.quality = vision::ValuePair::new(0, 14204);
    state.live.target_quality = 14204;
    state.live.durability = vision::ValuePair::new(35, 35);
    state.live.cp = vision::ValuePair::new(664, 664);
    state.live.condition = craft_sim::CraftCondition::Good;
    state.live.synthesis_window_rect = Some(syn_rect);
    state.live.synthesis_relocation_offset = (0.0, 0.0);
    state.live.synthesis_rois = vision::SynthesisWindowRois::default().with_normal_hq_offset();
    state.live.character_panel_open = true;
    state.live.last_character_stats = Some(vision::CharacterStatsReading {
        window_open: true,
        craftsmanship: Some(5634),
        control: Some(5629),
        max_cp: Some(764),
        confidence: 0.98,
        relocation_offset: (0.0, 0.0),
        elapsed_ms: 4.2,
    });
    state.live.last_observation = Some(vision::SynthesisObservation {
        window_open: true,
        step: Some(1),
        durability: Some(vision::ValuePair::new(35, 35)),
        progress: Some(vision::ValuePair::new(0, 5622)),
        quality: Some(vision::ValuePair::new(0, 14204)),
        cp: Some(vision::ValuePair::new(664, 664)),
        condition: Some(craft_sim::CraftCondition::Good),
        crafter_level: Some(100),
        observed_buffs: None,
        confidence: 0.98,
    });
    state.live.last_exp_bar = Some(vision::ExpBarReading {
        job: Some(craft_sim::DoHJob::Wvr),
        level: Some(100),
        job_score: 0.97,
        level_confidence: 0.96,
        ..Default::default()
    });
    if let Some(top1) = state.live.recommendations.first_mut() {
        top1.action = craft_sim::ExpertAction::MuscleMemory;
        top1.name_cn = "坚信".to_string();
        top1.keybind = Some("3".to_string());
        top1.hotbar_slot_rect = Some(hb0_slot2);
        top1.missing_from_hotbar = false;
        top1.reason_tag = "起手高效推进".to_string();
        top1.expected_quality = 14204;
        top1.win_prob = 0.96;
        top1.completion_prob = 1.0;
        top1.delta_cp = -6;
        top1.delta_durability = -10;
    }
    if let Some(top2) = state.live.recommendations.get_mut(1) {
        top2.action = craft_sim::ExpertAction::Reflect;
        top2.name_cn = "闲静".to_string();
        top2.keybind = Some("6".to_string());
        top2.hotbar_slot_rect = Some(hb0_slot5);
        top2.missing_from_hotbar = false;
        top2.reason_tag = "起手内静".to_string();
    }
    state
}

fn draw_subtle_panel(canvas: &mut RgbaImage, rect: ffprofile::PixelRect) {
    let x0 = rect.x.round().max(0.0) as u32;
    let y0 = rect.y.round().max(0.0) as u32;
    let x1 = (rect.x + rect.width).round().min(canvas.width() as f32) as u32;
    let y1 = (rect.y + rect.height).round().min(canvas.height() as f32) as u32;
    let fill = [24u8, 29, 39, 255];
    for y in y0..y1 {
        for x in x0..x1 {
            canvas.put_pixel(x, y, image::Rgba(fill));
        }
    }
}

/// Strictly headless side-by-side comparison PNG generator for Clean vs Debug overlay modes:
/// - `clean_path`: Clean preset (`OverlayPresetMode::Clean`) — HUD card + recommended skill highlight + lightweight key recognition boxes & readings, zero outer frames/grids.
/// - `debug_path`: Debug preset (`OverlayPresetMode::Debug`) — exact same scene with all window outer frames, calibration header, auxiliary ROIs, and hotbar grids overlaid.
pub fn render_fix821_overlay_comparison_pair(
    clean_path: &Path,
    debug_path: &Path,
) -> Result<(), String> {
    let state = build_fix821_overlay_comparison_state();
    let scene = state.build_live_overlay_scene();
    let (w, h) = (1600u32, 900u32);
    let viewport = overlay::OverlayViewport::for_offline_preview(w, h, w, h);
    let renderer = match overlay_cjk_font_bytes() {
        Some(bytes) => overlay::OverlayRenderer::with_font_bytes(bytes),
        None => overlay::OverlayRenderer::new_with_system_fonts(),
    };

    let build_backdrop = || {
        let mut canvas = RgbaImage::from_pixel(w, h, image::Rgba([18, 22, 30, 255]));
        if let Some(ref snap) = state.dat_snapshot {
            let proj = ffprofile::AddonGeometryProjector::new(
                &snap.addon,
                &snap.cfg,
                (w, h),
                state.config.roi_calibration,
            );
            for name in [
                "Synthesis",
                "Character",
                "_ActionContents",
                "_ParameterWidget",
                "_ActionBar",
                "_ActionBar01",
                "_ActionBar02",
                "_Exp",
            ] {
                if let Some(r) = proj.project_addon(name) {
                    draw_subtle_panel(&mut canvas, r);
                }
            }
        }
        canvas
    };

    let render_with_preset =
        |preset: crate::config::OverlayPresetMode, out_path: &Path| -> Result<(), String> {
            let mask = crate::config::OverlayLayerFlags::from_preset(preset).to_mask();
            let rendered = renderer.render_to_size(&scene, mask, &viewport, (w, h));
            let mut canvas = build_backdrop();
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    let sr = rendered.rgba_premul[idx] as f32;
                    let sg = rendered.rgba_premul[idx + 1] as f32;
                    let sb = rendered.rgba_premul[idx + 2] as f32;
                    let sa = rendered.rgba_premul[idx + 3] as f32 / 255.0;
                    let bg = canvas.get_pixel(x, y).0;
                    let inv = 1.0 - sa;
                    canvas.put_pixel(
                        x,
                        y,
                        image::Rgba([
                            (sr + bg[0] as f32 * inv).clamp(0.0, 255.0) as u8,
                            (sg + bg[1] as f32 * inv).clamp(0.0, 255.0) as u8,
                            (sb + bg[2] as f32 * inv).clamp(0.0, 255.0) as u8,
                            255,
                        ]),
                    );
                }
            }
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            canvas.save(out_path).map_err(|e| e.to_string())
        };

    render_with_preset(crate::config::OverlayPresetMode::Clean, clean_path)?;
    render_with_preset(crate::config::OverlayPresetMode::Debug, debug_path)?;
    Ok(())
}

/// Strictly headless QA suite for Item 825 (compact horizontal HUD strip + auto-docking obstacle
/// avoidance + interactive Settings Virtual HUD Canvas):
/// 1) `fix825-hud-strip-docked-clean.png`
/// 2) `fix825-hud-strip-docked-bottom.png`
/// 3) `fix825-settings-virtual-canvas-light.png`
pub fn render_fix825_qa_suite(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let renderer = match overlay_cjk_font_bytes() {
        Some(bytes) => overlay::OverlayRenderer::with_font_bytes(bytes),
        None => overlay::OverlayRenderer::new_with_system_fonts(),
    };
    let (w, h) = (1600u32, 900u32);
    let viewport = overlay::OverlayViewport::for_offline_preview(w, h, w, h);

    let render_clean_overlay = |state: &AppState, out_path: &Path| -> Result<(), String> {
        let scene = state.build_live_overlay_scene();
        let mask =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Clean)
                .to_mask();
        let rendered = renderer.render_to_size(&scene, mask, &viewport, (w, h));

        let mut canvas = RgbaImage::from_pixel(w, h, image::Rgba([18, 22, 30, 255]));
        if let Some(ref snap) = state.dat_snapshot {
            let proj = ffprofile::AddonGeometryProjector::new(
                &snap.addon,
                &snap.cfg,
                (w, h),
                state.config.roi_calibration,
            );
            for name in [
                "_ParameterWidget",
                "_ActionBar",
                "_ActionBar01",
                "_ActionBar02",
                "_Exp",
            ] {
                if let Some(r) = proj.project_addon(name) {
                    draw_subtle_panel(&mut canvas, r);
                }
            }
            if let Some(syn_r) = state
                .live
                .synthesis_window_rect
                .or_else(|| proj.project_addon("Synthesis"))
            {
                draw_subtle_panel(&mut canvas, syn_r);
            }
        } else if let Some(syn_r) = state.live.synthesis_window_rect {
            draw_subtle_panel(&mut canvas, syn_r);
        }

        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let sr = rendered.rgba_premul[idx] as f32;
                let sg = rendered.rgba_premul[idx + 1] as f32;
                let sb = rendered.rgba_premul[idx + 2] as f32;
                let sa = rendered.rgba_premul[idx + 3] as f32 / 255.0;
                let bg = canvas.get_pixel(x, y).0;
                let inv = 1.0 - sa;
                canvas.put_pixel(
                    x,
                    y,
                    image::Rgba([
                        (sr + bg[0] as f32 * inv).clamp(0.0, 255.0) as u8,
                        (sg + bg[1] as f32 * inv).clamp(0.0, 255.0) as u8,
                        (sb + bg[2] as f32 * inv).clamp(0.0, 255.0) as u8,
                        255,
                    ]),
                );
            }
        }
        canvas.save(out_path).map_err(|e| e.to_string())
    };

    let build_hud_state = |syn_rect: ffprofile::PixelRect, include_duty: bool| -> AppState {
        let mut s = build_fix821_overlay_comparison_state();
        s.config.overlay_preset = crate::config::OverlayPresetMode::Clean;
        s.config.overlay_layers =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Clean);
        s.config.hud_mode = crate::config::HudMode::DockSynthesis;
        s.config.hud_dock_side = crate::config::HudDockSide::Auto;
        s.config.overlay_show_sparkline = true;
        s.live.character_panel_open = false;
        if !include_duty {
            s.live.cosmic_steady_hand_charges = 0;
            s.live.cosmic_steady_hand_max_charges = 0;
        }
        s.live.expected_remaining_steps = Some(18.0);
        s.live.synthesis_window_rect = Some(syn_rect);
        s.live.step = 8;
        s.live.progress = vision::ValuePair::new(3620, 5622);
        s.live.quality = vision::ValuePair::new(6840, 14204);
        s.live.durability = vision::ValuePair::new(25, 35);
        s.live.cp = vision::ValuePair::new(492, 664);
        if let Some(ref mut obs) = s.live.last_observation {
            obs.step = Some(8);
            obs.progress = Some(s.live.progress);
            obs.quality = Some(s.live.quality);
            obs.durability = Some(s.live.durability);
            obs.cp = Some(s.live.cp);
        }
        if let Some(top1) = s.live.recommendations.first_mut() {
            top1.name_cn = "坚信".to_string();
            top1.keybind = Some("3".to_string());
            top1.reason_tag = "推进留耐".to_string();
            top1.win_prob = 0.94;
            top1.completion_prob = 1.0;
        }
        s.live_points = [
            (1, 0.0, 0.0, 74.0),
            (2, 22.0, 4.0, 78.0),
            (3, 38.0, 12.0, 82.0),
            (4, 50.0, 22.0, 80.0),
            (5, 58.0, 31.0, 86.0),
            (6, 62.0, 39.0, 90.0),
            (7, 64.0, 45.0, 92.0),
            (8, 64.0, 48.0, 94.0),
        ]
        .into_iter()
        .map(|(step, prog, qual, win)| crate::chart::ChartPoint {
            step,
            progress_pct: prog,
            quality_pct: qual,
            winrate_pct: win,
            durability_pct: 70.0,
            cp_pct: 74.0,
            action_cn: "坚信".to_string(),
            condition: craft_sim::CraftCondition::Normal,
        })
        .collect();
        s
    };

    // 1) Clean overlay: horizontal HUD strip docked neatly ABOVE the Synthesis window
    let syn_top = ffprofile::PixelRect::new(594.0, 172.0, 476.0, 379.0);
    let top_state = build_hud_state(syn_top, true);
    let docked_clean_path = out_dir.join("fix825-hud-strip-docked-clean.png");
    render_clean_overlay(&top_state, &docked_clean_path)?;
    written.push(docked_clean_path);

    // 2) Clean overlay: Top blocked by screen edge -> Auto-avoidance cleanly docks BELOW Synthesis
    let syn_near_top = ffprofile::PixelRect::new(594.0, 26.0, 476.0, 379.0);
    let bottom_state = build_hud_state(syn_near_top, false);
    let docked_bottom_path = out_dir.join("fix825-hud-strip-docked-bottom.png");
    render_clean_overlay(&bottom_state, &docked_bottom_path)?;
    written.push(docked_bottom_path);

    // 3) Light theme Settings -> 常规与浮层 page showing mode selector + interactive Virtual HUD Canvas
    let mut settings_state = AppState::audit_settings_state(false);
    settings_state.settings_tab = SettingsTab::General;
    settings_state.overlay_enabled = true;
    settings_state.config.overlay_enabled = true;
    settings_state.config.hud_mode = crate::config::HudMode::DockSynthesis;
    settings_state.config.hud_dock_side = crate::config::HudDockSide::Auto;
    settings_state.config.overlay_show_sparkline = true;
    settings_state.dat_snapshot = top_state.dat_snapshot.clone();
    settings_state.live.frame_size = Some((1600, 900));
    settings_state.live.synthesis_window_rect = Some(syn_top);
    let (settings_img, _) = render_state_to_image(&mut settings_state, 1180, 860);
    let settings_canvas_path = out_dir.join("fix825-settings-virtual-canvas-light.png");
    settings_img
        .save(&settings_canvas_path)
        .map_err(|e| e.to_string())?;
    written.push(settings_canvas_path);

    Ok(written)
}

/// Render the 3 Item 826 Plan A headless QA PNGs into `out_dir`:
/// 1. `fix826-plan-a-wide-light.png` (1180x780, light theme, active craft)
/// 2. `fix826-plan-a-min-width-light.png` (800x640 minimum window, light theme, active craft)
/// 3. `fix826-plan-a-profile-edit-dark.png` (1000x720, dark theme, profile editor modal open)
#[cfg(test)]
pub fn render_fix826_plan_a_qa_pngs(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let mut wide_light = AppState::audit_live_state(false, false);
    wide_light.overlay_enabled = true;
    wide_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_wide, _) = render_state_to_image(&mut wide_light, 1180, 780);
    let p_wide = out_dir.join("fix826-plan-a-wide-light.png");
    img_wide.save(&p_wide).map_err(|e| e.to_string())?;
    written.push(p_wide);

    let (img_min, _) = render_state_to_image(&mut wide_light, 800, 640);
    let p_min = out_dir.join("fix826-plan-a-min-width-light.png");
    img_min.save(&p_min).map_err(|e| e.to_string())?;
    written.push(p_min);

    let mut edit_dark = AppState::audit_live_override_state(true);
    edit_dark.overlay_enabled = true;
    edit_dark.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_edit, _) = render_state_to_image(&mut edit_dark, 1000, 720);
    let p_edit = out_dir.join("fix826-plan-a-profile-edit-dark.png");
    img_edit.save(&p_edit).map_err(|e| e.to_string())?;
    written.push(p_edit);

    Ok(written)
}

/// Render a composite showcase of the real Strategy Bar across Auto & Manual semantic states
/// (Auto Balanced, Manual Safe-Green, Manual Balanced-Blue, Manual Fast-Amber, Manual Max-Fast-Red).
#[cfg(test)]
fn render_strategy_states_composite(dark: bool) -> RgbaImage {
    let width = 620u32;
    let height = 422u32;
    let mode = if dark {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };
    let p = crate::theme::Palette::for_dark(dark);

    let scenarios: [(&str, bool, f32, Option<&str>); 5] = [
        (
            "自动模式 · AI 托管均衡点（柔和降饱和）",
            true,
            0.48,
            Some("自动·均衡"),
        ),
        (
            "手动 · 求稳偏左（翡翠绿中心外扩 + 护盾微染）",
            false,
            0.14,
            None,
        ),
        (
            "手动 · 中点磁吸均衡（50% 品牌蓝锚点刻度）",
            false,
            0.50,
            None,
        ),
        (
            "手动 · 轻度省步（暖琥珀渐变外扩 + 闪电微染）",
            false,
            0.68,
            None,
        ),
        (
            "手动 · 极速省步（暖橙→珊瑚红 + 闪电高亮）",
            false,
            0.96,
            None,
        ),
    ];

    let states: Vec<AppState> = scenarios
        .iter()
        .map(|(_, auto, u, auto_lbl)| {
            let mut st = AppState::audit_live_state(dark, false);
            st.config.theme_mode = mode;
            st.config.speed_auto = *auto;
            st.config.speed_manual_u = *u;
            st.live.effective_speed_u = Some(*u);
            st.live.auto_stance_label = auto_lbl.map(ToString::to_string);
            st
        })
        .collect();

    let ctx = egui::Context::default();
    setup_fonts(&ctx);
    apply_theme(&ctx, mode);

    let mut textures: HashMap<egui::TextureId, RgbaImage> = HashMap::new();
    let mut last_output: Option<egui::FullOutput> = None;

    for frame_idx in 0..3 {
        let out = ctx.run(
            make_raw_input(width, height, (frame_idx + 1) as f64 * 0.016),
            |ctx| {
                egui::CentralPanel::default()
                    .frame(
                        egui::Frame::new()
                            .fill(p.bg)
                            .inner_margin(egui::Margin::same(14)),
                    )
                    .show(ctx, |ui| {
                        crate::theme::card_frame(p)
                            .inner_margin(egui::Margin::symmetric(16, 13))
                            .show(ui, |ui| {
                                let inner_w = ui.available_width();
                                ui.set_width(inner_w);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(if dark {
                                            "策略滑块视觉态 · 暗色主题 (Dark)"
                                        } else {
                                            "策略滑块视觉态 · 亮色主题 (Light)"
                                        })
                                        .size(14.0)
                                        .strong()
                                        .color(p.text),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                egui::RichText::new(
                                                    "5刻度 · 中点±4.5%磁吸 · 中心外扩语义色",
                                                )
                                                .size(11.0)
                                                .color(p.text_muted),
                                            );
                                        },
                                    );
                                });
                                ui.add_space(10.0);

                                let mut dummy_actions = Vec::new();
                                for (idx, ((caption, _, _, _), st)) in
                                    scenarios.iter().zip(states.iter()).enumerate()
                                {
                                    if idx > 0 {
                                        ui.add_space(6.0);
                                        let sep = ui
                                            .allocate_exact_size(
                                                egui::vec2(inner_w, 1.0),
                                                egui::Sense::hover(),
                                            )
                                            .0;
                                        ui.painter().hline(
                                            sep.x_range(),
                                            sep.center().y,
                                            egui::Stroke::new(1.0_f32, p.border),
                                        );
                                        ui.add_space(6.0);
                                    }
                                    ui.label(
                                        egui::RichText::new(*caption)
                                            .size(11.0)
                                            .color(p.text_muted),
                                    );
                                    ui.add_space(3.0);
                                    ui.push_id(("fix828_state_row", idx), |ui| {
                                        crate::ui::live::render_strategy_bar(
                                            ui,
                                            st,
                                            inner_w,
                                            p,
                                            &mut dummy_actions,
                                        );
                                    });
                                }
                            });
                    });
            },
        );
        apply_texture_deltas(&out.textures_delta, &mut textures);
        last_output = Some(out);
    }

    let out = last_output.expect("frame output");
    let bg_rgba = [p.bg.r(), p.bg.g(), p.bg.b(), 255];
    rasterize_full_output(&ctx, &out, &textures, width, height, bg_rgba)
}

/// Render the 3 Item 828 headless QA PNGs into `out_dir`:
/// 1. `fix828-strategy-min-width-light.png` (800x640 minimum window, light theme, single-row strategy bar)
/// 2. `fix828-strategy-states-light.png` (light theme composite showing Safe-Green / Balanced-Blue / Fast-Red)
/// 3. `fix828-strategy-states-dark.png` (dark theme composite showing the same states)
#[cfg(test)]
pub fn render_fix828_strategy_qa_pngs(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let mut min_light = AppState::audit_live_state(false, false);
    min_light.overlay_enabled = true;
    min_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_min, _) = render_state_to_image(&mut min_light, 800, 640);
    let p_min = out_dir.join("fix828-strategy-min-width-light.png");
    img_min.save(&p_min).map_err(|e| e.to_string())?;
    written.push(p_min);

    let img_states_light = render_strategy_states_composite(false);
    let p_states_light = out_dir.join("fix828-strategy-states-light.png");
    img_states_light
        .save(&p_states_light)
        .map_err(|e| e.to_string())?;
    written.push(p_states_light);

    let img_states_dark = render_strategy_states_composite(true);
    let p_states_dark = out_dir.join("fix828-strategy-states-dark.png");
    img_states_dark
        .save(&p_states_dark)
        .map_err(|e| e.to_string())?;
    written.push(p_states_dark);

    Ok(written)
}

/// Build a realistic connected idle light-mode state (with `.DAT` hotbar mapping, synced profile,
/// and recent craft history) matching the live desktop idle screen for Item 829 QA verification.
#[cfg(test)]
pub fn build_fix829_idle_light_state() -> AppState {
    let mut s = AppState::audit_live_state(false, false);
    s.overlay_enabled = true;
    s.live.session_phase = craft_session::SessionPhase::Idle;
    s.live.is_crafting = false;
    s.live.recipe_identified = false;
    s.live.is_settling = false;
    s.live.terminal_outcome = None;
    s.live.in_deterministic_kill_zone = false;
    s.live.recommendations.clear();
    s.live.active_buffs.clear();
    s.live.capture_ms = Some(10.8);
    s.live.window_status_text = "已连接 FF14（3366×1319）· 准备就绪".to_string();
    s.live_points.clear();
    s.dat_mapped_skill_count = 34;
    s
}

/// Render the 2 Item 829 headless QA PNGs into `out_dir`:
/// 1. `fix829-unified-sidebar-idle-light.png` (960x720 idle light mode: single bottom-left live card, zero empty #2/#3 rows)
/// 2. `fix829-unified-sidebar-active-light.png` (1180x780 active craft light mode: highlighted bottom-left live card + history at top)
#[cfg(test)]
pub fn render_fix829_unified_sidebar_qa_pngs(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let mut idle_light = build_fix829_idle_light_state();
    idle_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_idle, _) = render_state_to_image(&mut idle_light, 960, 720);
    let p_idle = out_dir.join("fix829-unified-sidebar-idle-light.png");
    img_idle.save(&p_idle).map_err(|e| e.to_string())?;
    written.push(p_idle);

    let mut active_light = AppState::audit_live_state(false, false);
    active_light.overlay_enabled = true;
    active_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_active, _) = render_state_to_image(&mut active_light, 1180, 780);
    let p_active = out_dir.join("fix829-unified-sidebar-active-light.png");
    img_active.save(&p_active).map_err(|e| e.to_string())?;
    written.push(p_active);

    Ok(written)
}

/// Render the 3 Item 830 headless QA PNGs into `out_dir` verifying the merged `ded2a1d` + `3bacc10` + `c989cb0` UI:
/// 1. `fix830-merged-ded2a1d-active-light.png` (1180x780 active light: ded2a1d compact bottom-left card + resizable sidebar + slimmer decision card + 3bacc10 slider)
/// 2. `fix830-merged-ded2a1d-idle-light.png` (960x720 idle light: compact bottom-left card + no empty #2/#3 + 3bacc10 slider)
/// 3. `fix830-merged-ded2a1d-min-width-light.png` (800x640 min width light: zero overlap & single-row slider)
#[cfg(test)]
pub fn render_fix830_merged_ded2a1d_qa_pngs(out_dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut written = Vec::new();

    let mut active_light = AppState::audit_live_state(false, false);
    active_light.overlay_enabled = true;
    active_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_active, _) = render_state_to_image(&mut active_light, 1180, 780);
    let p_active = out_dir.join("fix830-merged-ded2a1d-active-light.png");
    img_active.save(&p_active).map_err(|e| e.to_string())?;
    written.push(p_active);

    let mut idle_light = build_fix829_idle_light_state();
    idle_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_idle, _) = render_state_to_image(&mut idle_light, 960, 720);
    let p_idle = out_dir.join("fix830-merged-ded2a1d-idle-light.png");
    img_idle.save(&p_idle).map_err(|e| e.to_string())?;
    written.push(p_idle);

    let mut min_light = AppState::audit_live_state(false, false);
    min_light.overlay_enabled = true;
    min_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
    let (img_min, _) = render_state_to_image(&mut min_light, 800, 640);
    let p_min = out_dir.join("fix830-merged-ded2a1d-min-width-light.png");
    img_min.save(&p_min).map_err(|e| e.to_string())?;
    written.push(p_min);

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_text_shapes_intersects_clip_rect_and_skips_clipped_out_text() {
        let ctx = egui::Context::default();
        setup_fonts(&ctx);
        let out = ctx.run(make_raw_input(400, 200, 0.016), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let clip = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(400.0, 100.0));
                let clipped_painter = ui.painter().with_clip_rect(clip);
                let font = egui::FontId::proportional(12.0);
                // Fully inside clip_rect
                clipped_painter.text(
                    egui::pos2(10.0, 20.0),
                    egui::Align2::LEFT_TOP,
                    "visible-inside",
                    font.clone(),
                    egui::Color32::BLACK,
                );
                // Partially crossing bottom clip boundary y=100
                clipped_painter.text(
                    egui::pos2(10.0, 95.0),
                    egui::Align2::LEFT_TOP,
                    "partial-edge",
                    font.clone(),
                    egui::Color32::BLACK,
                );
                // Completely outside clip_rect (e.g. scrolled behind bottom status bar)
                clipped_painter.text(
                    egui::pos2(10.0, 120.0),
                    egui::Align2::LEFT_TOP,
                    "clipped-outside",
                    font,
                    egui::Color32::BLACK,
                );
            });
        });

        let texts = collect_text_shapes(&out);
        let inside = texts
            .iter()
            .find(|t| t.text == "visible-inside")
            .expect("visible-inside should be collected");
        assert!(inside.rect.max.y <= 100.0);

        let partial = texts
            .iter()
            .find(|t| t.text == "partial-edge")
            .expect("partial-edge should be collected with clipped rect");
        assert!(
            partial.rect.max.y <= 100.0 + 1e-3,
            "partial text rect must be clipped to clip_rect bottom: {:?}",
            partial.rect
        );

        assert!(
            texts.iter().all(|t| t.text != "clipped-outside"),
            "text completely outside clip_rect must be omitted"
        );
    }
}
