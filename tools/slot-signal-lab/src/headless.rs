use std::collections::HashMap;
use std::path::{Path, PathBuf};

use eframe::egui;
use image::RgbaImage;

use crate::theme::{Palette, apply_theme, setup_fonts};
use crate::ui::{LabState, draw_ui};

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

struct StoredTexture {
    image: RgbaImage,
    nearest: bool,
}

fn apply_texture_deltas(
    deltas: &egui::TexturesDelta,
    textures: &mut HashMap<egui::TextureId, StoredTexture>,
) {
    for (id, delta) in &deltas.set {
        let (dw, dh) = (delta.image.width() as u32, delta.image.height() as u32);
        let pixels: Vec<[u8; 4]> = match &delta.image {
            egui::ImageData::Color(c) => c.pixels.iter().map(|px| px.to_array()).collect(),
        };
        let nearest = delta.options.magnification == egui::TextureFilter::Nearest;
        if let Some([px, py]) = delta.pos {
            if let Some(tex) = textures.get_mut(id) {
                for y in 0..dh {
                    for x in 0..dw {
                        let tx = px as u32 + x;
                        let ty = py as u32 + y;
                        if tx < tex.image.width() && ty < tex.image.height() {
                            tex.image
                                .put_pixel(tx, ty, image::Rgba(pixels[(y * dw + x) as usize]));
                        }
                    }
                }
            }
        } else {
            let mut img = RgbaImage::new(dw, dh);
            for y in 0..dh {
                for x in 0..dw {
                    img.put_pixel(x, y, image::Rgba(pixels[(y * dw + x) as usize]));
                }
            }
            textures.insert(
                *id,
                StoredTexture {
                    image: img,
                    nearest,
                },
            );
        }
    }
    for id in &deltas.free {
        textures.remove(id);
    }
}

#[inline]
fn sample_texture(tex: &StoredTexture, u: f32, v: f32) -> [f32; 4] {
    let w = tex.image.width();
    let h = tex.image.height();
    if w == 0 || h == 0 {
        return [255.0, 255.0, 255.0, 255.0];
    }
    if tex.nearest {
        let x = ((u.clamp(0.0, 1.0) * w as f32).floor() as u32).min(w - 1);
        let y = ((v.clamp(0.0, 1.0) * h as f32).floor() as u32).min(h - 1);
        let p = tex.image.get_pixel(x, y).0;
        return [
            f32::from(p[0]),
            f32::from(p[1]),
            f32::from(p[2]),
            f32::from(p[3]),
        ];
    }

    let fx = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let p00 = tex.image.get_pixel(x0, y0).0;
    let p10 = tex.image.get_pixel(x1, y0).0;
    let p01 = tex.image.get_pixel(x0, y1).0;
    let p11 = tex.image.get_pixel(x1, y1).0;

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

fn rasterize_full_output(
    ctx: &egui::Context,
    out: &egui::FullOutput,
    textures: &HashMap<egui::TextureId, StoredTexture>,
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
                        let tp = sample_texture(tex, u, v);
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

/// Render a `LabState` completely headlessly into an RGBA PNG image (zero window, zero GPU, zero Xvfb).
pub fn render_state_headless(state: &mut LabState, width: u32, height: u32) -> RgbaImage {
    let ctx = egui::Context::default();
    setup_fonts(&ctx);
    apply_theme(&ctx, state.dark_mode);

    let mut textures: HashMap<egui::TextureId, StoredTexture> = HashMap::new();
    let mut last_output: Option<egui::FullOutput> = None;

    for frame_idx in 0..3 {
        let out = ctx.run(
            make_raw_input(width, height, (frame_idx + 1) as f64 * 0.016),
            |ctx| {
                draw_ui(ctx, state);
            },
        );
        apply_texture_deltas(&out.textures_delta, &mut textures);
        last_output = Some(out);
    }

    let out = last_output.expect("egui frame output");
    let bg = Palette::for_dark(state.dark_mode).bg;
    rasterize_full_output(
        &ctx,
        &out,
        &textures,
        width,
        height,
        [bg.r(), bg.g(), bg.b(), 255],
    )
}

/// Export both Light and Dark headless preview PNGs (`signal-lab-light.png` & `signal-lab-dark.png`)
/// populated with the realistic multi-phase `--sim` waveform into `out_dir`.
pub fn render_preview_pair(out_dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir)?;
    let mut written = Vec::with_capacity(2);

    for (filename, dark) in [
        ("signal-lab-light.png", false),
        ("signal-lab-dark.png", true),
    ] {
        let mut state = LabState::new_sim_preview(dark);
        let img = render_state_headless(&mut state, 1440, 920);
        let path = out_dir.join(filename);
        img.save(&path)?;
        written.push(path);
    }

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_render_preview_produces_distinct_light_and_dark_images() {
        let mut light_state = LabState::new_sim_preview(false);
        let mut dark_state = LabState::new_sim_preview(true);
        let light = render_state_headless(&mut light_state, 1280, 820);
        let dark = render_state_headless(&mut dark_state, 1280, 820);
        assert_eq!(light.dimensions(), (1280, 820));
        assert_eq!(dark.dimensions(), (1280, 820));
        // Background corner pixel should be bright in light theme and dark in dark theme
        let lp = light.get_pixel(4, 4).0;
        let dp = dark.get_pixel(4, 4).0;
        assert!(lp[0] > 200 && dp[0] < 40, "light={lp:?}, dark={dp:?}");
    }
}
