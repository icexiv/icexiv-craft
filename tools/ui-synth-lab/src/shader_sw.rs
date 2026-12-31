//! Exact CPU software simulation of FFXIV DX11 SM5 UI shaders and blend states.
//!
//! Verified via REA against `ffxiv_dx11.exe` and `sqpack/ffxiv/050000`:
//! - `PrimitiveUIVS.shcd` + `PrimitiveUIPS.shcd`:
//!   `out.rgb = saturate((RemapMatrix * tex + RemapVector).rgb * (MulRGB * 0.01) * VertexColor.rgb + AddRGB / 255.0)`
//!   `out.a   = saturate((RemapMatrix * tex + RemapVector).a * VertexColor.a * (alpha / 255.0))`
//! - Grayscale BT.601 weights (`0x14063c30b`): `(0.299, 0.587, 0.114)`.
//! - Complete 8-entry `BlendMode` table (`0x1428aef70`), straight sRGB backbuffer compositing
//!   post-`ToneMapping.shcd` (`[Device + 0x570]` `@0x14063a873`).

use image::{RgbImage, RgbaImage};

use crate::uld::NineGridNodeData;

/// Straight RGBA8 surface in row-major order (`len == width * height * 4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaSurface {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbaSurface {
    pub fn new_zero(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; (width as usize) * (height as usize) * 4],
        }
    }

    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Self {
        debug_assert_eq!(data.len(), (width as usize) * (height as usize) * 4);
        Self {
            width,
            height,
            data,
        }
    }

    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.data[idx],
            self.data[idx + 1],
            self.data[idx + 2],
            self.data[idx + 3],
        ]
    }

    #[inline]
    pub fn put_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        self.data[idx..idx + 4].copy_from_slice(&rgba);
    }

    pub fn crop(&self, u: u32, v: u32, w: u32, h: u32) -> Self {
        let w = w.min(self.width.saturating_sub(u));
        let h = h.min(self.height.saturating_sub(v));
        let mut out = Self::new_zero(w.max(1), h.max(1));
        if w == 0 || h == 0 {
            return out;
        }
        let sw = self.width as usize;
        let dw = w as usize;
        for row in 0..(h as usize) {
            let src_off = ((v as usize + row) * sw + (u as usize)) * 4;
            let dst_off = row * dw * 4;
            out.data[dst_off..dst_off + dw * 4]
                .copy_from_slice(&self.data[src_off..src_off + dw * 4]);
        }
        out
    }

    pub fn blit_from(&mut self, src: &Self, dst_x: u32, dst_y: u32) {
        let copy_w = src.width.min(self.width.saturating_sub(dst_x)) as usize;
        let copy_h = src.height.min(self.height.saturating_sub(dst_y)) as usize;
        if copy_w == 0 || copy_h == 0 {
            return;
        }
        let dw = self.width as usize;
        let sw = src.width as usize;
        for row in 0..copy_h {
            let src_off = row * sw * 4;
            let dst_off = ((dst_y as usize + row) * dw + dst_x as usize) * 4;
            self.data[dst_off..dst_off + copy_w * 4]
                .copy_from_slice(&src.data[src_off..src_off + copy_w * 4]);
        }
    }
}

/// Shaded straight-alpha `f32` `[0.0, 1.0]` RGBA surface produced by `PrimitiveUIPS` or `FontEdgePS`.
#[derive(Debug, Clone)]
pub struct ShadedSurface {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<f32>,
}

impl ShadedSurface {
    pub fn new_zero(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: vec![0.0; (width as usize) * (height as usize) * 4],
        }
    }
}

/// Straight-sRGB `f32` `[0.0, 1.0]` RGB render target simulating DX11's final backbuffer RTV.
#[derive(Debug, Clone)]
pub struct CanvasF32 {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<f32>,
}

impl CanvasF32 {
    pub fn from_solid_rgb(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        let r = f32::from(rgb[0]) / 255.0;
        let g = f32::from(rgb[1]) / 255.0;
        let b = f32::from(rgb[2]) / 255.0;
        let n = (width as usize) * (height as usize);
        let mut buf = Vec::with_capacity(n * 3);
        for _ in 0..n {
            buf.push(r);
            buf.push(g);
            buf.push(b);
        }
        Self {
            width,
            height,
            rgb: buf,
        }
    }

    pub fn from_rgb_image(img: &RgbImage) -> Self {
        let (width, height) = img.dimensions();
        let raw = img.as_raw();
        let mut rgb = Vec::with_capacity(raw.len());
        for &b in raw {
            rgb.push(f32::from(b) / 255.0);
        }
        Self { width, height, rgb }
    }

    pub fn from_rgba_image(img: &RgbaImage) -> Self {
        let (width, height) = img.dimensions();
        let raw = img.as_raw();
        let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for px in raw.as_chunks::<4>().0 {
            rgb.push(f32::from(px[0]) / 255.0);
            rgb.push(f32::from(px[1]) / 255.0);
            rgb.push(f32::from(px[2]) / 255.0);
        }
        Self { width, height, rgb }
    }

    pub fn to_rgb_image(&self) -> RgbImage {
        let mut out = Vec::with_capacity(self.rgb.len());
        for &v in &self.rgb {
            out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        RgbImage::from_raw(self.width, self.height, out).expect("valid RGB buffer size")
    }

    pub fn to_rgba_image(&self) -> RgbaImage {
        let n = (self.width as usize) * (self.height as usize);
        let mut out = Vec::with_capacity(n * 4);
        for px in self.rgb.as_chunks::<3>().0 {
            out.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push(255);
        }
        RgbaImage::from_raw(self.width, self.height, out).expect("valid RGBA buffer size")
    }

    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [f32; 3] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        [self.rgb[idx], self.rgb[idx + 1], self.rgb[idx + 2]]
    }

    /// Composite a [`ShadedSurface`] onto this canvas at `(x, y)` using DX11 [`BlendMode`].
    pub fn blend_surface(&mut self, src: &ShadedSurface, x: i32, y: i32, mode: BlendMode) {
        let cw = self.width as i32;
        let ch = self.height as i32;
        let sw = src.width as i32;
        let sh = src.height as i32;

        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + sw).min(cw);
        let y1 = (y + sh).min(ch);
        if x1 <= x0 || y1 <= y0 {
            return;
        }

        let dst_stride = self.width as usize;
        let src_stride = src.width as usize;
        for dy in y0..y1 {
            let sy = (dy - y) as usize;
            let dst_row = (dy as usize) * dst_stride;
            let src_row = sy * src_stride;
            for dx in x0..x1 {
                let sx = (dx - x) as usize;
                let di = (dst_row + dx as usize) * 3;
                let si = (src_row + sx) * 4;
                let dst = [self.rgb[di], self.rgb[di + 1], self.rgb[di + 2]];
                let s = [
                    src.rgba[si],
                    src.rgba[si + 1],
                    src.rgba[si + 2],
                    src.rgba[si + 3],
                ];
                let out = blend_pixel(dst, s, mode);
                self.rgb[di] = out[0];
                self.rgb[di + 1] = out[1];
                self.rgb[di + 2] = out[2];
            }
        }
    }

    /// Fill a solid rectangle with straight-alpha compositing (useful for debug labels/borders).
    pub fn fill_rect_rgba(&mut self, x: i32, y: i32, w: u32, h: u32, rgba: [u8; 4]) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w as i32).min(self.width as i32);
        let y1 = (y + h as i32).min(self.height as i32);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let s = [
            f32::from(rgba[0]) / 255.0,
            f32::from(rgba[1]) / 255.0,
            f32::from(rgba[2]) / 255.0,
            f32::from(rgba[3]) / 255.0,
        ];
        let stride = self.width as usize;
        for dy in y0..y1 {
            let row = (dy as usize) * stride;
            for dx in x0..x1 {
                let di = (row + dx as usize) * 3;
                let dst = [self.rgb[di], self.rgb[di + 1], self.rgb[di + 2]];
                let out = blend_pixel(dst, s, BlendMode::Normal);
                self.rgb[di] = out[0];
                self.rgb[di + 1] = out[1];
                self.rgb[di + 2] = out[2];
            }
        }
    }
}

/// Complete 8-entry DX11 UI `BlendMode` table verified at `ffxiv_dx11.exe@0x1428aef70`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlendMode {
    /// `0`: `(SRC_ALPHA, INV_SRC_ALPHA, ADD)`
    Normal = 0,
    /// `1`: `BlendEnable = FALSE` (direct overwrite)
    Opaque = 1,
    /// `2`: `(SRC_ALPHA, ONE, ADD)` -> `dst + src * a`
    Additive = 2,
    /// `3`: `(SRC_ALPHA, ONE, REV_SUBTRACT)` -> `dst - src * a`
    Subtractive = 3,
    /// `4`: `(ZERO, SRC_COLOR, ADD)` -> `dst * src`
    Multiply = 4,
    /// `5`: `(ONE, ZERO, ADD)` -> `src`
    Replace = 5,
    /// `6`: `(ONE, ONE, MIN)` -> `min(dst, src)`
    Darken = 6,
    /// `7`: `(ONE, ONE, MAX)` -> `max(dst, src)`
    Lighten = 7,
}

impl BlendMode {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Normal,
            1 => Self::Opaque,
            2 => Self::Additive,
            3 => Self::Subtractive,
            4 => Self::Multiply,
            5 => Self::Replace,
            6 => Self::Darken,
            7 => Self::Lighten,
            _ => Self::Normal,
        }
    }
}

/// Exact DX11 blend math on straight-sRGB `[0.0, 1.0]` pixels.
#[inline]
pub fn blend_pixel(dst: [f32; 3], src: [f32; 4], mode: BlendMode) -> [f32; 3] {
    let a = src[3].clamp(0.0, 1.0);
    match mode {
        BlendMode::Normal => {
            let inv = 1.0 - a;
            [
                (src[0] * a + dst[0] * inv).clamp(0.0, 1.0),
                (src[1] * a + dst[1] * inv).clamp(0.0, 1.0),
                (src[2] * a + dst[2] * inv).clamp(0.0, 1.0),
            ]
        }
        BlendMode::Opaque | BlendMode::Replace => [
            src[0].clamp(0.0, 1.0),
            src[1].clamp(0.0, 1.0),
            src[2].clamp(0.0, 1.0),
        ],
        BlendMode::Additive => [
            (dst[0] + src[0] * a).clamp(0.0, 1.0),
            (dst[1] + src[1] * a).clamp(0.0, 1.0),
            (dst[2] + src[2] * a).clamp(0.0, 1.0),
        ],
        BlendMode::Subtractive => [
            (dst[0] - src[0] * a).clamp(0.0, 1.0),
            (dst[1] - src[1] * a).clamp(0.0, 1.0),
            (dst[2] - src[2] * a).clamp(0.0, 1.0),
        ],
        BlendMode::Multiply => [
            (dst[0] * src[0]).clamp(0.0, 1.0),
            (dst[1] * src[1]).clamp(0.0, 1.0),
            (dst[2] * src[2]).clamp(0.0, 1.0),
        ],
        BlendMode::Darken => [
            dst[0].min(src[0]).clamp(0.0, 1.0),
            dst[1].min(src[1]).clamp(0.0, 1.0),
            dst[2].min(src[2]).clamp(0.0, 1.0),
        ],
        BlendMode::Lighten => [
            dst[0].max(src[0]).clamp(0.0, 1.0),
            dst[1].max(src[1]).clamp(0.0, 1.0),
            dst[2].max(src[2]).clamp(0.0, 1.0),
        ],
    }
}

/// Exact BT.601 luminance weights verified at `ffxiv_dx11.exe@0x14063c30b`.
pub const BT601_LUMA_WEIGHTS: [f32; 3] = [0.299, 0.587, 0.114];

/// `g_RemapMatrix` and `g_RemapVector` constant buffer parameters in `PrimitiveUIPS.shcd`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemapParams {
    pub matrix: [[f32; 4]; 4],
    pub vector: [f32; 4],
}

impl RemapParams {
    pub const IDENTITY: Self = Self {
        matrix: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        vector: [0.0, 0.0, 0.0, 0.0],
    };

    pub const GRAYSCALE_BT601: Self = Self {
        matrix: [
            [0.299, 0.587, 0.114, 0.0],
            [0.299, 0.587, 0.114, 0.0],
            [0.299, 0.587, 0.114, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        vector: [0.0, 0.0, 0.0, 0.0],
    };

    #[inline]
    pub fn apply(&self, tex: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = self.matrix[r][0] * tex[0]
                + self.matrix[r][1] * tex[1]
                + self.matrix[r][2] * tex[2]
                + self.matrix[r][3] * tex[3]
                + self.vector[r];
        }
        out
    }
}

/// Parameters for `PrimitiveUIVS.shcd` + `PrimitiveUIPS.shcd`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrimitiveUiParams {
    pub mul_rgb: [u16; 3],
    pub add_rgb: [i16; 3],
    pub vertex_color: [f32; 4],
    pub alpha: u8,
    pub remap: RemapParams,
}

impl Default for PrimitiveUiParams {
    fn default() -> Self {
        Self {
            mul_rgb: [100, 100, 100],
            add_rgb: [0, 0, 0],
            vertex_color: [1.0, 1.0, 1.0, 1.0],
            alpha: 255,
            remap: RemapParams::IDENTITY,
        }
    }
}

/// Exact per-pixel `PrimitiveUIPS.shcd` formula:
/// `saturate((Remap * tex + RemapVec) * (MulRGB * 0.01) * VertexColor + AddRGB / 255.0)`.
/// `AddRGB` never modifies Alpha (`o4.w = 0.0` in `PrimitiveUIVS.shcd`).
#[inline]
pub fn shade_primitive_ui_pixel(tex: [f32; 4], params: &PrimitiveUiParams) -> [f32; 4] {
    let rem = params.remap.apply(tex);
    let m0 = f32::from(params.mul_rgb[0]) * 0.01;
    let m1 = f32::from(params.mul_rgb[1]) * 0.01;
    let m2 = f32::from(params.mul_rgb[2]) * 0.01;
    let a0 = f32::from(params.add_rgb[0]) / 255.0;
    let a1 = f32::from(params.add_rgb[1]) / 255.0;
    let a2 = f32::from(params.add_rgb[2]) / 255.0;
    let alpha_mul = f32::from(params.alpha) / 255.0;
    [
        (rem[0] * m0 * params.vertex_color[0] + a0).clamp(0.0, 1.0),
        (rem[1] * m1 * params.vertex_color[1] + a1).clamp(0.0, 1.0),
        (rem[2] * m2 * params.vertex_color[2] + a2).clamp(0.0, 1.0),
        (rem[3] * params.vertex_color[3] * alpha_mul).clamp(0.0, 1.0),
    ]
}

/// Shade a whole RGBA8 surface with `PrimitiveUIPS.shcd`.
pub fn apply_primitive_ui_ps(src: &RgbaSurface, params: &PrimitiveUiParams) -> ShadedSurface {
    let mut out = ShadedSurface::new_zero(src.width, src.height);
    let is_identity_remap = params.remap == RemapParams::IDENTITY;
    let m0 = f32::from(params.mul_rgb[0]) * 0.01 * params.vertex_color[0];
    let m1 = f32::from(params.mul_rgb[1]) * 0.01 * params.vertex_color[1];
    let m2 = f32::from(params.mul_rgb[2]) * 0.01 * params.vertex_color[2];
    let a0 = f32::from(params.add_rgb[0]) / 255.0;
    let a1 = f32::from(params.add_rgb[1]) / 255.0;
    let a2 = f32::from(params.add_rgb[2]) / 255.0;
    let ma = params.vertex_color[3] * (f32::from(params.alpha) / 255.0);

    if is_identity_remap {
        for (spx, dpx) in src
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.rgba.as_chunks_mut::<4>().0.iter_mut())
        {
            dpx[0] = (f32::from(spx[0]) / 255.0 * m0 + a0).clamp(0.0, 1.0);
            dpx[1] = (f32::from(spx[1]) / 255.0 * m1 + a1).clamp(0.0, 1.0);
            dpx[2] = (f32::from(spx[2]) / 255.0 * m2 + a2).clamp(0.0, 1.0);
            dpx[3] = (f32::from(spx[3]) / 255.0 * ma).clamp(0.0, 1.0);
        }
    } else {
        for (spx, dpx) in src
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.rgba.as_chunks_mut::<4>().0.iter_mut())
        {
            let tex = [
                f32::from(spx[0]) / 255.0,
                f32::from(spx[1]) / 255.0,
                f32::from(spx[2]) / 255.0,
                f32::from(spx[3]) / 255.0,
            ];
            let s = shade_primitive_ui_pixel(tex, params);
            dpx.copy_from_slice(&s);
        }
    }
    out
}

pub fn flip_rgba(src: &RgbaSurface, flip_h: bool, flip_v: bool) -> RgbaSurface {
    if !flip_h && !flip_v {
        return src.clone();
    }
    let w = src.width as usize;
    let h = src.height as usize;
    let mut out = RgbaSurface::new_zero(src.width, src.height);
    for y in 0..h {
        let sy = if flip_v { h - 1 - y } else { y };
        for x in 0..w {
            let sx = if flip_h { w - 1 - x } else { x };
            let si = (sy * w + sx) * 4;
            let di = (y * w + x) * 4;
            out.data[di..di + 4].copy_from_slice(&src.data[si..si + 4]);
        }
    }
    out
}

/// Bilinear resize matching DX11 / PIL half-texel center sampling (`(p + 0.5) * src / dst - 0.5`).
pub fn resize_rgba_bilinear(src: &RgbaSurface, dst_w: u32, dst_h: u32) -> RgbaSurface {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = RgbaSurface::new_zero(dst_w, dst_h);

    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;

    for dy in 0..dh {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        let ify = 1.0 - fy;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let dst_row = dy * dw;

        for dx in 0..dw {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let ifx = 1.0 - fx;

            let i00 = (row0 + x0) * 4;
            let i01 = (row0 + x1) * 4;
            let i10 = (row1 + x0) * 4;
            let i11 = (row1 + x1) * 4;
            let di = (dst_row + dx) * 4;

            // Premultiplied-alpha bilinear interpolation avoids RGB bleed from alpha=0 texels
            // (e.g. img02/Synthesis2_hr1.tex transparent pixels carry RGB=255).
            let w00 = ifx * ify;
            let w01 = fx * ify;
            let w10 = ifx * fy;
            let w11 = fx * fy;
            let a00 = f32::from(src.data[i00 + 3]);
            let a01 = f32::from(src.data[i01 + 3]);
            let a10 = f32::from(src.data[i10 + 3]);
            let a11 = f32::from(src.data[i11 + 3]);
            let out_a = a00 * w00 + a01 * w01 + a10 * w10 + a11 * w11;
            out.data[di + 3] = out_a.round().clamp(0.0, 255.0) as u8;
            if out_a > 1e-4 {
                let inv_a = 1.0 / out_a;
                for c in 0..3 {
                    let premul = f32::from(src.data[i00 + c]) * a00 * w00
                        + f32::from(src.data[i01 + c]) * a01 * w01
                        + f32::from(src.data[i10 + c]) * a10 * w10
                        + f32::from(src.data[i11 + c]) * a11 * w11;
                    out.data[di + c] = (premul * inv_a).round().clamp(0.0, 255.0) as u8;
                }
            } else {
                out.data[di] = 0;
                out.data[di + 1] = 0;
                out.data[di + 2] = 0;
            }
        }
    }
    out
}

/// Repeat-tile an RGBA8 sprite to `(dst_w, dst_h)`.
pub fn tile_rgba(src: &RgbaSurface, dst_w: u32, dst_h: u32) -> RgbaSurface {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    let sw = src.width.max(1) as usize;
    let sh = src.height.max(1) as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = RgbaSurface::new_zero(dst_w, dst_h);
    for dy in 0..dh {
        let sy = dy % sh;
        let src_row = sy * sw;
        let dst_row = dy * dw;
        for dx in 0..dw {
            let sx = dx % sw;
            let si = (src_row + sx) * 4;
            let di = (dst_row + dx) * 4;
            out.data[di..di + 4].copy_from_slice(&src.data[si..si + 4]);
        }
    }
    out
}

/// Exact `D3D11_TEXTURE_ADDRESS_MIRROR` (`ImageNode.wrap == 3`): alternating mirror tile along
/// any axis where destination exceeds source size (otherwise bilinear resize on that axis).
pub fn mirror_tile_rgba(src: &RgbaSurface, dst_w: u32, dst_h: u32) -> RgbaSurface {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);

    let step_x = if dst_w > src.width {
        let sw = src.width as usize;
        let h = src.height as usize;
        let dw = dst_w as usize;
        let mut tmp = RgbaSurface::new_zero(dst_w, src.height);
        for y in 0..h {
            let srow = y * sw;
            let drow = y * dw;
            for x in 0..dw {
                let period = x / sw;
                let rem = x % sw;
                let sx = if period.is_multiple_of(2) {
                    rem
                } else {
                    sw - 1 - rem
                };
                let si = (srow + sx) * 4;
                let di = (drow + x) * 4;
                tmp.data[di..di + 4].copy_from_slice(&src.data[si..si + 4]);
            }
        }
        tmp
    } else {
        resize_rgba_bilinear(src, dst_w, src.height)
    };

    if dst_h > step_x.height {
        let w = step_x.width as usize;
        let sh = step_x.height as usize;
        let dh = dst_h as usize;
        let mut out = RgbaSurface::new_zero(step_x.width, dst_h);
        for y in 0..dh {
            let period = y / sh;
            let rem = y % sh;
            let sy = if period.is_multiple_of(2) {
                rem
            } else {
                sh - 1 - rem
            };
            let src_off = sy * w * 4;
            let dst_off = y * w * 4;
            out.data[dst_off..dst_off + w * 4]
                .copy_from_slice(&step_x.data[src_off..src_off + w * 4]);
        }
        out
    } else {
        resize_rgba_bilinear(&step_x, step_x.width, dst_h)
    }
}

/// Rotate an RGBA8 sprite around its center by `rot_deg` degrees clockwise (matching FFXIV
/// `AtkImageNode` rotation convention where `-90°` rotates 90° CCW, expanding bounding box).
pub fn rotate_rgba_bilinear(src: &RgbaSurface, rot_deg: f32) -> RgbaSurface {
    let norm = rot_deg.rem_euclid(360.0);
    if norm < 1e-3 || (360.0 - norm) < 1e-3 {
        return src.clone();
    }
    let sw = src.width as usize;
    let sh = src.height as usize;
    // Fast exact paths for cardinal rotations (exact match to PIL.rotate(-rot_deg, expand=True))
    if (norm - 270.0).abs() < 1e-3 {
        // -90 deg = 90 deg CCW: (sw, sh) -> (sh, sw), dst(x, y) = src(sw - 1 - y, x)
        let mut out = RgbaSurface::new_zero(src.height, src.width);
        let dw = out.width as usize;
        let dh = out.height as usize;
        for dy in 0..dh {
            let sx = sw - 1 - dy;
            for dx in 0..dw {
                let sy = dx;
                let si = (sy * sw + sx) * 4;
                let di = (dy * dw + dx) * 4;
                out.data[di..di + 4].copy_from_slice(&src.data[si..si + 4]);
            }
        }
        return out;
    }
    if (norm - 90.0).abs() < 1e-3 {
        // +90 deg = 90 deg CW: (sw, sh) -> (sh, sw), dst(x, y) = src(y, sh - 1 - x)
        let mut out = RgbaSurface::new_zero(src.height, src.width);
        let dw = out.width as usize;
        let dh = out.height as usize;
        for dy in 0..dh {
            let sx = dy;
            for dx in 0..dw {
                let sy = sh - 1 - dx;
                let si = (sy * sw + sx) * 4;
                let di = (dy * dw + dx) * 4;
                out.data[di..di + 4].copy_from_slice(&src.data[si..si + 4]);
            }
        }
        return out;
    }
    if (norm - 180.0).abs() < 1e-3 {
        return flip_rgba(src, true, true);
    }

    // General arbitrary-angle bilinear rotation around center with expanded bounds.
    let rad = rot_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let out_w = ((sw as f32 * cos_a.abs()) + (sh as f32 * sin_a.abs()))
        .ceil()
        .max(1.0) as u32;
    let out_h = ((sw as f32 * sin_a.abs()) + (sh as f32 * cos_a.abs()))
        .ceil()
        .max(1.0) as u32;
    let dw = out_w as usize;
    let dh = out_h as usize;
    let cx_s = (sw as f32 - 1.0) * 0.5;
    let cy_s = (sh as f32 - 1.0) * 0.5;
    let cx_d = (dw as f32 - 1.0) * 0.5;
    let cy_d = (dh as f32 - 1.0) * 0.5;

    let mut out = RgbaSurface::new_zero(out_w, out_h);
    for dy in 0..dh {
        let ry = dy as f32 - cy_d;
        for dx in 0..dw {
            let rx = dx as f32 - cx_d;
            // Inverse clockwise rotation to source coordinates
            let sx = rx * cos_a + ry * sin_a + cx_s;
            let sy = -rx * sin_a + ry * cos_a + cy_s;
            if sx < 0.0 || sy < 0.0 || sx > (sw - 1) as f32 || sy > (sh - 1) as f32 {
                continue;
            }
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let i00 = (y0 * sw + x0) * 4;
            let i01 = (y0 * sw + x1) * 4;
            let i10 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let di = (dy * dw + dx) * 4;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w01 = fx * (1.0 - fy);
            let w10 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let a00 = f32::from(src.data[i00 + 3]);
            let a01 = f32::from(src.data[i01 + 3]);
            let a10 = f32::from(src.data[i10 + 3]);
            let a11 = f32::from(src.data[i11 + 3]);
            let out_a = a00 * w00 + a01 * w01 + a10 * w10 + a11 * w11;
            out.data[di + 3] = out_a.round().clamp(0.0, 255.0) as u8;
            if out_a > 1e-4 {
                let inv_a = 1.0 / out_a;
                for c in 0..3 {
                    let premul = f32::from(src.data[i00 + c]) * a00 * w00
                        + f32::from(src.data[i01 + c]) * a01 * w01
                        + f32::from(src.data[i10 + c]) * a10 * w10
                        + f32::from(src.data[i11 + c]) * a11 * w11;
                    out.data[di + c] = (premul * inv_a).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// Compose an `AtkNineGridNode` into an RGBA8 buffer of size `(dst_w, dst_h)`:
/// - `parts_type == 0`: Divide 1 sprite using `(top, bottom, left, right)` logical margins
/// - `parts_type == 1`: Compose 9 consecutive sprites (`TL, T, TR, L, C, R, BL, B, BR`)
/// - `render_type == 0`: Scale edges/center with bilinear interpolation
/// - `render_type == 1`: Tile edges/center
pub fn render_ninegrid_rgba<F>(
    ng: &NineGridNodeData,
    dst_w: u32,
    dst_h: u32,
    ui_scale: f32,
    mut fetch_part: F,
) -> Option<RgbaSurface>
where
    F: FnMut(u32, usize) -> Option<(RgbaSurface, u32)>,
{
    let w = dst_w.max(1);
    let h = dst_h.max(1);
    let mut out = RgbaSurface::new_zero(w, h);

    let fill_patch = |patch: &RgbaSurface, pw: u32, ph: u32| -> RgbaSurface {
        if ng.render_type == 1 {
            tile_rgba(patch, pw, ph)
        } else {
            resize_rgba_bilinear(patch, pw, ph)
        }
    };

    if ng.parts_type == 1 {
        let mut parts = Vec::with_capacity(9);
        for i in 0..9usize {
            let (p, div) = fetch_part(ng.parts_list_id, ng.part_id as usize + i)?;
            let sf = ui_scale / (div.max(1) as f32);
            let scaled = if (sf - 1.0).abs() < 1e-3 {
                p
            } else {
                let sw = ((p.width as f32) * sf).round().max(1.0) as u32;
                let sh = ((p.height as f32) * sf).round().max(1.0) as u32;
                resize_rgba_bilinear(&p, sw, sh)
            };
            parts.push(scaled);
        }
        let lw = parts[0].width.min(w);
        let rw = parts[2].width.min(w.saturating_sub(lw));
        let th = parts[0].height.min(h);
        let bh = parts[6].height.min(h.saturating_sub(th));
        let cw = w.saturating_sub(lw + rw);
        let ch = h.saturating_sub(th + bh);

        // 4 corners
        out.blit_from(&parts[0].crop(0, 0, lw, th), 0, 0);
        out.blit_from(&parts[2].crop(0, 0, rw, th), w - rw, 0);
        out.blit_from(&parts[6].crop(0, 0, lw, bh), 0, h - bh);
        out.blit_from(&parts[8].crop(0, 0, rw, bh), w - rw, h - bh);

        // Top & bottom edges
        if cw > 0 {
            if th > 0 {
                out.blit_from(&fill_patch(&parts[1], cw, th), lw, 0);
            }
            if bh > 0 {
                out.blit_from(&fill_patch(&parts[7], cw, bh), lw, h - bh);
            }
        }
        // Left & right edges
        if ch > 0 {
            if lw > 0 {
                out.blit_from(&fill_patch(&parts[3], lw, ch), 0, th);
            }
            if rw > 0 {
                out.blit_from(&fill_patch(&parts[5], rw, ch), w - rw, th);
            }
        }
        // Center
        if cw > 0 && ch > 0 {
            out.blit_from(&fill_patch(&parts[4], cw, ch), lw, th);
        }
    } else {
        let (spr, div) = fetch_part(ng.parts_list_id, ng.part_id as usize)?;
        let sw = spr.width;
        let sh = spr.height;
        let t_log = ng.top.max(0) as u32;
        let b_log = ng.bottom.max(0) as u32;
        let l_log = ng.left.max(0) as u32;
        let r_log = ng.right.max(0) as u32;

        let t_s = (t_log * div).min(sh);
        let b_s = (b_log * div).min(sh.saturating_sub(t_s));
        let l_s = (l_log * div).min(sw);
        let r_s = (r_log * div).min(sw.saturating_sub(l_s));

        let t_d = ((t_log as f32) * ui_scale).round().min(h as f32) as u32;
        let b_d = ((b_log as f32) * ui_scale)
            .round()
            .min((h.saturating_sub(t_d)) as f32) as u32;
        let l_d = ((l_log as f32) * ui_scale).round().min(w as f32) as u32;
        let r_d = ((r_log as f32) * ui_scale)
            .round()
            .min((w.saturating_sub(l_d)) as f32) as u32;
        let cw = w.saturating_sub(l_d + r_d);
        let ch = h.saturating_sub(t_d + b_d);

        let xs_s = [0, l_s, sw - r_s, sw];
        let ys_s = [0, t_s, sh - b_s, sh];
        let xs_d = [0, l_d, l_d + cw, w];
        let ys_d = [0, t_d, t_d + ch, h];

        for gy in 0..3 {
            for gx in 0..3 {
                let dw_c = xs_d[gx + 1].saturating_sub(xs_d[gx]);
                let dh_c = ys_d[gy + 1].saturating_sub(ys_d[gy]);
                let sw_c = xs_s[gx + 1].saturating_sub(xs_s[gx]);
                let sh_c = ys_s[gy + 1].saturating_sub(ys_s[gy]);
                if dw_c == 0 || dh_c == 0 || sw_c == 0 || sh_c == 0 {
                    continue;
                }
                let patch = spr.crop(xs_s[gx], ys_s[gy], sw_c, sh_c);
                let rendered = if gx == 1 || gy == 1 {
                    fill_patch(&patch, dw_c, dh_c)
                } else {
                    resize_rgba_bilinear(&patch, dw_c, dh_c)
                };
                out.blit_from(&rendered, xs_d[gx], ys_d[gy]);
            }
        }
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitive_ui_ps_formula_and_bt601_grayscale_match_dx11() {
        // Basic MulRGB + AddRGB + VertexColor + clamping
        let params = PrimitiveUiParams {
            mul_rgb: [50, 100, 200],
            add_rgb: [51, -255, 0],
            vertex_color: [1.0, 0.5, 1.0, 0.8],
            alpha: 255,
            remap: RemapParams::IDENTITY,
        };
        let out = shade_primitive_ui_pixel([0.4, 0.6, 0.8, 0.5], &params);
        // R: 0.4 * 0.5 * 1.0 + 51/255 = 0.2 + 0.2 = 0.4
        assert!((out[0] - 0.4).abs() < 1e-5);
        // G: 0.6 * 1.0 * 0.5 - 1.0 = -0.7 -> clamped to 0.0
        assert!((out[1] - 0.0).abs() < 1e-5);
        // B: 0.8 * 2.0 * 1.0 + 0.0 = 1.6 -> clamped to 1.0
        assert!((out[2] - 1.0).abs() < 1e-5);
        // A: 0.5 * 0.8 * 1.0 = 0.4 (AddRGB never affects Alpha!)
        assert!((out[3] - 0.4).abs() < 1e-5);

        // BT.601 Grayscale
        let gray_params = PrimitiveUiParams {
            remap: RemapParams::GRAYSCALE_BT601,
            ..Default::default()
        };
        let g = shade_primitive_ui_pixel([1.0, 0.5, 0.25, 0.9], &gray_params);
        let expected_luma = 0.299 * 1.0 + 0.587 * 0.5 + 0.114 * 0.25;
        assert!((g[0] - expected_luma).abs() < 1e-5);
        assert!((g[1] - expected_luma).abs() < 1e-5);
        assert!((g[2] - expected_luma).abs() < 1e-5);
        assert!((g[3] - 0.9).abs() < 1e-5);
    }

    #[test]
    fn all_8_dx11_blend_modes_match_specification() {
        let dst = [0.6, 0.4, 0.2];
        let src = [0.5, 0.8, 0.4, 0.5];

        // 0: Normal
        let n = blend_pixel(dst, src, BlendMode::Normal);
        assert!((n[0] - 0.55).abs() < 1e-5);
        assert!((n[1] - 0.60).abs() < 1e-5);
        assert!((n[2] - 0.30).abs() < 1e-5);

        // 1: Opaque
        assert_eq!(blend_pixel(dst, src, BlendMode::Opaque), [0.5, 0.8, 0.4]);

        // 2: Additive (dst + src * a)
        let add = blend_pixel(dst, src, BlendMode::Additive);
        assert!((add[0] - 0.85).abs() < 1e-5);
        assert!((add[1] - 0.80).abs() < 1e-5);
        assert!((add[2] - 0.40).abs() < 1e-5);

        // 3: Subtractive (dst - src * a)
        let sub = blend_pixel(dst, src, BlendMode::Subtractive);
        assert!((sub[0] - 0.35).abs() < 1e-5);
        assert!((sub[1] - 0.00).abs() < 1e-5);
        assert!((sub[2] - 0.00).abs() < 1e-5);

        // 4: Multiply (dst * src)
        let mul = blend_pixel(dst, src, BlendMode::Multiply);
        assert!((mul[0] - 0.30).abs() < 1e-5);
        assert!((mul[1] - 0.32).abs() < 1e-5);
        assert!((mul[2] - 0.08).abs() < 1e-5);

        // 5: Replace
        assert_eq!(blend_pixel(dst, src, BlendMode::Replace), [0.5, 0.8, 0.4]);

        // 6: Darken (min)
        assert_eq!(blend_pixel(dst, src, BlendMode::Darken), [0.5, 0.4, 0.2]);

        // 7: Lighten (max)
        assert_eq!(blend_pixel(dst, src, BlendMode::Lighten), [0.6, 0.8, 0.4]);
    }

    #[test]
    fn mirror_tile_alternates_horizontal_and_vertical_periods() {
        // 3x1 horizontal gradient [10, 20, 30]
        let mut s = RgbaSurface::new_zero(3, 1);
        s.put_pixel(0, 0, [10, 0, 0, 255]);
        s.put_pixel(1, 0, [20, 0, 0, 255]);
        s.put_pixel(2, 0, [30, 0, 0, 255]);
        let m = mirror_tile_rgba(&s, 8, 1);
        let reds: Vec<u8> = (0..8).map(|x| m.pixel(x, 0)[0]).collect();
        assert_eq!(reds, vec![10, 20, 30, 30, 20, 10, 10, 20]);
    }

    #[test]
    fn rotate_90_ccw_and_cw_invert_each_other() {
        let mut s = RgbaSurface::new_zero(3, 2);
        for y in 0..2 {
            for x in 0..3 {
                s.put_pixel(x, y, [(x * 40) as u8, (y * 100) as u8, 128, 255]);
            }
        }
        let ccw = rotate_rgba_bilinear(&s, -90.0);
        assert_eq!((ccw.width, ccw.height), (2, 3));
        // Top-right of src (2, 0) -> top-left of ccw (0, 0)
        assert_eq!(ccw.pixel(0, 0), s.pixel(2, 0));
        // Back via +90 deg CW recovers original identically
        let back = rotate_rgba_bilinear(&ccw, 90.0);
        assert_eq!(back, s);
    }

    #[test]
    fn ninegrid_divide_and_compose_modes_render_corners_and_center() {
        // parts_type = 0 (Divide): 6x6 sprite with distinct corners (red) and center (green)
        let mut src = RgbaSurface::new_zero(6, 6);
        for y in 0..6 {
            for x in 0..6 {
                let is_center = (2..4).contains(&x) && (2..4).contains(&y);
                let col = if is_center {
                    [0, 200, 0, 255]
                } else {
                    [200, 0, 0, 255]
                };
                src.put_pixel(x, y, col);
            }
        }
        let ng_div = NineGridNodeData {
            parts_list_id: 1,
            part_id: 0,
            parts_type: 0,
            render_type: 0,
            top: 2,
            bottom: 2,
            left: 2,
            right: 2,
            blend_mode: 0,
            unk13: 0,
        };
        let out_div = render_ninegrid_rgba(&ng_div, 12, 12, 1.0, |_, _| Some((src.clone(), 1)))
            .expect("divide ninegrid");
        assert_eq!(out_div.pixel(0, 0), [200, 0, 0, 255]);
        assert_eq!(out_div.pixel(6, 6), [0, 200, 0, 255]);
        assert_eq!(out_div.pixel(11, 11), [200, 0, 0, 255]);

        // parts_type = 1 (Compose, render_type = 1 Tile): 9 distinct solid 2x2 parts
        let ng_cmp = NineGridNodeData {
            parts_list_id: 2,
            part_id: 0,
            parts_type: 1,
            render_type: 1,
            top: 2,
            bottom: 2,
            left: 2,
            right: 2,
            blend_mode: 0,
            unk13: 0,
        };
        let out_cmp = render_ninegrid_rgba(&ng_cmp, 10, 10, 1.0, |_, idx| {
            let mut p = RgbaSurface::new_zero(2, 2);
            let v = ((idx + 1) * 25) as u8;
            for y in 0..2 {
                for x in 0..2 {
                    p.put_pixel(x, y, [v, 10, 20, 255]);
                }
            }
            Some((p, 1))
        })
        .expect("compose ninegrid");
        // TL corner (part 0 -> 25), Center (part 4 -> 125), BR corner (part 8 -> 225)
        assert_eq!(out_cmp.pixel(0, 0)[0], 25);
        assert_eq!(out_cmp.pixel(5, 5)[0], 125);
        assert_eq!(out_cmp.pixel(9, 9)[0], 225);
    }
}
