//! Stress-test 3D backdrop generators for translucent UI themes (`T3..=T7`).
//!
//! Covers 4 adversarial scene regimes:
//! 1. [`StressBackground::DarkNight`]: dark nocturnal vista (`L ≈ 20..36`)
//! 2. [`StressBackground::BrightSnow`]: blinding snowfield (`L ≈ 245`)
//! 3. [`StressBackground::SharpSplitBw`]: razor-sharp black/white vertical & quadrant split
//! 4. [`StressBackground::HighFreqColor`]: high-frequency saturated chromatic interference pattern

use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StressBackground {
    DarkNight,
    BrightSnow,
    SharpSplitBw,
    HighFreqColor,
}

impl StressBackground {
    pub const ALL: [Self; 4] = [
        Self::DarkNight,
        Self::BrightSnow,
        Self::SharpSplitBw,
        Self::HighFreqColor,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::DarkNight => "dark_night",
            Self::BrightSnow => "bright_snow",
            Self::SharpSplitBw => "sharp_split_bw",
            Self::HighFreqColor => "high_freq_color",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::DarkNight => "DarkNight",
            Self::BrightSnow => "BrightSnow",
            Self::SharpSplitBw => "SharpSplitBW",
            Self::HighFreqColor => "HighFreqColor",
        }
    }
}

/// Deterministic stress background generator (`width × height` RGB8).
pub fn generate_background(kind: StressBackground, width: u32, height: u32) -> RgbImage {
    let mut img = RgbImage::new(width, height);
    let wf = width.max(1) as f32;
    let hf = height.max(1) as f32;

    match kind {
        StressBackground::DarkNight => {
            for y in 0..height {
                let ny = y as f32 / hf;
                for x in 0..width {
                    let nx = x as f32 / wf;
                    let wave = (nx * 5.0 + ny * 3.0).sin() * 4.0;
                    let r = (16.0 + ny * 14.0 + wave * 0.5).clamp(8.0, 42.0) as u8;
                    let g = (20.0 + ny * 18.0 + wave * 0.6).clamp(10.0, 48.0) as u8;
                    let b = (32.0 + (1.0 - ny) * 16.0 + wave).clamp(16.0, 62.0) as u8;
                    // Deterministic sparse faint stars in upper half
                    let h = hash2d(x, y);
                    let px = if ny < 0.55 && (h & 0x3FF) == 0 {
                        let s = 120 + ((h >> 10) & 0x3F) as u8;
                        Rgb([s, s, s.saturating_add(15)])
                    } else {
                        Rgb([r, g, b])
                    };
                    img.put_pixel(x, y, px);
                }
            }
        }
        StressBackground::BrightSnow => {
            // Target mean luminance ≈ 245 with subtle snowdrift contours
            for y in 0..height {
                let ny = y as f32 / hf;
                for x in 0..width {
                    let nx = x as f32 / wf;
                    let drift = (nx * 7.5 + ny * 2.5).sin() * 4.0
                        + (nx * 19.0 - ny * 11.0).cos() * 2.5;
                    let r = (242.0 + drift).clamp(232.0, 255.0) as u8;
                    let g = (245.0 + drift).clamp(235.0, 255.0) as u8;
                    let b = (250.0 + drift * 0.7).clamp(240.0, 255.0) as u8;
                    img.put_pixel(x, y, Rgb([r, g, b]));
                }
            }
        }
        StressBackground::SharpSplitBw => {
            let mid_x = width / 2;
            let split_y = (height * 3) / 4;
            for y in 0..height {
                for x in 0..width {
                    let bright = if y < split_y {
                        x >= mid_x
                    } else {
                        // Reverse polarity in bottom quarter to stress bottom bevel & buttons
                        x < mid_x
                    };
                    let px = if bright {
                        Rgb([246, 248, 252])
                    } else {
                        Rgb([16, 18, 24])
                    };
                    img.put_pixel(x, y, px);
                }
            }
        }
        StressBackground::HighFreqColor => {
            for y in 0..height {
                let yf = y as f32;
                for x in 0..width {
                    let xf = x as f32;
                    let checker = ((x / 12) + (y / 12)) & 1;
                    let sr = ((xf * 0.17 + yf * 0.09).sin() * 0.5 + 0.5) * 220.0;
                    let sg = ((xf * 0.11 - yf * 0.19).cos() * 0.5 + 0.5) * 220.0;
                    let sb = (((xf + yf) * 0.14).sin() * 0.5 + 0.5) * 220.0;
                    let boost = if checker == 0 { 25.0 } else { -20.0 };
                    let r = (sr + boost).clamp(15.0, 250.0) as u8;
                    let g = (sg - boost).clamp(15.0, 250.0) as u8;
                    let b = (sb + boost * 0.5).clamp(15.0, 250.0) as u8;
                    img.put_pixel(x, y, Rgb([r, g, b]));
                }
            }
        }
    }

    img
}

/// Crop a sub-rectangle from a full-screen background (clamping safely to edge).
pub fn crop_background(bg: &RgbImage, origin_x: i32, origin_y: i32, w: u32, h: u32) -> RgbImage {
    let (bw, bh) = bg.dimensions();
    let mut out = RgbImage::new(w, h);
    if bw == 0 || bh == 0 {
        return out;
    }
    for y in 0..h {
        let sy = (origin_y + y as i32).clamp(0, bh as i32 - 1) as u32;
        for x in 0..w {
            let sx = (origin_x + x as i32).clamp(0, bw as i32 - 1) as u32;
            out.put_pixel(x, y, *bg.get_pixel(sx, sy));
        }
    }
    out
}

/// Composite a rendered window image back into a full-screen background at `(origin_x, origin_y)`.
pub fn paste_window_onto_frame(
    full_bg: &RgbImage,
    window: &RgbImage,
    origin_x: i32,
    origin_y: i32,
) -> RgbImage {
    let mut frame = full_bg.clone();
    let (fw, fh) = frame.dimensions();
    let (ww, wh) = window.dimensions();
    for y in 0..wh {
        let dy = origin_y + y as i32;
        if dy < 0 || dy >= fh as i32 {
            continue;
        }
        for x in 0..ww {
            let dx = origin_x + x as i32;
            if dx < 0 || dx >= fw as i32 {
                continue;
            }
            frame.put_pixel(dx as u32, dy as u32, *window.get_pixel(x, y));
        }
    }
    frame
}

#[inline]
fn hash2d(x: u32, y: u32) -> u32 {
    let mut h = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_luma(img: &RgbImage) -> f32 {
        let mut sum = 0.0f64;
        for p in img.pixels() {
            sum += 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
        }
        (sum / (img.width() as f64 * img.height() as f64)) as f32
    }

    #[test]
    fn stress_backgrounds_hit_target_luminance_and_contrast_regimes() {
        let dark = generate_background(StressBackground::DarkNight, 160, 120);
        let dark_l = mean_luma(&dark);
        assert!(dark_l > 10.0 && dark_l < 45.0, "dark mean luma={dark_l}");

        let snow = generate_background(StressBackground::BrightSnow, 160, 120);
        let snow_l = mean_luma(&snow);
        assert!(
            (snow_l - 245.0).abs() <= 6.0,
            "snow mean luma should be ~245, got {snow_l}"
        );

        let split = generate_background(StressBackground::SharpSplitBw, 160, 120);
        assert!(split.get_pixel(20, 20)[0] < 30);
        assert!(split.get_pixel(140, 20)[0] > 230);

        let hf = generate_background(StressBackground::HighFreqColor, 160, 120);
        let mut min_r = 255u8;
        let mut max_r = 0u8;
        for p in hf.pixels() {
            min_r = min_r.min(p[0]);
            max_r = max_r.max(p[0]);
        }
        assert!(max_r - min_r > 180, "high-freq color lacks dynamic range");
    }
}
