//! High-fidelity `ui/uld/WKSMission.uld` (`990×642`) Cosmic Exploration mission board renderer
//! for `WksMissionBoardReader` 8-theme positive (`UIColor[1]` + forced white override) and
//! negative (`440×302` narrow panel + confusable title) regression testing.

use std::sync::Arc;

use ffprofile::SqPackReader;
use image::RgbImage;

use crate::font_sw::{NativeFontEngine, TextDrawParams};
use crate::ground_truth::{RectPx, WksMissionGroundTruth, WksMissionVariant};
use crate::scenes::UldTextureCache;
use crate::scenes::backgrounds::StressBackground;
use crate::shader_sw::{
    BlendMode, CanvasF32, PrimitiveUiParams, apply_primitive_ui_ps, render_ninegrid_rgba,
    resize_rgba_bilinear,
};
use crate::uicolor::{UiColorTable, UiTheme};
use crate::uld::{NineGridNodeData, UldFile, UldNode};

#[derive(Debug, Clone)]
pub struct WksMissionParams {
    pub variant: WksMissionVariant,
    pub theme: UiTheme,
    pub ui_scale: f32,
    pub title_text: String,
    pub panel_width_log: f32,
    pub panel_height_log: f32,
}

impl WksMissionParams {
    pub fn positive_uicolor1(theme: UiTheme, ui_scale: f32) -> Self {
        Self {
            variant: WksMissionVariant::PositiveUiColor1,
            theme,
            ui_scale,
            title_text: "探索任务".to_string(),
            panel_width_log: WksMissionRenderer::LOGICAL_W,
            panel_height_log: WksMissionRenderer::LOGICAL_H,
        }
    }

    pub fn positive_white_title(theme: UiTheme, ui_scale: f32) -> Self {
        Self {
            variant: WksMissionVariant::PositiveWhiteTitle,
            theme,
            ui_scale,
            title_text: "探索任务".to_string(),
            panel_width_log: WksMissionRenderer::LOGICAL_W,
            panel_height_log: WksMissionRenderer::LOGICAL_H,
        }
    }

    pub fn negative_narrow_info(theme: UiTheme, ui_scale: f32) -> Self {
        Self {
            variant: WksMissionVariant::NegativeNarrowInfo,
            theme,
            ui_scale,
            // Even with identical title text, 440-wide panel lacks the right-half N9 divider!
            title_text: "探索任务".to_string(),
            panel_width_log: 440.0,
            panel_height_log: 302.0,
        }
    }

    pub fn negative_confusable_title(theme: UiTheme, ui_scale: f32, title: &str) -> Self {
        Self {
            variant: WksMissionVariant::NegativeConfusableTitle,
            theme,
            ui_scale,
            title_text: title.to_string(),
            panel_width_log: WksMissionRenderer::LOGICAL_W,
            panel_height_log: WksMissionRenderer::LOGICAL_H,
        }
    }
}

/// High-fidelity renderer for `ui/uld/WKSMission.uld` (`990×642`).
pub struct WksMissionRenderer {
    pub uld: UldFile,
    pub uicolors: Arc<UiColorTable>,
    pub fonts: Arc<NativeFontEngine>,
    pub tex_cache: Arc<UldTextureCache>,
}

impl WksMissionRenderer {
    pub const LOGICAL_W: f32 = 990.0;
    pub const LOGICAL_H: f32 = 642.0;

    pub fn load(
        reader: &Arc<SqPackReader>,
        uicolors: Arc<UiColorTable>,
        fonts: Arc<NativeFontEngine>,
        tex_cache: Arc<UldTextureCache>,
    ) -> anyhow::Result<Self> {
        let uld = UldFile::parse(&reader.read_bytes("ui/uld/WKSMission.uld")?)?;
        Ok(Self {
            uld,
            uicolors,
            fonts,
            tex_cache,
        })
    }

    pub fn pixel_size(w_log: f32, h_log: f32, ui_scale: f32) -> (u32, u32) {
        (
            (w_log * ui_scale).round().max(1.0) as u32,
            (h_log * ui_scale).round().max(1.0) as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ninegrid(
        &self,
        canvas: &mut CanvasF32,
        ng: &NineGridNodeData,
        theme: UiTheme,
        x_log: f32,
        y_log: f32,
        w_log: f32,
        h_log: f32,
        ui_scale: f32,
        alpha: u8,
        mul_rgb: [u16; 3],
    ) {
        let pw = (w_log * ui_scale).round().max(1.0) as u32;
        let ph = (h_log * ui_scale).round().max(1.0) as u32;
        let Some(composed) = render_ninegrid_rgba(ng, pw, ph, ui_scale, |pl_id, idx| {
            self.tex_cache.get_part_rgba(&self.uld, pl_id, idx, theme)
        }) else {
            return;
        };
        let shaded = apply_primitive_ui_ps(
            &composed,
            &PrimitiveUiParams {
                mul_rgb,
                alpha,
                ..Default::default()
            },
        );
        canvas.blend_surface(
            &shaded,
            (x_log * ui_scale).round() as i32,
            (y_log * ui_scale).round() as i32,
            BlendMode::from_u8(ng.blend_mode),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_image_part(
        &self,
        canvas: &mut CanvasF32,
        parts_list_id: u32,
        part_idx: usize,
        theme: UiTheme,
        x_log: f32,
        y_log: f32,
        w_log: f32,
        h_log: f32,
        ui_scale: f32,
        alpha: u8,
        mul_rgb: [u16; 3],
        blend: BlendMode,
    ) {
        let Some((base, _)) =
            self.tex_cache
                .get_part_rgba(&self.uld, parts_list_id, part_idx, theme)
        else {
            return;
        };
        let pw = (w_log * ui_scale).round().max(1.0) as u32;
        let ph = (h_log * ui_scale).round().max(1.0) as u32;
        let sized = resize_rgba_bilinear(&base, pw, ph);
        let shaded = apply_primitive_ui_ps(
            &sized,
            &PrimitiveUiParams {
                mul_rgb,
                alpha,
                ..Default::default()
            },
        );
        canvas.blend_surface(
            &shaded,
            (x_log * ui_scale).round() as i32,
            (y_log * ui_scale).round() as i32,
            blend,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_title_text(
        &self,
        canvas: &mut CanvasF32,
        node: &UldNode,
        text: &str,
        theme: UiTheme,
        ax: f32,
        ay: f32,
        aw: f32,
        ah: f32,
        ui_scale: f32,
        override_fg: Option<[u8; 4]>,
    ) {
        let Some(t) = node.as_text() else {
            return;
        };
        let fg = override_fg.unwrap_or_else(|| {
            if t.uses_uicolor_fg() {
                self.uicolors
                    .get_or(t.color_raw, theme, [255, 255, 255, 255])
            } else {
                crate::uld::TextNodeData::raw_color_rgba(t.color_raw)
            }
        });
        let ed = if t.uses_uicolor_edge() {
            self.uicolors.get_or(t.edge_raw, theme, [0, 0, 0, 255])
        } else {
            crate::uld::TextNodeData::raw_color_rgba(t.edge_raw)
        };
        self.fonts.draw_text(
            canvas,
            text,
            TextDrawParams {
                x_log: ax,
                y_log: ay,
                w_log: aw,
                h_log: ah,
                font_type: t.font_type,
                font_size: t.font_size,
                alignment: t.alignment,
                fg_rgba: fg,
                edge_rgba: ed,
                has_edge: t.has_edge(),
                has_shadow: t.has_drop_shadow(),
                ui_scale,
                char_spacing: t.char_spacing,
            },
        );
    }

    /// Render `WKSMission` (`Comp 1039` + mission list rows) onto `bg_rgb`.
    pub fn render_window(&self, bg_rgb: &RgbImage, params: &WksMissionParams) -> RgbImage {
        let lw = params.panel_width_log;
        let lh = params.panel_height_log;
        let mut canvas = CanvasF32::from_rgb_image(bg_rgb);
        let theme = params.theme;
        let s = params.ui_scale;
        let c1039 = self.uld.component(1039).expect("WKSMission Comp 1039");

        // 1. Semi-transparent blue-violet body `N17` & `N16` (`WKSWindow.tex`, `theme_flag = 0x00`)
        let body_w = (lw - 34.0).max(40.0);
        let body_h = (lh - 38.0).max(40.0);
        if let Some(n17) = c1039.node(17).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                &mut canvas,
                n17,
                theme,
                17.0,
                22.0,
                body_w,
                body_h,
                s,
                218,
                [100, 100, 100],
            );
        }
        if let Some(n16) = c1039.node(16).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                &mut canvas,
                n16,
                theme,
                17.0,
                22.0,
                body_w,
                body_h,
                s,
                175,
                [90, 90, 90],
            );
        }

        // 2. Decorative grid overlay `N14` (`WKSHudLine_Corner.tex`, `a=51`)
        if let Some(n14) = c1039.node(14).and_then(|n| n.as_image()) {
            self.draw_image_part(
                &mut canvas,
                n14.parts_list_id,
                n14.part_id as usize,
                theme,
                17.0,
                22.0,
                body_w,
                body_h,
                s,
                c1039.node(14).map_or(51, |n| n.alpha),
                [100, 100, 100],
                BlendMode::from_u8(n14.blend_mode),
            );
        }

        // 3. Outer metallic frame `N3` (`WKSWindowFrame.tex`, `mul=(80,80,80)`) & gold top ruler `N2`
        if let Some(n3) = c1039.node(3).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                &mut canvas,
                n3,
                theme,
                0.0,
                0.0,
                lw,
                lh,
                s,
                255,
                [80, 80, 80],
            );
        }
        if let Some(n2) = c1039.node(2).and_then(|n| n.as_image()) {
            self.draw_image_part(
                &mut canvas,
                n2.parts_list_id,
                n2.part_id as usize,
                theme,
                45.0,
                5.0,
                (lw - 90.0).max(20.0),
                12.0,
                s,
                255,
                [100, 100, 100],
                BlendMode::Normal,
            );
        }

        // 4. Full-width glowing horizontal accent line `N9` (`y = 53..58`, `WKSWindow.tex`, `bm=2 Additive`)
        let line_w = (lw - 56.0).max(40.0);
        if let Some(n9) = c1039.node(9) {
            if let Some(ng) = n9.as_ninegrid() {
                self.draw_ninegrid(
                    &mut canvas,
                    ng,
                    theme,
                    28.0,
                    53.0,
                    line_w,
                    16.0,
                    s,
                    255,
                    [100, 100, 100],
                );
            } else if let Some(im) = n9.as_image() {
                self.draw_image_part(
                    &mut canvas,
                    im.parts_list_id,
                    im.part_id as usize,
                    theme,
                    28.0,
                    53.0,
                    line_w,
                    16.0,
                    s,
                    255,
                    [100, 100, 100],
                    BlendMode::from_u8(im.blend_mode),
                );
            }
        }

        // 5. Close button `N8` (`Comp 1009`)
        if let Some(c1009) = self.uld.component(1009)
            && let Some(im) = c1009.nodes.iter().find_map(|n| n.as_image())
        {
            self.draw_image_part(
                &mut canvas,
                im.parts_list_id,
                im.part_id as usize,
                theme,
                lw - 42.0,
                26.0,
                24.0,
                24.0,
                s,
                255,
                [100, 100, 100],
                BlendMode::Normal,
            );
        }

        // 6. Main title `N6 (30, 28, 160×31)`: either `UIColor[1]` or white override
        let override_fg = match params.variant {
            WksMissionVariant::PositiveWhiteTitle => Some([248, 250, 255, 255]),
            WksMissionVariant::PositiveUiColor1
            | WksMissionVariant::NegativeNarrowInfo
            | WksMissionVariant::NegativeConfusableTitle => None,
        };
        if let Some(n6) = c1039.node(6) {
            self.draw_title_text(
                &mut canvas,
                n6,
                &params.title_text,
                theme,
                30.0,
                28.0,
                160.0,
                31.0,
                s,
                override_fg,
            );
        }

        // 7. Authentic interior mission board rows (left list + right details on full-width board)
        let mission_entries = [
            "A-1 高精度复合板紧急调配",
            "A-2 月面基地用精密合金量产",
            "A-3 晶体核心稳定化测试",
            "EX  星际航道耐压组件加工",
        ];
        if let Some(n6) = c1039.node(6) {
            for (i, &label) in mission_entries.iter().enumerate() {
                let ry = 92.0 + (i as f32) * 44.0;
                if ry + 36.0 > lh - 28.0 {
                    break;
                }
                let row_w = (lw * 0.44).clamp(160.0, 380.0);
                canvas.fill_rect_rgba(
                    (32.0 * s).round() as i32,
                    (ry * s).round() as i32,
                    (row_w * s).round() as u32,
                    (34.0 * s).round() as u32,
                    if i == 0 {
                        [52, 74, 148, 190]
                    } else {
                        [34, 46, 98, 145]
                    },
                );
                self.fonts.draw_text(
                    &mut canvas,
                    label,
                    TextDrawParams {
                        x_log: 42.0,
                        y_log: ry + 7.0,
                        w_log: row_w - 16.0,
                        h_log: 20.0,
                        font_type: 0,
                        font_size: 14,
                        alignment: 3,
                        fg_rgba: [238, 242, 252, 255],
                        edge_rgba: [18, 24, 48, 255],
                        has_edge: false,
                        has_shadow: true,
                        ui_scale: s,
                        char_spacing: 0,
                    },
                );
            }
            let _ = n6;
        }

        canvas.to_rgb_image()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_ground_truth(
        &self,
        sample_id: String,
        image_rel_path: String,
        params: &WksMissionParams,
        background: StressBackground,
        frame_w: u32,
        frame_h: u32,
        origin_px: (i32, i32),
    ) -> WksMissionGroundTruth {
        let ox = origin_px.0 as f32;
        let oy = origin_px.1 as f32;
        let s = params.ui_scale;
        let expected_open = matches!(
            params.variant,
            WksMissionVariant::PositiveUiColor1 | WksMissionVariant::PositiveWhiteTitle
        );
        WksMissionGroundTruth {
            sample_id,
            image_rel_path,
            variant: params.variant,
            expected_open,
            theme_id: params.theme.id(),
            theme_code: params.theme.code().to_string(),
            ui_scale: params.ui_scale,
            background,
            frame_width: frame_w,
            frame_height: frame_h,
            window_origin_px: origin_px,
            title_text: params.title_text.clone(),
            window_rect_px: RectPx::from_logical(
                ox,
                oy,
                0.0,
                0.0,
                params.panel_width_log,
                params.panel_height_log,
                s,
            ),
        }
    }
}
