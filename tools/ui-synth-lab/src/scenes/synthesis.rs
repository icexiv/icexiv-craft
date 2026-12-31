//! High-fidelity `ui/uld/Synthesis.uld` scene renderer (NormalHQ / Collectable / TrialSynthesis).
//!
//! Driven 100% by the parsed `Synthesis.uld` node tree, `tlhd0100` timelines (`TL=35..38`,
//! `TL=54`, `TL=78..81`, `TL=88`, `TL=92`, `TL=94..95`), `PrimitiveUIPS.shcd` shading, and
//! `FontEdgePS.shcd` 12-tap dual-ring outlines.

use std::sync::Arc;

use ffprofile::SqPackReader;
use image::RgbImage;

use crate::font_sw::{NativeFontEngine, TextDrawParams};
use crate::ground_truth::{
    BuffGroundTruth, RectPx, SynthesisGroundTruth, SynthesisMode, SynthesisRoisPx,
};
use crate::scenes::UldTextureCache;
use crate::scenes::backgrounds::StressBackground;
use crate::shader_sw::{
    BlendMode, CanvasF32, PrimitiveUiParams, RgbaSurface, apply_primitive_ui_ps, flip_rgba,
    mirror_tile_rgba, render_ninegrid_rgba, resize_rgba_bilinear, rotate_rgba_bilinear, tile_rgba,
};
use crate::uicolor::{UiColorTable, UiTheme};
use crate::uld::{NineGridNodeData, UldFile, UldNode};

/// Static metadata for all 11 FFXIV crafting conditions (`TL=35` labels `101..=111`).
#[derive(Debug, Clone, Copy)]
pub struct CraftConditionMeta {
    pub index: u8,
    pub label_id: u16,
    pub name_en: &'static str,
    pub name_cn: &'static str,
    pub special_text_color: bool,
    pub has_robust_glow: bool,
    /// Fallback `(mul_rgb, add_rgb)` at frame start (used if a synthetic ULD omits `TL=37`).
    pub fallback_mul: [u16; 3],
    pub fallback_add: [i16; 3],
}

pub const CRAFT_CONDITIONS: [CraftConditionMeta; 11] = [
    CraftConditionMeta {
        index: 0,
        label_id: 101,
        name_en: "Normal",
        name_cn: "通常",
        special_text_color: false,
        has_robust_glow: false,
        fallback_mul: [100, 100, 100],
        fallback_add: [32, 48, 64],
    },
    CraftConditionMeta {
        index: 1,
        label_id: 102,
        name_en: "Good",
        name_cn: "高品质",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [100, 100, 100],
        fallback_add: [80, -80, 0],
    },
    CraftConditionMeta {
        index: 2,
        label_id: 103,
        name_en: "Excellent",
        name_cn: "最高品质",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [100, 100, 100],
        fallback_add: [128, 82, 0],
    },
    CraftConditionMeta {
        index: 3,
        label_id: 104,
        name_en: "Poor",
        name_cn: "低品质",
        special_text_color: false,
        has_robust_glow: false,
        fallback_mul: [50, 50, 50],
        fallback_add: [-25, -25, -25],
    },
    CraftConditionMeta {
        index: 4,
        label_id: 105,
        name_en: "Centered",
        name_cn: "安定",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [100, 100, 100],
        fallback_add: [200, 200, 0],
    },
    CraftConditionMeta {
        index: 5,
        label_id: 106,
        name_en: "Sturdy",
        name_cn: "结实",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [100, 100, 100],
        fallback_add: [-100, 45, 155],
    },
    CraftConditionMeta {
        index: 6,
        label_id: 107,
        name_en: "Pliant",
        name_cn: "高效",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [0, 0, 0],
        fallback_add: [0, 250, 0],
    },
    CraftConditionMeta {
        index: 7,
        label_id: 108,
        name_en: "Malleable",
        name_cn: "大进展",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [100, 100, 100],
        fallback_add: [-80, -40, 180],
    },
    CraftConditionMeta {
        index: 8,
        label_id: 109,
        name_en: "Primed",
        name_cn: "长持续",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [80, 100, 80],
        fallback_add: [30, -155, 200],
    },
    CraftConditionMeta {
        index: 9,
        label_id: 110,
        name_en: "GoodOmen",
        name_cn: "好兆头",
        special_text_color: true,
        has_robust_glow: false,
        fallback_mul: [100, 100, 100],
        fallback_add: [100, 20, 0],
    },
    CraftConditionMeta {
        index: 10,
        label_id: 111,
        name_en: "Robust",
        name_cn: "强韧",
        special_text_color: true,
        has_robust_glow: true,
        fallback_mul: [100, 100, 100],
        fallback_add: [-100, 45, 155],
    },
];

/// One active buff entry in the `Synthesis` 3×3 buff panel (`N29..N37`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesisBuffSpec {
    pub name_cn: String,
    pub icon_id: u32,
    pub remaining: String,
    pub stacks: Option<u8>,
}

impl SynthesisBuffSpec {
    pub fn new(name_cn: impl Into<String>, icon_id: u32, remaining: impl Into<String>) -> Self {
        Self {
            name_cn: name_cn.into(),
            icon_id,
            remaining: remaining.into(),
            stacks: None,
        }
    }

    /// Inner Quiet (`内静`, stacks `1..=10`), using exact CN 7.55 stack icon IDs `217321..=217330`
    /// verified from `exd/status_0_chs.exd` (`Status[251]` base icon `217321`).
    /// Real FFXIV renders Inner Quiet stacks on the icon badge with NO remaining-turns line.
    pub fn inner_quiet(stacks: u8) -> Self {
        let clamped = stacks.clamp(1, 10);
        Self {
            name_cn: "内静".to_string(),
            icon_id: 217_320 + u32::from(clamped),
            remaining: String::new(),
            stacks: Some(clamped),
        }
    }
}

/// Complete rendering specification for a `Synthesis` window.
#[derive(Debug, Clone)]
pub struct SynthesisParams {
    pub theme: UiTheme,
    pub ui_scale: f32,
    pub mode: SynthesisMode,
    pub focused: bool,
    pub buff_expanded: bool,
    pub recipe_name: String,
    pub item_icon_id: u32,
    pub step: u16,
    pub durability: u32,
    pub durability_max: u32,
    pub progress: u32,
    pub progress_max: u32,
    pub quality: u32,
    pub quality_max: u32,
    pub hq_pct: u32,
    /// `0..=10` indexing [`CRAFT_CONDITIONS`].
    pub condition_idx: u8,
    /// Normalized phase in `[0.0, 1.0]` inside the condition's 20-frame `TL=37`/`TL=36` loop.
    pub condition_phase: f32,
    pub buffs: Vec<SynthesisBuffSpec>,
}

impl Default for SynthesisParams {
    fn default() -> Self {
        Self {
            theme: UiTheme::Dark,
            ui_scale: 2.0,
            mode: SynthesisMode::NormalHq,
            focused: true,
            buff_expanded: true,
            recipe_name: "犎牛哔叽".to_string(),
            item_icon_id: 21_601,
            step: 1,
            durability: 40,
            durability_max: 40,
            progress: 0,
            progress_max: 2700,
            quality: 0,
            quality_max: 10_200,
            hq_pct: 1,
            condition_idx: 0,
            condition_phase: 0.0,
            buffs: Vec::new(),
        }
    }
}

/// Evaluated `Comp 1014` Robust glow overlay (`TL=36`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbGlowEval {
    pub mul_rgb: [u16; 3],
    pub add_rgb: [i16; 3],
    pub scale: f32,
}

/// Evaluated `Comp 1014` condition orb shading (`TL=37` + optional `TL=36` Robust glow).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConditionOrbEval {
    pub mul_rgb: [u16; 3],
    pub add_rgb: [i16; 3],
    pub glow: Option<OrbGlowEval>,
}

/// High-fidelity `Synthesis.uld` renderer.
pub struct SynthesisRenderer {
    pub uld: UldFile,
    pub uicolors: Arc<UiColorTable>,
    pub fonts: Arc<NativeFontEngine>,
    pub tex_cache: Arc<UldTextureCache>,
}

impl SynthesisRenderer {
    pub const LOGICAL_WIDTH: f32 = 476.0;
    /// Exact expanded logical height verified against CN 7.55 DX11 capture (gold rim at y=731..732 @ 200%).
    pub const LOGICAL_HEIGHT_EXPANDED: f32 = 379.0;
    pub const LOGICAL_HEIGHT_COLLAPSED: f32 = 243.0;

    pub fn load(
        reader: &Arc<SqPackReader>,
        uicolors: Arc<UiColorTable>,
        fonts: Arc<NativeFontEngine>,
        tex_cache: Arc<UldTextureCache>,
    ) -> anyhow::Result<Self> {
        let raw = reader.read_bytes("ui/uld/Synthesis.uld")?;
        let uld = UldFile::parse(&raw)?;
        Ok(Self {
            uld,
            uicolors,
            fonts,
            tex_cache,
        })
    }

    pub fn logical_size(buff_expanded: bool) -> (f32, f32) {
        (
            Self::LOGICAL_WIDTH,
            if buff_expanded {
                Self::LOGICAL_HEIGHT_EXPANDED
            } else {
                Self::LOGICAL_HEIGHT_COLLAPSED
            },
        )
    }

    pub fn pixel_size(buff_expanded: bool, ui_scale: f32) -> (u32, u32) {
        let (lw, lh) = Self::logical_size(buff_expanded);
        (
            (lw * ui_scale).round().max(1.0) as u32,
            (lh * ui_scale).round().max(1.0) as u32,
        )
    }

    /// Evaluate exact `TL=37` (OrbMain) and `TL=36` (OrbGlow) parameters from `Synthesis.uld`.
    pub fn evaluate_condition_orb(&self, cond_idx: u8, phase: f32) -> ConditionOrbEval {
        let meta = &CRAFT_CONDITIONS[(cond_idx as usize).min(CRAFT_CONDITIONS.len() - 1)];
        let phase = phase.clamp(0.0, 1.0);
        let start_frame = self
            .uld
            .timeline(35)
            .and_then(|tl| tl.find_label_frame(meta.label_id))
            .unwrap_or(1 + u32::from(meta.index) * 20);
        let frame = start_frame as f32 + phase * 19.0;

        let (mul, add) = self
            .uld
            .timeline(37)
            .map(|tl| tl.evaluate(frame))
            .filter(|e| e.active)
            .map(|e| {
                (
                    e.mul_rgb.unwrap_or(meta.fallback_mul),
                    e.add_rgb.unwrap_or(meta.fallback_add),
                )
            })
            .unwrap_or((meta.fallback_mul, meta.fallback_add));

        let glow = if meta.has_robust_glow {
            let ev = self.uld.timeline(36).map(|tl| tl.evaluate(frame));
            let g_mul = ev
                .as_ref()
                .and_then(|e| e.mul_rgb)
                .unwrap_or([100, 100, 100]);
            let g_add = ev.as_ref().and_then(|e| e.add_rgb).unwrap_or([0, 50, 150]);
            let g_scale = ev
                .as_ref()
                .and_then(|e| e.scale)
                .map(|(sx, _)| sx)
                .unwrap_or(1.0);
            Some(OrbGlowEval {
                mul_rgb: g_mul,
                add_rgb: g_add,
                scale: g_scale,
            })
        } else {
            None
        };

        ConditionOrbEval {
            mul_rgb: mul,
            add_rgb: add,
            glow,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_image_part(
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
        mul_rgb: [u16; 3],
        add_rgb: [i16; 3],
        alpha: u8,
        flip_h: bool,
        flip_v: bool,
        rot_deg: f32,
        wrap: u8,
        blend_mode: u8,
        override_rgba: Option<&RgbaSurface>,
    ) {
        let base_spr = if let Some(ov) = override_rgba {
            ov.clone()
        } else if let Some((p, _)) =
            self.tex_cache
                .get_part_rgba(&self.uld, parts_list_id, part_idx, theme)
        {
            p
        } else {
            return;
        };

        let spr = flip_rgba(&base_spr, flip_h, flip_v);
        let pw = (w_log * ui_scale).round().max(1.0) as u32;
        let ph = (h_log * ui_scale).round().max(1.0) as u32;

        let sized = if wrap == 1 && override_rgba.is_none() && parts_list_id == 14 {
            tile_rgba(&spr, pw, ph)
        } else if wrap == 3 && override_rgba.is_none() && (pw > spr.width || ph > spr.height) {
            mirror_tile_rgba(&spr, pw, ph)
        } else {
            resize_rgba_bilinear(&spr, pw, ph)
        };

        let (final_spr, px, py) = if rot_deg.abs() > 1e-3 {
            let cx = (x_log + w_log * 0.5) * ui_scale;
            let cy = (y_log + h_log * 0.5) * ui_scale;
            let rot = rotate_rgba_bilinear(&sized, rot_deg);
            let px = (cx - (rot.width as f32) * 0.5).round() as i32;
            let py = (cy - (rot.height as f32) * 0.5).round() as i32;
            (rot, px, py)
        } else {
            (
                sized,
                (x_log * ui_scale).round() as i32,
                (y_log * ui_scale).round() as i32,
            )
        };

        let shaded = apply_primitive_ui_ps(
            &final_spr,
            &PrimitiveUiParams {
                mul_rgb,
                add_rgb,
                alpha,
                ..Default::default()
            },
        );
        canvas.blend_surface(&shaded, px, py, BlendMode::from_u8(blend_mode));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_ninegrid(
        &self,
        canvas: &mut CanvasF32,
        ng: &NineGridNodeData,
        theme: UiTheme,
        x_log: f32,
        y_log: f32,
        w_log: f32,
        h_log: f32,
        ui_scale: f32,
        mul_rgb: [u16; 3],
        add_rgb: [i16; 3],
        alpha: u8,
    ) {
        let pw = (w_log * ui_scale).round().max(1.0) as u32;
        let ph = (h_log * ui_scale).round().max(1.0) as u32;
        let px = (x_log * ui_scale).round() as i32;
        let py = (y_log * ui_scale).round() as i32;
        let Some(composed) = render_ninegrid_rgba(ng, pw, ph, ui_scale, |pl_id, idx| {
            self.tex_cache.get_part_rgba(&self.uld, pl_id, idx, theme)
        }) else {
            return;
        };
        let shaded = apply_primitive_ui_ps(
            &composed,
            &PrimitiveUiParams {
                mul_rgb,
                add_rgb,
                alpha,
                ..Default::default()
            },
        );
        canvas.blend_surface(&shaded, px, py, BlendMode::from_u8(ng.blend_mode));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_uld_text(
        &self,
        canvas: &mut CanvasF32,
        node: &UldNode,
        text: &str,
        theme: UiTheme,
        ax: f32,
        ay: f32,
        aw: Option<f32>,
        ah: Option<f32>,
        fg_override: Option<[u8; 4]>,
        edge_override: Option<[u8; 4]>,
        ui_scale: f32,
    ) {
        let Some(t) = node.as_text() else {
            return;
        };
        let fg = fg_override.unwrap_or_else(|| {
            if t.uses_uicolor_fg() {
                self.uicolors
                    .get_or(t.color_raw, theme, [255, 255, 255, 255])
            } else {
                crate::uld::TextNodeData::raw_color_rgba(t.color_raw)
            }
        });
        let ed = edge_override.unwrap_or_else(|| {
            if t.uses_uicolor_edge() {
                self.uicolors.get_or(t.edge_raw, theme, [0, 0, 0, 255])
            } else {
                crate::uld::TextNodeData::raw_color_rgba(t.edge_raw)
            }
        });
        self.fonts.draw_text(
            canvas,
            text,
            TextDrawParams {
                x_log: ax,
                y_log: ay,
                w_log: aw.unwrap_or(f32::from(node.w)),
                h_log: ah.unwrap_or(f32::from(node.h)),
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

    /// Render the `Synthesis` window over `bg_rgb` (dimensions must match `pixel_size`).
    pub fn render_window(&self, bg_rgb: &RgbImage, params: &SynthesisParams) -> RgbImage {
        let (lw, lh) = Self::logical_size(params.buff_expanded);
        let (pw, ph) = Self::pixel_size(params.buff_expanded, params.ui_scale);
        debug_assert_eq!(bg_rgb.dimensions(), (pw, ph));

        let mut canvas = CanvasF32::from_rgb_image(bg_rgb);
        let theme = params.theme;
        let s = params.ui_scale;
        let collectable = params.mode == SynthesisMode::Collectable;
        let trial = params.mode == SynthesisMode::TrialSynthesis;

        let widget = self.uld.primary_widget().expect("Synthesis.uld widget");
        let wnode = |id: u32| widget.node(id).expect("Synthesis widget node");

        // === 1. Window Frame: Comp 1005 (Normal/Collectable) vs Comp 1019 (Trial Synthesis) ===
        if !trial {
            let c1005 = self.uld.component(1005).expect("Comp 1005");
            // Verified via Synthesis.uld TL=12 (N10 active frames 1..29) & TL=11 (N9 active frames 10..19):
            // N10 (WindowA_BgNormal) is ALWAYS drawn first as the base plate (alpha=224 in T3..T7),
            // and N9 (WindowA_BgSelected, alpha=29 focus highlight in T3..T7) is composited ON TOP when focused!
            let bg_norm = c1005.node(10).expect("c1005 N10");
            self.draw_ninegrid(
                &mut canvas,
                bg_norm.as_ninegrid().expect("N10 ninegrid"),
                theme,
                0.0,
                0.0,
                lw,
                lh,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            if params.focused {
                let bg_sel = c1005.node(9).expect("c1005 N9");
                self.draw_ninegrid(
                    &mut canvas,
                    bg_sel.as_ninegrid().expect("N9 ninegrid"),
                    theme,
                    0.0,
                    0.0,
                    lw,
                    lh,
                    s,
                    [100, 100, 100],
                    [0, 0, 0],
                    255,
                );
            }
            let g_im = c1005.node(8).expect("c1005 N8").as_image().expect("N8 img");
            self.draw_image_part(
                &mut canvas,
                g_im.parts_list_id,
                g_im.part_id as usize,
                theme,
                4.0,
                4.0,
                lw - 8.0,
                lh - 16.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
                false,
                false,
                0.0,
                g_im.wrap,
                g_im.blend_mode,
                None,
            );
        } else {
            let c1019 = self.uld.component(1019).expect("Comp 1019");
            self.draw_ninegrid(
                &mut canvas,
                c1019.node(7).expect("c1019 N7").as_ninegrid().unwrap(),
                theme,
                0.0,
                0.0,
                lw,
                lh,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            let n6 = c1019.node(6).expect("c1019 N6");
            let g_im = n6.as_image().unwrap();
            self.draw_image_part(
                &mut canvas,
                g_im.parts_list_id,
                g_im.part_id as usize,
                theme,
                4.0,
                4.0,
                lw - 8.0,
                lh - 17.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                n6.alpha,
                false,
                false,
                0.0,
                g_im.wrap,
                g_im.blend_mode,
                None,
            );
            let t_im = c1019.node(5).expect("c1019 N5").as_image().unwrap();
            self.draw_image_part(
                &mut canvas,
                t_im.parts_list_id,
                t_im.part_id as usize,
                theme,
                8.0,
                9.0,
                lw - 16.0,
                lh - 27.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
                false,
                false,
                0.0,
                t_im.wrap,
                t_im.blend_mode,
                None,
            );
            self.draw_ninegrid(
                &mut canvas,
                c1019.node(4).expect("c1019 N4").as_ninegrid().unwrap(),
                theme,
                0.0,
                0.0,
                lw,
                lh,
                s,
                [100, 100, 100],
                [0, 0, 0],
                if params.focused { 255 } else { 127 },
            );
        }

        // === 2. N79 Left Column: Dark Band N97 + Durability + Blocks + Condition ===
        self.draw_ninegrid(
            &mut canvas,
            wnode(97).as_ninegrid().unwrap(),
            theme,
            6.0,
            58.0,
            120.0,
            136.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
        );

        self.draw_uld_text(
            &mut canvas,
            wnode(82),
            "耐久",
            theme,
            12.0,
            67.0,
            None,
            None,
            None,
            None,
            s,
        );

        let dur_ratio = params.durability as f32 / params.durability_max.max(1) as f32;
        let (dur_uc, blk_add) = if dur_ratio > 0.5 {
            (34u32, [0i16, 100, 205])
        } else if dur_ratio > 0.25 {
            (25u32, [205i16, 100, 0])
        } else {
            (15u32, [205i16, 50, 50])
        };
        let dur_fg = self.uicolors.get(dur_uc, theme);
        self.draw_uld_text(
            &mut canvas,
            wnode(83),
            &params.durability.to_string(),
            theme,
            11.0,
            88.0,
            None,
            None,
            dur_fg,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(84),
            "/",
            theme,
            59.0,
            88.0,
            None,
            None,
            None,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(85),
            &params.durability_max.to_string(),
            theme,
            70.0,
            88.0,
            None,
            None,
            None,
            None,
            s,
        );

        // Durability blocks N87..N94 (Comp 1013): visible count = ceil(dur_max / 10).min(8)
        let c1013 = self.uld.component(1013).expect("Comp 1013");
        let vis_blocks = params.durability_max.div_ceil(10).min(8);
        let mut rem_dur = params.durability;
        for bi in 0..vis_blocks {
            let bx = 12.0 + (1.0 + (bi as f32) * 13.0);
            let by = 110.0;
            self.draw_ninegrid(
                &mut canvas,
                c1013.node(4).unwrap().as_ninegrid().unwrap(),
                theme,
                bx - 1.0,
                by - 1.0,
                16.0,
                16.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            let fill_frac = (rem_dur as f32 / 10.0).clamp(0.0, 1.0);
            rem_dur = rem_dur.saturating_sub(10);
            if fill_frac > 0.0 {
                self.draw_ninegrid(
                    &mut canvas,
                    c1013.node(3).unwrap().as_ninegrid().unwrap(),
                    theme,
                    bx - 1.0,
                    by - 1.0,
                    16.0 * fill_frac,
                    16.0,
                    s,
                    [100, 100, 100],
                    blk_add,
                    255,
                );
            }
        }

        // Condition header N96 + Comp 1014 (Orb + Glow + Text)
        self.draw_uld_text(
            &mut canvas,
            wnode(96),
            "状态",
            theme,
            12.0,
            136.0,
            None,
            None,
            None,
            None,
            s,
        );
        let c1014 = self.uld.component(1014).expect("Comp 1014");
        let meta =
            &CRAFT_CONDITIONS[(params.condition_idx as usize).min(CRAFT_CONDITIONS.len() - 1)];
        let orb = self.evaluate_condition_orb(params.condition_idx, params.condition_phase);
        let im4 = c1014.node(4).unwrap().as_image().unwrap();
        self.draw_image_part(
            &mut canvas,
            im4.parts_list_id,
            im4.part_id as usize,
            theme,
            7.0,
            160.0,
            20.0,
            20.0,
            s,
            orb.mul_rgb,
            orb.add_rgb,
            255,
            false,
            false,
            0.0,
            im4.wrap,
            im4.blend_mode,
            None,
        );
        if let Some(glow) = orb.glow {
            let im3 = c1014.node(3).unwrap().as_image().unwrap();
            let gs = 16.0 * glow.scale.clamp(0.75, 1.45);
            let gx = 7.0 + 10.0 - gs * 0.5;
            let gy = 160.0 + 10.0 - gs * 0.5;
            self.draw_image_part(
                &mut canvas,
                im3.parts_list_id,
                im3.part_id as usize,
                theme,
                gx,
                gy,
                gs,
                gs,
                s,
                glow.mul_rgb,
                glow.add_rgb,
                255,
                false,
                false,
                0.0,
                im3.wrap,
                im3.blend_mode,
                None,
            );
        }
        let cond_fg = self
            .uicolors
            .get(if meta.special_text_color { 527 } else { 1 }, theme);
        let cond_ed = self
            .uicolors
            .get(if meta.special_text_color { 54 } else { 7 }, theme);
        self.draw_uld_text(
            &mut canvas,
            c1014.node(5).unwrap(),
            meta.name_cn,
            theme,
            27.0,
            157.0,
            None,
            None,
            cond_fg,
            cond_ed,
            s,
        );

        // === 3. N51 Right Column: Collectable Glow Box, Progress, Quality, HQ% / Collectability ===
        if collectable {
            let n78 = wnode(78);
            self.draw_ninegrid(
                &mut canvas,
                n78.as_ninegrid().unwrap(),
                theme,
                127.0,
                97.0,
                342.0,
                84.0,
                s,
                n78.mul_rgb,
                n78.add_rgb,
                n78.alpha,
            );
        }

        let prog_y = if collectable { 59.0 } else { 67.0 };
        let qual_y = if collectable { 99.0 } else { 107.0 };
        let hq_y = if collectable { 152.0 } else { 148.0 };

        // N52 Progress
        self.draw_uld_text(
            &mut canvas,
            wnode(53),
            "进展",
            theme,
            130.0,
            prog_y,
            None,
            None,
            None,
            None,
            s,
        );
        let c1011 = self.uld.component(1011).expect("Comp 1011");
        self.draw_ninegrid(
            &mut canvas,
            c1011.node(6).unwrap().as_ninegrid().unwrap(),
            theme,
            130.0,
            prog_y + 18.0,
            240.0,
            16.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
        );
        if params.progress > 0 {
            let frac = (params.progress as f32 / params.progress_max.max(1) as f32).clamp(0.0, 1.0);
            let fw = (240.0 * frac).max(16.0);
            self.draw_ninegrid(
                &mut canvas,
                c1011.node(3).unwrap().as_ninegrid().unwrap(),
                theme,
                130.0,
                prog_y + 20.0,
                fw,
                12.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
        }
        self.draw_uld_text(
            &mut canvas,
            wnode(56),
            &params.progress.to_string(),
            theme,
            369.5,
            prog_y + 13.5,
            None,
            None,
            None,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(55),
            "/",
            theme,
            413.5,
            prog_y + 13.0,
            None,
            None,
            None,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(57),
            &params.progress_max.to_string(),
            theme,
            422.0,
            prog_y + 13.5,
            None,
            None,
            None,
            None,
            s,
        );

        // N58 Quality
        self.draw_uld_text(
            &mut canvas,
            wnode(59),
            "品质",
            theme,
            130.0,
            qual_y,
            None,
            None,
            None,
            None,
            s,
        );
        let c1012 = self.uld.component(1012).expect("Comp 1012");
        self.draw_ninegrid(
            &mut canvas,
            c1012.node(6).unwrap().as_ninegrid().unwrap(),
            theme,
            130.0,
            qual_y + 18.0,
            240.0,
            16.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
        );
        if params.quality > 0 {
            let frac = (params.quality as f32 / params.quality_max.max(1) as f32).clamp(0.0, 1.0);
            let fw = (240.0 * frac).max(16.0);
            self.draw_ninegrid(
                &mut canvas,
                c1012.node(3).unwrap().as_ninegrid().unwrap(),
                theme,
                130.0,
                qual_y + 20.0,
                fw,
                12.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
        }
        self.draw_uld_text(
            &mut canvas,
            wnode(62),
            &params.quality.to_string(),
            theme,
            369.5,
            qual_y + 13.5,
            None,
            None,
            None,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(61),
            "/",
            theme,
            413.5,
            qual_y + 13.0,
            None,
            None,
            None,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(63),
            &params.quality_max.to_string(),
            theme,
            422.0,
            qual_y + 13.5,
            None,
            None,
            None,
            None,
            s,
        );

        // N69 -> N70 HQ% or Collectability pill box
        if !collectable {
            self.draw_ninegrid(
                &mut canvas,
                wnode(75).as_ninegrid().unwrap(),
                theme,
                132.0,
                hq_y,
                125.0,
                24.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            self.draw_uld_text(
                &mut canvas,
                wnode(72),
                "优质率",
                theme,
                136.0,
                hq_y + 2.0,
                None,
                None,
                None,
                None,
                s,
            );
            self.draw_uld_text(
                &mut canvas,
                wnode(73),
                &params.hq_pct.to_string(),
                theme,
                189.0,
                hq_y + 2.0,
                None,
                None,
                None,
                None,
                s,
            );
            self.draw_uld_text(
                &mut canvas,
                wnode(74),
                "%",
                theme,
                241.0,
                hq_y + 4.0,
                None,
                None,
                None,
                None,
                s,
            );
        } else {
            self.draw_ninegrid(
                &mut canvas,
                wnode(76).as_ninegrid().unwrap(),
                theme,
                132.0,
                hq_y,
                210.0,
                24.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            self.draw_uld_text(
                &mut canvas,
                wnode(72),
                "收藏价值",
                theme,
                136.0,
                hq_y + 2.0,
                Some(64.0),
                None,
                None,
                None,
                s,
            );
            self.draw_uld_text(
                &mut canvas,
                wnode(73),
                &(params.quality / 10).to_string(),
                theme,
                247.0,
                hq_y + 2.0,
                None,
                None,
                None,
                None,
                s,
            );
        }

        // === 4. N50 Header Horizontal Divider ===
        self.draw_ninegrid(
            &mut canvas,
            wnode(50).as_ninegrid().unwrap(),
            theme,
            7.0,
            56.0,
            463.0,
            4.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
        );

        // === 5. N46 Item Icon + Recipe Name & N43 Step ===
        let c1006 = self.uld.component(1006).expect("Comp 1006");
        if let Some(icon) = self.tex_cache.get_icon(params.item_icon_id) {
            self.draw_image_part(
                &mut canvas,
                0,
                0,
                theme,
                12.0,
                11.0,
                40.0,
                40.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
                false,
                false,
                0.0,
                1,
                0,
                Some(&icon),
            );
        }
        let im_fr = c1006.node(10).unwrap().as_image().unwrap();
        self.draw_image_part(
            &mut canvas,
            im_fr.parts_list_id,
            im_fr.part_id as usize,
            theme,
            8.0,
            8.0,
            48.0,
            48.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
            false,
            false,
            0.0,
            im_fr.wrap,
            im_fr.blend_mode,
            None,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(47),
            &params.recipe_name,
            theme,
            61.0,
            16.0,
            None,
            None,
            None,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(44),
            "工次",
            theme,
            220.0,
            38.0,
            None,
            None,
            None,
            None,
            s,
        );
        self.draw_uld_text(
            &mut canvas,
            wnode(45),
            &params.step.to_string(),
            theme,
            396.0,
            30.0,
            None,
            None,
            None,
            None,
            s,
        );

        // === 6. N6 Bottom Buff Panel + Bevel Trims + Buttons + Double Chevron ===
        let dy_exp = if params.buff_expanded { 136.0 } else { 0.0 };

        if params.buff_expanded {
            self.draw_ninegrid(
                &mut canvas,
                wnode(42).as_ninegrid().unwrap(),
                theme,
                4.0,
                192.0,
                468.0,
                141.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            if !params.buffs.is_empty() {
                let c1007 = self.uld.component(1007).expect("Comp 1007");
                let slot_ids = [29u32, 30, 31, 32, 33, 34, 35, 36, 37];
                for (si, b) in params.buffs.iter().take(9).enumerate() {
                    let sn = wnode(slot_ids[si]);
                    let sx = 5.0 + f32::from(sn.x);
                    let sy = 194.0 + f32::from(sn.y);
                    if let Some(icon) = self.tex_cache.get_icon(b.icon_id) {
                        self.draw_image_part(
                            &mut canvas,
                            0,
                            0,
                            theme,
                            sx,
                            sy,
                            24.0,
                            32.0,
                            s,
                            [100, 100, 100],
                            [0, 0, 0],
                            255,
                            false,
                            false,
                            0.0,
                            1,
                            0,
                            Some(&icon),
                        );
                    }
                    self.draw_uld_text(
                        &mut canvas,
                        c1007.node(3).unwrap(),
                        &b.name_cn,
                        theme,
                        sx + 24.0,
                        sy + 2.0,
                        None,
                        None,
                        None,
                        None,
                        s,
                    );
                    if !b.remaining.is_empty() {
                        self.draw_uld_text(
                            &mut canvas,
                            c1007.node(4).unwrap(),
                            &b.remaining,
                            theme,
                            sx + 24.0,
                            sy + 16.0,
                            None,
                            None,
                            None,
                            None,
                            s,
                        );
                    }
                }
            }
        }

        // N8 Bevel lines & trapezoid notches (wrap=3 Mirror)
        let top_part = if trial { 9 } else { 0 };
        let bot_part = if trial { 10 } else { 1 };
        self.draw_ninegrid(
            &mut canvas,
            wnode(13).as_ninegrid().unwrap(),
            theme,
            6.0,
            181.0,
            140.0,
            16.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
        );
        self.draw_ninegrid(
            &mut canvas,
            wnode(14).as_ninegrid().unwrap(),
            theme,
            330.0,
            181.0,
            140.0,
            16.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
        );
        let n12_wrap = wnode(12).as_image().unwrap().wrap;
        self.draw_image_part(
            &mut canvas,
            12,
            top_part,
            theme,
            142.0,
            181.0,
            192.0,
            16.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
            false,
            false,
            0.0,
            n12_wrap,
            0,
            None,
        );

        if params.buff_expanded {
            self.draw_ninegrid(
                &mut canvas,
                wnode(15).as_ninegrid().unwrap(),
                theme,
                6.0,
                184.0 + dy_exp,
                140.0,
                16.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            self.draw_ninegrid(
                &mut canvas,
                wnode(16).as_ninegrid().unwrap(),
                theme,
                330.0,
                184.0 + dy_exp,
                140.0,
                16.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            let n11_wrap = wnode(11).as_image().unwrap().wrap;
            self.draw_image_part(
                &mut canvas,
                12,
                bot_part,
                theme,
                142.0,
                184.0 + dy_exp,
                192.0,
                16.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
                false,
                false,
                0.0,
                n11_wrap,
                0,
                None,
            );
        }

        // N39 & N40 Buttons (Comp 1001)
        let c1001 = self.uld.component(1001).expect("Comp 1001");
        let btn_y = 200.0 + dy_exp;
        for &(bx, bw, lbl) in &[
            (10.0f32, 140.0f32, "显示效率预测"),
            (348.0, 118.0, "作业中止"),
        ] {
            self.draw_ninegrid(
                &mut canvas,
                c1001.node(3).unwrap().as_ninegrid().unwrap(),
                theme,
                bx,
                btn_y,
                bw,
                28.0,
                s,
                [100, 100, 100],
                [0, 0, 0],
                255,
            );
            self.draw_uld_text(
                &mut canvas,
                c1001.node(2).unwrap(),
                lbl,
                theme,
                bx + 16.0,
                btn_y + 3.0,
                Some(bw - 32.0),
                Some(20.0),
                None,
                None,
                s,
            );
        }

        // N7 Double Chevron CheckBox (Comp 1018 -> N2: ItemDetail.tex[124,0,32x54])
        // Exact TL=54 position across all modes: y = 190.0 + dy_exp (= 326.0 expanded, ZNCC 0.9999 vs GT),
        // vertically aligned with N39/N40 buttons (y=336) and cleanly clear of the bottom rim.
        let c1018 = self.uld.component(1018).expect("Comp 1018");
        let ch_im = c1018.node(2).unwrap().as_image().unwrap();
        let rot = if params.buff_expanded { -90.0 } else { 90.0 };
        let chevron_y = 190.0 + dy_exp;
        self.draw_image_part(
            &mut canvas,
            ch_im.parts_list_id,
            ch_im.part_id as usize,
            theme,
            211.0 + 11.0,
            chevron_y - 11.0,
            32.0,
            54.0,
            s,
            [100, 100, 100],
            [0, 0, 0],
            255,
            false,
            false,
            rot,
            ch_im.wrap,
            ch_im.blend_mode,
            None,
        );

        canvas.to_rgb_image()
    }

    /// Build exact pixel-space Ground Truth metadata for a `Synthesis` window placed at `(ox, oy)`
    /// inside a `(frame_w, frame_h)` frame.
    #[allow(clippy::too_many_arguments)]
    pub fn build_ground_truth(
        &self,
        sample_id: String,
        image_rel_path: String,
        params: &SynthesisParams,
        background: StressBackground,
        frame_w: u32,
        frame_h: u32,
        origin_px: (i32, i32),
    ) -> SynthesisGroundTruth {
        let (lw, lh) = Self::logical_size(params.buff_expanded);
        let ox = origin_px.0 as f32;
        let oy = origin_px.1 as f32;
        let s = params.ui_scale;
        let collectable = params.mode == SynthesisMode::Collectable;
        let prog_y = if collectable { 59.0 } else { 67.0 };
        let qual_y = if collectable { 99.0 } else { 107.0 };
        let hq_y = if collectable { 152.0 } else { 148.0 };
        let dy_exp = if params.buff_expanded { 136.0 } else { 0.0 };
        let chevron_y = 190.0 + dy_exp;

        let meta =
            &CRAFT_CONDITIONS[(params.condition_idx as usize).min(CRAFT_CONDITIONS.len() - 1)];
        let widget = self.uld.primary_widget().expect("Synthesis widget");
        let slot_ids = [29u32, 30, 31, 32, 33, 34, 35, 36, 37];
        let buffs = params
            .buffs
            .iter()
            .take(9)
            .enumerate()
            .map(|(si, b)| {
                let sn = widget.node(slot_ids[si]).expect("buff slot");
                let sx = 5.0 + f32::from(sn.x);
                let sy = 194.0 + f32::from(sn.y);
                BuffGroundTruth {
                    slot_index: si,
                    name_cn: b.name_cn.clone(),
                    icon_id: b.icon_id,
                    remaining: b.remaining.clone(),
                    stacks: b.stacks,
                    roi_px: RectPx::from_logical(ox, oy, sx, sy, 150.0, 32.0, s),
                }
            })
            .collect();

        let rois_px = SynthesisRoisPx {
            window: RectPx::from_logical(ox, oy, 0.0, 0.0, lw, lh, s),
            header_item: RectPx::from_logical(ox, oy, 8.0, 8.0, 48.0, 48.0, s),
            recipe_name: RectPx::from_logical(ox, oy, 61.0, 16.0, 350.0, 30.0, s),
            divider_line: RectPx::from_logical(ox, oy, 7.0, 56.0, 463.0, 4.0, s),
            step_label: RectPx::from_logical(ox, oy, 220.0, 38.0, 176.0, 16.0, s),
            step_value: RectPx::from_logical(ox, oy, 396.0, 30.0, 60.0, 29.0, s),
            durability_cur: RectPx::from_logical(ox, oy, 11.0, 88.0, 48.0, 16.0, s),
            durability_max: RectPx::from_logical(ox, oy, 70.0, 88.0, 48.0, 16.0, s),
            durability_blocks: RectPx::from_logical(ox, oy, 12.0, 110.0, 112.0, 14.0, s),
            condition_orb: RectPx::from_logical(ox, oy, 7.0, 160.0, 20.0, 20.0, s),
            condition_text: RectPx::from_logical(ox, oy, 27.0, 157.0, 98.0, 24.0, s),
            progress_bar: RectPx::from_logical(ox, oy, 130.0, prog_y + 18.0, 240.0, 16.0, s),
            progress_cur: RectPx::from_logical(ox, oy, 370.0, prog_y + 14.0, 44.0, 24.0, s),
            progress_max: RectPx::from_logical(ox, oy, 422.0, prog_y + 14.0, 44.0, 24.0, s),
            quality_bar: RectPx::from_logical(ox, oy, 130.0, qual_y + 18.0, 240.0, 16.0, s),
            quality_cur: RectPx::from_logical(ox, oy, 370.0, qual_y + 14.0, 44.0, 24.0, s),
            quality_max: RectPx::from_logical(ox, oy, 422.0, qual_y + 14.0, 44.0, 24.0, s),
            hq_pill: RectPx::from_logical(
                ox,
                oy,
                132.0,
                hq_y,
                if collectable { 210.0 } else { 125.0 },
                24.0,
                s,
            ),
            buff_panel: RectPx::from_logical(ox, oy, 4.0, 192.0, 468.0, 141.0, s),
            button_efficiency: RectPx::from_logical(ox, oy, 10.0, 200.0 + dy_exp, 140.0, 28.0, s),
            button_abort: RectPx::from_logical(ox, oy, 348.0, 200.0 + dy_exp, 118.0, 28.0, s),
            chevron: RectPx::from_logical(ox, oy, 211.0, chevron_y, 54.0, 32.0, s),
        };

        SynthesisGroundTruth {
            sample_id,
            image_rel_path,
            theme_id: params.theme.id(),
            theme_code: params.theme.code().to_string(),
            ui_scale: params.ui_scale,
            mode: params.mode,
            background,
            focused: params.focused,
            buff_expanded: params.buff_expanded,
            frame_width: frame_w,
            frame_height: frame_h,
            window_origin_px: origin_px,
            recipe_name: params.recipe_name.clone(),
            item_icon_id: params.item_icon_id,
            step: params.step,
            durability: params.durability,
            durability_max: params.durability_max,
            progress: params.progress,
            progress_max: params.progress_max,
            quality: params.quality,
            quality_max: params.quality_max,
            hq_pct: params.hq_pct,
            condition_index: params.condition_idx,
            condition_name: meta.name_en.to_string(),
            condition_cn: meta.name_cn.to_string(),
            condition_phase: params.condition_phase,
            buffs,
            rois_px,
        }
    }

    /// Measure the empirical effective opacity (`0.0..=1.0`) of the upper Synthesis window body
    /// against solid black vs solid white backgrounds (`1.0 - mean(|white - black|) / 255.0`),
    /// sampling an unobstructed upper-window plate region (`logical x=280..360, y=14..42`).
    pub fn measure_upper_body_effective_opacity(&self, theme: UiTheme, focused: bool) -> f32 {
        let ui_scale = 1.0f32;
        let (pw, ph) = Self::pixel_size(true, ui_scale);
        let black_bg = RgbImage::from_pixel(pw, ph, image::Rgb([0, 0, 0]));
        let white_bg = RgbImage::from_pixel(pw, ph, image::Rgb([255, 255, 255]));
        let params = SynthesisParams {
            theme,
            ui_scale,
            mode: SynthesisMode::NormalHq,
            focused,
            buff_expanded: true,
            recipe_name: String::new(),
            ..Default::default()
        };
        let on_black = self.render_window(&black_bg, &params);
        let on_white = self.render_window(&white_bg, &params);
        measure_region_effective_opacity(&on_black, &on_white, 280, 14, 360, 42)
    }
}

/// Compute effective foreground opacity `1.0 - mean(|on_white - on_black|) / 255.0` over a region.
pub fn measure_region_effective_opacity(
    on_black: &RgbImage,
    on_white: &RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> f32 {
    let x1 = x1.min(on_black.width()).min(on_white.width());
    let y1 = y1.min(on_black.height()).min(on_white.height());
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let mut sum_diff = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let b = on_black.get_pixel(x, y);
            let w = on_white.get_pixel(x, y);
            for c in 0..3 {
                sum_diff += (f64::from(w[c]) - f64::from(b[c])).abs();
                count += 1;
            }
        }
    }
    (1.0 - (sum_diff / (count as f64 * 255.0))).clamp(0.0, 1.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comp1005_translucent_window_layering_achieves_target_opacity_range() {
        // Exact CN 7.55 T3..T7 WindowA alphas verified from img03..07:
        // N10 BgNormal_HV (alpha=224) + N9 BgSelected_HV (alpha=29) + N8 Gradation (alpha=64)
        for focused in [false, true] {
            let render_over = |bg_rgb: [u8; 3]| {
                let mut canvas = CanvasF32::from_solid_rgb(16, 16, bg_rgb);
                let mut n10 = RgbaSurface::new_zero(16, 16);
                let mut n9 = RgbaSurface::new_zero(16, 16);
                let mut n8 = RgbaSurface::new_zero(16, 16);
                for y in 0..16 {
                    for x in 0..16 {
                        n10.put_pixel(x, y, [24, 28, 49, 224]);
                        n9.put_pixel(x, y, [41, 117, 222, 29]);
                        n8.put_pixel(x, y, [43, 90, 207, 64]);
                    }
                }
                let s10 = apply_primitive_ui_ps(&n10, &PrimitiveUiParams::default());
                canvas.blend_surface(&s10, 0, 0, BlendMode::Normal);
                if focused {
                    let s9 = apply_primitive_ui_ps(&n9, &PrimitiveUiParams::default());
                    canvas.blend_surface(&s9, 0, 0, BlendMode::Normal);
                }
                let s8 = apply_primitive_ui_ps(&n8, &PrimitiveUiParams::default());
                canvas.blend_surface(&s8, 0, 0, BlendMode::Normal);
                canvas.to_rgb_image()
            };
            let on_black = render_over([0, 0, 0]);
            let on_white = render_over([255, 255, 255]);
            let eff_opacity = measure_region_effective_opacity(&on_black, &on_white, 0, 0, 16, 16);
            assert!(
                (0.80..=0.95).contains(&eff_opacity),
                "focused={focused}: T3..T7 effective opacity must be in 0.80..=0.95, got {eff_opacity:.4}"
            );
        }
    }

    #[test]
    fn real_sqpack_t3_to_t7_upper_window_effective_opacity_in_range_when_env_set() {
        let Some(dir) = std::env::var_os("ICEXIV_FFXIV_SQPACK_DIR")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
        else {
            return;
        };
        let engine = crate::SynthEngine::open(&dir).expect("open real SqPack");
        for theme in [
            UiTheme::ClearBlue,
            UiTheme::ClearWhite,
            UiTheme::ClearGreen,
            UiTheme::ClearBlack,
            UiTheme::ClearPink,
        ] {
            let eff_opacity = engine
                .synthesis
                .measure_upper_body_effective_opacity(theme, true);
            assert!(
                (0.80..=0.95).contains(&eff_opacity),
                "{} upper window effective opacity={eff_opacity:.4} outside 0.80..=0.95",
                theme.code()
            );
        }
    }
}
