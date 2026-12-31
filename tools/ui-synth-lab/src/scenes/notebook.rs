//! High-fidelity `ui/uld/WKSRecipeNotebook.uld` (`738×417`) and `ui/uld/RecipeNoteBook.uld`
//! (`900×650`) scene renderers for CraftLog detection & Synthesis window arbitration testing.

use std::sync::Arc;

use ffprofile::SqPackReader;
use image::RgbImage;

use crate::font_sw::{NativeFontEngine, TextDrawParams};
use crate::ground_truth::{NotebookGroundTruth, NotebookKind, NotebookRoisPx, RectPx};
use crate::scenes::UldTextureCache;
use crate::scenes::backgrounds::StressBackground;
use crate::shader_sw::{
    BlendMode, CanvasF32, PrimitiveUiParams, RgbaSurface, apply_primitive_ui_ps,
    render_ninegrid_rgba, resize_rgba_bilinear, rotate_rgba_bilinear,
};
use crate::uicolor::{UiColorTable, UiTheme};
use crate::uld::{NineGridNodeData, UldFile, UldNode};

/// One crafting material row in `WKSRecipeNotebook` (`Comp 1028`, `N43..N45`) or `RecipeNoteBook`.
#[derive(Debug, Clone)]
pub struct NotebookMaterialSpec {
    pub name_cn: String,
    pub icon_id: u32,
    pub need_per_craft: u32,
    /// Displayed `持有/需要` fraction text for `RecipeNoteBook` (e.g. `"8/20"`, `"6/44"`).
    pub owned_need_text: String,
    /// Separate NQ owned count for `WKSRecipeNotebook` `Comp 1028 N12`.
    pub nq_owned: u32,
    pub hq_owned: u32,
}

#[derive(Debug, Clone)]
pub struct NotebookParams {
    pub kind: NotebookKind,
    pub theme: UiTheme,
    pub ui_scale: f32,
    pub focused: bool,
    pub recipe_name: String,
    pub item_icon_id: u32,
    pub difficulty: u32,
    pub durability: u32,
    pub init_quality: u32,
    pub quality_max: u32,
    pub craftable_count: u32,
    pub owned_count: u32,
    /// Row 2 HQ / Collectable held count (`WKSRecipeNotebook` `N36` row 2 `\ue03c<n>`).
    pub owned_hq_count: u32,
    pub list_entries: Vec<String>,
    pub materials: Vec<NotebookMaterialSpec>,
}

impl NotebookParams {
    pub fn default_wks(theme: UiTheme, ui_scale: f32) -> Self {
        Self {
            kind: NotebookKind::WksRecipeNotebook,
            theme,
            ui_scale,
            focused: true,
            recipe_name: "宇宙探索用高精度复合板".to_string(),
            item_icon_id: 21_601,
            difficulty: 6600,
            durability: 70,
            init_quality: 0,
            quality_max: 14_200,
            craftable_count: 12,
            owned_count: 3,
            owned_hq_count: 2,
            list_entries: vec![
                "宇宙探索用高精度复合板".to_string(),
                "月面基地用精密合金".to_string(),
                "星际导航用晶体核心".to_string(),
                "宇宙服耐压纤维".to_string(),
            ],
            materials: vec![
                NotebookMaterialSpec {
                    name_cn: "宇宙合金锭".to_string(),
                    icon_id: 21_201,
                    need_per_craft: 2,
                    owned_need_text: "8/20".to_string(),
                    nq_owned: 20,
                    hq_owned: 4,
                },
                NotebookMaterialSpec {
                    name_cn: "月面高纯硅晶".to_string(),
                    icon_id: 22_601,
                    need_per_craft: 4,
                    owned_need_text: "6/44".to_string(),
                    nq_owned: 48,
                    hq_owned: 2,
                },
                NotebookMaterialSpec {
                    name_cn: "耐热碳纤维".to_string(),
                    icon_id: 20_801,
                    need_per_craft: 1,
                    owned_need_text: "15/10".to_string(),
                    nq_owned: 15,
                    hq_owned: 0,
                },
            ],
        }
    }

    pub fn default_recipe_note(theme: UiTheme, ui_scale: f32) -> Self {
        Self {
            kind: NotebookKind::RecipeNoteBook,
            theme,
            ui_scale,
            focused: true,
            recipe_name: "犎牛哔叽".to_string(),
            item_icon_id: 21_601,
            difficulty: 2700,
            durability: 40,
            init_quality: 0,
            quality_max: 10_200,
            craftable_count: 25,
            owned_count: 8,
            owned_hq_count: 0,
            list_entries: vec![
                "犎牛哔叽".to_string(),
                "雷鸣纤维".to_string(),
                "圣虹布".to_string(),
                "收藏用犎牛哔叽工作帽".to_string(),
            ],
            materials: vec![
                NotebookMaterialSpec {
                    name_cn: "犎牛粗毛".to_string(),
                    icon_id: 21_601,
                    need_per_craft: 3,
                    owned_need_text: "8/20".to_string(),
                    nq_owned: 8,
                    hq_owned: 6,
                },
                NotebookMaterialSpec {
                    name_cn: "雷鸣纤维".to_string(),
                    icon_id: 21_202,
                    need_per_craft: 2,
                    owned_need_text: "6/44".to_string(),
                    nq_owned: 6,
                    hq_owned: 2,
                },
                NotebookMaterialSpec {
                    name_cn: "炼金纤维".to_string(),
                    icon_id: 22_601,
                    need_per_craft: 1,
                    owned_need_text: "15/10".to_string(),
                    nq_owned: 15,
                    hq_owned: 0,
                },
                NotebookMaterialSpec {
                    name_cn: "雷之碎晶".to_string(),
                    icon_id: 20_802,
                    need_per_craft: 8,
                    owned_need_text: "99/8".to_string(),
                    nq_owned: 99,
                    hq_owned: 0,
                },
            ],
        }
    }
}

/// High-fidelity renderer for `WKSRecipeNotebook.uld` and `RecipeNoteBook.uld`.
pub struct NotebookRenderer {
    pub wks_uld: UldFile,
    pub recipe_uld: UldFile,
    pub uicolors: Arc<UiColorTable>,
    pub fonts: Arc<NativeFontEngine>,
    pub tex_cache: Arc<UldTextureCache>,
}

impl NotebookRenderer {
    pub fn load(
        reader: &Arc<SqPackReader>,
        uicolors: Arc<UiColorTable>,
        fonts: Arc<NativeFontEngine>,
        tex_cache: Arc<UldTextureCache>,
    ) -> anyhow::Result<Self> {
        let wks_raw = reader.read_bytes("ui/uld/WKSRecipeNotebook.uld")?;
        let recipe_raw = reader.read_bytes("ui/uld/RecipeNoteBook.uld")?;
        Ok(Self {
            wks_uld: UldFile::parse(&wks_raw)?,
            recipe_uld: UldFile::parse(&recipe_raw)?,
            uicolors,
            fonts,
            tex_cache,
        })
    }

    pub fn logical_size(kind: NotebookKind) -> (f32, f32) {
        match kind {
            NotebookKind::WksRecipeNotebook => (738.0, 417.0),
            NotebookKind::RecipeNoteBook => (900.0, 650.0),
        }
    }

    pub fn pixel_size(kind: NotebookKind, ui_scale: f32) -> (u32, u32) {
        let (lw, lh) = Self::logical_size(kind);
        (
            (lw * ui_scale).round().max(1.0) as u32,
            (lh * ui_scale).round().max(1.0) as u32,
        )
    }

    fn uld_for(&self, kind: NotebookKind) -> &UldFile {
        match kind {
            NotebookKind::WksRecipeNotebook => &self.wks_uld,
            NotebookKind::RecipeNoteBook => &self.recipe_uld,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ninegrid(
        &self,
        canvas: &mut CanvasF32,
        uld: &UldFile,
        ng: &NineGridNodeData,
        theme: UiTheme,
        x_log: f32,
        y_log: f32,
        w_log: f32,
        h_log: f32,
        ui_scale: f32,
        alpha: u8,
        rot_deg: f32,
    ) {
        let pw = (w_log * ui_scale).round().max(1.0) as u32;
        let ph = (h_log * ui_scale).round().max(1.0) as u32;
        let Some(composed) = render_ninegrid_rgba(ng, pw, ph, ui_scale, |pl_id, idx| {
            self.tex_cache.get_part_rgba(uld, pl_id, idx, theme)
        }) else {
            return;
        };
        let (surf, px, py) = if rot_deg.abs() > 1e-3 {
            let rot = rotate_rgba_bilinear(&composed, rot_deg);
            // Vertical WindowA_Line in ULD is rotated -90 around top-left origin `(x_log, y_log)`
            // so it extends upward from y_log by w_log.
            let px = (x_log * ui_scale).round() as i32;
            let py = if (rot_deg + 90.0).abs() < 1e-2 {
                ((y_log - w_log) * ui_scale).round() as i32
            } else {
                (y_log * ui_scale).round() as i32
            };
            (rot, px, py)
        } else {
            (
                composed,
                (x_log * ui_scale).round() as i32,
                (y_log * ui_scale).round() as i32,
            )
        };
        let shaded = apply_primitive_ui_ps(
            &surf,
            &PrimitiveUiParams {
                alpha,
                ..Default::default()
            },
        );
        canvas.blend_surface(&shaded, px, py, BlendMode::from_u8(ng.blend_mode));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_image_part(
        &self,
        canvas: &mut CanvasF32,
        uld: &UldFile,
        parts_list_id: u32,
        part_idx: usize,
        theme: UiTheme,
        x_log: f32,
        y_log: f32,
        w_log: f32,
        h_log: f32,
        ui_scale: f32,
        override_rgba: Option<&RgbaSurface>,
    ) {
        let base = if let Some(ov) = override_rgba {
            ov.clone()
        } else if let Some((p, _)) =
            self.tex_cache
                .get_part_rgba(uld, parts_list_id, part_idx, theme)
        {
            p
        } else {
            return;
        };
        let pw = (w_log * ui_scale).round().max(1.0) as u32;
        let ph = (h_log * ui_scale).round().max(1.0) as u32;
        let sized = resize_rgba_bilinear(&base, pw, ph);
        let shaded = apply_primitive_ui_ps(&sized, &PrimitiveUiParams::default());
        canvas.blend_surface(
            &shaded,
            (x_log * ui_scale).round() as i32,
            (y_log * ui_scale).round() as i32,
            BlendMode::Normal,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_uld_text(
        &self,
        canvas: &mut CanvasF32,
        node: &UldNode,
        text: &str,
        theme: UiTheme,
        ax: f32,
        ay: f32,
        aw: Option<f32>,
        ah: Option<f32>,
        ui_scale: f32,
    ) {
        let Some(t) = node.as_text() else {
            return;
        };
        let fg = if t.uses_uicolor_fg() {
            self.uicolors
                .get_or(t.color_raw, theme, [255, 255, 255, 255])
        } else {
            crate::uld::TextNodeData::raw_color_rgba(t.color_raw)
        };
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

    /// Render either `WKSRecipeNotebook` or `RecipeNoteBook` onto `bg_rgb`.
    pub fn render_window(&self, bg_rgb: &RgbImage, params: &NotebookParams) -> RgbImage {
        let uld = self.uld_for(params.kind);
        let (lw, lh) = Self::logical_size(params.kind);
        let mut canvas = CanvasF32::from_rgb_image(bg_rgb);
        let theme = params.theme;
        let s = params.ui_scale;
        let widget = uld.primary_widget().expect("notebook widget");
        let wnode = |id: u32| widget.node(id).expect("notebook widget node");

        let (win_comp_id, title_str) = match params.kind {
            NotebookKind::WksRecipeNotebook => (1012u32, "宇宙制作笔记"),
            NotebookKind::RecipeNoteBook => (1014u32, "制作笔记"),
        };

        // === 1. Window Frame + Gradation + Title ===
        // Same AtkComponentWindow layering as Synthesis Comp 1005:
        // always draw N10 (WindowA_BgNormal, alpha=224 in T3..T7) first, then composite N9 (BgSelected) on top when focused!
        let win_comp = uld.component(win_comp_id).expect("Window component");
        let bg_norm = win_comp.node(10).unwrap();
        self.draw_ninegrid(
            &mut canvas,
            uld,
            bg_norm.as_ninegrid().unwrap(),
            theme,
            0.0,
            0.0,
            lw,
            lh,
            s,
            255,
            0.0,
        );
        if params.focused {
            let bg_sel = win_comp.node(9).unwrap();
            self.draw_ninegrid(
                &mut canvas,
                uld,
                bg_sel.as_ninegrid().unwrap(),
                theme,
                0.0,
                0.0,
                lw,
                lh,
                s,
                255,
                0.0,
            );
        }
        let grad_im = win_comp.node(8).unwrap().as_image().unwrap();
        self.draw_image_part(
            &mut canvas,
            uld,
            grad_im.parts_list_id,
            grad_im.part_id as usize,
            theme,
            4.0,
            4.0,
            lw - 8.0,
            lh - 16.0,
            s,
            None,
        );
        // Title text: `WKSRecipeNotebook` renders CN 7.55 compact `fs=14` title at `(12, 11)`
        // (measured real DX11 ink `x = 12.4..94.8, y = 13.2..26.7`); `RecipeNoteBook` uses ULD N3.
        match params.kind {
            NotebookKind::WksRecipeNotebook => {
                let title_node = win_comp.node(3).unwrap();
                if let Some(t) = title_node.as_text() {
                    let fg = if t.uses_uicolor_fg() {
                        self.uicolors
                            .get_or(t.color_raw, theme, [255, 255, 255, 255])
                    } else {
                        crate::uld::TextNodeData::raw_color_rgba(t.color_raw)
                    };
                    let ed = if t.uses_uicolor_edge() {
                        self.uicolors.get_or(t.edge_raw, theme, [0, 0, 0, 255])
                    } else {
                        crate::uld::TextNodeData::raw_color_rgba(t.edge_raw)
                    };
                    self.fonts.draw_text(
                        &mut canvas,
                        title_str,
                        TextDrawParams {
                            x_log: 12.0,
                            y_log: 9.0,
                            w_log: 100.0,
                            h_log: 22.0,
                            font_type: 0,
                            font_size: 14,
                            alignment: t.alignment,
                            fg_rgba: fg,
                            edge_rgba: ed,
                            has_edge: t.has_edge(),
                            has_shadow: t.has_drop_shadow(),
                            ui_scale: s,
                            char_spacing: t.char_spacing,
                        },
                    );
                }
            }
            NotebookKind::RecipeNoteBook => {
                self.draw_uld_text(
                    &mut canvas,
                    win_comp.node(3).unwrap(),
                    title_str,
                    theme,
                    12.0,
                    7.0,
                    Some(220.0),
                    Some(31.0),
                    s,
                );
            }
        }
        // Top-right close button (WindowA_Button)
        let close_comp_id = match params.kind {
            NotebookKind::WksRecipeNotebook => 1009,
            NotebookKind::RecipeNoteBook => 1011,
        };
        if let Some(cc) = uld.component(close_comp_id)
            && let Some(im) = cc.node(2).and_then(|n| n.as_image())
        {
            self.draw_image_part(
                &mut canvas,
                uld,
                im.parts_list_id,
                im.part_id as usize,
                theme,
                lw - 33.0,
                6.0,
                28.0,
                28.0,
                s,
                None,
            );
        }

        // === 2. Dividers + Right Column Detail Panel + Left List + Action Buttons ===
        match params.kind {
            NotebookKind::WksRecipeNotebook => {
                // Top divider N51 (10, 36, 718x4), lower-left N52 (10, 271, 335x4), vertical N53 (340, 387, 351x4 rot=-90)
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(51).as_ninegrid().unwrap(),
                    theme,
                    10.0,
                    36.0,
                    718.0,
                    4.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(52).as_ninegrid().unwrap(),
                    theme,
                    10.0,
                    271.0,
                    335.0,
                    4.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(53).as_ninegrid().unwrap(),
                    theme,
                    340.0,
                    387.0,
                    351.0,
                    4.0,
                    s,
                    255,
                    -90.0,
                );

                // Left recipe list rows (inside N4 at (16, 44, 322x220))
                let c1026 = uld.component(1026).expect("WKS Comp 1026");
                for (i, entry) in params.list_entries.iter().take(5).enumerate() {
                    let ry = 46.0 + (i as f32) * 38.0;
                    let row_ng = c1026.node(18).unwrap().as_ninegrid().unwrap();
                    self.draw_ninegrid(
                        &mut canvas,
                        uld,
                        row_ng,
                        theme,
                        48.0,
                        ry,
                        282.0,
                        34.0,
                        s,
                        if i == 0 { 220 } else { 110 },
                        0.0,
                    );
                    self.draw_uld_text(
                        &mut canvas,
                        c1026.node(6).unwrap(),
                        entry,
                        theme,
                        54.0,
                        ry + 7.0,
                        Some(266.0),
                        Some(20.0),
                        s,
                    );
                }
                self.draw_uld_text(
                    &mut canvas,
                    wnode(12),
                    "制作说明",
                    theme,
                    19.0,
                    281.0,
                    None,
                    None,
                    s,
                );

                // Right column header & detail box N37 (CN 7.55 runtime TL 105 shifted -20px: y=40, 372x100, alpha=153)
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(37).as_ninegrid().unwrap(),
                    theme,
                    348.0,
                    40.0,
                    372.0,
                    100.0,
                    s,
                    wnode(37).alpha,
                    0.0,
                );
                if let Some(icon) = self.tex_cache.get_icon(params.item_icon_id) {
                    self.draw_image_part(
                        &mut canvas,
                        uld,
                        0,
                        0,
                        theme,
                        356.0,
                        49.0,
                        40.0,
                        40.0,
                        s,
                        Some(&icon),
                    );
                }
                if let Some(c1006) = uld.component(1006)
                    && let Some(im) = c1006.node(10).and_then(|n| n.as_image())
                {
                    self.draw_image_part(
                        &mut canvas,
                        uld,
                        im.parts_list_id,
                        im.part_id as usize,
                        theme,
                        352.0,
                        46.0,
                        48.0,
                        48.0,
                        s,
                        None,
                    );
                }
                self.draw_uld_text(
                    &mut canvas,
                    wnode(19),
                    &params.recipe_name,
                    theme,
                    402.0,
                    48.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(21),
                    "难度",
                    theme,
                    358.0,
                    98.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(22),
                    &params.difficulty.to_string(),
                    theme,
                    442.0,
                    98.0,
                    Some(64.0),
                    Some(14.0),
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(24),
                    "耐久",
                    theme,
                    358.0,
                    114.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(25),
                    &params.durability.to_string(),
                    theme,
                    442.0,
                    114.0,
                    Some(64.0),
                    Some(14.0),
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(27),
                    "初期品质",
                    theme,
                    532.0,
                    97.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(28),
                    &params.init_quality.to_string(),
                    theme,
                    622.0,
                    94.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(29),
                    "品质上限",
                    theme,
                    537.0,
                    114.0,
                    None,
                    None,
                    s,
                );
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(31).as_ninegrid().unwrap(),
                    theme,
                    621.0,
                    110.5,
                    93.0,
                    3.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(30),
                    &params.quality_max.to_string(),
                    theme,
                    634.0,
                    114.5,
                    Some(75.0),
                    Some(14.0),
                    s,
                );

                // Craftable / owned row (TL 105: y=142) & materials header (y=182)
                self.draw_uld_text(
                    &mut canvas,
                    wnode(33),
                    "可制作数量",
                    theme,
                    358.0,
                    142.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(34),
                    &params.craftable_count.to_string(),
                    theme,
                    442.0,
                    142.0,
                    Some(64.0),
                    Some(14.0),
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(35),
                    "持有数量",
                    theme,
                    530.0,
                    142.0,
                    None,
                    None,
                    s,
                );
                // N36 Row 1: NQ held count (right-aligned to x=709)
                self.draw_uld_text(
                    &mut canvas,
                    wnode(36),
                    &params.owned_count.to_string(),
                    theme,
                    634.0,
                    142.0,
                    Some(75.0),
                    Some(14.0),
                    s,
                );
                // N36 Row 2: separated `\ue03c<HQ>` held count flush below Row 1 (y=157..171)
                if params.owned_hq_count > 0 {
                    let row2_text = format!("\u{e03c}{}", params.owned_hq_count);
                    self.draw_uld_text(
                        &mut canvas,
                        wnode(36),
                        &row2_text,
                        theme,
                        634.0,
                        157.0,
                        Some(75.0),
                        Some(14.0),
                        s,
                    );
                }
                self.draw_uld_text(
                    &mut canvas,
                    wnode(41),
                    "素材",
                    theme,
                    346.0,
                    182.0,
                    None,
                    None,
                    s,
                );

                // Material rows N43..N45 (Comp 1028, aligned to CN 7.55 runtime TL 105):
                // separated N4 (req/craft), N19 divider ridge, N12 (owned NQ), N15 (owned HQ), N18 (name)
                let c1028 = uld.component(1028);
                let frame_im = uld
                    .component(1006)
                    .and_then(|c| c.node(10))
                    .and_then(|n| n.as_image());
                for (mi, mat) in params.materials.iter().take(3).enumerate() {
                    let row_x = 346.0;
                    let row_y = 194.0 + (mi as f32) * 46.0;
                    // Material slot backdrop & icon
                    if let Some(icon) = self.tex_cache.get_icon(mat.icon_id) {
                        self.draw_image_part(
                            &mut canvas,
                            uld,
                            0,
                            0,
                            theme,
                            row_x + 48.0,
                            row_y + 4.0,
                            40.0,
                            40.0,
                            s,
                            Some(&icon),
                        );
                    }
                    if let Some(im) = frame_im {
                        self.draw_image_part(
                            &mut canvas,
                            uld,
                            im.parts_list_id,
                            im.part_id as usize,
                            theme,
                            row_x + 44.0,
                            row_y + 1.0,
                            48.0,
                            48.0,
                            s,
                            None,
                        );
                    }
                    if let Some(c) = c1028 {
                        // N4: per-craft required quantity (`Miedinger 20pt TopRight`, x=354..386, y=205..223)
                        if let Some(n4) = c.node(4) {
                            self.draw_uld_text(
                                &mut canvas,
                                n4,
                                &mat.need_per_craft.to_string(),
                                theme,
                                row_x + 6.0,
                                row_y + 11.5,
                                Some(34.0),
                                Some(20.0),
                                s,
                            );
                        }
                        // N19: thin horizontal divider above owned NQ/HQ (y=224..227, strictly above 227.5)
                        if let Some(n19_ng) = c.node(19).and_then(|n| n.as_ninegrid()) {
                            self.draw_ninegrid(
                                &mut canvas,
                                uld,
                                n19_ng,
                                theme,
                                row_x + 100.0,
                                row_y + 30.0,
                                94.0,
                                3.0,
                                s,
                                255,
                                0.0,
                            );
                        }
                        // N12: separated owned NQ count (`Axis 12pt Center`, x=448..488, y=228..242)
                        if let Some(n12) = c.node(12) {
                            self.draw_uld_text(
                                &mut canvas,
                                n12,
                                &mat.nq_owned.to_string(),
                                theme,
                                448.0,
                                row_y + 34.5,
                                Some(40.0),
                                Some(14.0),
                                s,
                            );
                        }
                        // N15: separated owned HQ count (`Axis 12pt Center`, x=496..536, y=228..242)
                        if let Some(n15) = c.node(15) {
                            self.draw_uld_text(
                                &mut canvas,
                                n15,
                                &mat.hq_owned.to_string(),
                                theme,
                                496.0,
                                row_y + 34.5,
                                Some(40.0),
                                Some(14.0),
                                s,
                            );
                        }
                        // N18: material name
                        if let Some(n18) = c.node(18) {
                            self.draw_uld_text(
                                &mut canvas,
                                n18,
                                &mat.name_cn,
                                theme,
                                row_x + 196.0,
                                row_y + 8.0,
                                Some(172.0),
                                Some(34.0),
                                s,
                            );
                        }
                    }
                }

                // Bottom-right "开始制作作业" button (Comp 1005 ButtonB at (574, 353, 140x32))
                let c1005 = uld.component(1005).expect("WKS ButtonB 1005");
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    c1005.node(3).unwrap().as_ninegrid().unwrap(),
                    theme,
                    574.0,
                    353.0,
                    140.0,
                    32.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_uld_text(
                    &mut canvas,
                    c1005.node(2).unwrap(),
                    "开始制作作业",
                    theme,
                    574.0 + 10.0,
                    353.0 + 4.0,
                    Some(120.0),
                    Some(24.0),
                    s,
                );
            }
            NotebookKind::RecipeNoteBook => {
                // Dividers: N106 (10,76,882x4), N107 (180,514,335x4), N105 (179,631,554x4 rot=-90), N108 (510,631,554x4 rot=-90)
                // Also subtle title-bar divider at y=35 matching RecipeNote layout
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(106).as_ninegrid().unwrap(),
                    theme,
                    10.0,
                    35.0,
                    882.0,
                    4.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(106).as_ninegrid().unwrap(),
                    theme,
                    10.0,
                    76.0,
                    882.0,
                    4.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(107).as_ninegrid().unwrap(),
                    theme,
                    180.0,
                    514.0,
                    335.0,
                    4.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(105).as_ninegrid().unwrap(),
                    theme,
                    179.0,
                    631.0,
                    554.0,
                    4.0,
                    s,
                    255,
                    -90.0,
                );
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(108).as_ninegrid().unwrap(),
                    theme,
                    510.0,
                    631.0,
                    554.0,
                    4.0,
                    s,
                    255,
                    -90.0,
                );

                // Left search panel & middle recipe list
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(27).as_ninegrid().unwrap(),
                    theme,
                    10.0,
                    86.0,
                    166.0,
                    56.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(25),
                    "配方搜索",
                    theme,
                    18.0,
                    84.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(55),
                    "制作说明",
                    theme,
                    189.0,
                    524.0,
                    None,
                    None,
                    s,
                );
                if let Some(c1009) = uld.component(1009) {
                    for (i, entry) in params.list_entries.iter().take(6).enumerate() {
                        let ry = 120.0 + (i as f32) * 32.0;
                        self.draw_uld_text(
                            &mut canvas,
                            c1009.node(2).unwrap(),
                            entry,
                            theme,
                            196.0,
                            ry,
                            Some(280.0),
                            Some(20.0),
                            s,
                        );
                    }
                }

                // Right column detail box N81 (518, 100, 372x100, alpha=153)
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    wnode(81).as_ninegrid().unwrap(),
                    theme,
                    518.0,
                    100.0,
                    372.0,
                    100.0,
                    s,
                    wnode(81).alpha,
                    0.0,
                );
                if let Some(icon) = self.tex_cache.get_icon(params.item_icon_id) {
                    self.draw_image_part(
                        &mut canvas,
                        uld,
                        0,
                        0,
                        theme,
                        526.0,
                        109.0,
                        40.0,
                        40.0,
                        s,
                        Some(&icon),
                    );
                }
                if let Some(c1006) = uld.component(1006)
                    && let Some(im) = c1006.node(10).and_then(|n| n.as_image())
                {
                    self.draw_image_part(
                        &mut canvas,
                        uld,
                        im.parts_list_id,
                        im.part_id as usize,
                        theme,
                        522.0,
                        106.0,
                        48.0,
                        48.0,
                        s,
                        None,
                    );
                }
                self.draw_uld_text(
                    &mut canvas,
                    wnode(63),
                    &params.recipe_name,
                    theme,
                    572.0,
                    108.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(65),
                    "难度",
                    theme,
                    528.0,
                    158.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(66),
                    &params.difficulty.to_string(),
                    theme,
                    612.0,
                    158.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(68),
                    "耐久",
                    theme,
                    528.0,
                    174.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(69),
                    &params.durability.to_string(),
                    theme,
                    612.0,
                    174.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(71),
                    "初期品质",
                    theme,
                    702.0,
                    157.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(72),
                    &params.init_quality.to_string(),
                    theme,
                    792.0,
                    154.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(71),
                    "品质上限",
                    theme,
                    702.0,
                    174.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(66),
                    &params.quality_max.to_string(),
                    theme,
                    792.0,
                    174.0,
                    None,
                    None,
                    s,
                );

                // Craftable / owned row (y=200) & materials header (y=290)
                self.draw_uld_text(
                    &mut canvas,
                    wnode(77),
                    "可制作数量",
                    theme,
                    528.0,
                    200.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(78),
                    &params.craftable_count.to_string(),
                    theme,
                    604.0,
                    200.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(79),
                    "持有数量",
                    theme,
                    700.0,
                    200.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(80),
                    &params.owned_count.to_string(),
                    theme,
                    804.0,
                    202.0,
                    None,
                    None,
                    s,
                );
                self.draw_uld_text(
                    &mut canvas,
                    wnode(87),
                    "素材",
                    theme,
                    516.0,
                    290.0,
                    None,
                    None,
                    s,
                );

                let frame_im = uld
                    .component(1006)
                    .and_then(|c| c.node(10))
                    .and_then(|n| n.as_image());
                for (mi, mat) in params.materials.iter().take(4).enumerate() {
                    let row_x = 516.0;
                    let row_y = 308.0 + (mi as f32) * 48.0;
                    if let Some(icon) = self.tex_cache.get_icon(mat.icon_id) {
                        self.draw_image_part(
                            &mut canvas,
                            uld,
                            0,
                            0,
                            theme,
                            row_x + 48.0,
                            row_y + 4.0,
                            40.0,
                            40.0,
                            s,
                            Some(&icon),
                        );
                    }
                    if let Some(im) = frame_im {
                        self.draw_image_part(
                            &mut canvas,
                            uld,
                            im.parts_list_id,
                            im.part_id as usize,
                            theme,
                            row_x + 44.0,
                            row_y + 1.0,
                            48.0,
                            48.0,
                            s,
                            None,
                        );
                    }
                    self.draw_uld_text(
                        &mut canvas,
                        wnode(66),
                        &mat.need_per_craft.to_string(),
                        theme,
                        row_x + 4.0,
                        row_y + 14.0,
                        Some(34.0),
                        Some(20.0),
                        s,
                    );
                    self.draw_uld_text(
                        &mut canvas,
                        wnode(78),
                        &mat.owned_need_text,
                        theme,
                        row_x + 98.0,
                        row_y + 14.0,
                        Some(58.0),
                        Some(20.0),
                        s,
                    );
                    self.draw_uld_text(
                        &mut canvas,
                        wnode(63),
                        &mat.name_cn,
                        theme,
                        row_x + 168.0,
                        row_y + 10.0,
                        Some(196.0),
                        Some(28.0),
                        s,
                    );
                }

                // Bottom-right buttons: "开始简易制作作业" (Comp 1004 ButtonA at (602, 604, 140x28))
                // and "开始制作作业" (Comp 1005 ButtonB at (744, 600, 140x32))
                let c1004 = uld.component(1004).expect("RecipeNote ButtonA 1004");
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    c1004.node(3).unwrap().as_ninegrid().unwrap(),
                    theme,
                    602.0,
                    604.0,
                    140.0,
                    28.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_uld_text(
                    &mut canvas,
                    c1004.node(2).unwrap(),
                    "开始简易制作作业",
                    theme,
                    602.0 + 8.0,
                    604.0 + 3.0,
                    Some(124.0),
                    Some(20.0),
                    s,
                );

                let c1005 = uld.component(1005).expect("RecipeNote ButtonB 1005");
                self.draw_ninegrid(
                    &mut canvas,
                    uld,
                    c1005.node(3).unwrap().as_ninegrid().unwrap(),
                    theme,
                    744.0,
                    600.0,
                    140.0,
                    32.0,
                    s,
                    255,
                    0.0,
                );
                self.draw_uld_text(
                    &mut canvas,
                    c1005.node(2).unwrap(),
                    "开始制作作业",
                    theme,
                    744.0 + 10.0,
                    600.0 + 4.0,
                    Some(120.0),
                    Some(24.0),
                    s,
                );
            }
        }

        canvas.to_rgb_image()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_ground_truth(
        &self,
        sample_id: String,
        image_rel_path: String,
        params: &NotebookParams,
        background: StressBackground,
        frame_w: u32,
        frame_h: u32,
        origin_px: (i32, i32),
        adversarial_synth_prior_origin: Option<(i32, i32)>,
    ) -> NotebookGroundTruth {
        let (lw, lh) = Self::logical_size(params.kind);
        let ox = origin_px.0 as f32;
        let oy = origin_px.1 as f32;
        let s = params.ui_scale;
        let rois_px = match params.kind {
            NotebookKind::WksRecipeNotebook => NotebookRoisPx {
                window: RectPx::from_logical(ox, oy, 0.0, 0.0, lw, lh, s),
                title_text: RectPx::from_logical(ox, oy, 10.0, 5.0, 155.0, 32.0, s),
                top_divider: RectPx::from_logical(ox, oy, 10.0, 36.0, 718.0, 4.0, s),
                craftable_label: RectPx::from_logical(ox, oy, 358.0, 142.0, 80.0, 20.0, s),
                start_button: RectPx::from_logical(ox, oy, 574.0, 353.0, 140.0, 32.0, s),
                quick_synth_button: None,
            },
            NotebookKind::RecipeNoteBook => NotebookRoisPx {
                window: RectPx::from_logical(ox, oy, 0.0, 0.0, lw, lh, s),
                title_text: RectPx::from_logical(ox, oy, 10.0, 5.0, 110.0, 32.0, s),
                top_divider: RectPx::from_logical(ox, oy, 10.0, 35.0, 882.0, 4.0, s),
                craftable_label: RectPx::from_logical(ox, oy, 528.0, 200.0, 80.0, 20.0, s),
                start_button: RectPx::from_logical(ox, oy, 744.0, 600.0, 140.0, 32.0, s),
                quick_synth_button: Some(RectPx::from_logical(
                    ox, oy, 602.0, 604.0, 140.0, 28.0, s,
                )),
            },
        };

        let mat1 = params.materials.first();
        NotebookGroundTruth {
            sample_id,
            image_rel_path,
            kind: params.kind,
            theme_id: params.theme.id(),
            theme_code: params.theme.code().to_string(),
            ui_scale: params.ui_scale,
            background,
            frame_width: frame_w,
            frame_height: frame_h,
            window_origin_px: origin_px,
            title_text: params.kind.title_cn().to_string(),
            recipe_name: params.recipe_name.clone(),
            difficulty: params.difficulty,
            durability: params.durability,
            max_quality: params.quality_max,
            craftable_count: params.craftable_count,
            owned_nq: params.owned_count,
            owned_hq: params.owned_hq_count,
            mat1_req: mat1.map(|m| m.need_per_craft),
            mat1_owned_nq: mat1.map(|m| m.nq_owned),
            mat1_owned_hq: mat1.map(|m| m.hq_owned),
            adversarial_synth_prior_origin,
            rois_px,
        }
    }
}
