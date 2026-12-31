//! High-fidelity `ui/uld/Character.uld` (`736×622`) + `ui/uld/CharacterStatus.uld` (`370×530`),
//! `ui/uld/CharacterProfile.uld`, and `ui/uld/CharacterClass.uld` scene renderer for
//! `CharacterStatsReader` 8-theme positive & non-status-tab negative regression testing.

use std::sync::Arc;

use ffprofile::SqPackReader;
use image::RgbImage;

use crate::font_sw::{NativeFontEngine, TextDrawParams};
use crate::ground_truth::{CharacterGroundTruth, CharacterPageKind, CharacterRoisPx, RectPx};
use crate::scenes::UldTextureCache;
use crate::scenes::backgrounds::StressBackground;
use crate::shader_sw::{
    BlendMode, CanvasF32, PrimitiveUiParams, RgbaSurface, apply_primitive_ui_ps,
    render_ninegrid_rgba, resize_rgba_bilinear,
};
use crate::uicolor::{UiColorTable, UiTheme};
use crate::uld::{NineGridNodeData, UldFile, UldNode};

/// All 8 Disciples of the Hand (DoH) jobs with their official CN full names and SqPack icon IDs.
pub const DOH_JOB_SPECS: &[(&str, &str, u32)] = &[
    ("CRP", "刻木匠", 62_108),
    ("BSM", "锻铁匠", 62_109),
    ("ARM", "铸甲匠", 62_110),
    ("GSM", "雕金匠", 62_111),
    ("LTW", "制革匠", 62_112),
    ("WVR", "裁衣匠", 62_113),
    ("ALC", "炼金术士", 62_114),
    ("CUL", "烹调师", 62_115),
];

#[derive(Debug, Clone)]
pub struct CharacterParams {
    pub page: CharacterPageKind,
    pub theme: UiTheme,
    pub ui_scale: f32,
    pub focused: bool,
    pub job_code: String,
    pub job_name_cn: String,
    pub job_icon_id: u32,
    pub level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub max_cp: u16,
    pub current_cp: u16,
}

impl CharacterParams {
    pub fn doh_status(
        theme: UiTheme,
        ui_scale: f32,
        job_idx: usize,
        level: u8,
        craftsmanship: u16,
        control: u16,
        max_cp: u16,
    ) -> Self {
        let (code, name_cn, icon_id) = DOH_JOB_SPECS[job_idx % DOH_JOB_SPECS.len()];
        Self {
            page: CharacterPageKind::StatusDoH,
            theme,
            ui_scale,
            focused: true,
            job_code: code.to_string(),
            job_name_cn: name_cn.to_string(),
            job_icon_id: icon_id,
            level,
            craftsmanship,
            control,
            max_cp,
            current_cp: max_cp,
        }
    }

    pub fn negative_page(page: CharacterPageKind, theme: UiTheme, ui_scale: f32) -> Self {
        let mut p = Self::doh_status(theme, ui_scale, 5, 100, 5634, 5629, 764);
        p.page = page;
        p
    }
}

/// High-fidelity renderer for `Character.uld` + `CharacterStatus/Profile/Class.uld`.
pub struct CharacterRenderer {
    pub char_uld: UldFile,
    pub status_uld: UldFile,
    pub profile_uld: UldFile,
    pub class_uld: UldFile,
    pub uicolors: Arc<UiColorTable>,
    pub fonts: Arc<NativeFontEngine>,
    pub tex_cache: Arc<UldTextureCache>,
}

impl CharacterRenderer {
    pub const LOGICAL_W: f32 = 736.0;
    pub const LOGICAL_H: f32 = 622.0;

    pub fn load(
        reader: &Arc<SqPackReader>,
        uicolors: Arc<UiColorTable>,
        fonts: Arc<NativeFontEngine>,
        tex_cache: Arc<UldTextureCache>,
    ) -> anyhow::Result<Self> {
        let char_uld = UldFile::parse(&reader.read_bytes("ui/uld/Character.uld")?)?;
        let status_uld = UldFile::parse(&reader.read_bytes("ui/uld/CharacterStatus.uld")?)?;
        let profile_uld = UldFile::parse(&reader.read_bytes("ui/uld/CharacterProfile.uld")?)?;
        let class_uld = UldFile::parse(&reader.read_bytes("ui/uld/CharacterClass.uld")?)?;
        Ok(Self {
            char_uld,
            status_uld,
            profile_uld,
            class_uld,
            uicolors,
            fonts,
            tex_cache,
        })
    }

    pub fn pixel_size(ui_scale: f32) -> (u32, u32) {
        (
            (Self::LOGICAL_W * ui_scale).round().max(1.0) as u32,
            (Self::LOGICAL_H * ui_scale).round().max(1.0) as u32,
        )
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
    ) {
        let pw = (w_log * ui_scale).round().max(1.0) as u32;
        let ph = (h_log * ui_scale).round().max(1.0) as u32;
        let Some(composed) = render_ninegrid_rgba(ng, pw, ph, ui_scale, |pl_id, idx| {
            self.tex_cache.get_part_rgba(uld, pl_id, idx, theme)
        }) else {
            return;
        };
        let shaded = apply_primitive_ui_ps(
            &composed,
            &PrimitiveUiParams {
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
        uld: &UldFile,
        parts_list_id: u32,
        part_idx: usize,
        theme: UiTheme,
        x_log: f32,
        y_log: f32,
        w_log: f32,
        h_log: f32,
        ui_scale: f32,
        alpha: u8,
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
        let shaded = apply_primitive_ui_ps(
            &sized,
            &PrimitiveUiParams {
                alpha,
                ..Default::default()
            },
        );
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

    /// Render the `Character` window (`736×622`) onto `bg_rgb`.
    pub fn render_window(&self, bg_rgb: &RgbImage, params: &CharacterParams) -> RgbImage {
        let lw = Self::LOGICAL_W;
        let lh = Self::LOGICAL_H;
        let mut canvas = CanvasF32::from_rgb_image(bg_rgb);
        let theme = params.theme;
        let s = params.ui_scale;
        let c_wid = self.char_uld.primary_widget().expect("Character widget");
        let s_wid = self
            .status_uld
            .primary_widget()
            .expect("CharacterStatus widget");

        // === 1. Outer AtkComponentWindow (`Character.uld` `Comp 1004`) ===
        let win_comp = self
            .char_uld
            .component(1004)
            .expect("Character window Comp 1004");
        if let Some(bg_norm) = win_comp.node(11).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                &mut canvas,
                &self.char_uld,
                bg_norm,
                theme,
                0.0,
                0.0,
                lw,
                lh,
                s,
                255,
            );
        }
        if params.focused
            && let Some(bg_sel) = win_comp.node(10).and_then(|n| n.as_ninegrid())
        {
            self.draw_ninegrid(
                &mut canvas,
                &self.char_uld,
                bg_sel,
                theme,
                0.0,
                0.0,
                lw,
                lh,
                s,
                win_comp.node(10).map_or(127, |n| n.alpha),
            );
        }
        if let Some(grad) = win_comp.node(9).and_then(|n| n.as_image()) {
            self.draw_image_part(
                &mut canvas,
                &self.char_uld,
                grad.parts_list_id,
                grad.part_id as usize,
                theme,
                4.0,
                4.0,
                lw - 8.0,
                lh - 16.0,
                s,
                255,
                None,
            );
        }
        // `Comp 1004 N8`: top full-width `WindowA_Line` horizontal divider (`y = 33`, `x = 10..726`)
        if let Some(top_line) = win_comp.node(8).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                &mut canvas,
                &self.char_uld,
                top_line,
                theme,
                10.0,
                33.0,
                716.0,
                4.0,
                s,
                255,
            );
        }
        if let Some(title_n) = win_comp.node(3) {
            self.draw_uld_text(
                &mut canvas,
                title_n,
                "角色",
                theme,
                12.0,
                6.0,
                Some(120.0),
                Some(28.0),
                s,
            );
        }

        // === 2. Top Tab Bar (`Comp 1005` `TabButtonA.tex`) ===
        let active_tab = match params.page {
            CharacterPageKind::StatusDoH => 0usize,
            CharacterPageKind::Profile => 1usize,
            CharacterPageKind::Classes => 2usize,
        };
        let tabs: &[(&str, f32)] = &[
            ("状态参数", 16.0),
            ("个人信息", 106.0),
            ("职业/特职", 196.0),
            ("称号", 286.0),
        ];
        if let Some(tab_comp) = self.char_uld.component(1005) {
            let ng_node = tab_comp
                .nodes
                .iter()
                .find_map(|n| n.as_ninegrid().map(|ng| (n, ng)));
            let txt_node = tab_comp.nodes.iter().find(|n| n.as_text().is_some());
            for (ti, &(lbl, tx)) in tabs.iter().enumerate() {
                if let Some((_, ng)) = ng_node {
                    let mut tab_ng = *ng;
                    tab_ng.part_id = if ti == active_tab { 1 } else { 0 };
                    self.draw_ninegrid(
                        &mut canvas,
                        &self.char_uld,
                        &tab_ng,
                        theme,
                        tx,
                        42.0,
                        88.0,
                        24.0,
                        s,
                        if ti == active_tab { 255 } else { 205 },
                    );
                }
                if let Some(tn) = txt_node {
                    self.draw_uld_text(
                        &mut canvas,
                        tn,
                        lbl,
                        theme,
                        tx + 4.0,
                        45.0,
                        Some(80.0),
                        Some(18.0),
                        s,
                    );
                }
            }
        }

        // === 3. Right Column: Job Banner (`N63`: `N69`, `N67`, `N64`, `N65`) & Preview Box ===
        if let Some(n69) = c_wid.node(69).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                &mut canvas,
                &self.char_uld,
                n69,
                theme,
                393.0,
                116.0,
                330.0,
                56.0,
                s,
                c_wid.node(69).map_or(200, |n| n.alpha),
            );
        }
        if let Some(icon) = self.tex_cache.get_icon(params.job_icon_id) {
            self.draw_image_part(
                &mut canvas,
                &self.char_uld,
                0,
                0,
                theme,
                450.0,
                137.0,
                28.0,
                28.0,
                s,
                255,
                Some(&icon),
            );
        }
        if let Some(n64) = c_wid.node(64) {
            let lvl_str = format!("{}级", params.level);
            self.draw_uld_text(
                &mut canvas,
                n64,
                &lvl_str,
                theme,
                452.0,
                118.0,
                Some(200.0),
                Some(20.0),
                s,
            );
        }
        if let Some(n65) = c_wid.node(65) {
            self.draw_uld_text(
                &mut canvas,
                n65,
                &params.job_name_cn,
                theme,
                481.0,
                141.0,
                Some(157.0),
                Some(28.0),
                s,
            );
        }
        // Subtle 3D character preview viewport backdrop on right (`PreviewA` region)
        canvas.fill_rect_rgba(
            (396.0 * s).round() as i32,
            (180.0 * s).round() as i32,
            (324.0 * s).round() as u32,
            (416.0 * s).round() as u32,
            [24, 28, 36, 175],
        );

        // === 4. Left Content Area (`+(16, 72)` offset) ===
        match params.page {
            CharacterPageKind::StatusDoH => {
                self.render_status_doh_page(&mut canvas, s_wid, theme, s, params);
            }
            CharacterPageKind::Profile => {
                self.render_profile_page(&mut canvas, s_wid, theme, s);
            }
            CharacterPageKind::Classes => {
                self.render_classes_page(&mut canvas, s_wid, theme, s);
            }
        }

        canvas.to_rgb_image()
    }

    fn render_status_doh_page(
        &self,
        canvas: &mut CanvasF32,
        s_wid: &crate::uld::UldWidget,
        theme: UiTheme,
        s: f32,
        params: &CharacterParams,
    ) {
        // 1. Top HP / CP bar backdrop `N93` (`BgParts.tex`, `(16, 72, 368×56)`)
        if let Some(n93) = s_wid.node(93).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                canvas,
                &self.status_uld,
                n93,
                theme,
                16.0,
                72.0,
                368.0,
                56.0,
                s,
                s_wid.node(93).map_or(200, |n| n.alpha),
            );
        }

        // HP bar on left `(24, 75..124)`
        if let Some(n21) = s_wid.node(21) {
            self.draw_uld_text(canvas, n21, "体力", theme, 32.0, 82.0, None, None, s);
        }
        if let Some(n22) = s_wid.node(22) {
            self.draw_uld_text(canvas, n22, "54200", theme, 104.0, 77.0, None, None, s);
        }
        if let Some(n23) = s_wid.node(23) {
            self.draw_uld_text(
                canvas,
                n23,
                "54200",
                theme,
                104.0,
                98.0,
                Some(64.0),
                Some(26.0),
                s,
            );
        }
        // Green HP fill bar
        canvas.fill_rect_rgba(
            (32.0 * s).round() as i32,
            (97.0 * s).round() as i32,
            (136.0 * s).round() as u32,
            (8.0 * s).round() as u32,
            [98, 178, 72, 245],
        );

        // 2. CP slot `N20 (208, 75, 144×49)`:
        //    - `N21 (211, 82)` "制作力"
        //    - `N24 (212, 97, 136×8)` purple CP fill bar (`Character.tex part=45`)
        //    - `N25 (208, 97, 144×12)` bar frame (`Character.tex part=40`)
        //    - `N22 (284, 77)` current CP / `N23 (284, 98, 64×26)` max CP
        if let Some(n21) = s_wid.node(21) {
            self.draw_uld_text(canvas, n21, "制作力", theme, 211.0, 82.0, None, None, s);
        }
        if let Some(n24) = s_wid.node(24).and_then(|n| n.as_image()) {
            let fill_frac = if params.max_cp > 0 {
                (f32::from(params.current_cp) / f32::from(params.max_cp)).clamp(0.15, 1.0)
            } else {
                1.0
            };
            self.draw_image_part(
                canvas,
                &self.status_uld,
                n24.parts_list_id,
                n24.part_id as usize,
                theme,
                212.0,
                97.0,
                136.0 * fill_frac,
                8.0,
                s,
                255,
                None,
            );
        }
        if let Some(n25) = s_wid.node(25).and_then(|n| n.as_image()) {
            self.draw_image_part(
                canvas,
                &self.status_uld,
                n25.parts_list_id,
                n25.part_id as usize,
                theme,
                208.0,
                97.0,
                144.0,
                12.0,
                s,
                255,
                None,
            );
        }
        if let Some(n22) = s_wid.node(22) {
            self.draw_uld_text(
                canvas,
                n22,
                &params.current_cp.to_string(),
                theme,
                284.0,
                77.0,
                Some(64.0),
                Some(20.0),
                s,
            );
        }
        if let Some(n23) = s_wid.node(23) {
            self.draw_uld_text(
                canvas,
                n23,
                &params.max_cp.to_string(),
                theme,
                284.0,
                98.0,
                Some(64.0),
                Some(26.0),
                s,
            );
        }

        // 3. Horizontal group dividers: `N30 (22, 149, 364×4)` and `N77 (205, 329, 182×4)`
        if let Some(n30) = s_wid.node(30).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                canvas,
                &self.status_uld,
                n30,
                theme,
                22.0,
                149.0,
                364.0,
                4.0,
                s,
                255,
            );
        }
        if let Some(n77) = s_wid.node(77).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                canvas,
                &self.status_uld,
                n77,
                theme,
                205.0,
                329.0,
                182.0,
                4.0,
                s,
                255,
            );
        }

        // 4. Crafting stats group `N73 (199, 312)`:
        //    - `N76 (220, 316)` "制作"
        //    - `N78 (209, 332, 172×24)` (`Comp 1004`): `N2` "作业精度" + `N3` craftsmanship value
        //    - `N79 (209, 352, 172×24)` (`Comp 1004`): `N2` "加工精度" + `N3` control value
        if let Some(n76) = s_wid.node(76) {
            self.draw_uld_text(canvas, n76, "制作", theme, 220.0, 316.0, None, None, s);
        }
        if let Some(c1004) = self.status_uld.component(1004) {
            let lbl_n = c1004.node(2);
            let val_n = c1004.node(3);

            // Representative base attributes above the crafting section (for authentic visual context)
            let base_rows = [
                ("力量", "412", 160.0),
                ("灵巧", "438", 180.0),
                ("耐力", "2890", 200.0),
                ("智力", "425", 220.0),
                ("精神", "419", 240.0),
            ];
            for (lbl, val, ry) in base_rows {
                if let Some(ln) = lbl_n {
                    self.draw_uld_text(canvas, ln, lbl, theme, 26.0, ry, Some(96.0), Some(20.0), s);
                }
                if let Some(vn) = val_n {
                    self.draw_uld_text(
                        canvas,
                        vn,
                        val,
                        theme,
                        134.0,
                        ry,
                        Some(54.0),
                        Some(20.0),
                        s,
                    );
                }
            }

            // `N78`: 作业精度 + craftsmanship value
            if let Some(ln) = lbl_n {
                self.draw_uld_text(
                    canvas,
                    ln,
                    "作业精度",
                    theme,
                    209.0,
                    332.0,
                    Some(110.0),
                    Some(24.0),
                    s,
                );
            }
            if let Some(vn) = val_n {
                self.draw_uld_text(
                    canvas,
                    vn,
                    &params.craftsmanship.to_string(),
                    theme,
                    327.0,
                    332.0,
                    Some(54.0),
                    Some(24.0),
                    s,
                );
            }
            // `N79`: 加工精度 + control value
            if let Some(ln) = lbl_n {
                self.draw_uld_text(
                    canvas,
                    ln,
                    "加工精度",
                    theme,
                    209.0,
                    352.0,
                    Some(110.0),
                    Some(24.0),
                    s,
                );
            }
            if let Some(vn) = val_n {
                self.draw_uld_text(
                    canvas,
                    vn,
                    &params.control.to_string(),
                    theme,
                    327.0,
                    352.0,
                    Some(54.0),
                    Some(24.0),
                    s,
                );
            }
        }
    }

    fn render_profile_page(
        &self,
        canvas: &mut CanvasF32,
        s_wid: &crate::uld::UldWidget,
        theme: UiTheme,
        s: f32,
    ) {
        // Render `CharacterProfile.uld` section card & profile text (no CP bar, no crafting stats!)
        if let Some(p_wid) = self.profile_uld.primary_widget()
            && let Some(bg_ng) = p_wid.nodes.iter().find_map(|n| n.as_ninegrid())
        {
            self.draw_ninegrid(
                canvas,
                &self.profile_uld,
                bg_ng,
                theme,
                16.0,
                76.0,
                368.0,
                168.0,
                s,
                180,
            );
        }
        if let Some(c1004) = self.status_uld.component(1004) {
            let lbl_n = c1004.node(2);
            let rows = [
                ("种族 / 部族", "精灵族 / 森林之民", 92.0),
                ("出生日期", "灵2月 14日", 122.0),
                ("守护神", "工艺神 比尔格", 152.0),
                ("大国防联军", "双蛇党 · 蛇牙耀士", 182.0),
                ("自由部队", "星辉工坊", 212.0),
            ];
            for (k, v, y) in rows {
                if let Some(ln) = lbl_n {
                    self.draw_uld_text(canvas, ln, k, theme, 28.0, y, Some(120.0), Some(20.0), s);
                    self.draw_uld_text(canvas, ln, v, theme, 160.0, y, Some(200.0), Some(20.0), s);
                }
            }
        }
        if let Some(n30) = s_wid.node(30).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                canvas,
                &self.status_uld,
                n30,
                theme,
                22.0,
                258.0,
                364.0,
                4.0,
                s,
                255,
            );
        }
    }

    fn render_classes_page(
        &self,
        canvas: &mut CanvasF32,
        s_wid: &crate::uld::UldWidget,
        theme: UiTheme,
        s: f32,
    ) {
        // Render `CharacterClass.uld` class/job grid (no CP bar, no crafting stats!)
        if let Some(c_wid) = self.class_uld.primary_widget()
            && let Some(bg_ng) = c_wid.nodes.iter().find_map(|n| n.as_ninegrid())
        {
            self.draw_ninegrid(
                canvas,
                &self.class_uld,
                bg_ng,
                theme,
                16.0,
                76.0,
                368.0,
                490.0,
                s,
                180,
            );
        }
        if let Some(n76) = s_wid.node(76) {
            self.draw_uld_text(canvas, n76, "战斗精英", theme, 28.0, 86.0, None, None, s);
            self.draw_uld_text(canvas, n76, "能工巧匠", theme, 28.0, 260.0, None, None, s);
        }
        if let Some(n30) = s_wid.node(30).and_then(|n| n.as_ninegrid()) {
            self.draw_ninegrid(
                canvas,
                &self.status_uld,
                n30,
                theme,
                22.0,
                248.0,
                364.0,
                4.0,
                s,
                255,
            );
        }
        if let Some(c1004) = self.status_uld.component(1004)
            && let Some(ln) = c1004.node(2)
        {
            for (i, &(_, name_cn, icon_id)) in DOH_JOB_SPECS.iter().enumerate() {
                let col = (i % 2) as f32;
                let row = (i / 2) as f32;
                let bx = 28.0 + col * 176.0;
                let by = 286.0 + row * 40.0;
                if let Some(icon) = self.tex_cache.get_icon(icon_id) {
                    self.draw_image_part(
                        canvas,
                        &self.char_uld,
                        0,
                        0,
                        theme,
                        bx,
                        by,
                        24.0,
                        24.0,
                        s,
                        255,
                        Some(&icon),
                    );
                }
                self.draw_uld_text(
                    canvas,
                    ln,
                    &format!("{name_cn} 100"),
                    theme,
                    bx + 30.0,
                    by + 2.0,
                    Some(132.0),
                    Some(20.0),
                    s,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_ground_truth(
        &self,
        sample_id: String,
        image_rel_path: String,
        params: &CharacterParams,
        background: StressBackground,
        frame_w: u32,
        frame_h: u32,
        origin_px: (i32, i32),
    ) -> CharacterGroundTruth {
        let ox = origin_px.0 as f32;
        let oy = origin_px.1 as f32;
        let s = params.ui_scale;
        let is_positive = params.page == CharacterPageKind::StatusDoH;
        CharacterGroundTruth {
            sample_id,
            image_rel_path,
            page: params.page,
            expected_open: is_positive,
            theme_id: params.theme.id(),
            theme_code: params.theme.code().to_string(),
            ui_scale: params.ui_scale,
            background,
            frame_width: frame_w,
            frame_height: frame_h,
            window_origin_px: origin_px,
            job_code: is_positive.then(|| params.job_code.clone()),
            job_name_cn: is_positive.then(|| params.job_name_cn.clone()),
            level: is_positive.then_some(params.level),
            craftsmanship: is_positive.then_some(params.craftsmanship),
            control: is_positive.then_some(params.control),
            max_cp: is_positive.then_some(params.max_cp),
            rois_px: CharacterRoisPx {
                window: RectPx::from_logical(ox, oy, 0.0, 0.0, Self::LOGICAL_W, Self::LOGICAL_H, s),
                top_divider: RectPx::from_logical(ox, oy, 10.0, 33.0, 716.0, 4.0, s),
                cp_bar: RectPx::from_logical(ox, oy, 212.0, 97.0, 136.0, 8.0, s),
                craftsmanship: RectPx::from_logical(ox, oy, 327.0, 332.0, 54.0, 24.0, s),
                control: RectPx::from_logical(ox, oy, 327.0, 352.0, 54.0, 24.0, s),
                job_level: RectPx::from_logical(ox, oy, 452.0, 118.0, 200.0, 20.0, s),
                job_name: RectPx::from_logical(ox, oy, 481.0, 141.0, 157.0, 28.0, s),
            },
        }
    }
}
