use icexiv_data::dat::{AddonConfigEntry, AddonData, FfxivCfg, HotbarGridLayout};
use serde::{Deserialize, Serialize};

/// 抓帧图像坐标系下的像素矩形（左上角为原点）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl PixelRect {
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn center(&self) -> (f32, f32) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn clamp_to_frame(&self, frame_w: u32, frame_h: u32) -> Self {
        let fw = frame_w as f32;
        let fh = frame_h as f32;
        let x = self.x.clamp(0.0, fw);
        let y = self.y.clamp(0.0, fh);
        let max_w = (fw - x).max(0.0);
        let max_h = (fh - y).max(0.0);
        Self {
            x,
            y,
            width: self.width.clamp(0.0, max_w),
            height: self.height.clamp(0.0, max_h),
        }
    }
}

/// `_ActionContents` 任务指令控件的单槽 / 双槽排布模式（基于 `actioncontents.uld` 180×120 真值）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DutyActionLayoutMode {
    /// 单槽模式：唯一居中按钮（如未接取含特殊技能的探索任务时的「宇宙返回」），
    /// 48×48 外金框逻辑坐标 `(68, 26, 48, 48)`，中心 `(92, 50)`。
    Single,
    /// 双槽模式：左格任务指令 1（宇宙稳手 / 奇迹之材）`(38, 26, 48, 48)`，
    /// 右格任务指令 2（宇宙返回）`(93, 26, 48, 48)`。
    #[default]
    Dual,
}

impl DutyActionLayoutMode {
    /// `_ActionContents` 标准逻辑基准尺寸（`actioncontents.uld` 根节点 `N1`）。
    pub const WIDGET_BASE_WIDTH: f32 = 180.0;
    pub const WIDGET_BASE_HEIGHT: f32 = 120.0;

    /// 返回 180×120 逻辑空间内目标任务指令槽位的外金框（48×48）坐标 `(x, y, w, h)`：
    /// - `Single`, `slot 0`: `(68.0, 26.0, 48.0, 48.0)`（中心 `(92, 50)`）
    /// - `Dual`,   `slot 0` (Duty Action 1): `(38.0, 26.0, 48.0, 48.0)`（中心 `(62, 50)`）
    /// - `Dual`,   `slot 1` (Duty Action 2): `(93.0, 26.0, 48.0, 48.0)`（中心 `(117, 50)`）
    pub const fn slot_local_rect(self, slot_index: u8) -> Option<(f32, f32, f32, f32)> {
        match (self, slot_index) {
            (Self::Single, 0) => Some((68.0, 26.0, 48.0, 48.0)),
            (Self::Dual, 0) => Some((38.0, 26.0, 48.0, 48.0)),
            (Self::Dual, 1) => Some((93.0, 26.0, 48.0, 48.0)),
            _ => None,
        }
    }
}

/// 实机校准校正参数（默认零偏移、1.0 倍有效缩放）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeometryCalibration {
    pub dx: f32,
    pub dy: f32,
    pub eff_scale: f32,
}

impl Default for GeometryCalibration {
    fn default() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            eff_scale: 1.0,
        }
    }
}

/// 基于 `ADDON.DAT` + `FFXIV.cfg` + 实时抓帧尺寸 `(frame_w, frame_h)` 预测窗口与热键栏像素框
#[derive(Debug, Clone)]
pub struct AddonGeometryProjector<'a> {
    addon: &'a AddonData,
    cfg: &'a FfxivCfg,
    content_origin: (f32, f32),
    frame_w: u32,
    frame_h: u32,
    calibration: GeometryCalibration,
    buffer_to_game_scale: f32,
}

impl<'a> AddonGeometryProjector<'a> {
    pub fn new(
        addon: &'a AddonData,
        cfg: &'a FfxivCfg,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
    ) -> Self {
        Self {
            addon,
            cfg,
            content_origin: (0.0, 0.0),
            frame_w: frame_size.0.max(1),
            frame_h: frame_size.1.max(1),
            calibration,
            buffer_to_game_scale: 1.0,
        }
    }

    /// 指定抓帧图像内部有效游戏客户区的起点与尺寸（例如含顶部标题栏的未裁切整窗截图），
    /// 百分比锚点 `(x_pct, y_pct)` 将严格按客户区 `(width, height)` 投影并平移至 `(origin_x, origin_y)`。
    pub fn with_client_rect(
        mut self,
        origin_x: f32,
        origin_y: f32,
        client_w: u32,
        client_h: u32,
    ) -> Self {
        self.content_origin = (
            if origin_x.is_finite() { origin_x } else { 0.0 },
            if origin_y.is_finite() { origin_y } else { 0.0 },
        );
        self.frame_w = client_w.max(1);
        self.frame_h = client_h.max(1);
        self
    }

    pub fn content_origin(&self) -> (f32, f32) {
        self.content_origin
    }

    fn sanitize_buffer_to_game_scale(scale: f32) -> f32 {
        if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        }
    }

    /// 设置抓帧像素缓冲相对游戏渲染坐标系的缩放倍率（默认 `1.0`），与用户手动校准分离。
    pub fn with_buffer_to_game_scale(mut self, buffer_to_game_scale: f32) -> Self {
        self.buffer_to_game_scale = Self::sanitize_buffer_to_game_scale(buffer_to_game_scale);
        self
    }

    pub fn buffer_to_game_scale(&self) -> f32 {
        self.buffer_to_game_scale
    }

    pub fn frame_size(&self) -> (u32, u32) {
        (self.frame_w, self.frame_h)
    }

    pub fn cfg(&self) -> &FfxivCfg {
        self.cfg
    }

    pub fn addon(&self) -> &AddonData {
        self.addon
    }

    pub fn calibration(&self) -> GeometryCalibration {
        self.calibration
    }

    /// 按 FF14 客户端实际分辨率门槛折算生效的高分辨率 UI 缩放倍率（`UiHighScale`）。
    ///
    /// FF14 实机引擎在窗口分辨率低于对应门槛时会自动回退 `UiHighScale`（官方系统设置标注值，均为 1152×648 的精确倍率）：
    /// - `300%` (4K, `3.0`): 需 `frame_w >= 3456 && frame_h >= 1944`，否则回退下一档；
    /// - `200%` (WQHD, `2.0`): 需 `frame_w >= 2304 && frame_h >= 1296`，否则回退下一档；
    /// - `150%` (FullHD, `1.5`): 需 `frame_w >= 1728 && frame_h >= 972`，否则回退至 `100%` (`1.0`)。
    pub fn effective_ui_high_scale_for_frame(configured: f32, frame_size: (u32, u32)) -> f32 {
        let (fw, fh) = frame_size;
        if configured >= 2.9 {
            if fw >= 3456 && fh >= 1944 {
                return 3.0;
            }
            if fw >= 2304 && fh >= 1296 {
                return 2.0;
            }
            if fw >= 1728 && fh >= 972 {
                return 1.5;
            }
            return 1.0;
        }
        if configured >= 1.9 {
            if fw >= 2304 && fh >= 1296 {
                return 2.0;
            }
            if fw >= 1728 && fh >= 972 {
                return 1.5;
            }
            return 1.0;
        }
        if configured >= 1.4 {
            if fw >= 1728 && fh >= 972 {
                return 1.5;
            }
            return 1.0;
        }
        configured.max(0.1)
    }

    /// 返回当前抓帧尺寸下实际生效的高分辨率 UI 缩放倍率
    pub fn effective_ui_high_scale(&self) -> f32 {
        Self::effective_ui_high_scale_for_frame(
            self.cfg.ui_high_scale_factor(),
            (self.frame_w, self.frame_h),
        )
    }

    /// 计算单条 `AddonConfigEntry` 在显式 `buffer_to_game_scale` 下的有效缩放倍率：
    /// `effective_scale = addon_scale * high_scale * buffer_to_game_scale * calibration.eff_scale`
    pub fn effective_entry_scale_with_scale(
        &self,
        entry: &AddonConfigEntry,
        buffer_to_game_scale: f32,
    ) -> f32 {
        let addon_scale = if entry.scale > 0.0 && entry.scale.is_finite() {
            entry.scale
        } else {
            self.cfg.ui_base_scale_factor()
        };
        let b2g = Self::sanitize_buffer_to_game_scale(buffer_to_game_scale);
        (addon_scale * self.effective_ui_high_scale() * b2g * self.calibration.eff_scale).max(0.1)
    }

    /// 计算单条 `AddonConfigEntry` 在当前抓帧像素坐标系下的有效缩放倍率（默认使用本投影器的 `buffer_to_game_scale`，初始为 `1.0`）。
    ///
    /// FF14 `ADDON.DAT` 的 `width × height` 以 100% 逻辑 UI 像素存储，`entry.scale` 为单窗口缩放倍率
    /// （异常非正值时回退到 `FFXIV.cfg` 的 `UiBaseScale`），`UiHighScale`（100%/150%/200%/300%）
    /// 在窗口达到对应最低分辨率门槛时生效（例如 150% 需 `>= 1750×984`，分屏窄窗 `1671×1319` 自动回退 100%），
    /// 与 `entry.scale`、`buffer_to_game_scale` 及手动校准 `calibration.eff_scale` 相乘得到抓帧图像中的实际像素缩放。
    pub fn effective_entry_scale(&self, entry: &AddonConfigEntry) -> f32 {
        self.effective_entry_scale_with_scale(entry, self.buffer_to_game_scale)
    }

    /// 使用显式 `buffer_to_game_scale` 按给定基准尺寸、锚点与单窗口缩放投影像素矩形。
    #[allow(clippy::too_many_arguments)]
    pub fn project_rect_with_scale(
        &self,
        base_width: f32,
        base_height: f32,
        x_pct: f32,
        y_pct: f32,
        anchor_factors: (f32, f32),
        addon_scale: f32,
        buffer_to_game_scale: f32,
    ) -> PixelRect {
        let eff_addon = if addon_scale > 0.0 && addon_scale.is_finite() {
            addon_scale
        } else {
            self.cfg.ui_base_scale_factor()
        };
        let b2g = Self::sanitize_buffer_to_game_scale(buffer_to_game_scale);
        let scale = (eff_addon * self.effective_ui_high_scale() * b2g * self.calibration.eff_scale)
            .max(0.1);
        let width = base_width * scale;
        let height = base_height * scale;
        let anchor_x =
            self.content_origin.0 + (x_pct / 100.0) * self.frame_w as f32 + self.calibration.dx;
        let anchor_y =
            self.content_origin.1 + (y_pct / 100.0) * self.frame_h as f32 + self.calibration.dy;
        let (fx, fy) = anchor_factors;

        PixelRect {
            x: anchor_x - fx * width,
            y: anchor_y - fy * height,
            width,
            height,
        }
    }

    /// 使用显式 `buffer_to_game_scale` 投影单条 `AddonConfigEntry` 到当前抓帧像素坐标。
    pub fn project_entry_with_scale(
        &self,
        entry: &AddonConfigEntry,
        buffer_to_game_scale: f32,
    ) -> PixelRect {
        self.project_rect_with_scale(
            entry.width as f32,
            entry.height as f32,
            entry.x_pct,
            entry.y_pct,
            entry.anchor.offset_factors(),
            entry.scale,
            buffer_to_game_scale,
        )
    }

    /// 投影单条 `AddonConfigEntry` 到当前抓帧像素坐标（默认传本投影器的 `buffer_to_game_scale`，初始为 `1.0`）
    pub fn project_entry(&self, entry: &AddonConfigEntry) -> PixelRect {
        self.project_entry_with_scale(entry, self.buffer_to_game_scale)
    }

    /// 按 Addon 名投影窗口框（例如 `"Synthesis"`, `"RecipeNote"`, `"_ParameterWidget"`, `"_Exp"`, `"Character"`, `"_ActionBar"`）
    pub fn project_addon(&self, name: &str) -> Option<PixelRect> {
        let entry = self.addon.get_by_name(name)?;
        Some(self.project_entry(entry))
    }

    /// 投影经验条控件（`_Exp`）像素框
    pub fn project_exp_bar(&self) -> Option<PixelRect> {
        let entry = self.addon.exp_bar()?;
        Some(self.project_entry(entry))
    }

    /// 投影角色窗口（`Character`）像素框
    pub fn project_character_window(&self) -> Option<PixelRect> {
        let entry = self.addon.character_window()?;
        Some(self.project_entry(entry))
    }

    /// 投影普通制作笔记窗口（`RecipeNote`，逻辑基准 `900 × 650`）像素框
    pub fn project_recipe_note_window(&self) -> Option<PixelRect> {
        self.project_addon("RecipeNote")
    }

    /// 投影宇宙制作笔记窗口（`WKSRecipeNotebook`，逻辑基准 `738 × 417`）像素框
    pub fn project_wks_recipe_notebook_window(&self) -> Option<PixelRect> {
        self.project_addon("WKSRecipeNotebook")
    }

    /// 投影宇宙探索任务板窗口（`WKSMission`，`ADDON.DAT` CRC32 `0x968b3803`，逻辑基准 `990 × 642`）像素框
    pub fn project_wks_mission_window(&self) -> Option<PixelRect> {
        self.project_addon("WKSMission")
    }

    /// 投影任务指令悬浮控件（`_ActionContents`，逻辑基准 `180 × 120`）像素框
    pub fn project_action_contents_window(&self) -> Option<PixelRect> {
        self.project_addon("_ActionContents")
    }

    /// 按 `actioncontents.uld` 精确逻辑坐标投影 `_ActionContents` 内部任务指令按钮外金框（48×48）：
    /// - `Single` `slot_index = 0` → `(68, 26, 48, 48)`（中心 `(92, 50)`）
    /// - `Dual`   `slot_index = 0`（任务指令 1 / 宇宙稳手）→ `(38, 26, 48, 48)`（中心 `(62, 50)`）
    /// - `Dual`   `slot_index = 1`（任务指令 2 / 宇宙返回）→ `(93, 26, 48, 48)`（中心 `(117, 50)`）
    pub fn project_duty_action_slot(
        &self,
        mode: DutyActionLayoutMode,
        slot_index: u8,
    ) -> Option<PixelRect> {
        let (lx, ly, lw, lh) = mode.slot_local_rect(slot_index)?;
        let widget = self.project_action_contents_window()?;
        let sx = widget.width / DutyActionLayoutMode::WIDGET_BASE_WIDTH;
        let sy = widget.height / DutyActionLayoutMode::WIDGET_BASE_HEIGHT;
        Some(PixelRect {
            x: widget.x + lx * sx,
            y: widget.y + ly * sy,
            width: lw * sx,
            height: lh * sy,
        })
    }

    /// 基于原生 `ui/uld/actionbarcustom.uld` 全部 6 种布局真值的归一化网格内边距
    /// `(pad_left, pad_right, pad_top, pad_bottom)`（相对 100% 逻辑外框尺寸）。
    ///
    /// 覆盖旧版 `icexiv-data` 的 `HotbarGridLayout::grid_padding_fractions()`（其中 `Grid12x1`
    /// 遗漏了顶部锁头带来的 +14 逻辑像素下移且垂直步距误为 45.8px）；待上游 `icexiv-data`
    /// 升版包含该修复后可移除此本地覆盖。
    const fn hotbar_grid_padding_fractions(layout: HotbarGridLayout) -> (f32, f32, f32, f32) {
        match layout {
            HotbarGridLayout::Grid1x12 => (47.5 / 624.0, 36.5 / 624.0, 14.0 / 72.0, 14.0 / 72.0),
            HotbarGridLayout::Grid2x6 => (47.5 / 331.0, 13.5 / 331.0, 11.5 / 121.0, 11.5 / 121.0),
            HotbarGridLayout::Grid3x4 => (47.5 / 241.0, 13.5 / 241.0, 11.5 / 170.0, 11.5 / 170.0),
            HotbarGridLayout::Grid4x3 => (13.5 / 162.0, 13.5 / 162.0, 11.5 / 260.0, 52.5 / 260.0),
            HotbarGridLayout::Grid6x2 => (13.5 / 117.0, 13.5 / 117.0, 11.5 / 358.0, 52.5 / 358.0),
            HotbarGridLayout::Grid12x1 => (14.0 / 72.0, 14.0 / 72.0, 27.5 / 618.0, 50.5 / 618.0),
        }
    }

    /// 计算热键栏外框内部 12 格图标网格区域（扣除编号/锁图标边距，供槽位投影与调试叠画共用）
    pub fn hotbar_grid_rect(bar_rect: PixelRect, layout: HotbarGridLayout) -> PixelRect {
        let (pad_l, pad_r, pad_t, pad_b) = Self::hotbar_grid_padding_fractions(layout);
        PixelRect {
            x: bar_rect.x + bar_rect.width * pad_l,
            y: bar_rect.y + bar_rect.height * pad_t,
            width: bar_rect.width * (1.0 - pad_l - pad_r),
            height: bar_rect.height * (1.0 - pad_t - pad_b),
        }
    }

    /// 投影第 `bar_0_based`（0..=9）热键栏的 12 格图标网格区域与排布
    pub fn project_hotbar_grid(&self, bar_0_based: u8) -> Option<(PixelRect, HotbarGridLayout)> {
        let entry = self.addon.action_bar(bar_0_based)?;
        let bar_rect = self.project_entry(entry);
        let layout = entry.hotbar_layout().unwrap_or(HotbarGridLayout::Grid1x12);
        Some((Self::hotbar_grid_rect(bar_rect, layout), layout))
    }

    /// 投影第 `bar_0_based`（0..=9）热键栏中第 `slot_0_based`（0..=11）格子的像素框
    pub fn project_hotbar_slot(&self, bar_0_based: u8, slot_0_based: u8) -> Option<PixelRect> {
        if slot_0_based >= 12 {
            return None;
        }
        let (grid, layout) = self.project_hotbar_grid(bar_0_based)?;
        let (rows, cols) = layout.dimensions();

        let cell_w = grid.width / cols as f32;
        let cell_h = grid.height / rows as f32;
        let row = slot_0_based / cols;
        let col = slot_0_based % cols;

        Some(PixelRect {
            x: grid.x + col as f32 * cell_w,
            y: grid.y + row as f32 * cell_h,
            width: cell_w,
            height: cell_h,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_high_scale_respects_ffxiv_resolution_thresholds() {
        // 150% (FullHD) 门槛：1728 × 972；分屏窄窗 1671×1319 必须回退 1.0
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(1.5, (1671, 1319)),
            1.0
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(1.5, (1727, 1319)),
            1.0
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(1.5, (1920, 971)),
            1.0
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(1.5, (1728, 972)),
            1.5
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(1.5, (3366, 1319)),
            1.5
        );

        // 200% (WQHD) 门槛：2304 × 1296，不足时逐级回退 1.5 -> 1.0
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(2.0, (2304, 1296)),
            2.0
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(2.0, (3365, 1318)),
            2.0
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(2.0, (2303, 1296)),
            1.5
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(2.0, (1671, 1319)),
            1.0
        );

        // 300% (4K) 门槛：3456 × 1944
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(3.0, (3456, 1944)),
            3.0
        );
        assert_eq!(
            AddonGeometryProjector::effective_ui_high_scale_for_frame(3.0, (2560, 1440)),
            2.0
        );
    }

    #[test]
    fn buffer_to_game_scale_projects_accurately_for_1_0_1_5_and_2_0() {
        use icexiv_data::dat::{AddonAnchor, addon_name_crc};

        let mut entry_bytes = [0u8; 32];
        entry_bytes[0..4].copy_from_slice(&addon_name_crc("Synthesis").to_le_bytes());
        entry_bytes[4..8].copy_from_slice(&50.0f32.to_le_bytes());
        entry_bytes[8..12].copy_from_slice(&50.0f32.to_le_bytes());
        entry_bytes[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        entry_bytes[16..20].copy_from_slice(&0u32.to_le_bytes());
        entry_bytes[20..22].copy_from_slice(&476u16.to_le_bytes());
        entry_bytes[22..24].copy_from_slice(&379u16.to_le_bytes());
        entry_bytes[24] = AddonAnchor::Center as u8;
        entry_bytes[25] = 0;
        entry_bytes[27] = 255;

        let mut raw = vec![0u8; 0x70];
        raw[16..20].copy_from_slice(b"ADDN");
        raw[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&entry_bytes);
        raw.extend_from_slice(&16u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&4u16.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..4 {
            raw.extend_from_slice(&0u32.to_le_bytes());
        }
        let addon = AddonData::parse(&raw).expect("parse synthetic addon");
        let entry = addon.get_by_name("Synthesis").expect("Synthesis entry");

        // UiHighScale=1 (150%), on 1920x1080 it meets the 1750x984 threshold -> high_scale = 1.5
        let cfg = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t1\n").expect("cfg parse");
        let cal = GeometryCalibration {
            dx: 4.0,
            dy: -3.0,
            eff_scale: 1.05,
        };

        let projector = AddonGeometryProjector::new(&addon, &cfg, (1920, 1080), cal);
        assert_eq!(projector.buffer_to_game_scale(), 1.0);
        let default_rect = projector.project_entry(entry);

        for b2g in [1.0f32, 1.5, 2.0] {
            let expected_scale = 1.0 * 1.5 * b2g * 1.05;
            assert!(
                (projector.effective_entry_scale_with_scale(entry, b2g) - expected_scale).abs()
                    < 1e-4
            );

            let r = projector.project_entry_with_scale(entry, b2g);
            assert!((r.width - 476.0 * expected_scale).abs() < 1e-2);
            assert!((r.height - 379.0 * expected_scale).abs() < 1e-2);
            let (cx, cy) = r.center();
            assert!((cx - (960.0 + 4.0)).abs() < 1e-2);
            assert!((cy - (540.0 - 3.0)).abs() < 1e-2);

            let via_builder = AddonGeometryProjector::new(&addon, &cfg, (1920, 1080), cal)
                .with_buffer_to_game_scale(b2g)
                .project_addon("Synthesis")
                .expect("project Synthesis");
            assert_eq!(r, via_builder);

            let via_rect = projector.project_rect_with_scale(
                476.0,
                379.0,
                50.0,
                50.0,
                AddonAnchor::Center.offset_factors(),
                1.0,
                b2g,
            );
            assert_eq!(r, via_rect);
        }

        // Default project_entry matches explicit 1.0
        assert_eq!(default_rect, projector.project_entry_with_scale(entry, 1.0));
        // Invalid scale (0 or NaN) falls back safely to 1.0
        assert_eq!(default_rect, projector.project_entry_with_scale(entry, 0.0));
        assert_eq!(
            default_rect,
            projector.project_entry_with_scale(entry, f32::NAN)
        );
    }

    #[test]
    fn action_contents_uld_single_and_dual_slot_projection_matches_truth() {
        use icexiv_data::dat::{AddonAnchor, addon_name_crc};

        let mut entry_bytes = [0u8; 32];
        entry_bytes[0..4].copy_from_slice(&addon_name_crc("_ActionContents").to_le_bytes());
        entry_bytes[4..8].copy_from_slice(&50.0f32.to_le_bytes());
        entry_bytes[8..12].copy_from_slice(&50.0f32.to_le_bytes());
        entry_bytes[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        entry_bytes[16..20].copy_from_slice(&0u32.to_le_bytes());
        entry_bytes[20..22].copy_from_slice(&180u16.to_le_bytes());
        entry_bytes[22..24].copy_from_slice(&120u16.to_le_bytes());
        entry_bytes[24] = AddonAnchor::Center as u8;
        entry_bytes[25] = 3;
        entry_bytes[27] = 255;

        let mut raw = vec![0u8; 0x70];
        raw[16..20].copy_from_slice(b"ADDN");
        raw[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&entry_bytes);
        raw.extend_from_slice(&16u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&4u16.to_le_bytes());
        raw.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..4 {
            raw.extend_from_slice(&0u32.to_le_bytes());
        }
        let addon = AddonData::parse(&raw).expect("parse synthetic _ActionContents");
        let cfg = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t1\n").expect("cfg parse");
        let proj =
            AddonGeometryProjector::new(&addon, &cfg, (1920, 1080), GeometryCalibration::default());

        let win = proj
            .project_action_contents_window()
            .expect("_ActionContents rect");
        // 150% scale on 1920x1080 -> 270x180 centered at (960, 540) -> origin (825, 450)
        assert!((win.x - 825.0).abs() < 1e-2);
        assert!((win.y - 450.0).abs() < 1e-2);
        assert!((win.width - 270.0).abs() < 1e-2);
        assert!((win.height - 180.0).abs() < 1e-2);

        let single0 = proj
            .project_duty_action_slot(DutyActionLayoutMode::Single, 0)
            .expect("single slot 0");
        assert!((single0.x - (825.0 + 68.0 * 1.5)).abs() < 1e-2);
        assert!((single0.y - (450.0 + 26.0 * 1.5)).abs() < 1e-2);
        assert!((single0.width - 48.0 * 1.5).abs() < 1e-2);
        assert!((single0.height - 48.0 * 1.5).abs() < 1e-2);
        assert!(
            proj.project_duty_action_slot(DutyActionLayoutMode::Single, 1)
                .is_none()
        );

        let dual0 = proj
            .project_duty_action_slot(DutyActionLayoutMode::Dual, 0)
            .expect("dual slot 0");
        let dual1 = proj
            .project_duty_action_slot(DutyActionLayoutMode::Dual, 1)
            .expect("dual slot 1");
        assert!((dual0.x - (825.0 + 38.0 * 1.5)).abs() < 1e-2);
        assert!((dual0.y - (450.0 + 26.0 * 1.5)).abs() < 1e-2);
        assert!((dual1.x - (825.0 + 93.0 * 1.5)).abs() < 1e-2);
        assert!((dual1.y - (450.0 + 26.0 * 1.5)).abs() < 1e-2);
        // Center distance = 55.0 logic px * 1.5 = 82.5 px; vertical center at y=50 logic (NOT 60!)
        let (c0x, c0y) = dual0.center();
        let (c1x, _) = dual1.center();
        assert!(((c1x - c0x) - 55.0 * 1.5).abs() < 1e-2);
        assert!((c0y - (450.0 + 50.0 * 1.5)).abs() < 1e-2);
    }

    #[test]
    fn hotbar_grid_all_six_layouts_match_actionbarcustom_uld_truth() {
        use icexiv_data::dat::{AddonAnchor, addon_name_crc};

        struct LayoutSpec {
            bar: u8,
            name: &'static str,
            flags: u32,
            base_w: u16,
            base_h: u16,
            c0x: f32,
            c0y: f32,
            pitch_x: f32,
            pitch_y: f32,
            exp_gw: f32,
            exp_gh: f32,
        }

        // 全部 6 种布局的 actionbarcustom.uld 真值
        let specs = [
            LayoutSpec {
                bar: 0,
                name: "_ActionBar",
                flags: 0x0100,
                base_w: 624,
                base_h: 72,
                c0x: 70.0,
                c0y: 36.0,
                pitch_x: 45.0,
                pitch_y: 0.0,
                exp_gw: 540.0,
                exp_gh: 44.0,
            },
            LayoutSpec {
                bar: 1,
                name: "_ActionBar01",
                flags: 0x0201,
                base_w: 331,
                base_h: 121,
                c0x: 70.0,
                c0y: 36.0,
                pitch_x: 45.0,
                pitch_y: 49.0,
                exp_gw: 270.0,
                exp_gh: 98.0,
            },
            LayoutSpec {
                bar: 2,
                name: "_ActionBar02",
                flags: 0x0302,
                base_w: 241,
                base_h: 170,
                c0x: 70.0,
                c0y: 36.0,
                pitch_x: 45.0,
                pitch_y: 49.0,
                exp_gw: 180.0,
                exp_gh: 147.0,
            },
            LayoutSpec {
                bar: 3,
                name: "_ActionBar03",
                flags: 0x0403,
                base_w: 162,
                base_h: 260,
                c0x: 36.0,
                c0y: 36.0,
                pitch_x: 45.0,
                pitch_y: 49.0,
                exp_gw: 135.0,
                exp_gh: 196.0,
            },
            LayoutSpec {
                bar: 4,
                name: "_ActionBar04",
                flags: 0x0504,
                base_w: 117,
                base_h: 358,
                c0x: 36.0,
                c0y: 36.0,
                pitch_x: 45.0,
                pitch_y: 49.0,
                exp_gw: 90.0,
                exp_gh: 294.0,
            },
            LayoutSpec {
                bar: 5,
                name: "_ActionBar05",
                flags: 0x0605,
                base_w: 72,
                base_h: 618,
                c0x: 36.0,
                c0y: 50.0,
                pitch_x: 0.0,
                pitch_y: 45.0,
                exp_gw: 44.0,
                exp_gh: 540.0,
            },
        ];

        let mut raw = vec![0u8; 0x70];
        raw[16..20].copy_from_slice(b"ADDN");
        raw[0x60..0x64].copy_from_slice(&(specs.len() as u32).to_le_bytes());
        for spec in &specs {
            let mut e = [0u8; 32];
            e[0..4].copy_from_slice(&addon_name_crc(spec.name).to_le_bytes());
            e[4..8].copy_from_slice(&10.0f32.to_le_bytes());
            e[8..12].copy_from_slice(&10.0f32.to_le_bytes());
            e[12..16].copy_from_slice(&1.0f32.to_le_bytes());
            e[16..20].copy_from_slice(&spec.flags.to_le_bytes());
            e[20..22].copy_from_slice(&spec.base_w.to_le_bytes());
            e[22..24].copy_from_slice(&spec.base_h.to_le_bytes());
            e[24] = AddonAnchor::TopLeft as u8;
            e[25] = 1;
            e[27] = 255;
            raw.extend_from_slice(&e);
        }
        let addon = AddonData::parse(&raw).expect("parse synthetic 6-layout hotbars");

        for (ui_high, eff_scale) in [(0u32, 1.0f32), (1, 1.5)] {
            let cfg = FfxivCfg::parse(&format!("UiBaseScale\t2\nUiHighScale\t{ui_high}\n"))
                .expect("cfg parse");
            let proj = AddonGeometryProjector::new(
                &addon,
                &cfg,
                (1920, 1080),
                GeometryCalibration::default(),
            );
            let origin_x = 0.10 * 1920.0;
            let origin_y = 0.10 * 1080.0;

            for spec in &specs {
                let (grid, layout) = proj.project_hotbar_grid(spec.bar).expect("hotbar grid");
                assert!((grid.width - spec.exp_gw * eff_scale).abs() < 1e-2);
                assert!((grid.height - spec.exp_gh * eff_scale).abs() < 1e-2);

                let (_rows, cols) = layout.dimensions();
                for slot in 0..12u8 {
                    let rect = proj
                        .project_hotbar_slot(spec.bar, slot)
                        .expect("hotbar slot");
                    let (cx, cy) = rect.center();
                    let r = f32::from(slot / cols);
                    let c = f32::from(slot % cols);
                    let exp_cx = origin_x + (spec.c0x + c * spec.pitch_x) * eff_scale;
                    let exp_cy = origin_y + (spec.c0y + r * spec.pitch_y) * eff_scale;
                    assert!(
                        (cx - exp_cx).abs() < 1e-2,
                        "layout {layout:?} slot {slot} cx mismatch: got {cx}, expected {exp_cx}"
                    );
                    assert!(
                        (cy - exp_cy).abs() < 1e-2,
                        "layout {layout:?} slot {slot} cy mismatch: got {cy}, expected {exp_cy}"
                    );
                }
            }

            // 显式核验 12x1（bar 5）槽位 0 / 1 / 11 与垂直步距 45.0 及总高 540.0 * eff_scale
            let (grid_12x1, layout_12x1) = proj.project_hotbar_grid(5).expect("12x1 grid");
            assert_eq!(layout_12x1, HotbarGridLayout::Grid12x1);
            assert!((grid_12x1.height - 540.0 * eff_scale).abs() < 1e-2);
            let v0 = proj.project_hotbar_slot(5, 0).expect("12x1 slot 0");
            let v1 = proj.project_hotbar_slot(5, 1).expect("12x1 slot 1");
            let v11 = proj.project_hotbar_slot(5, 11).expect("12x1 slot 11");
            assert!((v0.center().0 - (origin_x + 36.0 * eff_scale)).abs() < 1e-2);
            assert!((v0.center().1 - (origin_y + 50.0 * eff_scale)).abs() < 1e-2);
            assert!((v1.center().0 - (origin_x + 36.0 * eff_scale)).abs() < 1e-2);
            assert!((v1.center().1 - (origin_y + 95.0 * eff_scale)).abs() < 1e-2);
            assert!((v11.center().0 - (origin_x + 36.0 * eff_scale)).abs() < 1e-2);
            assert!((v11.center().1 - (origin_y + 545.0 * eff_scale)).abs() < 1e-2);
            assert!(((v1.center().1 - v0.center().1) - 45.0 * eff_scale).abs() < 1e-2);
        }
    }

    #[test]
    fn geometry_calibration_serde_default_handles_empty_partial_and_unknown_fields() {
        let empty: GeometryCalibration = toml::from_str("").expect("empty table -> default");
        assert_eq!(empty, GeometryCalibration::default());
        assert_eq!(empty.dx, 0.0);
        assert_eq!(empty.dy, 0.0);
        assert_eq!(empty.eff_scale, 1.0);

        let partial_dx: GeometryCalibration =
            toml::from_str("dx = 3.5\n").expect("partial dx -> default dy/eff_scale");
        assert_eq!(
            partial_dx,
            GeometryCalibration {
                dx: 3.5,
                dy: 0.0,
                eff_scale: 1.0,
            }
        );

        let partial_scale: GeometryCalibration =
            toml::from_str("eff_scale = 1.25\nfuture_knob = true\n")
                .expect("partial + unknown field -> preserved eff_scale + default dx/dy");
        assert_eq!(
            partial_scale,
            GeometryCalibration {
                dx: 0.0,
                dy: 0.0,
                eff_scale: 1.25,
            }
        );
    }

    #[test]
    fn projector_with_client_rect_eliminates_macos_titlebar_vertical_drift() {
        use icexiv_data::dat::{AddonAnchor, addon_name_crc};

        // Issue #9 exact scenario: Synthesis anchored at y_pct = 12% on 1366x768 client area,
        // captured with a 32px macOS title bar (1366x800).
        let mut entry_bytes = [0u8; 32];
        entry_bytes[0..4].copy_from_slice(&addon_name_crc("Synthesis").to_le_bytes());
        entry_bytes[4..8].copy_from_slice(&50.0f32.to_le_bytes());
        entry_bytes[8..12].copy_from_slice(&12.0f32.to_le_bytes());
        entry_bytes[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        entry_bytes[16..20].copy_from_slice(&0u32.to_le_bytes());
        entry_bytes[20..22].copy_from_slice(&476u16.to_le_bytes());
        entry_bytes[22..24].copy_from_slice(&379u16.to_le_bytes());
        entry_bytes[24] = AddonAnchor::TopLeft as u8;
        entry_bytes[25] = 0;
        entry_bytes[27] = 255;

        let mut raw = vec![0u8; 0x70];
        raw[16..20].copy_from_slice(b"ADDN");
        raw[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&entry_bytes);
        let addon = AddonData::parse(&raw).expect("parse synthetic addon");
        let cfg = FfxivCfg::parse(
            "UiBaseScale\t2\nUiHighScale\t0\nScreenWidth\t1366\nScreenHeight\t768\nScreenMode\t0\n",
        )
        .expect("cfg parse");

        // Ground truth inside cropped 1366x768 client frame: y = 0.12 * 768 = 92.16
        let cropped =
            AddonGeometryProjector::new(&addon, &cfg, (1366, 768), GeometryCalibration::default());
        let rect_cropped = cropped.project_addon("Synthesis").expect("cropped rect");
        assert!((rect_cropped.y - 92.16).abs() < 1e-2);

        // Uncropped 1366x800 frame WITH client_rect (0, 32, 1366, 768):
        // must place window at 32.0 + 92.16 = 124.16 (0.0px drift vs naive 0.12 * 800 = 96.0 which drifted by 28.16px!)
        let with_titlebar =
            AddonGeometryProjector::new(&addon, &cfg, (1366, 800), GeometryCalibration::default())
                .with_client_rect(0.0, 32.0, 1366, 768);
        assert_eq!(with_titlebar.content_origin(), (0.0, 32.0));
        let rect_in_full = with_titlebar
            .project_addon("Synthesis")
            .expect("full-frame rect with client_rect");
        assert!((rect_in_full.y - (32.0 + rect_cropped.y)).abs() < 1e-2);
        assert!((rect_in_full.x - rect_cropped.x).abs() < 1e-2);
        assert!((rect_in_full.width - rect_cropped.width).abs() < 1e-2);
        assert!((rect_in_full.height - rect_cropped.height).abs() < 1e-2);
    }
}
