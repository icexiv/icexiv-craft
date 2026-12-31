use serde::{Deserialize, Serialize};

/// 通用浮层图层编号（`0..=63`，具体业务含义由上层应用定义）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OverlayLayer(pub u8);

impl OverlayLayer {
    /// 最大支持的图层编号（64 位掩码上限：`0..=63`）
    pub const MAX_ID: u8 = 63;

    pub const fn new(id: u8) -> Self {
        Self(id)
    }

    pub const fn id(self) -> u8 {
        self.0
    }

    /// 返回该图层对应的 64 位掩码位（超出 `0..=63` 时返回 `0`）
    pub const fn bit(self) -> u64 {
        if self.0 <= Self::MAX_ID {
            1u64 << self.0
        } else {
            0
        }
    }
}

/// 通用 64 位图层可见性位掩码
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayerMask(pub u64);

impl Default for LayerMask {
    fn default() -> Self {
        Self::all()
    }
}

impl LayerMask {
    pub const fn all() -> Self {
        Self(u64::MAX)
    }

    pub const fn none() -> Self {
        Self(0)
    }

    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u64 {
        self.0
    }

    pub const fn only(layer: OverlayLayer) -> Self {
        Self(layer.bit())
    }

    pub const fn is_enabled(self, layer: OverlayLayer) -> bool {
        (self.0 & layer.bit()) != 0
    }

    pub fn set(&mut self, layer: OverlayLayer, enabled: bool) {
        if enabled {
            self.0 |= layer.bit();
        } else {
            self.0 &= !layer.bit();
        }
    }

    pub const fn with(self, layer: OverlayLayer, enabled: bool) -> Self {
        if enabled {
            Self(self.0 | layer.bit())
        } else {
            Self(self.0 & !layer.bit())
        }
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub const fn any(self) -> bool {
        self.0 != 0
    }
}

/// 8-bit 非预乘 RGBA 颜色（渲染器光栅化时自动做全局透明度乘法与 premultiplied 转换）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    pub const TRANSPARENT: Self = Self::rgba(0, 0, 0, 0);
    pub const WHITE: Self = Self::rgb(255, 255, 255);
    pub const BLACK: Self = Self::rgb(0, 0, 0);
    pub const CYAN: Self = Self::rgb(82, 200, 250);
    pub const GREEN: Self = Self::rgb(102, 224, 138);
    pub const AMBER: Self = Self::rgb(248, 194, 78);
    pub const CORAL: Self = Self::rgb(245, 110, 110);
    pub const VIOLET: Self = Self::rgb(190, 140, 250);
    pub const LABEL_BG: Self = Self::rgba(14, 18, 26, 212);
    pub const CARD_BG: Self = Self::rgba(12, 16, 24, 224);

    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub const fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    pub fn scale_alpha(self, opacity: f32) -> Self {
        let scaled = (f32::from(self.a) * opacity.clamp(0.0, 1.0))
            .round()
            .clamp(0.0, 255.0) as u8;
        Self { a: scaled, ..self }
    }
}

/// 图元坐标空间
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoordSpace {
    /// 目标窗口抓帧像素坐标 `(0..frame_w, 0..frame_h)`
    WindowFramePixel,
    /// 目标窗口归一化坐标 `(0.0..=1.0, 0.0..=1.0)`
    WindowNormalized,
    /// Overlay 显示器逻辑坐标（原点为绑定显示器的左上角）
    OverlayLogical,
}

/// 描边样式
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum StrokeStyle {
    Solid,
    Dashed { dash: f32, gap: f32 },
}

/// 紧凑 HUD 卡片相对目标窗口可见区域的停靠角落
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HudAnchor {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// HUD 卡片单行视觉排版样式（保持与普通键值行完全兼容）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum HudRowStyle {
    /// 常规键值行
    #[default]
    Standard,
    /// 次要柔和信息行（更小字号 + 浅灰，降低视觉压迫）
    Muted,
    /// Top-1 核心推荐焦点块（放大加粗技能名 + 高对比独立键帽 + 策略标签 + 柔和暗玻璃底板）
    HeroAction {
        action_name: String,
        keycap: Option<String>,
        strategy_tag: Option<String>,
        kill_zone: bool,
        #[serde(default)]
        accent_override: Option<Color>,
    },
    /// 带紧凑内嵌进度条的数值行（用于进展 / 品质）
    ProgressBar {
        ratio: f32,
        bar_color: Color,
        #[serde(default)]
        target_ratio: Option<f32>,
    },
    /// 柔和提示/警告横幅行
    Banner,
}

/// HUD 卡片中的单行键值信息
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HudRow {
    pub label: String,
    pub value: String,
    pub value_color: Option<Color>,
    #[serde(default)]
    pub style: HudRowStyle,
}

impl HudRow {
    pub fn new(label: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            value: value.into(),
            value_color: None,
            style: HudRowStyle::Standard,
        }
    }

    pub fn with_color(mut self, color: Color) -> Self {
        self.value_color = Some(color);
        self
    }

    pub fn with_style(mut self, style: HudRowStyle) -> Self {
        self.style = style;
        self
    }
}

/// 折线图单条归一化序列（值域 `0.0..=1.0`，支持可选底部柔和半透明面积填充）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparklineSeries {
    pub label: String,
    pub values: Vec<f32>,
    pub color: Color,
    pub stroke_width: f32,
    #[serde(default)]
    pub fill_color: Option<Color>,
}

impl SparklineSeries {
    pub fn new(label: impl Into<String>, values: Vec<f32>, color: Color) -> Self {
        Self {
            label: label.into(),
            values,
            color,
            stroke_width: 1.8,
            fill_color: None,
        }
    }

    pub fn with_stroke_width(mut self, stroke_width: f32) -> Self {
        self.stroke_width = stroke_width.max(0.5);
        self
    }

    pub fn with_fill(mut self, fill_color: Color) -> Self {
        self.fill_color = Some(fill_color);
        self
    }
}

/// 嵌入 HUD 卡片底部的迷你走势图数据（进展 / 品质 / 胜率）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HudSparkline {
    /// 逻辑绘图区高度（默认 ~48px）
    pub height: f32,
    /// 多条归一化曲线（值域 `0.0..=1.0`）
    pub series: Vec<SparklineSeries>,
    /// 可选右侧状态摘要（如 `12步 · 胜率 88%`）
    #[serde(default)]
    pub summary_label: Option<String>,
}

impl HudSparkline {
    pub fn new(series: Vec<SparklineSeries>) -> Self {
        Self {
            height: 48.0,
            series,
            summary_label: None,
        }
    }

    pub fn with_height(mut self, height: f32) -> Self {
        self.height = height.clamp(28.0, 96.0);
        self
    }

    pub fn with_summary(mut self, summary: impl Into<String>) -> Self {
        self.summary_label = Some(summary.into());
        self
    }
}

/// 后端无关的调试绘制图元
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OverlayPrimitive {
    /// 矩形（可选填充、可选实线/虚线描边、可选圆角）
    Rect {
        space: CoordSpace,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        fill: Option<Color>,
        stroke: Option<(Color, f32, StrokeStyle)>,
        radius: f32,
    },
    /// 十字准星（用于锚点标定、点击点中心）
    Crosshair {
        space: CoordSpace,
        x: f32,
        y: f32,
        radius: f32,
        color: Color,
        stroke_width: f32,
    },
    /// 线段（实线或虚线）
    Line {
        space: CoordSpace,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        color: Color,
        stroke_width: f32,
        style: StrokeStyle,
    },
    /// 抗锯齿多段折线（可选向下闭合的柔和半透明面积填充）
    Polyline {
        space: CoordSpace,
        points: Vec<(f32, f32)>,
        color: Color,
        stroke_width: f32,
        #[serde(default)]
        fill_bottom: Option<(f32, Color)>,
    },
    /// 独立归一化迷你折线图区域（值域 `0.0..=1.0`，纯 `tiny-skia` 抗锯齿绘制）
    Sparkline {
        space: CoordSpace,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        bg_color: Option<Color>,
        border_color: Option<Color>,
        series: Vec<SparklineSeries>,
    },
    /// 带半透明深底圆角胶囊的标签文本（在亮/暗游戏背景下均可清晰阅读）
    Label {
        space: CoordSpace,
        x: f32,
        y: f32,
        text: String,
        text_color: Color,
        bg_color: Color,
        font_size: f32,
        padding: (f32, f32),
        radius: f32,
        /// 可选独立边框颜色（为空时默认回退到 `text_color.with_alpha(175)`）
        #[serde(default)]
        border_color: Option<Color>,
        /// 是否使用粗体/中等字重（推荐热键标签等核心高亮文字设为 `true`）
        #[serde(default)]
        bold: bool,
    },
    /// 规则网格（热键栏 12 格：支持 1×12 / 2×6 / 3×4 / 4×3 / 6×2 / 12×1、单元格高亮与角标）
    Grid {
        space: CoordSpace,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        rows: u8,
        cols: u8,
        stroke_color: Color,
        stroke_width: f32,
        fill: Option<Color>,
        /// 行优先单元格标签（索引 `0..(rows * cols)`）
        cell_labels: Vec<String>,
        /// 高亮单元格列表 `(cell_index, fill_color)`
        cell_highlights: Vec<(u8, Color)>,
    },
    /// 多行键值状态卡片（停靠在目标窗口角落，可选底部嵌入迷你走势图）
    HudCard {
        anchor: HudAnchor,
        margin: (f32, f32),
        title: String,
        rows: Vec<HudRow>,
        bg_color: Color,
        border_color: Color,
        title_color: Color,
        width: f32,
        #[serde(default)]
        sparkline: Option<HudSparkline>,
    },
    /// 紧凑横条式实时制作 HUD（显式外框 `(x, y, width, height)`；左半动作/键帽/核心指标，右半迷你走势图与胜率；无走势图且无指标行时渲染为单行极简待机胶囊）
    HudStrip {
        space: CoordSpace,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        bg_color: Color,
        border_color: Color,
        accent_color: Color,
        /// 左侧主推荐动作名（或待机单行胶囊主文案）
        action_name: String,
        /// 可选独立高对比键帽（如 `"3"`、`"C+2"`、`"未在快捷栏"`）
        #[serde(default)]
        keycap: Option<String>,
        /// 可选极短原因/状态标签（超宽自动省略，绝不换行撑高）
        #[serde(default)]
        reason_tag: Option<String>,
        /// 左下紧凑单行指标（如 `"满品 96% · 完工 100% · 剩 18 步"`；为空且无走势图时自动居中单行排版）
        #[serde(default)]
        metrics_line: String,
        /// 左下指标行文字颜色
        #[serde(default)]
        metrics_color: Option<Color>,
        /// 右上角当前胜率读数（如 `"94%"`）
        #[serde(default)]
        winrate_label: Option<String>,
        /// 右上角胜率读数文字颜色
        #[serde(default)]
        winrate_color: Option<Color>,
        /// 右半迷你走势图（为空时不绘制右侧分栏）
        #[serde(default)]
        sparkline: Option<HudSparkline>,
    },
}

/// 带图层归属的单条图元
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayItem {
    pub layer: OverlayLayer,
    pub primitive: OverlayPrimitive,
}

/// 后端无关的调试浮层场景 IR（可同时供给 Wayland `wl_shm` 宿主与 egui 离线预览）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayScene {
    pub items: Vec<OverlayItem>,
    /// 全局透明度倍率（`0.0..=1.0`）
    pub opacity: f32,
}

impl Default for OverlayScene {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayScene {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            opacity: 1.0,
        }
    }

    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    pub fn push(&mut self, layer: OverlayLayer, primitive: OverlayPrimitive) {
        self.items.push(OverlayItem { layer, primitive });
    }

    /// 合并另一场景中的所有图元（保留当前场景的 `opacity`）
    pub fn extend_from(&mut self, other: OverlayScene) {
        self.items.extend(other.items);
    }

    /// 按图层掩码过滤出可见子场景
    pub fn filter_by_mask(&self, mask: LayerMask) -> Self {
        let items = self
            .items
            .iter()
            .filter(|item| mask.is_enabled(item.layer))
            .cloned()
            .collect();
        Self {
            items,
            opacity: self.opacity,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn count_in_layer(&self, layer: OverlayLayer) -> usize {
        self.items.iter().filter(|i| i.layer == layer).count()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }
}
