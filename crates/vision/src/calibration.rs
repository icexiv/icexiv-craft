use ffprofile::PixelRect;
use serde::{Deserialize, Serialize};

/// 窗口内部归一化相对矩形（`[0.0, 1.0]`，与分辨率和 UI 缩放完全无关）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl NormalizedRect {
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.width > 0.0
            && self.height > 0.0
            && self.x >= 0.0
            && self.y >= 0.0
            && self.x + self.width <= 1.0001
            && self.y + self.height <= 1.0001
    }
}

/// 来自 `ADDON.DAT` 的窗口先验几何信息
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnchorPrior {
    pub projected_window: PixelRect,
    pub base_width: f32,
    pub base_height: f32,
}

/// 窗口自标定变换：`ADDON.DAT` 先验框 → 锚点自标定 `(origin, eff_scale)` → 窗口内归一化 ROI 像素坐标
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowCalibration {
    pub origin_x: f32,
    pub origin_y: f32,
    pub eff_scale: f32,
    pub base_width: f32,
    pub base_height: f32,
}

impl WindowCalibration {
    /// 直接从 `ADDON.DAT` 投影先验构造初始标定（无实机锚点匹配时使用）
    pub fn from_prior(prior: AnchorPrior) -> Self {
        let base_w = prior.base_width.max(1.0);
        let base_h = prior.base_height.max(1.0);
        let scale_x = prior.projected_window.width / base_w;
        let scale_y = prior.projected_window.height / base_h;
        let eff_scale = ((scale_x + scale_y) * 0.5).max(0.1);

        Self {
            origin_x: prior.projected_window.x,
            origin_y: prior.projected_window.y,
            eff_scale,
            base_width: base_w,
            base_height: base_h,
        }
    }

    /// 根据实机检测到的窗口内锚点矩形（如"作业中止"按钮）反推精确的 `(origin, eff_scale)`
    pub fn calibrate_from_anchor(
        detected_anchor: PixelRect,
        anchor_roi: NormalizedRect,
        base_width: f32,
        base_height: f32,
    ) -> Self {
        let base_w = base_width.max(1.0);
        let base_h = base_height.max(1.0);
        let roi_w = anchor_roi.width.max(1e-4);
        let roi_h = anchor_roi.height.max(1e-4);

        let est_win_w = detected_anchor.width / roi_w;
        let est_win_h = detected_anchor.height / roi_h;
        let eff_scale = ((est_win_w / base_w + est_win_h / base_h) * 0.5).max(0.1);

        let origin_x = detected_anchor.x - anchor_roi.x * base_w * eff_scale;
        let origin_y = detected_anchor.y - anchor_roi.y * base_h * eff_scale;

        Self {
            origin_x,
            origin_y,
            eff_scale,
            base_width: base_w,
            base_height: base_h,
        }
    }

    /// 当前标定下的完整窗口像素矩形
    pub fn window_rect(&self) -> PixelRect {
        PixelRect::new(
            self.origin_x,
            self.origin_y,
            self.base_width * self.eff_scale,
            self.base_height * self.eff_scale,
        )
    }

    /// 将窗口内归一化 ROI 转换为抓帧绝对像素矩形
    pub fn to_pixel_rect(&self, roi: NormalizedRect) -> PixelRect {
        let win_w = self.base_width * self.eff_scale;
        let win_h = self.base_height * self.eff_scale;
        PixelRect::new(
            self.origin_x + roi.x * win_w,
            self.origin_y + roi.y * win_h,
            roi.width * win_w,
            roi.height * win_h,
        )
    }

    /// 将窗口内归一化 ROI 转换为裁剪到抓帧边界内的像素矩形
    pub fn to_clamped_pixel_rect(
        &self,
        roi: NormalizedRect,
        frame_w: u32,
        frame_h: u32,
    ) -> PixelRect {
        self.to_pixel_rect(roi).clamp_to_frame(frame_w, frame_h)
    }

    /// 将抓帧内的像素矩形逆映射到窗口归一化坐标（供实机一次性校准采集 ROI）
    pub fn to_normalized_rect(&self, pixel: PixelRect) -> NormalizedRect {
        let win_w = (self.base_width * self.eff_scale).max(1.0);
        let win_h = (self.base_height * self.eff_scale).max(1.0);
        NormalizedRect::new(
            (pixel.x - self.origin_x) / win_w,
            (pixel.y - self.origin_y) / win_h,
            pixel.width / win_w,
            pixel.height / win_h,
        )
    }

    /// 基于当前先验标定生成锚点的局部搜索框（避免全屏模板匹配误匹配与耗时）
    pub fn anchor_search_region(
        &self,
        anchor_roi: NormalizedRect,
        margin_px: f32,
        frame_w: u32,
        frame_h: u32,
    ) -> PixelRect {
        let r = self.to_pixel_rect(anchor_roi);
        PixelRect::new(
            r.x - margin_px,
            r.y - margin_px,
            r.width + margin_px * 2.0,
            r.height + margin_px * 2.0,
        )
        .clamp_to_frame(frame_w, frame_h)
    }
}

/// FF14 `Synthesis`（制作作业）窗口的标准归一化 ROI 集合（基准尺寸 476×379，经实机像素标定）
///
/// 注：FF14 制作窗口本身不展示制作力（CP），CP 位于独立 HUD 参数条 `_ParameterWidget`，
/// 见 [`ParameterWidgetRois`]。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SynthesisWindowRois {
    /// 制作窗口顶部 `synthesis.uld` N47 配方名称安全区（逻辑 `(58, 13, 330×26) / (476×379)`，
    /// 跨普通 HQ / 收藏品 Compact / 折叠态 / 制作模拟器 100% 不变，避开右侧「工次」与 `#step` 角标）
    #[serde(default = "default_recipe_title_roi")]
    pub recipe_title: NormalizedRect,
    pub abort_button: NormalizedRect,
    pub durability: NormalizedRect,
    /// 耐久数字正下方 `synthesis.uld` id=87..94 的 8 个 `14×14` 耐久方块槽位区（用于耐久物理交叉校验）
    #[serde(default = "default_durability_blocks_roi")]
    pub durability_blocks: NormalizedRect,
    pub progress: NormalizedRect,
    pub quality: NormalizedRect,
    pub hq_rate: NormalizedRect,
    pub condition_orb: NormalizedRect,
    pub condition_text: NormalizedRect,
    pub step_count: NormalizedRect,
}

const fn default_recipe_title_roi() -> NormalizedRect {
    // 严格对应 `synthesis.uld` N47 标题安全区：逻辑 (58, 13, 330×26) / (476×379)
    // 100% 覆盖全库最宽配方（322px < 330px），严格位于「工次」(y >= 38) 上方与工次数字/#step (x >= 390) 左侧
    NormalizedRect::new(0.122, 0.034, 0.693, 0.069)
}

const fn default_durability_blocks_roi() -> NormalizedRect {
    // 严格对应 `synthesis.uld` id=87..94 的 8 个 14×14 逻辑槽位（13 逻辑像素等距，总宽 105 / 476 ≈ 0.221）
    NormalizedRect::new(0.025, 0.288, 0.221, 0.042)
}

impl SynthesisWindowRois {
    /// 普通非收藏品（HQ）配方中 `进展` / `品质` 数值与进度条相对收藏品布局的归一化下移量
    /// （FF14 ULD 在无收藏价值外框时将右侧 `进展 + 品质` 整体下移 8 逻辑像素 = 12px @ 1.5×）
    pub const NORMAL_HQ_PQ_DY: f32 = 12.0 / 568.5;
    /// 普通非收藏品（HQ）配方中 `优质率 %` 面板相对默认 `hq_rate` ROI 的归一化下移量（实机像素标定对齐「优质率 xx%」暗色凹槽正中）
    pub const NORMAL_HQ_RATE_DY: f32 = 0.028;
    /// 普通非收藏品（HQ）配方中 `优质率 %` 面板归一化宽度（完整包住右侧 `%` 符号）
    pub const NORMAL_HQ_RATE_WIDTH: f32 = 0.268;
    /// 普通非收藏品（HQ）配方中 `优质率 %` 面板归一化高度（贴合暗色凹槽且不压上方品质进度条）
    pub const NORMAL_HQ_RATE_HEIGHT: f32 = 0.066;

    /// 返回适配普通 HQ（非收藏品）配方的有效子 ROI（将 `progress` 与 `quality` 同步下移 `NORMAL_HQ_PQ_DY`，并将 `hq_rate` 下移加宽对齐「优质率 %」）
    pub fn with_normal_hq_offset(mut self) -> Self {
        self.progress.y = (self.progress.y + Self::NORMAL_HQ_PQ_DY)
            .clamp(0.0, (1.0 - self.progress.height).max(0.0));
        self.quality.y = (self.quality.y + Self::NORMAL_HQ_PQ_DY)
            .clamp(0.0, (1.0 - self.quality.height).max(0.0));
        self.hq_rate.y = (self.hq_rate.y + Self::NORMAL_HQ_RATE_DY)
            .clamp(0.0, (1.0 - Self::NORMAL_HQ_RATE_HEIGHT).max(0.0));
        self.hq_rate.width = Self::NORMAL_HQ_RATE_WIDTH.min((1.0 - self.hq_rate.x).max(0.0));
        self.hq_rate.height = Self::NORMAL_HQ_RATE_HEIGHT;
        self
    }
}

impl Default for SynthesisWindowRois {
    fn default() -> Self {
        Self {
            recipe_title: default_recipe_title_roi(),
            abort_button: NormalizedRect::new(0.736, 0.890, 0.235, 0.055),
            durability: NormalizedRect::new(0.029, 0.222, 0.224, 0.064),
            durability_blocks: default_durability_blocks_roi(),
            progress: NormalizedRect::new(0.780, 0.186, 0.196, 0.070),
            quality: NormalizedRect::new(0.780, 0.292, 0.196, 0.072),
            hq_rate: NormalizedRect::new(0.278, 0.364, 0.235, 0.070),
            condition_orb: NormalizedRect::new(0.023, 0.426, 0.034, 0.042),
            condition_text: NormalizedRect::new(0.058, 0.419, 0.154, 0.056),
            step_count: NormalizedRect::new(0.838, 0.080, 0.114, 0.066),
        }
    }
}

/// FF14 `_ParameterWidget`（角色体力/制作力参数条）的标准归一化 ROI 集合（基准尺寸 512×44，经实机像素标定）
///
/// 制作职业下 `_ParameterWidget` 在 512 宽容器内居中排布「体力」与「制作力（CP）」两条参数槽，
/// CP 数值与紫色进度条均位于右半区（不在 `Synthesis` 制作窗口内）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParameterWidgetRois {
    /// 制作力（CP）当前数值区（如 `758`、`644`）
    pub cp_value: NormalizedRect,
    /// 制作力（CP）紫色进度条区
    pub cp_bar: NormalizedRect,
}

impl Default for ParameterWidgetRois {
    fn default() -> Self {
        Self {
            cp_value: NormalizedRect::new(0.596, 0.485, 0.169, 0.455),
            cp_bar: NormalizedRect::new(0.512, 0.375, 0.292, 0.182),
        }
    }
}

/// FF14 `Character`（角色窗口）在「状态参数」页的标准归一化 ROI 集合（基准尺寸 736×622，经实机与 `character.uld` 标定）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CharacterWindowRois {
    /// 左侧状态参数面板暗灰主体区（用于判断角色窗口是否开启）
    pub panel_body: NormalizedRect,
    /// 「状态参数」标签页左侧金色激活指示角标
    pub stats_tab_indicator: NormalizedRect,
    /// 「制作力」紫色进度条区域（用于区分生产职业面板）
    pub cp_bar: NormalizedRect,
    /// 「制作力」上限数字区域（位于紫色进度条下方，如 `764`）
    pub max_cp: NormalizedRect,
    /// 「作业精度」标签文字区（用于防止误读战斗/采集职业属性）
    pub craftsmanship_label: NormalizedRect,
    /// 「加工精度」标签文字区
    pub control_label: NormalizedRect,
    /// 「作业精度」数值区（如 `5634`）
    pub craftsmanship: NormalizedRect,
    /// 「加工精度」数值区（如 `5629`）
    pub control: NormalizedRect,
    /// 右侧角色预览上方当前职业等级区（`character.uld` N64，如 `100级`）
    #[serde(default = "default_character_job_level_roi")]
    pub job_level: NormalizedRect,
    /// 右侧角色预览上方当前职业名区（`character.uld` N65，如 `裁衣匠` / `炼金术士`）
    #[serde(default = "default_character_job_name_roi")]
    pub job_name: NormalizedRect,
}

const fn default_character_job_level_roi() -> NormalizedRect {
    // 严格对应 `character.uld` N64 逻辑区 (452, 118, 200×20) / (736×622)，
    // 避开上方套装栏 N11 (y<=110) 与下方职业图标 N67 (y>=137)
    NormalizedRect::new(0.610, 0.186, 0.145, 0.034)
}

const fn default_character_job_name_roi() -> NormalizedRect {
    // 严格对应 `character.uld` N65 逻辑区 (481, 141, 157×28) / (736×622)，
    // 避开左侧 28×28 职业图标 N67 (x=450..478)
    NormalizedRect::new(0.651, 0.222, 0.225, 0.054)
}

impl Default for CharacterWindowRois {
    fn default() -> Self {
        Self {
            panel_body: NormalizedRect::new(0.035, 0.200, 0.480, 0.650),
            stats_tab_indicator: NormalizedRect::new(0.020, 0.080, 0.028, 0.026),
            cp_bar: NormalizedRect::new(0.285, 0.155, 0.195, 0.012),
            max_cp: NormalizedRect::new(0.390, 0.165, 0.092, 0.032),
            craftsmanship_label: NormalizedRect::new(0.275, 0.538, 0.085, 0.030),
            control_label: NormalizedRect::new(0.275, 0.570, 0.085, 0.030),
            craftsmanship: NormalizedRect::new(0.450, 0.538, 0.086, 0.029),
            control: NormalizedRect::new(0.450, 0.570, 0.086, 0.029),
            job_level: default_character_job_level_roi(),
            job_name: default_character_job_name_roi(),
        }
    }
}

/// 制作窗口版式（区分收藏品带橙框布局 vs 普通 HQ 配方布局）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SynthesisLayoutKind {
    #[default]
    Unknown,
    Collectable,
    NormalHq,
}

impl SynthesisLayoutKind {
    /// 依据实际生效的 `SynthesisWindowRois` 判断本帧识别到的制作窗版式
    pub fn from_rois(rois: &SynthesisWindowRois, window_open: bool) -> Self {
        if !window_open {
            return Self::Unknown;
        }
        let default_y = SynthesisWindowRois::default().progress.y;
        if (rois.progress.y - default_y).abs() >= SynthesisWindowRois::NORMAL_HQ_PQ_DY * 0.5 {
            Self::NormalHq
        } else {
            Self::Collectable
        }
    }

    /// 转换为配方反查可用的视觉版式提示：`Collectable => Some(true)`，`NormalHq => Some(false)`，`Unknown => None`
    pub const fn as_collectable_hint(self) -> Option<bool> {
        match self {
            Self::Collectable => Some(true),
            Self::NormalHq => Some(false),
            Self::Unknown => None,
        }
    }
}
