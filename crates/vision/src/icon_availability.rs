use std::time::Instant;

use craft_sim::{DoHJob, ExpertAction};
use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::actions::resolve_hotbar_action;

/// `ADDON.DAT` 不透明度阈值：低于此值视为半透明栏，冷启动阶段保守关闭无基线绝对判暗，
/// 避免透出的 3D 场景底色造成误判。
pub const MIN_OPAQUE_ALPHA_FOR_COLD_START: u8 = 220;

/// 面向热键栏一次性/限次可用性视觉检测的目标技能集合（3 专家技 + Lv.100 通用技「工匠的绝技」）
pub const SPECIALIST_AVAILABILITY_ACTIONS: [ExpertAction; 4] = [
    ExpertAction::CarefulObservation,
    ExpertAction::HeartAndSoul,
    ExpertAction::QuickInnovation,
    ExpertAction::TrainedPerfection,
];

/// 图标内部干净采样区定义（归一化至槽位外框 `0.0..=1.0`），用于扣除边框、左上快捷键文字、
/// 左下粉色 CP 数字以及可选的右下角充能角标区。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IconSampleRegion {
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
    /// 可选右下角角标扣除门槛 `(cut_x, cut_y)`：凡 `dx >= width * cut_x && dy >= height * cut_y`
    /// 的像素均被跳过（用于 `_ActionContents` 右下角 `x/y` 充能数字）。
    pub exclude_bottom_right: Option<(f32, f32)>,
}

impl IconSampleRegion {
    /// 常规热键栏（`ActionBar`）标准中心内缩采样区：`[22%..78%, 28%..72%]`，
    /// 稳定避开外框、左上快捷键文字、左下粉色 CP 数字与右下角数字徽章。
    pub const HOTBAR_INNER: Self = Self {
        x0: 0.22,
        x1: 0.78,
        y0: 0.28,
        y1: 0.72,
        exclude_bottom_right: None,
    };

    /// 任务技能栏（`_ActionContents`）左格图标主体采样区：`[14%..86%, 14%..80%]`
    /// 并扣除右下角 `[40%.., 58%..]` 充能数字区（与 `ffxiv_dx11.exe` REA 实测基准一致）。
    pub const DUTY_ACTION_BODY: Self = Self {
        x0: 0.14,
        x1: 0.86,
        y0: 0.14,
        y1: 0.80,
        exclude_bottom_right: Some((0.40, 0.58)),
    };
}

/// 采样区类别（用于索引客户端贴图在对应 ROI 下的实测亮/暗参考统计量）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IconSampleRegionKind {
    HotbarInner,
    DutyActionBody,
}

impl IconSampleRegionKind {
    pub const fn region(self) -> IconSampleRegion {
        match self {
            Self::HotbarInner => IconSampleRegion::HOTBAR_INNER,
            Self::DutyActionBody => IconSampleRegion::DUTY_ACTION_BODY,
        }
    }
}

/// 图标干净内部 ROI 的明度（`V = max(r,g,b)/255`）与 RGB 色度（`Chroma = (max-min)/255`）特征。
///
/// 由 `ffxiv_dx11.exe` DX11 UI 着色器（`PrimitiveUIVS`/`PrimitiveUIPS`）与 `AtkComponentIcon`
/// 逆向实证：常规热键栏（`ActionBar`）与任务栏（`_ActionContents`）在不可用/置暗时共享唯一变换
/// `MultiplyRGB = 50/100`（`RGB_disabled = round(0.50 * RGB_bright)`，零去饱和），
/// 因此 `V` 与 `Chroma` 同步腰斩为 `0.50×`，而 HSV 饱和度 `S = Chroma / V` 数学上严格不变。
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct IconLuminanceChroma {
    /// 像素明度均值 `mean(max(r, g, b) / 255.0)`
    pub mean_v: f32,
    /// 像素明度 90 分位 `p90(max(r, g, b) / 255.0)`
    pub p90_v: f32,
    /// 像素 RGB 色度均值 `mean((max(r, g, b) - min(r, g, b)) / 255.0)`
    pub mean_chroma: f32,
    /// 像素 RGB 色度 90 分位 `p90((max(r, g, b) - min(r, g, b)) / 255.0)`
    pub p90_chroma: f32,
    /// 实际采样像素数
    pub sample_count: u32,
}

impl IconLuminanceChroma {
    /// 按给定整体亮度增益缩放参考特征（用于适配 HDR / ReShade / 显示器亮度差异）
    pub fn scaled(self, gain: f32) -> Self {
        let g = gain.max(0.0);
        Self {
            mean_v: (self.mean_v * g).clamp(0.0, 1.0),
            p90_v: (self.p90_v * g).clamp(0.0, 1.0),
            mean_chroma: (self.mean_chroma * g).clamp(0.0, 1.0),
            p90_chroma: (self.p90_chroma * g).clamp(0.0, 1.0),
            sample_count: self.sample_count,
        }
    }
}

/// 客户端原生贴图（`060000.win32.dat*`）解码实测的亮态与 `0.50×` 不可用态参考特征
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IconShippedReference {
    pub action: ExpertAction,
    pub icon_id: u32,
    pub region_kind: IconSampleRegionKind,
    pub bright: IconLuminanceChroma,
    pub disabled_50pct: IconLuminanceChroma,
}

/// 查询已知制作/宇宙任务图标在对应 ROI 下的客户端原生贴图亮/暗参考统计量。
///
/// 全部数据均直接从国服 7.x 客户端 `sqpack/ffxiv/060000.win32.dat*` 解码原生 `_hr1.tex`
/// （`80×80`，`B5G5R5A1` / `BC7`）并在与线上完全一致的 ROI 上实测得到：
/// - 宇宙稳手 (`46843` / `001953_hr1.tex`)
/// - 奇迹之材 (`41269` / `061277_hr1.tex`, BC7)
/// - 设计变动 (`100395..100402` / `001984_hr1.tex`)
/// - 专心致志 (`100419..100426` / `001996_hr1.tex`)
/// - 工匠的绝技 (`100475..=100482` / `001998_hr1.tex`)
/// - 快速改革 (`100459..100466` / `001999_hr1.tex`)
pub const fn shipped_icon_reference(
    action: ExpertAction,
    region_kind: IconSampleRegionKind,
) -> Option<IconShippedReference> {
    match (action, region_kind) {
        (ExpertAction::StellarSteadyHand, IconSampleRegionKind::DutyActionBody) => {
            Some(IconShippedReference {
                action,
                icon_id: 1953,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.5763,
                    p90_v: 0.9020,
                    mean_chroma: 0.2275,
                    p90_chroma: 0.3529,
                    sample_count: 2373,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.2877,
                    p90_v: 0.4510,
                    mean_chroma: 0.1134,
                    p90_chroma: 0.1765,
                    sample_count: 2373,
                },
            })
        }
        (ExpertAction::StellarSteadyHand, IconSampleRegionKind::HotbarInner) => {
            Some(IconShippedReference {
                action,
                icon_id: 1953,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.6905,
                    p90_v: 0.9020,
                    mean_chroma: 0.2785,
                    p90_chroma: 0.3569,
                    sample_count: 1575,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3448,
                    p90_v: 0.4510,
                    mean_chroma: 0.1384,
                    p90_chroma: 0.1765,
                    sample_count: 1575,
                },
            })
        }
        (ExpertAction::MaterialMiracle, IconSampleRegionKind::DutyActionBody) => {
            Some(IconShippedReference {
                action,
                icon_id: 61277,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.7942,
                    p90_v: 1.0000,
                    mean_chroma: 0.4035,
                    p90_chroma: 0.7647,
                    sample_count: 2373,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3983,
                    p90_v: 0.5020,
                    mean_chroma: 0.2020,
                    p90_chroma: 0.3804,
                    sample_count: 2373,
                },
            })
        }
        (ExpertAction::MaterialMiracle, IconSampleRegionKind::HotbarInner) => {
            Some(IconShippedReference {
                action,
                icon_id: 61277,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.8122,
                    p90_v: 1.0000,
                    mean_chroma: 0.3904,
                    p90_chroma: 0.7176,
                    sample_count: 1575,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.4073,
                    p90_v: 0.5020,
                    mean_chroma: 0.1954,
                    p90_chroma: 0.3569,
                    sample_count: 1575,
                },
            })
        }
        (ExpertAction::CarefulObservation, IconSampleRegionKind::HotbarInner) => {
            Some(IconShippedReference {
                action,
                icon_id: 1984,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.6405,
                    p90_v: 0.9647,
                    mean_chroma: 0.1927,
                    p90_chroma: 0.4549,
                    sample_count: 1575,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3199,
                    p90_v: 0.4824,
                    mean_chroma: 0.0963,
                    p90_chroma: 0.2275,
                    sample_count: 1575,
                },
            })
        }
        (ExpertAction::CarefulObservation, IconSampleRegionKind::DutyActionBody) => {
            Some(IconShippedReference {
                action,
                icon_id: 1984,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.6109,
                    p90_v: 0.9647,
                    mean_chroma: 0.2120,
                    p90_chroma: 0.5176,
                    sample_count: 2373,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3050,
                    p90_v: 0.4824,
                    mean_chroma: 0.1059,
                    p90_chroma: 0.2588,
                    sample_count: 2373,
                },
            })
        }
        (ExpertAction::HeartAndSoul, IconSampleRegionKind::HotbarInner) => {
            Some(IconShippedReference {
                action,
                icon_id: 1996,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.5297,
                    p90_v: 1.0000,
                    mean_chroma: 0.2001,
                    p90_chroma: 0.4549,
                    sample_count: 1575,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.2651,
                    p90_v: 0.5020,
                    mean_chroma: 0.1006,
                    p90_chroma: 0.2275,
                    sample_count: 1575,
                },
            })
        }
        (ExpertAction::HeartAndSoul, IconSampleRegionKind::DutyActionBody) => {
            Some(IconShippedReference {
                action,
                icon_id: 1996,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.5710,
                    p90_v: 1.0000,
                    mean_chroma: 0.2247,
                    p90_chroma: 0.4824,
                    sample_count: 2373,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.2857,
                    p90_v: 0.5020,
                    mean_chroma: 0.1129,
                    p90_chroma: 0.2431,
                    sample_count: 2373,
                },
            })
        }
        (ExpertAction::QuickInnovation, IconSampleRegionKind::HotbarInner) => {
            Some(IconShippedReference {
                action,
                icon_id: 1999,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.6785,
                    p90_v: 1.0000,
                    mean_chroma: 0.4191,
                    p90_chroma: 0.7098,
                    sample_count: 1575,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3392,
                    p90_v: 0.5020,
                    mean_chroma: 0.2098,
                    p90_chroma: 0.3569,
                    sample_count: 1575,
                },
            })
        }
        (ExpertAction::QuickInnovation, IconSampleRegionKind::DutyActionBody) => {
            Some(IconShippedReference {
                action,
                icon_id: 1999,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.6625,
                    p90_v: 0.9647,
                    mean_chroma: 0.3690,
                    p90_chroma: 0.6784,
                    sample_count: 2373,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3312,
                    p90_v: 0.4824,
                    mean_chroma: 0.1847,
                    p90_chroma: 0.3373,
                    sample_count: 2373,
                },
            })
        }
        (ExpertAction::TrainedPerfection, IconSampleRegionKind::HotbarInner) => {
            Some(IconShippedReference {
                action,
                icon_id: 1998,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.7458,
                    p90_v: 0.9647,
                    mean_chroma: 0.4364,
                    p90_chroma: 0.7098,
                    sample_count: 1575,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3729,
                    p90_v: 0.4824,
                    mean_chroma: 0.2181,
                    p90_chroma: 0.3529,
                    sample_count: 1575,
                },
            })
        }
        (ExpertAction::TrainedPerfection, IconSampleRegionKind::DutyActionBody) => {
            Some(IconShippedReference {
                action,
                icon_id: 1998,
                region_kind,
                bright: IconLuminanceChroma {
                    mean_v: 0.7789,
                    p90_v: 0.9647,
                    mean_chroma: 0.4673,
                    p90_chroma: 0.7098,
                    sample_count: 2373,
                },
                disabled_50pct: IconLuminanceChroma {
                    mean_v: 0.3893,
                    p90_v: 0.4824,
                    mean_chroma: 0.2333,
                    p90_chroma: 0.3569,
                    sample_count: 2373,
                },
            })
        }
        _ => None,
    }
}

/// 8 个生产职业共用同一贴图的常驻制作技能在 `HOTBAR_INNER` (`[22%..78%, 28%..72%]`) 下的
/// 客户端实测亮态 `mean_v`（供 `HotbarGcdDetector::bright_reference_gain()` 计算同屏亮态参照增益）。
pub const fn shipped_job_invariant_hotbar_bright_v(action: ExpertAction) -> Option<f32> {
    match action {
        ExpertAction::HastyTouch => Some(0.4177),     // 001989_hr1
        ExpertAction::RapidSynthesis => Some(0.6627), // 001988_hr1
        ExpertAction::CarefulSynthesis => Some(0.6637), // 001986_hr1
        ExpertAction::Observe => Some(0.4480),        // 001954_hr1
        ExpertAction::Veneration => Some(0.5995),     // 001995_hr1
        ExpertAction::Innovation => Some(0.6033),     // 001987_hr1
        ExpertAction::GreatStrides => Some(0.8425),   // 001955_hr1
        ExpertAction::WasteNot => Some(0.6004),       // 001992_hr1
        ExpertAction::MasterMend => Some(0.6360),     // 001952_hr1
        ExpertAction::Manipulation => Some(0.6482),   // 001985_hr1
        ExpertAction::WasteNot2 => Some(0.6567),      // 001993_hr1
        _ => None,
    }
}

/// 图标可用性视觉判定结果
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IconAvailabilityState {
    /// 正常亮态（`MultiplyRGB = 100`）
    Bright,
    /// 不可用置暗态（`MultiplyRGB = 50`，`RGB' = round(0.50 * RGB)`）
    Disabled,
    /// 无法可靠判定（无基线且半透明 / 遮挡 / 越界 / 迟滞灰区 / GCD 压暗期）
    #[default]
    Unknown,
}

/// 单图标可用性判定详细输出
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct IconAvailabilityAssessment {
    pub state: IconAvailabilityState,
    /// 相对亮态基线或参考值的明度比 `sample.mean_v / ref.mean_v`
    pub v_ratio: Option<f32>,
    /// 相对亮态基线或参考值的色度比 `sample.mean_chroma / ref.mean_chroma`（低彩度图标为 `None`）
    pub chroma_ratio: Option<f32>,
    /// 置信度（`0.0..=1.0`）
    pub confidence: f32,
}

/// `0.50× V + Chroma` 统一判暗阈值配置
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IconAvailabilityConfig {
    /// 相对亮态基线判定为 `Disabled` 的 `V` 比值上限（默认 `0.65`，对应精确 `0.50×` 含宽容裕量）
    pub disabled_v_ratio_max: f32,
    /// 高彩图标（`chroma_bright >= min_chroma_for_check`）交叉核验 `Chroma` 比值上限（默认 `0.65`）
    pub disabled_chroma_ratio_max: f32,
    /// 亮态恢复迟滞门槛（`V` 比值 `>= bright_v_ratio_min` 判为 `Bright`，默认 `0.78`）
    pub bright_v_ratio_min: f32,
    /// 判定变暗的最小绝对明度降幅（防极暗噪声误触发，默认 `0.045`）
    pub min_abs_v_drop: f32,
    /// 有效亮态基线的最小明度下限（默认 `0.08`）
    pub min_valid_baseline_v: f32,
    /// 触发色度交叉核验的最小亮态色度（默认 `0.10`；低于此值如低彩度「制作」图标以 `V` 为主）
    pub min_chroma_for_check: f32,
    /// 无基线冷启动绝对判定允许的最小 `ADDON.DAT` 不透明度（默认 `220`）
    pub min_opaque_alpha_for_cold_start: u8,
    /// 冷启动无基线判定为 `Disabled` 的 `V` 比值上限（相对 shipped 亮态参考值，默认 `0.66`）
    pub cold_start_disabled_v_ratio_max: f32,
    /// 冷启动无基线判定为 `Disabled` 的 `Chroma` 比值上限（默认 `0.68`）
    pub cold_start_disabled_chroma_ratio_max: f32,
    /// 冷启动无基线判定为 `Bright` 的 `V` 比值下限（默认 `0.78`）
    pub cold_start_bright_v_ratio_min: f32,
}

impl Default for IconAvailabilityConfig {
    fn default() -> Self {
        Self {
            disabled_v_ratio_max: 0.65,
            disabled_chroma_ratio_max: 0.65,
            bright_v_ratio_min: 0.78,
            min_abs_v_drop: 0.045,
            min_valid_baseline_v: 0.08,
            min_chroma_for_check: 0.10,
            min_opaque_alpha_for_cold_start: MIN_OPAQUE_ALPHA_FOR_COLD_START,
            cold_start_disabled_v_ratio_max: 0.66,
            cold_start_disabled_chroma_ratio_max: 0.68,
            cold_start_bright_v_ratio_min: 0.78,
        }
    }
}

/// 校验槽位内部采样区是否严格完整落入 `[0..fw, 0..fh]`（不接受边缘裁切与钳位，
/// 防止仅露出的边框/顶部亮白快捷键文字残片污染采样）。
pub fn sample_region_within_frame(
    rect: PixelRect,
    fw: u32,
    fh: u32,
    region: IconSampleRegion,
) -> bool {
    if fw == 0
        || fh == 0
        || !rect.x.is_finite()
        || !rect.y.is_finite()
        || !rect.width.is_finite()
        || !rect.height.is_finite()
        || rect.width < 4.0
        || rect.height < 4.0
    {
        return false;
    }
    let raw_x0 = (rect.x + rect.width * region.x0).floor();
    let raw_x1 = (rect.x + rect.width * region.x1).ceil();
    let raw_y0 = (rect.y + rect.height * region.y0).floor();
    let raw_y1 = (rect.y + rect.height * region.y1).ceil();
    raw_x0 >= 0.0
        && raw_y0 >= 0.0
        && raw_x1 <= fw as f32
        && raw_y1 <= fh as f32
        && raw_x1 > raw_x0 + 1.0
        && raw_y1 > raw_y0 + 1.0
}

/// 图标干净内部 ROI 的扩展信号采样快照（纯只读诊断用，在 [`IconLuminanceChroma`] 基础上附加暗部底噪 `p10_v`）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct IconSignalSample {
    /// 与线上分类器完全同源的明度/色度基础特征
    pub base: IconLuminanceChroma,
    /// 像素明度 10 分位 `p10(max(r, g, b) / 255.0)`（暗部底噪，用于捕捉鼠标悬停白膜或半透明底色抬升）
    pub p10_v: f32,
}

impl IconSignalSample {
    /// 色度与明度比 `mean_chroma / mean_v`（当 `mean_v <= 1e-5` 时返回 `0.0`）
    pub fn chroma_over_v(self) -> f32 {
        if self.base.mean_v > 1e-5 {
            self.base.mean_chroma / self.base.mean_v
        } else {
            0.0
        }
    }
}

/// 在干净内部 ROI 上一次扫描提取 `mean_v`、`p90_v`、`mean_chroma`、`p90_chroma`（零堆分配）。
///
/// 若采样区越出画面边界或有效像素数为 0，直接返回 `None`。
pub fn sample_icon_luminance_chroma(
    frame: &RgbaImage,
    rect: PixelRect,
    region: IconSampleRegion,
) -> Option<IconLuminanceChroma> {
    sample_icon_signal(frame, rect, region).map(|s| s.base)
}

/// 在干净内部 ROI 上一次扫描提取基础特征与暗部底噪 `p10_v`（纯只读、零堆分配、与线上完全同源）。
pub fn sample_icon_signal(
    frame: &RgbaImage,
    rect: PixelRect,
    region: IconSampleRegion,
) -> Option<IconSignalSample> {
    let (fw, fh) = frame.dimensions();
    if !sample_region_within_frame(rect, fw, fh, region) {
        return None;
    }

    let x0 = (rect.x + rect.width * region.x0).floor() as u32;
    let x1 = (rect.x + rect.width * region.x1).ceil() as u32;
    let y0 = (rect.y + rect.height * region.y0).floor() as u32;
    let y1 = (rect.y + rect.height * region.y1).ceil() as u32;

    let badge_cut = region.exclude_bottom_right.map(|(cx, cy)| {
        (
            (rect.x + rect.width * cx).floor() as u32,
            (rect.y + rect.height * cy).floor() as u32,
        )
    });

    let raw = frame.as_raw();
    let row_bytes = (fw as usize) * 4;
    let mut sum_v = 0u64;
    let mut sum_c = 0u64;
    let mut count = 0u64;
    let mut v_hist = [0u32; 256];
    let mut c_hist = [0u32; 256];

    for y in y0..y1 {
        let row_off = (y as usize) * row_bytes;
        for x in x0..x1 {
            if let Some((cut_x, cut_y)) = badge_cut
                && x >= cut_x
                && y >= cut_y
            {
                continue;
            }
            let off = row_off + (x as usize) * 4;
            let r = raw[off];
            let g = raw[off + 1];
            let b = raw[off + 2];
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let ch = mx - mn;
            sum_v += u64::from(mx);
            sum_c += u64::from(ch);
            v_hist[usize::from(mx)] += 1;
            c_hist[usize::from(ch)] += 1;
            count += 1;
        }
    }

    if count == 0 {
        return None;
    }

    let p10_rank = ((count - 1) as f64 * 0.10) as u64;
    let p90_rank = ((count - 1) as f64 * 0.90) as u64;
    let p10_v = histogram_quantile_u8(&v_hist, p10_rank) as f32 / 255.0;
    let p90_v = histogram_quantile_u8(&v_hist, p90_rank) as f32 / 255.0;
    let p90_chroma = histogram_quantile_u8(&c_hist, p90_rank) as f32 / 255.0;
    let denom = count as f64 * 255.0;

    Some(IconSignalSample {
        base: IconLuminanceChroma {
            mean_v: (sum_v as f64 / denom) as f32,
            p90_v,
            mean_chroma: (sum_c as f64 / denom) as f32,
            p90_chroma,
            sample_count: count.min(u64::from(u32::MAX)) as u32,
        },
        p10_v,
    })
}

fn histogram_quantile_u8(hist: &[u32; 256], target_rank: u64) -> u8 {
    let mut acc = 0u64;
    for (bin, &cnt) in hist.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        acc += u64::from(cnt);
        if acc > target_rank {
            return bin as u8;
        }
    }
    255
}

/// 模式 1：相对已知亮态基线 `(v_bright, chroma_bright)` 判定当前帧为 `Bright` / `Disabled` / `Unknown`。
///
/// 基于 `RGB_disabled = round(0.50 * RGB_bright)`：
/// - `Disabled`：`v_ratio <= disabled_v_ratio_max`、`(baseline.mean_v - sample.mean_v) >= min_abs_v_drop`，
///   且对高彩图标（`baseline.mean_chroma >= min_chroma_for_check`）交叉核验 `chroma_ratio <= disabled_chroma_ratio_max`；
/// - `Bright`：`v_ratio >= bright_v_ratio_min` 且色度未异常坍塌；
/// - 迟滞灰区（`disabled_v_ratio_max..bright_v_ratio_min`）：若提供 `previous` 则维持上一稳定态。
pub fn classify_icon_against_baseline(
    sample: IconLuminanceChroma,
    baseline: IconLuminanceChroma,
    previous: Option<IconAvailabilityState>,
    cfg: &IconAvailabilityConfig,
) -> IconAvailabilityAssessment {
    classify_against_target(
        sample,
        baseline,
        previous,
        cfg.disabled_v_ratio_max,
        cfg.disabled_chroma_ratio_max,
        cfg.bright_v_ratio_min,
        cfg.min_abs_v_drop,
        cfg.min_valid_baseline_v,
        cfg.min_chroma_for_check,
    )
}

/// 模式 2：冷启动无单槽自基线时，基于客户端原生贴图参考值（可选乘以同屏亮态参照增益）进行判定。
///
/// 半透明栏（`addon_alpha < cfg.min_opaque_alpha_for_cold_start`，默认 `< 220`）保守关闭
/// 无基线绝对阈值并返回 `Unknown`，防止透出的 3D 背景干扰判暗。
pub fn classify_icon_cold_start(
    sample: IconLuminanceChroma,
    reference: IconShippedReference,
    addon_alpha: u8,
    bright_reference_gain: Option<f32>,
    previous: Option<IconAvailabilityState>,
    cfg: &IconAvailabilityConfig,
) -> IconAvailabilityAssessment {
    if addon_alpha < cfg.min_opaque_alpha_for_cold_start {
        return IconAvailabilityAssessment::default();
    }
    let gain = sanitize_bright_gain(bright_reference_gain);
    let target = reference.bright.scaled(gain);
    classify_against_target(
        sample,
        target,
        previous,
        cfg.cold_start_disabled_v_ratio_max,
        cfg.cold_start_disabled_chroma_ratio_max,
        cfg.cold_start_bright_v_ratio_min,
        cfg.min_abs_v_drop,
        cfg.min_valid_baseline_v,
        cfg.min_chroma_for_check,
    )
}

fn sanitize_bright_gain(gain: Option<f32>) -> f32 {
    match gain {
        Some(g) if g.is_finite() && g > 0.0 => g.clamp(0.55, 1.60),
        _ => 1.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_against_target(
    sample: IconLuminanceChroma,
    target: IconLuminanceChroma,
    previous: Option<IconAvailabilityState>,
    disabled_v_max: f32,
    disabled_c_max: f32,
    bright_v_min: f32,
    min_abs_v_drop: f32,
    min_valid_baseline_v: f32,
    min_chroma_for_check: f32,
) -> IconAvailabilityAssessment {
    if sample.sample_count == 0 || target.mean_v < min_valid_baseline_v {
        return IconAvailabilityAssessment::default();
    }

    let v_ratio = (sample.mean_v / target.mean_v).clamp(0.0, 2.5);
    let chroma_ratio = if target.mean_chroma >= min_chroma_for_check {
        Some((sample.mean_chroma / target.mean_chroma).clamp(0.0, 2.5))
    } else {
        None
    };
    let abs_v_drop = target.mean_v - sample.mean_v;

    let v_disabled = v_ratio <= disabled_v_max && abs_v_drop >= min_abs_v_drop;
    let c_disabled = chroma_ratio.is_none_or(|cr| cr <= disabled_c_max);

    if v_disabled && c_disabled {
        // 越靠近真实 0.50× 乘暗（或更低），置信度越高
        let v_margin = ((disabled_v_max - v_ratio) / disabled_v_max.max(0.1)).clamp(0.0, 1.0);
        let c_margin = chroma_ratio
            .map(|cr| ((disabled_c_max - cr) / disabled_c_max.max(0.1)).clamp(0.0, 1.0))
            .unwrap_or(v_margin);
        let conf = (0.72 + 0.24 * (0.6 * v_margin + 0.4 * c_margin)).clamp(0.68, 0.96);
        return IconAvailabilityAssessment {
            state: IconAvailabilityState::Disabled,
            v_ratio: Some(v_ratio),
            chroma_ratio,
            confidence: conf,
        };
    }

    let v_bright = v_ratio >= bright_v_min;
    let c_bright = chroma_ratio.is_none_or(|cr| cr >= disabled_c_max);
    if v_bright && c_bright {
        let margin = ((v_ratio - bright_v_min) / (1.0 - bright_v_min).max(0.1)).clamp(0.0, 1.0);
        let conf = (0.75 + 0.22 * margin).clamp(0.75, 0.97);
        return IconAvailabilityAssessment {
            state: IconAvailabilityState::Bright,
            v_ratio: Some(v_ratio),
            chroma_ratio,
            confidence: conf,
        };
    }

    // 迟滞带：保持上一稳定态，防止临界抖动
    if let Some(prev) = previous {
        match prev {
            IconAvailabilityState::Disabled if v_ratio < bright_v_min && c_disabled => {
                return IconAvailabilityAssessment {
                    state: IconAvailabilityState::Disabled,
                    v_ratio: Some(v_ratio),
                    chroma_ratio,
                    confidence: 0.65,
                };
            }
            IconAvailabilityState::Bright if v_ratio > disabled_v_max && c_bright => {
                return IconAvailabilityAssessment {
                    state: IconAvailabilityState::Bright,
                    v_ratio: Some(v_ratio),
                    chroma_ratio,
                    confidence: 0.65,
                };
            }
            _ => {}
        }
    }

    IconAvailabilityAssessment {
        state: IconAvailabilityState::Unknown,
        v_ratio: Some(v_ratio),
        chroma_ratio,
        confidence: 0.0,
    }
}

/// 单个被监控的专家技能热键栏槽位（可跨多条可见热键栏出现多个副本）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpecialistHotbarSlot {
    pub action: ExpertAction,
    pub bar: u8,
    pub slot: u8,
    pub rect: PixelRect,
    /// `ADDON.DAT` 中该热键栏的不透明度（`0..=255`；`< 220` 为半透明栏）
    pub alpha: u8,
}

/// 单个专家技能聚合后的单帧可用性观测结果（多槽位采用 `OR-bright / AND-dark`）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpecialistActionAvailability {
    pub action: ExpertAction,
    pub state: IconAvailabilityState,
    /// 本帧未越界且未被制作窗遮挡的采样槽位数
    pub visible_slots: u8,
    /// 本帧被制作窗遮挡而被剔除的槽位数
    pub occluded_slots: u8,
    /// 本帧判定为亮态的槽位数
    pub bright_slots: u8,
    /// 本帧判定为置暗不可用的槽位数
    pub disabled_slots: u8,
    /// 本帧已建立单槽自基线的槽位数
    pub learned_baseline_slots: u8,
    /// 代表性相对明度比（亮态取最大值，暗态取最小值，未知取中位数）
    pub v_ratio: Option<f32>,
    /// 代表性相对色度比
    pub chroma_ratio: Option<f32>,
    pub confidence: f32,
}

impl SpecialistActionAvailability {
    pub const fn empty(action: ExpertAction) -> Self {
        Self {
            action,
            state: IconAvailabilityState::Unknown,
            visible_slots: 0,
            occluded_slots: 0,
            bright_slots: 0,
            disabled_slots: 0,
            learned_baseline_slots: 0,
            v_ratio: None,
            chroma_ratio: None,
            confidence: 0.0,
        }
    }
}

/// 热键栏可用性联合观测结果（设计变动 / 专心致志 / 快速改革 / 工匠的绝技）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HotbarSpecialistReading {
    pub careful_observation: SpecialistActionAvailability,
    pub heart_and_soul: SpecialistActionAvailability,
    pub quick_innovation: SpecialistActionAvailability,
    pub trained_perfection: SpecialistActionAvailability,
    /// 是否因当前处于制作 GCD 全栏压暗期而抑制了可用性判定
    pub gcd_suppressed: bool,
    pub elapsed_ms: f32,
}

impl HotbarSpecialistReading {
    pub const fn get(&self, action: ExpertAction) -> Option<&SpecialistActionAvailability> {
        match action {
            ExpertAction::CarefulObservation => Some(&self.careful_observation),
            ExpertAction::HeartAndSoul => Some(&self.heart_and_soul),
            ExpertAction::QuickInnovation => Some(&self.quick_innovation),
            ExpertAction::TrainedPerfection => Some(&self.trained_perfection),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct TrackedSpecialistSlot {
    slot: SpecialistHotbarSlot,
    self_baseline: Option<IconLuminanceChroma>,
    last_state: Option<IconAvailabilityState>,
    bright_samples: u32,
}

/// 面向 3 专家技（设计变动 / 专心致志 / 快速改革）的多槽位热键栏可用性视觉检测器。
///
/// 特性：
/// - 直接从 [`FfxivProfileSnapshot`] 收集全部可见、未越界的热键栏槽位（支持同一技能放在多条热键栏，
///   不依赖仅保留单槽的 `SkillDispatchTable`），并保留每条热键栏的 `ADDON.DAT` `alpha`；
/// - 每帧支持传入 `synthesis_window_rect` 剔除被制作窗口遮挡的槽位；
/// - 多槽位聚合严格采用 **`OR-bright / AND-dark`** 策略：任意可见未遮挡槽位亮则判 `Bright`，
///   全部可见未遮挡槽位均置暗才判 `Disabled`；
/// - 支持传入常驻亮态参照增益（来自 `HotbarGcdDetector::bright_reference_gain()`）与单槽自基线学习；
/// - 半透明热键栏（`alpha < 220`）自动关闭冷启动无基线绝对判暗，GCD 压暗期严格冻结基线并返回 `Unknown`。
#[derive(Debug, Clone)]
pub struct HotbarSpecialistAvailabilityDetector {
    config: IconAvailabilityConfig,
    slots: Vec<TrackedSpecialistSlot>,
}

impl HotbarSpecialistAvailabilityDetector {
    /// 使用显式专家技能槽位列表构造检测器（便于单元测试与自定义场景）
    pub fn new(slots: Vec<SpecialistHotbarSlot>, config: IconAvailabilityConfig) -> Self {
        let tracked = slots
            .into_iter()
            .filter(|s| SPECIALIST_AVAILABILITY_ACTIONS.contains(&s.action))
            .map(|slot| TrackedSpecialistSlot {
                slot,
                self_baseline: None,
                last_state: None,
                bright_samples: 0,
            })
            .collect();
        Self {
            config,
            slots: tracked,
        }
    }

    /// 直接从 `FfxivProfileSnapshot` 收集当前职业全部 HUD 可见、完整落入抓帧边界的 3 专家技槽位。
    pub fn from_profile_snapshot(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
        config: IconAvailabilityConfig,
    ) -> Self {
        let (fw, fh) = frame_size;
        let projector =
            AddonGeometryProjector::new(&snapshot.addon, &snapshot.cfg, frame_size, calibration)
                .with_buffer_to_game_scale(buffer_to_game_scale);
        let effective_slots = snapshot
            .hotbar
            .effective_slots_for_job(job.class_job_id(), &snapshot.common);

        let mut collected: Vec<SpecialistHotbarSlot> = Vec::new();
        for slot in effective_slots {
            let Some(action) = resolve_hotbar_action(job, slot.cmd_type, slot.cmd_id) else {
                continue;
            };
            if !SPECIALIST_AVAILABILITY_ACTIONS.contains(&action) {
                continue;
            }
            if !snapshot.is_hotbar_visible(slot.hotbar_id) {
                continue;
            }
            let Some(rect) = projector.project_hotbar_slot(slot.hotbar_id, slot.slot_id) else {
                continue;
            };
            if rect.width < 8.0 || rect.height < 8.0 {
                continue;
            }
            if fw > 0
                && fh > 0
                && !sample_region_within_frame(rect, fw, fh, IconSampleRegion::HOTBAR_INNER)
            {
                continue;
            }
            if collected
                .iter()
                .any(|existing| existing.bar == slot.hotbar_id && existing.slot == slot.slot_id)
            {
                continue;
            }
            let alpha = snapshot
                .addon
                .action_bar(slot.hotbar_id)
                .map(|e| e.alpha)
                .unwrap_or(255);

            collected.push(SpecialistHotbarSlot {
                action,
                bar: slot.hotbar_id,
                slot: slot.slot_id,
                rect,
                alpha,
            });
        }

        Self::new(collected, config)
    }

    pub fn config(&self) -> IconAvailabilityConfig {
        self.config
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn slots(&self) -> impl Iterator<Item = &SpecialistHotbarSlot> {
        self.slots.iter().map(|s| &s.slot)
    }

    /// 获取某专家技当前所有槽位学习到的单槽亮态自基线（用于诊断与测试）
    pub fn learned_baselines(&self) -> Vec<(ExpertAction, u8, u8, Option<IconLuminanceChroma>)> {
        self.slots
            .iter()
            .map(|s| (s.slot.action, s.slot.bar, s.slot.slot, s.self_baseline))
            .collect()
    }

    /// 只读查询指定 `(bar, slot)` 当前学习到的单槽亮态自基线快照
    pub fn slot_baseline(&self, bar: u8, slot: u8) -> Option<IconLuminanceChroma> {
        self.slots
            .iter()
            .find(|s| s.slot.bar == bar && s.slot.slot == slot)
            .and_then(|s| s.self_baseline)
    }

    /// 只读查询指定 `(bar, slot)` 最近一次稳定判定状态
    pub fn slot_last_state(&self, bar: u8, slot: u8) -> Option<IconAvailabilityState> {
        self.slots
            .iter()
            .find(|s| s.slot.bar == bar && s.slot.slot == slot)
            .and_then(|s| s.last_state)
    }

    /// 清空全部单槽自基线与迟滞状态（换职业 / 换配方 / 分辨率或布局变更时调用）
    pub fn reset_baselines(&mut self) {
        for tracked in &mut self.slots {
            tracked.self_baseline = None;
            tracked.last_state = None;
            tracked.bright_samples = 0;
        }
    }

    /// 在已知全员亮态的校准帧上显式播种单槽自基线（也可为半透明热键栏建立相对基准）。
    pub fn seed_bright_baselines_from_frame(
        &mut self,
        frame: &RgbaImage,
        synthesis_window_rect: Option<PixelRect>,
    ) {
        for tracked in &mut self.slots {
            if synthesis_window_rect.is_some_and(|sw| rects_overlap(tracked.slot.rect, sw)) {
                continue;
            }
            if let Some(sample) = sample_icon_luminance_chroma(
                frame,
                tracked.slot.rect,
                IconSampleRegion::HOTBAR_INNER,
            ) && sample.mean_v >= self.config.min_valid_baseline_v
            {
                tracked.self_baseline = Some(sample);
                tracked.last_state = Some(IconAvailabilityState::Bright);
                tracked.bright_samples = tracked.bright_samples.saturating_add(1);
            }
        }
    }

    /// 观测单帧热键栏可用性（设计变动 / 专心致志 / 快速改革 / 工匠的绝技）。
    ///
    /// - `synthesis_window_rect`: 当前制作窗外框；与制作窗重叠的槽位本帧自动剔除；
    /// - `bright_reference_gain`: 可选同屏常驻亮态参照增益（来自 `HotbarGcdDetector::bright_reference_gain()`）；
    /// - `gcd_active`: 若当前处于制作 GCD 全栏同步压暗期，冻结全部基线并返回 `Unknown`（`gcd_suppressed = true`）。
    pub fn observe_frame(
        &mut self,
        frame: &RgbaImage,
        synthesis_window_rect: Option<PixelRect>,
        bright_reference_gain: Option<f32>,
        gcd_active: bool,
    ) -> HotbarSpecialistReading {
        let start = Instant::now();
        if gcd_active {
            return HotbarSpecialistReading {
                careful_observation: self.empty_with_learned_counts(
                    ExpertAction::CarefulObservation,
                    synthesis_window_rect,
                ),
                heart_and_soul: self
                    .empty_with_learned_counts(ExpertAction::HeartAndSoul, synthesis_window_rect),
                quick_innovation: self.empty_with_learned_counts(
                    ExpertAction::QuickInnovation,
                    synthesis_window_rect,
                ),
                trained_perfection: self.empty_with_learned_counts(
                    ExpertAction::TrainedPerfection,
                    synthesis_window_rect,
                ),
                gcd_suppressed: true,
                elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
            };
        }

        let cfg = self.config;
        let mut per_action_samples: [(usize, usize, usize, Vec<IconAvailabilityAssessment>); 4] = [
            (0, 0, 0, Vec::new()),
            (0, 0, 0, Vec::new()),
            (0, 0, 0, Vec::new()),
            (0, 0, 0, Vec::new()),
        ];

        for tracked in &mut self.slots {
            let Some(action_idx) = specialist_action_index(tracked.slot.action) else {
                continue;
            };
            if tracked.self_baseline.is_some() {
                per_action_samples[action_idx].2 += 1;
            }
            if synthesis_window_rect.is_some_and(|sw| rects_overlap(tracked.slot.rect, sw)) {
                per_action_samples[action_idx].1 += 1;
                continue;
            }
            let Some(sample) = sample_icon_luminance_chroma(
                frame,
                tracked.slot.rect,
                IconSampleRegion::HOTBAR_INNER,
            ) else {
                continue;
            };
            per_action_samples[action_idx].0 += 1;

            let assessment = if let Some(base) = tracked.self_baseline {
                classify_icon_against_baseline(sample, base, tracked.last_state, &cfg)
            } else if let Some(reference) =
                shipped_icon_reference(tracked.slot.action, IconSampleRegionKind::HotbarInner)
            {
                classify_icon_cold_start(
                    sample,
                    reference,
                    tracked.slot.alpha,
                    bright_reference_gain,
                    tracked.last_state,
                    &cfg,
                )
            } else {
                IconAvailabilityAssessment::default()
            };

            if assessment.state != IconAvailabilityState::Unknown {
                tracked.last_state = Some(assessment.state);
            }

            // 单槽自基线学习：仅在确认亮态时建立/温和跟踪亮态基准，绝不让暗态帧拉低基线
            if assessment.state == IconAvailabilityState::Bright
                && sample.mean_v >= cfg.min_valid_baseline_v
            {
                match tracked.self_baseline {
                    None => {
                        tracked.self_baseline = Some(sample);
                        tracked.bright_samples = 1;
                        per_action_samples[action_idx].2 += 1;
                    }
                    Some(prev) => {
                        let next = if sample.mean_v > prev.mean_v {
                            if tracked.bright_samples <= 2 || sample.mean_v > prev.mean_v * 1.12 {
                                sample
                            } else {
                                blend_luminance_chroma(prev, sample, 0.70)
                            }
                        } else if prev.mean_v > 1e-4 && (sample.mean_v / prev.mean_v) >= 0.88 {
                            blend_luminance_chroma(prev, sample, 0.015)
                        } else {
                            prev
                        };
                        tracked.self_baseline = Some(next);
                        tracked.bright_samples = tracked.bright_samples.saturating_add(1);
                    }
                }
            }

            per_action_samples[action_idx].3.push(assessment);
        }

        let careful_observation = aggregate_specialist_action(
            ExpertAction::CarefulObservation,
            per_action_samples[0].0,
            per_action_samples[0].1,
            per_action_samples[0].2,
            &per_action_samples[0].3,
        );
        let heart_and_soul = aggregate_specialist_action(
            ExpertAction::HeartAndSoul,
            per_action_samples[1].0,
            per_action_samples[1].1,
            per_action_samples[1].2,
            &per_action_samples[1].3,
        );
        let quick_innovation = aggregate_specialist_action(
            ExpertAction::QuickInnovation,
            per_action_samples[2].0,
            per_action_samples[2].1,
            per_action_samples[2].2,
            &per_action_samples[2].3,
        );
        let trained_perfection = aggregate_specialist_action(
            ExpertAction::TrainedPerfection,
            per_action_samples[3].0,
            per_action_samples[3].1,
            per_action_samples[3].2,
            &per_action_samples[3].3,
        );

        HotbarSpecialistReading {
            careful_observation,
            heart_and_soul,
            quick_innovation,
            trained_perfection,
            gcd_suppressed: false,
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
        }
    }

    fn empty_with_learned_counts(
        &self,
        action: ExpertAction,
        synthesis_window_rect: Option<PixelRect>,
    ) -> SpecialistActionAvailability {
        let mut out = SpecialistActionAvailability::empty(action);
        let mut learned = 0usize;
        let mut occluded = 0usize;
        for tracked in &self.slots {
            if tracked.slot.action != action {
                continue;
            }
            if tracked.self_baseline.is_some() {
                learned += 1;
            }
            if synthesis_window_rect.is_some_and(|sw| rects_overlap(tracked.slot.rect, sw)) {
                occluded += 1;
            }
        }
        out.learned_baseline_slots = learned.min(u8::MAX as usize) as u8;
        out.occluded_slots = occluded.min(u8::MAX as usize) as u8;
        out
    }
}

fn specialist_action_index(action: ExpertAction) -> Option<usize> {
    match action {
        ExpertAction::CarefulObservation => Some(0),
        ExpertAction::HeartAndSoul => Some(1),
        ExpertAction::QuickInnovation => Some(2),
        ExpertAction::TrainedPerfection => Some(3),
        _ => None,
    }
}

fn blend_luminance_chroma(
    prev: IconLuminanceChroma,
    next: IconLuminanceChroma,
    alpha: f32,
) -> IconLuminanceChroma {
    let keep = 1.0 - alpha;
    IconLuminanceChroma {
        mean_v: prev.mean_v * keep + next.mean_v * alpha,
        p90_v: prev.p90_v * keep + next.p90_v * alpha,
        mean_chroma: prev.mean_chroma * keep + next.mean_chroma * alpha,
        p90_chroma: prev.p90_chroma * keep + next.p90_chroma * alpha,
        sample_count: next.sample_count,
    }
}

/// 轴对齐矩形严格相交检测（用于剔除被制作窗口遮挡的热键栏槽位）
pub fn rects_overlap(a: PixelRect, b: PixelRect) -> bool {
    a.width > 0.0
        && a.height > 0.0
        && b.width > 0.0
        && b.height > 0.0
        && a.x < b.x + b.width
        && a.x + a.width > b.x
        && a.y < b.y + b.height
        && a.y + a.height > b.y
}

fn aggregate_specialist_action(
    action: ExpertAction,
    visible_slots: usize,
    occluded_slots: usize,
    learned_baseline_slots: usize,
    assessments: &[IconAvailabilityAssessment],
) -> SpecialistActionAvailability {
    let mut bright_slots = 0usize;
    let mut disabled_slots = 0usize;
    let mut best_bright: Option<IconAvailabilityAssessment> = None;
    let mut worst_disabled: Option<IconAvailabilityAssessment> = None;

    for &a in assessments {
        match a.state {
            IconAvailabilityState::Bright => {
                bright_slots += 1;
                if best_bright.is_none_or(|b| a.confidence > b.confidence) {
                    best_bright = Some(a);
                }
            }
            IconAvailabilityState::Disabled => {
                disabled_slots += 1;
                if worst_disabled.is_none_or(|w| a.confidence < w.confidence) {
                    worst_disabled = Some(a);
                }
            }
            IconAvailabilityState::Unknown => {}
        }
    }

    // OR-bright / AND-dark 聚合策略：
    // - 只要任意可见未遮挡槽位判定为亮，即判 Bright（防单槽被鼠标悬浮提示遮挡误判暗）；
    // - 必须全部可见未遮挡槽位一致判定为置暗，才判 Disabled。
    let (state, v_ratio, chroma_ratio, confidence) = if bright_slots > 0 {
        let rep = best_bright.unwrap_or_default();
        (
            IconAvailabilityState::Bright,
            rep.v_ratio,
            rep.chroma_ratio,
            rep.confidence,
        )
    } else if visible_slots > 0 && disabled_slots == visible_slots {
        let rep = worst_disabled.unwrap_or_default();
        (
            IconAvailabilityState::Disabled,
            rep.v_ratio,
            rep.chroma_ratio,
            rep.confidence,
        )
    } else {
        (IconAvailabilityState::Unknown, None, None, 0.0)
    };

    SpecialistActionAvailability {
        action,
        state,
        visible_slots: visible_slots.min(u8::MAX as usize) as u8,
        occluded_slots: occluded_slots.min(u8::MAX as usize) as u8,
        bright_slots: bright_slots.min(u8::MAX as usize) as u8,
        disabled_slots: disabled_slots.min(u8::MAX as usize) as u8,
        learned_baseline_slots: learned_baseline_slots.min(u8::MAX as usize) as u8,
        v_ratio,
        chroma_ratio,
        confidence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn fill_slot_with_color(img: &mut RgbaImage, rect: PixelRect, rgb: [u8; 3]) {
        let x0 = rect.x as u32;
        let y0 = rect.y as u32;
        let x1 = (rect.x + rect.width) as u32;
        let y1 = (rect.y + rect.height) as u32;
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Rgba([rgb[0], rgb[1], rgb[2], 255]));
            }
        }
        // 在左上角绘亮白快捷键文字、左下角绘粉色 CP 数字，验证 HOTBAR_INNER 采样区正确避开
        for y in y0..(y0 + 10).min(y1) {
            for x in x0..(x0 + 10).min(x1) {
                img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        for y in y1.saturating_sub(10)..y1 {
            for x in x0..(x0 + 14).min(x1) {
                img.put_pixel(x, y, Rgba([255, 130, 220, 255]));
            }
        }
    }

    fn scale_rgb_50pct(rgb: [u8; 3]) -> [u8; 3] {
        [
            (f32::from(rgb[0]) * 0.50).round() as u8,
            (f32::from(rgb[1]) * 0.50).round() as u8,
            (f32::from(rgb[2]) * 0.50).round() as u8,
        ]
    }

    #[test]
    fn sample_luminance_chroma_exact_50pct_halving_and_zero_allocation_p90() {
        let mut bright = RgbaImage::from_pixel(120, 120, Rgba([10, 10, 10, 255]));
        let mut dim50 = RgbaImage::from_pixel(120, 120, Rgba([10, 10, 10, 255]));
        let rect = PixelRect::new(20.0, 20.0, 60.0, 60.0);
        // 典型宇宙稳手色泽：mean_v ≈ 0.58, mean_chroma ≈ 0.23, mean_S ≈ 0.40
        let bright_rgb = [148u8, 120, 88];
        let dim_rgb = scale_rgb_50pct(bright_rgb);
        fill_slot_with_color(&mut bright, rect, bright_rgb);
        fill_slot_with_color(&mut dim50, rect, dim_rgb);

        let sb = sample_icon_luminance_chroma(&bright, rect, IconSampleRegion::HOTBAR_INNER)
            .expect("bright sample");
        let sd = sample_icon_luminance_chroma(&dim50, rect, IconSampleRegion::HOTBAR_INNER)
            .expect("dim sample");

        assert!((sb.mean_v - 148.0 / 255.0).abs() < 1e-3);
        assert!((sb.mean_chroma - 60.0 / 255.0).abs() < 1e-3);
        assert!((sd.mean_v / sb.mean_v - 0.50).abs() < 0.01);
        assert!((sd.mean_chroma / sb.mean_chroma - 0.50).abs() < 0.01);
        assert!((sd.p90_v / sb.p90_v - 0.50).abs() < 0.01);
        assert!((sd.p90_chroma / sb.p90_chroma - 0.50).abs() < 0.01);
    }

    #[test]
    fn baseline_classification_handles_50pct_multiply_grayscale_and_hysteresis() {
        let cfg = IconAvailabilityConfig::default();
        let ref_ssh = shipped_icon_reference(
            ExpertAction::StellarSteadyHand,
            IconSampleRegionKind::DutyActionBody,
        )
        .expect("steady hand ref");

        // 1. 真实 0.50× 乘暗（HSV S 不变 = 0.407）必须判定 Disabled
        let dim_res =
            classify_icon_against_baseline(ref_ssh.disabled_50pct, ref_ssh.bright, None, &cfg);
        assert_eq!(dim_res.state, IconAvailabilityState::Disabled);
        assert!(dim_res.confidence >= 0.72);

        // 2. 兼容合成灰度图（Chroma = 0，V = 0.28）同样判定 Disabled
        let synth_gray = IconLuminanceChroma {
            mean_v: 0.28,
            p90_v: 0.32,
            mean_chroma: 0.005,
            p90_chroma: 0.01,
            sample_count: 1000,
        };
        let gray_res = classify_icon_against_baseline(synth_gray, ref_ssh.bright, None, &cfg);
        assert_eq!(gray_res.state, IconAvailabilityState::Disabled);

        // 3. 迟滞区（v_ratio = 0.71）：从 Disabled 保持 Disabled，从 Bright 保持 Bright，无历史则 Unknown
        let mid_sample = ref_ssh.bright.scaled(0.71);
        assert_eq!(
            classify_icon_against_baseline(mid_sample, ref_ssh.bright, None, &cfg).state,
            IconAvailabilityState::Unknown
        );
        assert_eq!(
            classify_icon_against_baseline(
                mid_sample,
                ref_ssh.bright,
                Some(IconAvailabilityState::Bright),
                &cfg
            )
            .state,
            IconAvailabilityState::Bright
        );
        let mid_dim_chroma = IconLuminanceChroma {
            mean_chroma: ref_ssh.bright.mean_chroma * 0.60,
            ..mid_sample
        };
        assert_eq!(
            classify_icon_against_baseline(
                mid_dim_chroma,
                ref_ssh.bright,
                Some(IconAvailabilityState::Disabled),
                &cfg
            )
            .state,
            IconAvailabilityState::Disabled
        );

        // 4. 亮态恢复（v_ratio >= 0.78）明确回到 Bright
        let recovered = ref_ssh.bright.scaled(0.84);
        assert_eq!(
            classify_icon_against_baseline(
                recovered,
                ref_ssh.bright,
                Some(IconAvailabilityState::Disabled),
                &cfg
            )
            .state,
            IconAvailabilityState::Bright
        );
    }

    #[test]
    fn cold_start_covers_all_five_shipped_icons_and_guards_translucent_bars() {
        let cfg = IconAvailabilityConfig::default();
        let cases = [
            (
                ExpertAction::StellarSteadyHand,
                IconSampleRegionKind::DutyActionBody,
            ),
            (
                ExpertAction::MaterialMiracle,
                IconSampleRegionKind::DutyActionBody,
            ),
            (
                ExpertAction::CarefulObservation,
                IconSampleRegionKind::HotbarInner,
            ),
            (
                ExpertAction::HeartAndSoul,
                IconSampleRegionKind::HotbarInner,
            ),
            (
                ExpertAction::QuickInnovation,
                IconSampleRegionKind::HotbarInner,
            ),
            (
                ExpertAction::TrainedPerfection,
                IconSampleRegionKind::HotbarInner,
            ),
        ];
        for (action, kind) in cases {
            let reference = shipped_icon_reference(action, kind).expect("shipped reference");
            let bright_res =
                classify_icon_cold_start(reference.bright, reference, 255, None, None, &cfg);
            assert_eq!(
                bright_res.state,
                IconAvailabilityState::Bright,
                "{action:?} bright cold-start must be Bright"
            );
            let dim_res = classify_icon_cold_start(
                reference.disabled_50pct,
                reference,
                255,
                None,
                None,
                &cfg,
            );
            assert_eq!(
                dim_res.state,
                IconAvailabilityState::Disabled,
                "{action:?} 0.50x dim cold-start must be Disabled"
            );
            // 半透明热键栏（alpha < 220）必须保守返回 Unknown
            let translucent_res = classify_icon_cold_start(
                reference.disabled_50pct,
                reference,
                180,
                None,
                None,
                &cfg,
            );
            assert_eq!(
                translucent_res.state,
                IconAvailabilityState::Unknown,
                "{action:?} translucent bar (alpha=180) must disable cold-start absolute threshold"
            );
        }
    }

    #[test]
    fn specialist_detector_multi_slot_or_bright_and_dark_occlusion_gain_and_gcd_freeze() {
        let rect_co_1 = PixelRect::new(20.0, 20.0, 56.0, 56.0);
        let rect_co_2 = PixelRect::new(90.0, 20.0, 56.0, 56.0);
        let rect_hs = PixelRect::new(160.0, 20.0, 56.0, 56.0);
        let rect_qi = PixelRect::new(230.0, 20.0, 56.0, 56.0);
        let rect_qi_translucent = PixelRect::new(300.0, 20.0, 56.0, 56.0);

        let mut det = HotbarSpecialistAvailabilityDetector::new(
            vec![
                SpecialistHotbarSlot {
                    action: ExpertAction::CarefulObservation,
                    bar: 0,
                    slot: 0,
                    rect: rect_co_1,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::CarefulObservation,
                    bar: 1,
                    slot: 0,
                    rect: rect_co_2,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::HeartAndSoul,
                    bar: 0,
                    slot: 1,
                    rect: rect_hs,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::QuickInnovation,
                    bar: 0,
                    slot: 2,
                    rect: rect_qi,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::QuickInnovation,
                    bar: 2,
                    slot: 2,
                    rect: rect_qi_translucent,
                    alpha: 150, // 半透明热键栏
                },
            ],
            IconAvailabilityConfig::default(),
        );

        // 用接近原生贴图亮态的 RGB 构造亮帧：CO(0.64,0.19), HS(0.53,0.20), QI(0.68,0.42)
        let co_bright = [164u8, 140, 114];
        let hs_bright = [136u8, 110, 85];
        let qi_bright = [174u8, 118, 67];

        let mut bright_frame = RgbaImage::from_pixel(400, 120, Rgba([20, 22, 26, 255]));
        fill_slot_with_color(&mut bright_frame, rect_co_1, co_bright);
        fill_slot_with_color(&mut bright_frame, rect_co_2, co_bright);
        fill_slot_with_color(&mut bright_frame, rect_hs, hs_bright);
        fill_slot_with_color(&mut bright_frame, rect_qi, qi_bright);
        fill_slot_with_color(
            &mut bright_frame,
            rect_qi_translucent,
            scale_rgb_50pct(qi_bright),
        );

        // 1. 亮帧观测：CO/HS/QI 均为 Bright（QI 虽有半透明槽，但 OR-bright 由不透明槽直接判 Bright）
        let r_bright = det.observe_frame(&bright_frame, None, Some(1.0), false);
        assert!(!r_bright.gcd_suppressed);
        assert_eq!(
            r_bright.careful_observation.state,
            IconAvailabilityState::Bright
        );
        assert_eq!(r_bright.careful_observation.visible_slots, 2);
        assert_eq!(r_bright.careful_observation.learned_baseline_slots, 2);
        assert_eq!(r_bright.heart_and_soul.state, IconAvailabilityState::Bright);
        assert_eq!(
            r_bright.quick_innovation.state,
            IconAvailabilityState::Bright
        );

        // 2. OR-bright 验证：CO 仅槽位 1 变暗、槽位 2 仍亮 -> 必须仍判 Bright
        let mut mixed_co = bright_frame.clone();
        fill_slot_with_color(&mut mixed_co, rect_co_1, scale_rgb_50pct(co_bright));
        let r_mixed = det.observe_frame(&mixed_co, None, Some(1.0), false);
        assert_eq!(
            r_mixed.careful_observation.state,
            IconAvailabilityState::Bright
        );
        assert_eq!(r_mixed.careful_observation.bright_slots, 1);
        assert_eq!(r_mixed.careful_observation.disabled_slots, 1);

        // 3. 制作窗遮挡剔除 + AND-dark 验证：槽位 2 被制作窗遮挡，剩余唯一可见槽位 1 为暗 -> 判 Disabled
        let synth_covering_co2 = PixelRect::new(85.0, 10.0, 70.0, 90.0);
        let r_occ = det.observe_frame(&mixed_co, Some(synth_covering_co2), Some(1.0), false);
        assert_eq!(r_occ.careful_observation.occluded_slots, 1);
        assert_eq!(r_occ.careful_observation.visible_slots, 1);
        assert_eq!(
            r_occ.careful_observation.state,
            IconAvailabilityState::Disabled
        );

        // 4. 全部 CO 槽位均 0.50× 乘暗 -> AND-dark 判 Disabled
        let mut dim_all_co = bright_frame.clone();
        fill_slot_with_color(&mut dim_all_co, rect_co_1, scale_rgb_50pct(co_bright));
        fill_slot_with_color(&mut dim_all_co, rect_co_2, scale_rgb_50pct(co_bright));
        fill_slot_with_color(&mut dim_all_co, rect_hs, scale_rgb_50pct(hs_bright));
        let r_dim = det.observe_frame(&dim_all_co, None, Some(1.0), false);
        assert_eq!(
            r_dim.careful_observation.state,
            IconAvailabilityState::Disabled
        );
        assert_eq!(r_dim.careful_observation.disabled_slots, 2);
        assert_eq!(r_dim.heart_and_soul.state, IconAvailabilityState::Disabled);

        // 5. GCD 压暗期必须抑制全部专家技判定（返回 Unknown 且冻结基线）
        let r_gcd = det.observe_frame(&dim_all_co, None, Some(1.0), true);
        assert!(r_gcd.gcd_suppressed);
        assert_eq!(
            r_gcd.careful_observation.state,
            IconAvailabilityState::Unknown
        );
        assert_eq!(r_gcd.heart_and_soul.state, IconAvailabilityState::Unknown);
        assert_eq!(r_gcd.quick_innovation.state, IconAvailabilityState::Unknown);

        // 6. 冷启动 + HDR/暗屏参照增益（0.80×）验证：重置基线后，在 0.80× 屏幕增益下仍精准区分亮/暗
        det.reset_baselines();
        let mut hdr_dim_hs = RgbaImage::from_pixel(400, 120, Rgba([20, 22, 26, 255]));
        let scale_f = |rgb: [u8; 3], f: f32| -> [u8; 3] {
            [
                (f32::from(rgb[0]) * f).round() as u8,
                (f32::from(rgb[1]) * f).round() as u8,
                (f32::from(rgb[2]) * f).round() as u8,
            ]
        };
        fill_slot_with_color(&mut hdr_dim_hs, rect_co_1, scale_f(co_bright, 0.80));
        fill_slot_with_color(&mut hdr_dim_hs, rect_co_2, scale_f(co_bright, 0.80));
        fill_slot_with_color(&mut hdr_dim_hs, rect_hs, scale_f(hs_bright, 0.80 * 0.50));
        let r_hdr = det.observe_frame(&hdr_dim_hs, None, Some(0.80), false);
        assert_eq!(
            r_hdr.careful_observation.state,
            IconAvailabilityState::Bright
        );
        assert_eq!(r_hdr.heart_and_soul.state, IconAvailabilityState::Disabled);
    }

    #[test]
    fn trained_perfection_shipped_reference_and_detector_classification() {
        let cfg = IconAvailabilityConfig::default();
        let ref_hb = shipped_icon_reference(
            ExpertAction::TrainedPerfection,
            IconSampleRegionKind::HotbarInner,
        )
        .expect("TrainedPerfection HotbarInner shipped ref");
        assert_eq!(ref_hb.icon_id, 1998);
        assert_eq!(ref_hb.bright.sample_count, 1575);
        assert_eq!(ref_hb.disabled_50pct.sample_count, 1575);

        let ref_duty = shipped_icon_reference(
            ExpertAction::TrainedPerfection,
            IconSampleRegionKind::DutyActionBody,
        )
        .expect("TrainedPerfection DutyActionBody shipped ref");
        assert_eq!(ref_duty.icon_id, 1998);
        assert_eq!(ref_duty.bright.sample_count, 2373);

        // Cold-start bright / 0.50x dim / translucent bar guard
        assert_eq!(
            classify_icon_cold_start(ref_hb.bright, ref_hb, 255, None, None, &cfg).state,
            IconAvailabilityState::Bright
        );
        assert_eq!(
            classify_icon_cold_start(ref_hb.disabled_50pct, ref_hb, 255, None, None, &cfg).state,
            IconAvailabilityState::Disabled
        );
        assert_eq!(
            classify_icon_cold_start(ref_hb.disabled_50pct, ref_hb, 180, None, None, &cfg).state,
            IconAvailabilityState::Unknown
        );

        // Detector tracking + multi-slot OR-bright / AND-dark + GCD suppression + reading.get()
        let rect_tp_1 = PixelRect::new(20.0, 20.0, 56.0, 56.0);
        let rect_tp_2 = PixelRect::new(90.0, 20.0, 56.0, 56.0);
        let mut det = HotbarSpecialistAvailabilityDetector::new(
            vec![
                SpecialistHotbarSlot {
                    action: ExpertAction::TrainedPerfection,
                    bar: 0,
                    slot: 4,
                    rect: rect_tp_1,
                    alpha: 255,
                },
                SpecialistHotbarSlot {
                    action: ExpertAction::TrainedPerfection,
                    bar: 1,
                    slot: 4,
                    rect: rect_tp_2,
                    alpha: 255,
                },
            ],
            cfg,
        );
        assert_eq!(det.slot_count(), 2);

        // Approximate 001998_hr1.tex bright stats: mean_v ≈ 0.75 (190), mean_chroma ≈ 0.44 (111)
        let tp_bright = [190u8, 134, 79];
        let mut frame = RgbaImage::from_pixel(180, 100, Rgba([20, 22, 26, 255]));
        fill_slot_with_color(&mut frame, rect_tp_1, tp_bright);
        fill_slot_with_color(&mut frame, rect_tp_2, tp_bright);

        let r_bright = det.observe_frame(&frame, None, Some(1.0), false);
        assert_eq!(
            r_bright.trained_perfection.state,
            IconAvailabilityState::Bright
        );
        assert_eq!(
            r_bright.get(ExpertAction::TrainedPerfection),
            Some(&r_bright.trained_perfection)
        );
        assert_eq!(r_bright.trained_perfection.learned_baseline_slots, 2);

        // OR-bright: one slot dimmed, one slot bright -> still Bright
        let mut mixed = frame.clone();
        fill_slot_with_color(&mut mixed, rect_tp_1, scale_rgb_50pct(tp_bright));
        let r_mixed = det.observe_frame(&mixed, None, Some(1.0), false);
        assert_eq!(
            r_mixed.trained_perfection.state,
            IconAvailabilityState::Bright
        );

        // AND-dark: both slots 0.50x dimmed -> Disabled
        let mut all_dim = frame.clone();
        fill_slot_with_color(&mut all_dim, rect_tp_1, scale_rgb_50pct(tp_bright));
        fill_slot_with_color(&mut all_dim, rect_tp_2, scale_rgb_50pct(tp_bright));
        let r_dim = det.observe_frame(&all_dim, None, Some(1.0), false);
        assert_eq!(
            r_dim.trained_perfection.state,
            IconAvailabilityState::Disabled
        );
        assert_eq!(r_dim.trained_perfection.disabled_slots, 2);

        // GCD suppression returns Unknown while preserving learned baseline count
        let r_gcd = det.observe_frame(&all_dim, None, Some(1.0), true);
        assert!(r_gcd.gcd_suppressed);
        assert_eq!(
            r_gcd.trained_perfection.state,
            IconAvailabilityState::Unknown
        );
        assert_eq!(r_gcd.trained_perfection.learned_baseline_slots, 2);
    }

    #[test]
    fn sample_icon_signal_computes_p10_v_dark_floor_and_matches_base_sample() {
        // Construct a 100x100 frame with a 50x50 slot at (20, 20):
        // Within HOTBAR_INNER ([22%..78%, 28%..72%]), paint bottom 20% of rows with dark floor
        // V=30/255, middle 60% with V=150/255, and top 20% with bright highlight V=240/255.
        let rect = PixelRect::new(20.0, 20.0, 50.0, 50.0);
        let mut frame = RgbaImage::from_pixel(100, 100, Rgba([0, 0, 0, 255]));
        let x0 = (rect.x + rect.width * IconSampleRegion::HOTBAR_INNER.x0).floor() as u32;
        let x1 = (rect.x + rect.width * IconSampleRegion::HOTBAR_INNER.x1).ceil() as u32;
        let y0 = (rect.y + rect.height * IconSampleRegion::HOTBAR_INNER.y0).floor() as u32;
        let y1 = (rect.y + rect.height * IconSampleRegion::HOTBAR_INNER.y1).ceil() as u32;
        let h = (y1 - y0).max(1);
        for y in y0..y1 {
            let rel = y - y0;
            let rgb = if rel * 5 < h {
                [30u8, 24, 20] // 20% dark floor -> p10_v must be 30/255
            } else if rel * 5 >= h * 4 {
                [240u8, 210, 150] // 20% highlights -> p90_v must be 240/255
            } else {
                [150u8, 120, 80]
            };
            for x in x0..x1 {
                frame.put_pixel(x, y, Rgba([rgb[0], rgb[1], rgb[2], 255]));
            }
        }

        let base_only = sample_icon_luminance_chroma(&frame, rect, IconSampleRegion::HOTBAR_INNER)
            .expect("base sample");
        let sig = sample_icon_signal(&frame, rect, IconSampleRegion::HOTBAR_INNER)
            .expect("signal sample");
        assert_eq!(sig.base, base_only);
        assert!(
            (sig.p10_v - 30.0 / 255.0).abs() < 1e-4,
            "expected p10_v ≈ 30/255, got {}",
            sig.p10_v
        );
        assert!(
            (sig.base.p90_v - 240.0 / 255.0).abs() < 1e-4,
            "expected p90_v ≈ 240/255, got {}",
            sig.base.p90_v
        );
        assert!(sig.chroma_over_v() > 0.25 && sig.chroma_over_v() < 0.60);

        // Apply a simulated 30% additive white hover veil: dark floor p10_v must rise sharply.
        let mut hovered = frame.clone();
        for y in y0..y1 {
            for x in x0..x1 {
                let px = hovered.get_pixel_mut(x, y);
                for ch in 0..3 {
                    px[ch] =
                        ((f32::from(px[ch]) * 0.70 + 255.0 * 0.30).round()).clamp(0.0, 255.0) as u8;
                }
            }
        }
        let sig_hover = sample_icon_signal(&hovered, rect, IconSampleRegion::HOTBAR_INNER)
            .expect("hover signal sample");
        assert!(
            sig_hover.p10_v > sig.p10_v + 0.20,
            "white hover veil must lift p10_v significantly: before={}, after={}",
            sig.p10_v,
            sig_hover.p10_v
        );
    }
}
