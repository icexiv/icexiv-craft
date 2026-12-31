use std::sync::Arc;

use craft_sim::CraftCondition;
use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::primitives::{PanelBgMode, TextPolarity, extract_panel_text_foreground};
use crate::text_match::{
    BitmapTextFont, FontGenCache, best_shift_zncc, rasterize_text_template, resample_bilinear,
};

/// 全部 11 种 FF14 标准与高难可观测制作状态（固定索引顺序，便于向量化打分）
pub const ALL_CONDITIONS: [CraftCondition; 11] = [
    CraftCondition::Normal,
    CraftCondition::Good,
    CraftCondition::Excellent,
    CraftCondition::Poor,
    CraftCondition::Centered,
    CraftCondition::Sturdy,
    CraftCondition::Pliant,
    CraftCondition::Malleable,
    CraftCondition::Primed,
    CraftCondition::GoodOmen,
    CraftCondition::Robust,
];

fn condition_index(cond: CraftCondition) -> usize {
    match cond {
        CraftCondition::Normal => 0,
        CraftCondition::Good => 1,
        CraftCondition::Excellent => 2,
        CraftCondition::Poor => 3,
        CraftCondition::Centered => 4,
        CraftCondition::Sturdy => 5,
        CraftCondition::Pliant => 6,
        CraftCondition::Malleable => 7,
        CraftCondition::Primed => 8,
        CraftCondition::GoodOmen => 9,
        CraftCondition::Robust => 10,
    }
}

/// FF14 国服状态封闭词表条目（`GoodOmen` 同时兼容官方「好兆头」与旧译「良兆」）
#[derive(Debug, Clone, Copy)]
struct VocabEntry {
    condition: CraftCondition,
    label: &'static str,
    char_count: u8,
}

const CONDITION_VOCAB: &[VocabEntry] = &[
    VocabEntry {
        condition: CraftCondition::Normal,
        label: "通常",
        char_count: 2,
    },
    VocabEntry {
        condition: CraftCondition::Centered,
        label: "安定",
        char_count: 2,
    },
    VocabEntry {
        condition: CraftCondition::Sturdy,
        label: "结实",
        char_count: 2,
    },
    VocabEntry {
        condition: CraftCondition::Robust,
        label: "强韧",
        char_count: 2,
    },
    VocabEntry {
        condition: CraftCondition::Pliant,
        label: "高效",
        char_count: 2,
    },
    VocabEntry {
        condition: CraftCondition::GoodOmen,
        label: "良兆",
        char_count: 2,
    },
    VocabEntry {
        condition: CraftCondition::GoodOmen,
        label: "好兆头",
        char_count: 3,
    },
    VocabEntry {
        condition: CraftCondition::Good,
        label: "高品质",
        char_count: 3,
    },
    VocabEntry {
        condition: CraftCondition::Poor,
        label: "低品质",
        char_count: 3,
    },
    VocabEntry {
        condition: CraftCondition::Malleable,
        label: "大进展",
        char_count: 3,
    },
    VocabEntry {
        condition: CraftCondition::Primed,
        label: "长持续",
        char_count: 3,
    },
    VocabEntry {
        condition: CraftCondition::Excellent,
        label: "最高品质",
        char_count: 4,
    },
];

/// 状态球 HSV 特征摘要（便于诊断日志、离线校准与阈值调优）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbHsvStats {
    /// 亮区主色相（0..360°，环形均值；已抑制中心过曝泛白/泛青偏色）
    pub mean_hue_deg: f32,
    /// 亮区平均饱和度（0..=1）
    pub mean_saturation: f32,
    /// 亮区平均明度（0..=1）
    pub mean_value: f32,
    /// 中心核心峰值明度（0..=1）
    pub peak_value: f32,
    /// 亮像素占比（`V >= 0.45`）
    pub bright_ratio: f32,
    /// 高饱和亮像素色相环形离散度（度，用于区分彩虹 `Excellent` 最高品质）
    pub hue_dispersion_deg: f32,
    /// 亮且高饱和像素覆盖的 60° 色相扇区数量（0..=6）
    pub distinct_hue_sectors: u8,
}

/// 状态球分类结果
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbClassification {
    pub condition: CraftCondition,
    pub confidence: f32,
    pub stats: OrbHsvStats,
}

/// `condition_text` 封闭词表模板匹配单条候选
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionTextCandidate {
    pub condition: CraftCondition,
    pub label: String,
    /// 零均值归一化互相关（ZNCC，`[-1.0, 1.0]`，越大越匹配）
    pub score: f32,
}

/// `condition_text` ROI 视觉分析特征（字符数/宽长比 + 可选中文模板 ZNCC）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionTextAnalysis {
    /// 估计中文字符数（通常为 2 / 3 / 4）
    pub estimated_char_count: u8,
    /// 竖向投影合并后的连通字块数
    pub block_count: u8,
    /// 紧致前景包围盒宽高比（`width / height`，2字≈2.0, 3字≈3.0, 4字≈4.1）
    pub aspect_ratio: f32,
    /// 紧致前景包围盒像素尺寸 `(width, height)`
    pub bbox_size: (u32, u32),
    /// 字数估计置信度（0..=1）
    pub char_count_confidence: f32,
    /// 封闭词表中文模板匹配 Top-1 候选（无可用 CJK 字体时为 `None`）
    pub top_candidate: Option<ConditionTextCandidate>,
    /// 封闭词表中文模板匹配 Top-2 候选
    pub second_candidate: Option<ConditionTextCandidate>,
    /// 是否启用了 CJK 字体模板匹配（`false` 表示平滑降级为纯字数 + 宽长比模式）
    pub used_template_matching: bool,
    /// 按 `ALL_CONDITIONS` 顺序存储的各状态最佳模板 ZNCC 分数（无模板时为 0）
    #[serde(skip)]
    pub condition_template_scores: [f32; 11],
    /// 状态文字核心是否为高饱和暖金色（FF14 特殊高亮状态特征，用于弱化与白字「通常」/暗字「低品质」的误混）
    #[serde(skip)]
    pub text_is_warm_gold: bool,
}

/// 状态球 HSV + 状态文字视觉特征（字数/宽长比 + CJK 模板匹配）联合分类结果
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionClassification {
    pub condition: CraftCondition,
    pub confidence: f32,
    pub orb: OrbClassification,
    pub text: Option<ConditionTextAnalysis>,
}

impl ConditionClassification {
    /// 供 UI / 诊断日志使用的单行紧凑摘要，例如：
    /// `球 HSV(206°, S0.75, V0.88) · 字形 ~2字(w/h=2.00) 模板=结实(0.76)`
    pub fn diagnostic_summary(&self) -> String {
        let s = self.orb.stats;
        let orb_part = format!(
            "球 HSV({:.0}°, S{:.2}, V{:.2})",
            s.mean_hue_deg, s.mean_saturation, s.mean_value
        );
        match &self.text {
            Some(t) => {
                if let Some(top) = &t.top_candidate {
                    format!(
                        "{orb_part} · 字形 ~{}字(w/h={:.2}) 模板={}({:.2})",
                        t.estimated_char_count, t.aspect_ratio, top.label, top.score
                    )
                } else {
                    format!(
                        "{orb_part} · 字形 ~{}字(w/h={:.2}, 无模板降级)",
                        t.estimated_char_count, t.aspect_ratio
                    )
                }
            }
            None => format!("{orb_part} · 字形未检出"),
        }
    }
}

/// 可选的状态文字 OCR 双校验输入（由外部文字识别或测试注入）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionTextHint {
    pub raw_text: String,
    pub parsed: Option<CraftCondition>,
    pub confidence: f32,
}

impl ConditionTextHint {
    /// 解析 FF14 国服/英文常见制作状态文本
    pub fn from_text(raw_text: impl Into<String>, confidence: f32) -> Self {
        let raw_text = raw_text.into();
        let parsed = parse_condition_text(&raw_text);
        Self {
            raw_text,
            parsed,
            confidence: confidence.clamp(0.0, 1.0),
        }
    }
}

/// 从中文或英文状态名解析 `CraftCondition`
pub fn parse_condition_text(text: &str) -> Option<CraftCondition> {
    let t = text.trim();
    if t.is_empty() {
        return None;
    }
    let lower = t.to_ascii_lowercase();
    if t.contains("最高品质") || lower.contains("excellent") {
        Some(CraftCondition::Excellent)
    } else if t.contains("高品质") || lower == "good" {
        Some(CraftCondition::Good)
    } else if t.contains("低品质") || lower.contains("poor") {
        Some(CraftCondition::Poor)
    } else if t.contains("通常") || lower.contains("normal") {
        Some(CraftCondition::Normal)
    } else if t.contains("安定") || lower.contains("centered") {
        Some(CraftCondition::Centered)
    } else if t.contains("结实") || lower.contains("sturdy") {
        Some(CraftCondition::Sturdy)
    } else if t.contains("高效") || lower.contains("pliant") {
        Some(CraftCondition::Pliant)
    } else if t.contains("大进展") || lower.contains("malleable") {
        Some(CraftCondition::Malleable)
    } else if t.contains("长持续") || lower.contains("primed") {
        Some(CraftCondition::Primed)
    } else if t.contains("强韧") || lower.contains("robust") {
        Some(CraftCondition::Robust)
    } else if t.contains("好兆头") || t.contains("良兆") || lower.contains("good omen") {
        Some(CraftCondition::GoodOmen)
    } else {
        None
    }
}

/// 基于 `condition_orb` ROI 亮区 HSV 颜色分布分类全部 10 种 FF14 标准与高难状态球。
///
/// 实机校准说明：
/// - `Normal`（通常 / 白球）：高亮低饱和（实测 `S≈0.14, V≈0.89`）
/// - `Poor`（低品质 / 黑紫球）：极暗或暗紫低亮（`peak_value < 0.56` 或 `bright_ratio < 0.06`）
/// - `Excellent`（最高品质 / 彩虹球）：高饱和像素覆盖 `>= 3` 个 60° 色相扇区且色相离散度 `>= 42°`
/// - `Good`（高品质 / 红球）：红/绯红色相 `H ∈ [322°, 360°) ∪ [0°, 18°)`（闪动脉冲帧球心会短暂泛粉紫 `277°..315°`，但外环光晕仍保持 `330°..350°` 绯红且 `R > B`）
/// - `GoodOmen`（良兆 / 好兆头）：暖橙珊瑚色相 `H ∈ [18°, 42°)`
/// - `Centered`（安定 / 黄球）：明黄色相 `H ∈ [42°, 78°)`
/// - `Pliant`（高效 / 绿球）：翠绿色相 `H ∈ [78°, 160°)`
/// - `Sturdy`（结实 / 天蓝青蓝球）：实机实测亮核过曝至 `RGB(137,255,255) H=180°`，外圈光晕主色相
///   `H≈205°..214°`（抑制过曝像素后均值约 `205°..209°`），分区 `H ∈ [160°, 218°)`
/// - `Malleable`（大进展 / 深钴蓝球）：深蓝色相 `H ∈ [218°, 258°)`（蓝系相邻球色由联合分类器结合字数/模板彻底消歧）
/// - `Primed`（长持续 / 紫球）：紫/蓝紫色相 `H ∈ [258°, 322°)`（主峰 `~288°`，外环与球心一致偏紫）
pub fn classify_condition_orb(orb_rgba: &RgbaImage) -> OrbClassification {
    let (w, h) = orb_rgba.dimensions();
    if w == 0 || h == 0 {
        return OrbClassification {
            condition: CraftCondition::Normal,
            confidence: 0.0,
            stats: OrbHsvStats {
                mean_hue_deg: 0.0,
                mean_saturation: 0.0,
                mean_value: 0.0,
                peak_value: 0.0,
                bright_ratio: 0.0,
                hue_dispersion_deg: 0.0,
                distinct_hue_sectors: 0,
            },
        };
    }

    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let max_r = (w.min(h) as f32 * 0.5).max(1.0);

    // Estimate local panel background RGB from the 4 outer corner pixels (r > 0.85, transparent outer rim)
    // so deviation-weighted centroid locks onto the opaque orb core on ALL 8 themes (including Poor black orb on Light bg!).
    let mut corner_r = [0u8; 32];
    let mut corner_g = [0u8; 32];
    let mut corner_b = [0u8; 32];
    let mut corner_n = 0usize;
    for y in 0..h {
        let dy = (y as f32 - cy) / max_r;
        for x in 0..w {
            let dx = (x as f32 - cx) / max_r;
            if dx * dx + dy * dy >= 0.85 * 0.85 && corner_n < 32 {
                let px = orb_rgba.get_pixel(x, y);
                corner_r[corner_n] = px[0];
                corner_g[corner_n] = px[1];
                corner_b[corner_n] = px[2];
                corner_n += 1;
            }
        }
    }
    let (bg_r, bg_g, bg_b) = if corner_n >= 4 {
        let mid = corner_n / 2;
        (
            f32::from(*corner_r[..corner_n].select_nth_unstable(mid).1),
            f32::from(*corner_g[..corner_n].select_nth_unstable(mid).1),
            f32::from(*corner_b[..corner_n].select_nth_unstable(mid).1),
        )
    } else {
        (36.0, 36.0, 36.0)
    };
    let bg_luma = 0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b;
    let bg_is_light = bg_luma >= 120.0;

    // 第一遍：按相对背景色差质心锁定球心（在浅底黑球 Poor 上同样精准锁定球心，绝不被浅底背景拉偏）
    let mut cent_w = 0.0f32;
    let mut cent_x = 0.0f32;
    let mut cent_y = 0.0f32;
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 - cx) / max_r;
            let dy = (y as f32 - cy) / max_r;
            let r_box = (dx * dx + dy * dy).sqrt();
            if r_box <= 0.72 {
                let px = orb_rgba.get_pixel(x, y);
                let dev = (f32::from(px[0]) - bg_r)
                    .abs()
                    .max((f32::from(px[1]) - bg_g).abs())
                    .max((f32::from(px[2]) - bg_b).abs());
                if dev >= 24.0 {
                    let wt = (dev - 20.0).powi(2);
                    cent_w += wt;
                    cent_x += x as f32 * wt;
                    cent_y += y as f32 * wt;
                }
            }
        }
    }
    let (orb_cx, orb_cy) = if cent_w > 1e-4 {
        (
            (cent_x / cent_w).clamp(cx - max_r * 0.35, cx + max_r * 0.35),
            (cent_y / cent_w).clamp(cy - max_r * 0.35, cy + max_r * 0.35),
        )
    } else {
        (cx, cy)
    };

    // Strict opaque inner-core peak value (`r_c <= 0.42`): prevents bright light-theme background
    // outside r > 0.42 from leaking into `peak_value` on Poor black orb!
    let mut peak_value = 0.0f32;
    for y in 0..h {
        for x in 0..w {
            let r_c = (((x as f32 - orb_cx) / max_r).powi(2)
                + ((y as f32 - orb_cy) / max_r).powi(2))
            .sqrt();
            if r_c <= 0.44 {
                let px = orb_rgba.get_pixel(x, y);
                let (_, _, val) = rgb_to_hsv(px[0], px[1], px[2]);
                if val > peak_value {
                    peak_value = val;
                }
            }
        }
    }

    let mut total_pixels = 0u32;
    let mut bright_pixels = 0u32;

    let mut sum_w = 0.0f32;
    let mut sum_s = 0.0f32;
    let mut sum_v = 0.0f32;

    // 色相环形统计严格收紧到不透明内芯 `r_c <= 0.45`（及 `r_c <= 0.56` 高背景色差光晕）：
    // 彻底避开 `Synthesis2_hr1.tex` 在 `r > 0.42` 后的半透明背景透底污染（T1/T2/T4/T7）。
    let mut hue_w = 0.0f32;
    let mut hue_cos = 0.0f32;
    let mut hue_sin = 0.0f32;
    let mut outer_hue_w = 0.0f32;
    let mut outer_hue_cos = 0.0f32;
    let mut outer_hue_sin = 0.0f32;
    let mut sector_counts = [0u32; 6];
    let mut sat_pixels = 0u32;

    let core_radius = 0.46f32;
    let outer_max_r = if bg_is_light { 0.52f32 } else { 0.78f32 };

    for y in 0..h {
        for x in 0..w {
            let r_c = (((x as f32 - orb_cx) / max_r).powi(2)
                + ((y as f32 - orb_cy) / max_r).powi(2))
            .sqrt();
            if r_c > outer_max_r {
                continue;
            }
            let px = orb_rgba.get_pixel(x, y);
            let dev = (f32::from(px[0]) - bg_r)
                .abs()
                .max((f32::from(px[1]) - bg_g).abs())
                .max((f32::from(px[2]) - bg_b).abs());
            // Outside the strict opaque core, ignore pixels indistinguishable from the panel background
            if r_c > core_radius && dev < 34.0 {
                continue;
            }

            let (hue, sat, val) = rgb_to_hsv(px[0], px[1], px[2]);

            if r_c <= core_radius {
                total_pixels += 1;
            }

            let mut ch = [px[0], px[1], px[2]];
            ch.sort_unstable();
            // 双通道同时接近 255 时存在明显 bloom 通道剪裁，大幅降低其对色相均值的影响
            let bloom_clipped = ch[2] >= 252 && ch[1] >= 246;
            // 脉冲闪动瞬间球心高亮低饱和泛粉/泛白（如红球闪动核心 RGB≈213,160,239, H≈280°），对其大幅降权
            let flash_core = peak_value >= 0.78 && val >= peak_value - 0.13 && sat < 0.42;

            if r_c <= core_radius && val >= 0.45 {
                bright_pixels += 1;
                let radial_w = (1.0 - r_c * 0.55).clamp(0.45, 1.0);
                let w_val = radial_w * val;
                sum_w += w_val;
                sum_s += sat * w_val;
                sum_v += val * w_val;
            }

            if val >= 0.45 && sat >= 0.30 && (r_c <= core_radius || dev >= 42.0) {
                sat_pixels += 1;
                let clip_w = if bloom_clipped {
                    0.12
                } else if flash_core && r_c < 0.32 {
                    0.18
                } else {
                    1.0
                };
                let halo_w = if r_c <= core_radius { 1.0 } else { 0.70 };
                let rad = hue.to_radians();
                let hw = halo_w * clip_w * sat * sat * val;
                hue_w += hw;
                hue_cos += rad.cos() * hw;
                hue_sin += rad.sin() * hw;
                let sector = ((hue / 60.0).floor() as usize).min(5);
                sector_counts[sector] += 1;
            }

            // 独立统计内环边缘光晕（仅在暗底或高背景色差区域，避开浅底/高饱和彩底半透明外缘污染）
            if !bg_is_light
                && r_c >= 0.36
                && r_c <= outer_max_r
                && val >= 0.38
                && sat >= 0.28
                && dev >= 48.0
            {
                let flare_pen = if bloom_clipped {
                    0.10
                } else if flash_core {
                    0.20
                } else {
                    1.0
                };
                let rad = hue.to_radians();
                let ohw = r_c.clamp(0.36, 0.85).powf(1.2) * sat.powf(2.5) * flare_pen;
                outer_hue_w += ohw;
                outer_hue_cos += rad.cos() * ohw;
                outer_hue_sin += rad.sin() * ohw;
            }
        }
    }

    let bright_ratio = if total_pixels > 0 {
        bright_pixels as f32 / total_pixels as f32
    } else {
        0.0
    };
    let mean_saturation = if sum_w > 0.0 { sum_s / sum_w } else { 0.0 };
    let mean_value = if sum_w > 0.0 { sum_v / sum_w } else { 0.0 };

    let circular_mean_deg = |c: f32, s: f32| -> f32 {
        let mut deg = s.atan2(c).to_degrees();
        if deg < 0.0 {
            deg += 360.0;
        }
        deg
    };

    let (all_hue_deg, hue_dispersion_deg) = if hue_w > 0.0 {
        let deg = circular_mean_deg(hue_cos, hue_sin);
        let r_bar = ((hue_cos / hue_w).powi(2) + (hue_sin / hue_w).powi(2))
            .sqrt()
            .clamp(0.0, 1.0);
        let circ_std = if r_bar >= 0.9999 {
            0.0
        } else {
            (-2.0 * r_bar.max(1e-4).ln()).sqrt().to_degrees()
        };
        (deg, circ_std)
    } else {
        (0.0, 0.0)
    };

    // 当外环存在充足的高饱和光晕信号时，优先采用外环主色相，彻底免疫球心闪动偏色
    let mean_hue_deg = if outer_hue_w > 1e-4 && outer_hue_w >= hue_w * 0.12 {
        circular_mean_deg(outer_hue_cos, outer_hue_sin)
    } else {
        all_hue_deg
    };

    let min_sector_px = (sat_pixels / 10).max(2);
    let distinct_hue_sectors = sector_counts
        .iter()
        .filter(|&&c| c >= min_sector_px)
        .count() as u8;

    let stats = OrbHsvStats {
        mean_hue_deg,
        mean_saturation,
        mean_value,
        peak_value,
        bright_ratio,
        hue_dispersion_deg,
        distinct_hue_sectors,
    };

    // 1. 低品质（黑球 / 暗紫球）
    if peak_value < 0.56 || bright_ratio < 0.06 {
        let conf = (1.0 - peak_value).clamp(0.55, 0.95);
        return OrbClassification {
            condition: CraftCondition::Poor,
            confidence: conf,
            stats,
        };
    }

    // 2. 最高品质（彩虹球）
    if distinct_hue_sectors >= 3 && hue_dispersion_deg >= 42.0 && sat_pixels >= 12 {
        let conf = (0.72 + (f32::from(distinct_hue_sectors) - 2.0) * 0.07).clamp(0.72, 0.97);
        return OrbClassification {
            condition: CraftCondition::Excellent,
            confidence: conf,
            stats,
        };
    }

    // 3. 通常（白球）
    let sat_ratio = if bright_pixels > 0 {
        sat_pixels as f32 / bright_pixels as f32
    } else {
        0.0
    };
    if mean_saturation < 0.23 || (mean_saturation < 0.27 && sat_ratio < 0.35) {
        let conf = (0.98 - mean_saturation * 1.1).clamp(0.74, 0.98);
        return OrbClassification {
            condition: CraftCondition::Normal,
            confidence: conf,
            stats,
        };
    }

    // 4. 其余彩色状态球按校准后外环主色相 H 分区
    let (condition, center_hue, half_width) = if !(18.0..322.0).contains(&mean_hue_deg) {
        let dist = circular_hue_distance(mean_hue_deg, 354.0);
        return OrbClassification {
            condition: CraftCondition::Good,
            confidence: hue_confidence(dist, 32.0, mean_saturation),
            stats,
        };
    } else if mean_hue_deg < 42.0 {
        (CraftCondition::GoodOmen, 30.0, 14.0)
    } else if mean_hue_deg < 78.0 {
        (CraftCondition::Centered, 58.0, 18.0)
    } else if mean_hue_deg < 160.0 {
        (CraftCondition::Pliant, 122.0, 42.0)
    } else if mean_hue_deg < 218.0 {
        // 实机实测「结实 (Sturdy)」为天蓝/青蓝球（外晕 205°..214°）
        (CraftCondition::Sturdy, 202.0, 24.0)
    } else if mean_hue_deg < 258.0 {
        // 「大进展 (Malleable)」为更深的钴蓝/靛蓝球
        (CraftCondition::Malleable, 236.0, 22.0)
    } else {
        (CraftCondition::Primed, 288.0, 34.0)
    };

    let dist = circular_hue_distance(mean_hue_deg, center_hue);
    OrbClassification {
        condition,
        confidence: hue_confidence(dist, half_width, mean_saturation),
        stats,
    }
}

/// 根据状态球 HSV 特征计算全部 11 种状态的连续软似然分数（`[0.0, 1.0]`）。
/// 相邻色相（如蓝系的 `Sturdy` / `Robust` / `Malleable`、暖色系的 `GoodOmen` / `Centered`）保留平滑重叠权重，
/// 其中 `Robust`（强韧）与 `Sturdy`（结实）共享天蓝球原型 `(202°, 28°)`，由联合分类器结合中文模板 ZNCC 精准消歧。
pub fn orb_condition_likelihoods(orb: &OrbClassification) -> [f32; 11] {
    let s = orb.stats;
    let mut scores = [0.02f32; 11];

    // 1. 低品质（暗球）
    let poor_score = if s.peak_value < 0.56 || s.bright_ratio < 0.06 {
        (1.0 - s.peak_value).clamp(0.70, 0.98)
    } else if s.peak_value < 0.68 {
        ((0.68 - s.peak_value) / 0.12 * 0.45).clamp(0.02, 0.45)
    } else {
        0.02
    };
    scores[condition_index(CraftCondition::Poor)] = poor_score;

    // 2. 最高品质（彩虹球）
    let exc_score = if s.distinct_hue_sectors >= 3 && s.hue_dispersion_deg >= 42.0 {
        (0.78 + (f32::from(s.distinct_hue_sectors) - 3.0) * 0.08).clamp(0.78, 0.98)
    } else if s.distinct_hue_sectors >= 2 && s.hue_dispersion_deg >= 30.0 {
        0.35
    } else {
        0.02
    };
    scores[condition_index(CraftCondition::Excellent)] = exc_score;

    // 3. 通常（低饱和白球）
    let normal_score = if s.peak_value >= 0.62 {
        if s.mean_saturation <= 0.22 {
            (0.96 - s.mean_saturation * 0.8).clamp(0.75, 0.96)
        } else if s.mean_saturation <= 0.36 {
            ((0.36 - s.mean_saturation) / 0.14 * 0.55).clamp(0.03, 0.55)
        } else {
            0.02
        }
    } else {
        0.03
    };
    scores[condition_index(CraftCondition::Normal)] = normal_score;

    // 4. 其余 8 种彩色状态球：饱和度因子 × 色相高斯核（`Robust` 与 `Sturdy` 共享天蓝球原型）
    let chromatic_gate = if s.peak_value < 0.52 || s.bright_ratio < 0.05 {
        0.08
    } else if exc_score >= 0.78 {
        0.22
    } else {
        ((s.mean_saturation - 0.16) / 0.24).clamp(0.05, 1.0)
    };

    let hue_protos: &[(CraftCondition, f32, f32)] = &[
        (CraftCondition::Good, 354.0, 26.0),
        (CraftCondition::GoodOmen, 30.0, 18.0),
        (CraftCondition::Centered, 58.0, 20.0),
        (CraftCondition::Pliant, 122.0, 34.0),
        (CraftCondition::Sturdy, 202.0, 28.0),
        (CraftCondition::Robust, 202.0, 28.0),
        (CraftCondition::Malleable, 232.0, 28.0),
        (CraftCondition::Primed, 288.0, 28.0),
    ];

    for &(cond, center, sigma) in hue_protos {
        let d = circular_hue_distance(s.mean_hue_deg, center);
        let gauss = (-0.5 * (d / sigma).powi(2)).exp();
        let sc = (chromatic_gate * (0.04 + 0.94 * gauss)).clamp(0.02, 0.98);
        scores[condition_index(cond)] = sc;
    }

    // 保证主分类胜出者在球色似然中不低于其置信度下界（`Robust` 与 `Sturdy` 同色，保持对称下界）
    let primary_idx = condition_index(orb.condition);
    scores[primary_idx] = scores[primary_idx].max(orb.confidence * 0.92);
    if orb.condition == CraftCondition::Sturdy {
        let robust_idx = condition_index(CraftCondition::Robust);
        scores[robust_idx] = scores[robust_idx].max(orb.confidence * 0.92);
    }
    scores
}

/// 分析 `condition_text` ROI 的字形结构（字符数、宽长比）并结合封闭词表中文模板匹配（ZNCC）。
/// 当本机无可用 CJK 字体时自动平滑降级为纯字数 + 宽长比分析。
pub fn analyze_condition_text(text_rgba: &RgbaImage) -> Option<ConditionTextAnalysis> {
    analyze_condition_text_inner(text_rgba, true, TextPolarity::AutoBlind)
}

/// 同 [`analyze_condition_text`]，允许传入可选 L1 1-bit 极性位 [`TextPolarity`]。
pub fn analyze_condition_text_with_polarity(
    text_rgba: &RgbaImage,
    polarity: TextPolarity,
) -> Option<ConditionTextAnalysis> {
    analyze_condition_text_inner(text_rgba, true, polarity)
}

/// 无 CJK 字体模板降级路径（供单元测试显式验证无系统字体时的鲁棒性）
pub fn analyze_condition_text_without_templates(
    text_rgba: &RgbaImage,
) -> Option<ConditionTextAnalysis> {
    analyze_condition_text_inner(text_rgba, false, TextPolarity::AutoBlind)
}

fn analyze_condition_text_inner(
    text_rgba: &RgbaImage,
    enable_templates: bool,
    polarity: TextPolarity,
) -> Option<ConditionTextAnalysis> {
    let (w, h) = text_rgba.dimensions();
    if w < 12 || h < 8 {
        return None;
    }
    let w_usize = w as usize;
    let h_usize = h as usize;

    // 1. L1 2D 局部中值去底（统一支持全部 8 套主题与半透明透底）：
    //    注意特殊状态文字（`UIColor[527] = (255, 174, 0)` 暖金 + `UIColor[54] = (142, 106, 12)` 棕描边）
    //    在深底上亮度高于底色，而在浅底上 B 通道远低于底色——`extract_panel_text_foreground`
    //    在多通道上同时捕获两种极性！
    let fg = extract_panel_text_foreground(text_rgba, PanelBgMode::LocalMedian2D, polarity)?;
    if fg.peak < 42.0 {
        return None;
    }
    let base_sig = &fg.data;
    let peak_base = fg.peak;

    // 2b. 5×5 局部均值光晕抑制（剥离 FF14 金字外发光晕，同时完整保留干净锐利笔画核心）
    let mut sharp_sig = vec![0.0f32; w_usize * h_usize];
    let mut peak_sharp = 0.0f32;
    for y in 0..h_usize {
        let y_lo = y.saturating_sub(2);
        let y_hi = (y + 2).min(h_usize - 1);
        for x in 0..w_usize {
            let x_lo = x.saturating_sub(2);
            let x_hi = (x + 2).min(w_usize - 1);
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for ny in y_lo..=y_hi {
                let row = ny * w_usize;
                for nx in x_lo..=x_hi {
                    sum += base_sig[row + nx];
                    cnt += 1;
                }
            }
            let mean = sum / cnt.max(1) as f32;
            let idx = y * w_usize + x;
            let v = (base_sig[idx] - 0.55 * mean).max(0.0);
            sharp_sig[idx] = v;
            if v > peak_sharp {
                peak_sharp = v;
            }
        }
    }

    let (sig, peak_sig, use_sharp) = if peak_sharp >= 18.0 {
        (&sharp_sig, peak_sharp, true)
    } else {
        (base_sig, peak_base, false)
    };

    // 3. 自适应二值化并提取水平主文字行（过滤边缘零星噪点与外发光晕）
    let thr = if use_sharp {
        (peak_sig * 0.38).max(16.0)
    } else {
        (peak_sig * 0.34).max(38.0)
    };
    let mut row_counts = vec![0usize; h_usize];
    for y in 0..h_usize {
        let mut cnt = 0usize;
        for x in 0..w_usize {
            if sig[y * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        row_counts[y] = cnt;
    }

    // 找出像素最密集的主文字水平带
    let (band_y0, band_y1) = find_dominant_row_band(&row_counts)?;
    let band_h = (band_y1 - band_y0 + 1) as f32;
    if band_h < 6.0 {
        return None;
    }

    // 计算主文字带内的竖向列投影
    let mut col_counts = vec![0usize; w_usize];
    for x in 0..w_usize {
        let mut cnt = 0usize;
        for y in band_y0..=band_y1 {
            if sig[y * w_usize + x] >= thr {
                cnt += 1;
            }
        }
        col_counts[x] = cnt;
    }

    // 找出有效文字列的紧致水平边界（忽略孤立单列单像素噪点）
    let (min_x, max_x) = find_text_horizontal_bounds(&col_counts, band_h)?;

    // 在有效水平范围内再次紧致裁剪垂直边界（排除右侧杂点造成的上下留白）
    let mut best_y0 = band_y1;
    let mut best_y1 = band_y0;
    for y in band_y0..=band_y1 {
        for x in min_x..=max_x {
            if sig[y * w_usize + x] >= thr {
                best_y0 = best_y0.min(y);
                best_y1 = best_y1.max(y);
            }
        }
    }
    if best_y0 > best_y1 {
        return None;
    }

    let line_h = (best_y1 - best_y0 + 1) as f32;
    let bbox_w = (max_x - min_x + 1) as u32;
    let bbox_h = (best_y1 - best_y0 + 1) as u32;
    if bbox_w < 8 || bbox_h < 6 {
        return None;
    }

    // 提取紧致文字核心像素的平均本色（检测 FF14 高亮状态暖金色特征）
    let mut fg_r_sum = 0.0f32;
    let mut fg_g_sum = 0.0f32;
    let mut fg_b_sum = 0.0f32;
    let mut fg_cnt = 0.0f32;
    let core_thr = peak_sig * 0.50;
    for y in best_y0..=best_y1 {
        for x in min_x..=max_x {
            if sig[y * w_usize + x] >= core_thr {
                let px = text_rgba.get_pixel(x as u32, y as u32);
                fg_r_sum += f32::from(px[0]);
                fg_g_sum += f32::from(px[1]);
                fg_b_sum += f32::from(px[2]);
                fg_cnt += 1.0;
            }
        }
    }
    let text_is_warm_gold = if fg_cnt >= 6.0 {
        let mr = (fg_r_sum / fg_cnt).round().clamp(0.0, 255.0) as u8;
        let mg = (fg_g_sum / fg_cnt).round().clamp(0.0, 255.0) as u8;
        let mb = (fg_b_sum / fg_cnt).round().clamp(0.0, 255.0) as u8;
        let (th, ts, tv) = rgb_to_hsv(mr, mg, mb);
        // Remove absolute `tv >= 0.60` dark-theme threshold: special condition gold/amber
        // stays strongly saturated (`S >= 0.52`, `H ∈ [20°..62°]`) across both dark and light themes.
        (20.0..=62.0).contains(&th) && ts >= 0.52 && tv >= 0.35
    } else {
        false
    };

    let aspect_ratio = bbox_w as f32 / bbox_h as f32;

    // 4. 统计中文字符块数量（合并同字左右偏旁微缝，切分异常宽粘连块）
    let block_count = count_cjk_glyph_blocks(&col_counts[min_x..=max_x], line_h);

    // 结合宽高比与字块数得到稳健字数估计（FF14 中文状态均为 2 / 3 / 4 字）
    let ratio_est = estimate_chars_from_aspect(aspect_ratio);
    let (estimated_char_count, char_count_confidence) = if block_count == ratio_est {
        (ratio_est, 0.94)
    } else if (i16::from(block_count) - i16::from(ratio_est)).abs() == 1 {
        // 若宽高比明显落在某档中心区间内，优先信任物理宽高比（避免左右偏旁极宽拆分干扰）
        let dist_to_ratio_center = (aspect_ratio - f32::from(ratio_est) * 1.02).abs();
        if dist_to_ratio_center <= 0.30 {
            (ratio_est, 0.84)
        } else {
            (block_count.clamp(1, 5), 0.72)
        }
    } else {
        (ratio_est, 0.76)
    };

    // 5. 封闭词表中文模板归一化互相关（ZNCC）
    let mut top_candidate = None;
    let mut second_candidate = None;
    let mut condition_template_scores = [0.0f32; 11];
    let mut used_template_matching = false;

    if enable_templates && let Some(bank) = get_template_bank() {
        used_template_matching = true;
        // 构造紧致包围盒归一化灰度图 [0..1]（剥离底噪与光晕残留）
        let bw = bbox_w as usize;
        let bh = bbox_h as usize;
        let mut crop_gray = vec![0.0f32; bw * bh];
        let floor_frac = 0.18f32;
        for dy in 0..bh {
            for dx in 0..bw {
                let v = sig[(best_y0 + dy) * w_usize + (min_x + dx)] / peak_sig;
                crop_gray[dy * bw + dx] = if v > floor_frac {
                    ((v - floor_frac) / (1.0 - floor_frac)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
        }

        // 预采样 2 / 3 / 4 字对应的标准模板网格，每帧仅做 3 次轻量双线性重采样
        let mut resampled: [Option<Vec<f32>>; 5] = [None, None, None, None, None];
        let mut scored: Vec<(CraftCondition, &'static str, f32)> =
            Vec::with_capacity(bank.templates.len());

        for tmpl in &bank.templates {
            let cc = tmpl.char_count as usize;
            // 若物理宽长比与该模板字数差距过大（> 1.35 字），跳过避免拉伸伪高分
            let expected_ar = f32::from(tmpl.char_count) * 1.02;
            if (aspect_ratio - expected_ar).abs() > 1.35 {
                continue;
            }
            let obs_vec = resampled[cc].get_or_insert_with(|| {
                resample_bilinear(&crop_gray, bw, bh, tmpl.width, tmpl.height)
            });
            let raw_zncc = best_shift_zncc(obs_vec, &tmpl.norm_pixels, tmpl.width, tmpl.height);
            // 温和的宽长比一致性惩罚，防止 2 字强行拉伸匹配 3 字模板
            let ar_diff = (aspect_ratio - expected_ar).abs();
            let ar_penalty = if ar_diff > 0.55 {
                (ar_diff - 0.55) * 0.25
            } else {
                0.0
            };
            let adj_score = (raw_zncc - ar_penalty).clamp(-1.0, 1.0);
            scored.push((tmpl.condition, tmpl.label, adj_score));

            let idx = condition_index(tmpl.condition);
            if adj_score > condition_template_scores[idx] {
                condition_template_scores[idx] = adj_score;
            }
        }

        scored.sort_by(|a, b| b.2.total_cmp(&a.2));
        if let Some(&(cond, label, score)) = scored.first() {
            top_candidate = Some(ConditionTextCandidate {
                condition: cond,
                label: label.to_string(),
                score,
            });
        }
        if let Some(&(cond, label, score)) = scored.get(1) {
            second_candidate = Some(ConditionTextCandidate {
                condition: cond,
                label: label.to_string(),
                score,
            });
        }
    }

    Some(ConditionTextAnalysis {
        estimated_char_count,
        block_count,
        aspect_ratio,
        bbox_size: (bbox_w, bbox_h),
        char_count_confidence,
        top_candidate,
        second_candidate,
        used_template_matching,
        condition_template_scores,
        text_is_warm_gold,
    })
}

/// 根据可选 `ConditionsFlag` 构建 11 态合法可观测掩码（`None` 或 `Some(0)` 表示全部放行）。
///
/// 关键游戏规则：若 `bit 10 (Robust)` 置位，即便 `bit 5 (Sturdy)` 未置位（如 `1363`/`1491`），
/// `Sturdy` 仍作为 `Robust` 的下一回合确定性后继合法可观测，由 [`CraftCondition::is_observable_under_flag`] 保证。
pub fn observable_condition_mask(conditions_flag: Option<u16>) -> [bool; 11] {
    let Some(flag) = conditions_flag.filter(|&f| f != 0) else {
        return [true; 11];
    };
    let mut mask = [false; 11];
    let mut any = false;
    for (idx, &cond) in ALL_CONDITIONS.iter().enumerate() {
        if cond.is_observable_under_flag(flag) {
            mask[idx] = true;
            any = true;
        }
    }
    if !any {
        return [true; 11];
    }
    mask
}

/// 联合分类器：融合 `condition_orb` HSV + `condition_text` 视觉特征（字数/宽长比 + 封闭词表中文模板 ZNCC）
/// + 可选外部 `ConditionTextHint`，输出全部 11 种 FF14 可观测状态的高置信识别结果。
pub fn classify_condition_joint(
    orb_rgba: &RgbaImage,
    text_rgba: Option<&RgbaImage>,
    text_hint: Option<&ConditionTextHint>,
) -> ConditionClassification {
    classify_condition_joint_with_flag(orb_rgba, text_rgba, text_hint, None)
}

/// 支持可选配方 `ConditionsFlag` 候选掩码过滤的联合分类器。
pub fn classify_condition_joint_with_flag(
    orb_rgba: &RgbaImage,
    text_rgba: Option<&RgbaImage>,
    text_hint: Option<&ConditionTextHint>,
    conditions_flag: Option<u16>,
) -> ConditionClassification {
    classify_condition_joint_with_flag_and_polarity(
        orb_rgba,
        text_rgba,
        text_hint,
        conditions_flag,
        TextPolarity::AutoBlind,
    )
}

/// 支持可选配方 `ConditionsFlag` 与 L1 极性提示 [`TextPolarity`] 的全 8 主题联合分类器。
pub fn classify_condition_joint_with_flag_and_polarity(
    orb_rgba: &RgbaImage,
    text_rgba: Option<&RgbaImage>,
    text_hint: Option<&ConditionTextHint>,
    conditions_flag: Option<u16>,
    polarity: TextPolarity,
) -> ConditionClassification {
    let orb = classify_condition_orb(orb_rgba);
    let text = text_rgba.and_then(|t| analyze_condition_text_with_polarity(t, polarity));
    fuse_condition_signals_with_flag(orb, text, text_hint, conditions_flag)
}

/// 融合已提取的状态球分类、文字视觉分析与可选外部文本提示（便于离线与无字体降级测试直接调用）
pub fn fuse_condition_signals(
    orb: OrbClassification,
    text: Option<ConditionTextAnalysis>,
    text_hint: Option<&ConditionTextHint>,
) -> ConditionClassification {
    fuse_condition_signals_with_flag(orb, text, text_hint, None)
}

/// 支持可选配方 `ConditionsFlag` 候选掩码过滤的信号融合函数。
pub fn fuse_condition_signals_with_flag(
    orb: OrbClassification,
    text: Option<ConditionTextAnalysis>,
    text_hint: Option<&ConditionTextHint>,
    conditions_flag: Option<u16>,
) -> ConditionClassification {
    let allowed = observable_condition_mask(conditions_flag);
    let orb_scores = orb_condition_likelihoods(&orb);

    let Some(ref text_analysis) = text else {
        let (raw_cond, raw_conf) = verify_condition_with_text(orb, text_hint);
        if allowed[condition_index(raw_cond)] {
            return ConditionClassification {
                condition: raw_cond,
                confidence: raw_conf,
                orb,
                text: None,
            };
        }
        // 若无文字时球主判不在当前配方合法候选集内，则从合法候选中取球似然（+提示）最高者
        let mut best_idx = None;
        let mut best_score = f32::NEG_INFINITY;
        for (idx, &cond) in ALL_CONDITIONS.iter().enumerate() {
            if !allowed[idx] {
                continue;
            }
            let mut sc = orb_scores[idx];
            if let Some(hint) = text_hint
                && hint.parsed == Some(cond)
            {
                sc += hint.confidence * 0.45;
            }
            if sc > best_score {
                best_score = sc;
                best_idx = Some(idx);
            }
        }
        let cond = best_idx.map_or(raw_cond, |i| ALL_CONDITIONS[i]);
        let conf = best_score.clamp(0.45, 0.95);
        return ConditionClassification {
            condition: cond,
            confidence: conf,
            orb,
            text: None,
        };
    };

    let len_scores = char_count_likelihoods(text_analysis);

    // 判断模板匹配置信度：
    // 仅在合法候选集内找 Top-1 与“球色未排除的合理竞争者”（orb_scores[j] >= 0.12 或为球主判）计算有效边际，
    // 防止共用“品质”二字的「高品质」vs「低品质」在亮球场景下或被配方掩码排除的候选误拉低边际。
    let orb_primary_idx = condition_index(orb.condition);
    let mut best_allowed_tmpl: Option<(usize, f32)> = None;
    let mut second_allowed_tmpl = 0.0f32;
    if text_analysis.used_template_matching {
        for (idx, &sc) in text_analysis.condition_template_scores.iter().enumerate() {
            if !allowed[idx] {
                continue;
            }
            match best_allowed_tmpl {
                None => best_allowed_tmpl = Some((idx, sc)),
                Some((_bi, bsc)) if sc > bsc => {
                    second_allowed_tmpl = bsc;
                    best_allowed_tmpl = Some((idx, sc));
                }
                Some((bi, _)) if idx != bi && sc > second_allowed_tmpl => {
                    second_allowed_tmpl = sc;
                }
                _ => {}
            }
        }
    }
    let top_tmpl_score = best_allowed_tmpl.map(|(_, s)| s).unwrap_or(0.0);
    let effective_tmpl_margin = if let Some((top_idx, top_score)) = best_allowed_tmpl {
        let mut best_rival: Option<f32> = None;
        for (j, &sc) in text_analysis.condition_template_scores.iter().enumerate() {
            if j == top_idx || !allowed[j] {
                continue;
            }
            if orb_scores[j] >= 0.12 || j == orb_primary_idx {
                best_rival = Some(best_rival.map_or(sc, |b| b.max(sc)));
            }
        }
        let rival = best_rival.unwrap_or(second_allowed_tmpl);
        (top_score - rival).max(0.0)
    } else {
        0.0
    };
    let has_strong_tmpl = text_analysis.used_template_matching && top_tmpl_score >= 0.35;

    let mut combined = [0.0f32; 11];
    for (idx, &cond) in ALL_CONDITIONS.iter().enumerate() {
        if !allowed[idx] {
            combined[idx] = -1.0;
            continue;
        }
        let o = orb_scores[idx];
        let l = len_scores[idx];

        let mut score = if has_strong_tmpl {
            let raw_t = text_analysis.condition_template_scores[idx];
            // 将 ZNCC 映射到 [0.02, 1.0]
            let t = ((raw_t - 0.10) / 0.72).clamp(0.02, 1.0);
            // 球色 × 字数结构门控 + 中文封闭词表模板 ZNCC：
            // 当中文模板高度确信且显著领先于球色候选（如「高品质」压倒闪动误判的「长持续」，
            // 或「强韧」与「结实」共享天蓝球但 ZNCC 边际显著领先），由中文词表主导决策。
            let orb_len = o * (0.28 + 0.72 * l);
            let tmpl_w = if top_tmpl_score >= 0.52 && effective_tmpl_margin >= 0.08 {
                0.65
            } else if top_tmpl_score >= 0.42 && effective_tmpl_margin >= 0.06 {
                0.56
            } else {
                0.42
            };
            (1.0 - tmpl_w) * orb_len + tmpl_w * t * (0.35 + 0.65 * l)
        } else {
            // 无系统 CJK 字体时的平滑降级路径：球色软似然 × 字数/宽长比结构似然
            o * (0.18 + 0.82 * l)
        };

        // 暖金色高亮状态文字（如「高品质」等）与中性白字「通常」/暗淡「低品质」的温和先验区分
        if text_analysis.text_is_warm_gold
            && matches!(cond, CraftCondition::Normal | CraftCondition::Poor)
        {
            score *= 0.72;
        }

        // 外部显式文本提示（如单元测试或外部 OCR 注入）
        if let Some(hint) = text_hint
            && let Some(hint_cond) = hint.parsed
            && hint_cond == cond
        {
            score += hint.confidence * 0.45;
        }
        combined[idx] = score;
    }

    let mut best_idx = allowed.iter().position(|&ok| ok).unwrap_or(0);
    let mut second_score = 0.0f32;
    for (i, &sc) in combined.iter().enumerate() {
        if !allowed[i] {
            continue;
        }
        if sc > combined[best_idx] {
            second_score = combined[best_idx].max(0.0);
            best_idx = i;
        } else if i != best_idx && sc > second_score {
            second_score = sc;
        }
    }

    let best_cond = ALL_CONDITIONS[best_idx];
    let best_score = combined[best_idx].max(0.0);
    let margin = (best_score - second_score).max(0.0);
    let mut conf = (0.55 + best_score * 0.30 + margin * 0.45).clamp(0.45, 0.99);
    let orb_matches = best_cond == orb.condition
        || (best_cond == CraftCondition::Robust && orb.condition == CraftCondition::Sturdy);
    if orb_matches && len_scores[best_idx] >= 0.85 {
        conf = (conf + 0.05).clamp(0.45, 0.99);
    }

    ConditionClassification {
        condition: best_cond,
        confidence: conf,
        orb,
        text,
    }
}

/// 根据 `condition_text` 观测到的字数与物理宽长比，计算 11 种状态的字长结构兼容性（`[0.03, 1.0]`）
fn char_count_likelihoods(text: &ConditionTextAnalysis) -> [f32; 11] {
    let mut out = [0.05f32; 11];
    let est = text.estimated_char_count;
    let ar = text.aspect_ratio;
    let conf = text.char_count_confidence;

    for (idx, &cond) in ALL_CONDITIONS.iter().enumerate() {
        // 允许的合法中文字符数（`GoodOmen` 同时支持 2 字「良兆」与 3 字「好兆头」）
        let allowed: &[u8] = match cond {
            CraftCondition::Normal
            | CraftCondition::Centered
            | CraftCondition::Sturdy
            | CraftCondition::Robust
            | CraftCondition::Pliant => &[2],
            CraftCondition::GoodOmen => &[2, 3],
            CraftCondition::Good
            | CraftCondition::Poor
            | CraftCondition::Malleable
            | CraftCondition::Primed => &[3],
            CraftCondition::Excellent => &[4],
        };

        let mut best_compat = 0.03f32;
        for &target in allowed {
            let diff = (i16::from(est) - i16::from(target)).abs();
            let ar_dist = (ar - f32::from(target) * 1.02).abs();
            let ar_gauss = (-0.5 * (ar_dist / 0.42).powi(2)).exp();
            let count_factor = match diff {
                0 => 1.0,
                1 => (0.22 * (1.0 - conf * 0.55)).max(0.08),
                _ => 0.03,
            };
            let compat = (count_factor * (0.40 + 0.60 * ar_gauss)).clamp(0.03, 1.0);
            if compat > best_compat {
                best_compat = compat;
            }
        }
        out[idx] = best_compat;
    }
    out
}

/// 融合状态球 HSV 分类与可选 `condition_text` OCR 提示（双校验接口）
pub fn verify_condition_with_text(
    orb: OrbClassification,
    text_hint: Option<&ConditionTextHint>,
) -> (CraftCondition, f32) {
    let Some(hint) = text_hint else {
        return (orb.condition, orb.confidence);
    };
    let Some(text_cond) = hint.parsed else {
        return (orb.condition, orb.confidence);
    };

    if text_cond == orb.condition {
        let fused = (orb.confidence.max(hint.confidence) + 0.08).clamp(0.0, 0.99);
        (orb.condition, fused)
    } else if hint.confidence >= orb.confidence + 0.15 {
        (text_cond, hint.confidence * 0.92)
    } else {
        (orb.condition, (orb.confidence * 0.82).clamp(0.35, 0.95))
    }
}

fn hue_confidence(dist_deg: f32, half_width: f32, mean_sat: f32) -> f32 {
    let hue_score = (1.0 - (dist_deg / (half_width * 1.4)).min(1.0)) * 0.30;
    let sat_score = (mean_sat * 0.55).min(0.30);
    (0.45 + hue_score + sat_score).clamp(0.50, 0.97)
}

fn circular_hue_distance(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % 360.0;
    if d > 180.0 { 360.0 - d } else { d }
}

/// 将 8-bit RGB 转为 HSV（`H ∈ [0, 360)`, `S ∈ [0, 1]`, `V ∈ [0, 1]`）
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = f32::from(r) / 255.0;
    let gf = f32::from(g) / 255.0;
    let bf = f32::from(b) / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let h = if delta < 1e-6 {
        0.0
    } else if (max - rf).abs() < 1e-6 {
        60.0 * (((gf - bf) / delta) % 6.0)
    } else if (max - gf).abs() < 1e-6 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };
    let h = if h < 0.0 { h + 360.0 } else { h };
    let s = if max > 1e-6 { delta / max } else { 0.0 };
    (h, s, max)
}

// ═══════════════════════════════════════════════════════════
// 文字行检测、字块计数与封闭词表 CJK 模板库（进程内 OnceLock 单次初始化）
// ═══════════════════════════════════════════════════════════

fn find_dominant_row_band(row_counts: &[usize]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None; // (total_px, y0, y1)
    let mut y = 0usize;
    while y < row_counts.len() {
        if row_counts[y] >= 2 {
            let start = y;
            let mut sum = 0usize;
            while y < row_counts.len() && row_counts[y] >= 2 {
                sum += row_counts[y];
                y += 1;
            }
            let end = y - 1;
            let span = end - start + 1;
            if span >= 5 {
                let replace = match best {
                    None => true,
                    Some((best_sum, _, _)) => sum > best_sum,
                };
                if replace {
                    best = Some((sum, start, end));
                }
            }
        } else {
            y += 1;
        }
    }
    best.map(|(_, y0, y1)| (y0, y1))
}

fn find_text_horizontal_bounds(col_counts: &[usize], line_h: f32) -> Option<(usize, usize)> {
    // 提取水平连续非空列段，丢弃孤立 1px 噪点
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut x = 0usize;
    while x < col_counts.len() {
        if col_counts[x] > 0 {
            let start = x;
            let mut sum = 0usize;
            while x < col_counts.len() && col_counts[x] > 0 {
                sum += col_counts[x];
                x += 1;
            }
            let end = x - 1;
            let rw = end - start + 1;
            if rw >= 2 || sum >= 3 {
                runs.push((start, end, sum));
            }
        } else {
            x += 1;
        }
    }
    if runs.is_empty() {
        return None;
    }

    // FF14 状态文字靠左紧贴状态球排列，去除右侧远离主串的无关边框/杂点
    let max_inter_gap = (line_h * 0.85).ceil() as usize;
    let first_start = runs[0].0;
    let mut last_end = runs[0].1;
    for &(rs, re, _) in runs.iter().skip(1) {
        if rs.saturating_sub(last_end) <= max_inter_gap {
            last_end = re;
        } else {
            break;
        }
    }
    Some((first_start, last_end))
}

fn count_cjk_glyph_blocks(col_counts: &[usize], line_h: f32) -> u8 {
    if col_counts.is_empty() || line_h < 4.0 {
        return 0;
    }

    // 1. 提取原始非空列段
    let mut segments: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < col_counts.len() {
        if col_counts[i] > 0 {
            let s = i;
            while i < col_counts.len() && col_counts[i] > 0 {
                i += 1;
            }
            segments.push((s, i - 1));
        } else {
            i += 1;
        }
    }
    if segments.is_empty() {
        return 0;
    }

    // 2. 合并同一汉字内部偏旁造成的 1~2px 微缝（合并后总宽不超过单个汉字上限 1.15*line_h）
    let max_char_w = (line_h * 1.16).round() as usize;
    let max_radical_gap = ((line_h * 0.16).round() as usize).max(1);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(segments.len());
    for seg in segments {
        if let Some(last) = merged.last_mut() {
            let gap = seg.0.saturating_sub(last.1 + 1);
            let combined_w = seg.1 - last.0 + 1;
            if gap <= max_radical_gap && combined_w <= max_char_w {
                last.1 = seg.1;
                continue;
            }
        }
        merged.push(seg);
    }

    // 3. 若相邻汉字因粗体/缩放轻微粘连（单段宽度 > 1.55*line_h），按比例拆分为多字
    let mut total_blocks = 0usize;
    for (s, e) in merged {
        let seg_w = (e - s + 1) as f32;
        if seg_w > line_h * 1.55 {
            total_blocks += (seg_w / (line_h * 1.02)).round().max(2.0) as usize;
        } else if seg_w >= line_h * 0.35 {
            total_blocks += 1;
        }
    }
    total_blocks.clamp(1, 6) as u8
}

fn estimate_chars_from_aspect(aspect_ratio: f32) -> u8 {
    // FF14 实测：2 字 ≈ 1.95..2.05，3 字 ≈ 2.95..3.15，4 字 ≈ 4.00..4.25
    if aspect_ratio < 2.52 {
        2
    } else if aspect_ratio < 3.58 {
        3
    } else {
        4
    }
}

struct ConditionTemplate {
    condition: CraftCondition,
    label: &'static str,
    char_count: u8,
    width: usize,
    height: usize,
    /// 已做零均值单位 L2 范数归一化的灰度模板
    norm_pixels: Vec<f32>,
}

struct TemplateBank {
    templates: Vec<ConditionTemplate>,
}

static TEMPLATE_BANK: FontGenCache<TemplateBank> = FontGenCache::new();

fn get_template_bank() -> Option<Arc<TemplateBank>> {
    TEMPLATE_BANK.get_or_build(build_template_bank)
}

fn build_template_bank(font: &dyn BitmapTextFont) -> Option<TemplateBank> {
    let mut templates = Vec::with_capacity(CONDITION_VOCAB.len());
    for entry in CONDITION_VOCAB {
        if let Some(t) = rasterize_label_template(font, *entry) {
            templates.push(t);
        }
    }
    if templates.len() >= 11 {
        Some(TemplateBank { templates })
    } else {
        None
    }
}

fn rasterize_label_template(
    font: &dyn BitmapTextFont,
    entry: VocabEntry,
) -> Option<ConditionTemplate> {
    // 统一归一化到 `(char_count * 16, 16)` 模板网格，保证单帧匹配 < 0.15ms
    let target_h = 16usize;
    let target_w = usize::from(entry.char_count) * 16;
    let norm_pixels = rasterize_text_template(font, entry.label, target_w, target_h)?;

    Some(ConditionTemplate {
        condition: entry.condition,
        label: entry.label,
        char_count: entry.char_count,
        width: target_w,
        height: target_h,
        norm_pixels,
    })
}
