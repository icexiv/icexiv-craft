use std::sync::Arc;

use craft_sim::CraftCondition;
use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::primitives::TextPolarity;
use crate::text_match::{
    BitmapTextFont, FontGenCache, TextTemplate, best_shift_zncc, resample_bilinear,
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

/// 封闭词表 `ChnAXIS` 状态文字匹配的最低 ZNCC 门槛（低于此值严格 fail-closed 返回 `None`）
pub const MIN_CONDITION_TEXT_ZNCC: f32 = 0.45;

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
}

const CONDITION_VOCAB: &[VocabEntry] = &[
    VocabEntry {
        condition: CraftCondition::Normal,
        label: "通常",
    },
    VocabEntry {
        condition: CraftCondition::Centered,
        label: "安定",
    },
    VocabEntry {
        condition: CraftCondition::Sturdy,
        label: "结实",
    },
    VocabEntry {
        condition: CraftCondition::Robust,
        label: "强韧",
    },
    VocabEntry {
        condition: CraftCondition::Pliant,
        label: "高效",
    },
    VocabEntry {
        condition: CraftCondition::GoodOmen,
        label: "良兆",
    },
    VocabEntry {
        condition: CraftCondition::GoodOmen,
        label: "好兆头",
    },
    VocabEntry {
        condition: CraftCondition::Good,
        label: "高品质",
    },
    VocabEntry {
        condition: CraftCondition::Poor,
        label: "低品质",
    },
    VocabEntry {
        condition: CraftCondition::Malleable,
        label: "大进展",
    },
    VocabEntry {
        condition: CraftCondition::Primed,
        label: "长持续",
    },
    VocabEntry {
        condition: CraftCondition::Excellent,
        label: "最高品质",
    },
];

/// `condition_text` 封闭词表模板匹配单条候选
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionTextCandidate {
    pub condition: CraftCondition,
    pub label: String,
    /// 零均值归一化互相关（ZNCC，`[-1.0, 1.0]`，越大越匹配）
    pub score: f32,
}

/// `condition_text` ROI 纯原生 `ChnAXIS` 封闭词表匹配分析结果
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
    /// 封闭词表中文模板匹配 Top-1 候选
    pub top_candidate: ConditionTextCandidate,
    /// 封闭词表中文模板匹配 Top-2 候选
    pub second_candidate: Option<ConditionTextCandidate>,
    /// 按 `ALL_CONDITIONS` 顺序存储的各状态最佳模板 ZNCC 分数
    #[serde(skip)]
    pub condition_template_scores: [f32; 11],
}

/// 纯原生 `ChnAXIS` 状态文字封闭词表分类结果
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionClassification {
    pub condition: CraftCondition,
    pub confidence: f32,
    pub text: Option<ConditionTextAnalysis>,
}

impl ConditionClassification {
    /// 供 UI / 诊断日志使用的单行紧凑摘要，例如：
    /// `字形 ~2字(w/h=2.00) 模板=结实(0.84) 次选=强韧(0.41)`
    pub fn diagnostic_summary(&self) -> String {
        match &self.text {
            Some(t) => match &t.second_candidate {
                Some(sec) => format!(
                    "字形 ~{}字(w/h={:.2}) 模板={}({:.2}) 次选={}({:.2})",
                    t.estimated_char_count,
                    t.aspect_ratio,
                    t.top_candidate.label,
                    t.top_candidate.score,
                    sec.label,
                    sec.score
                ),
                None => format!(
                    "字形 ~{}字(w/h={:.2}) 模板={}({:.2})",
                    t.estimated_char_count,
                    t.aspect_ratio,
                    t.top_candidate.label,
                    t.top_candidate.score
                ),
            },
            None => format!("外部提示={}", self.condition.name_cn()),
        }
    }
}

/// 可选的状态文字外部提示输入（由外部文字识别或测试注入）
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

/// 单侧描边剥离前景通道（共享同一次 2D 局部中值去底，零额外背景估计开销）：
/// - `LightOnDark`：浅字/高亮字在深底（自动抑制深色描边）
/// - `DarkOnLight`：深字在浅底（自动抑制浅色描边）
/// - `BrightChromaCore`：高色度亮芯描边字（如浅底/经典蓝底上的高亮金字配深棕描边，剥离暗描边不黏连笔画）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForegroundChannel {
    LightOnDark,
    DarkOnLight,
    BrightChromaCore,
}

/// 使用本机原生 `ChnAXIS` 字库对 `condition_text` ROI 执行封闭词表模板匹配（ZNCC）。
/// 无可用原生字库或未检出有效文字前景时严格 fail-closed 返回 `None`。
pub fn analyze_condition_text(text_rgba: &RgbaImage) -> Option<ConditionTextAnalysis> {
    analyze_condition_text_with_polarity(text_rgba, TextPolarity::AutoBlind)
}

/// 同 [`analyze_condition_text`]，允许传入可选 L1 1-bit 极性位 [`TextPolarity`]。
pub fn analyze_condition_text_with_polarity(
    text_rgba: &RgbaImage,
    polarity: TextPolarity,
) -> Option<ConditionTextAnalysis> {
    // 严格 fail-closed：未激活原生 ChnAXIS 字库时直接返回 None，不靠颜色/字数猜测
    let bank = get_template_bank()?;

    let (w, h) = text_rgba.dimensions();
    if w < 12 || h < 8 {
        return None;
    }
    let w_usize = w as usize;
    let h_usize = h as usize;

    // 1. 按列局部上下边缘带估计面板底色（支持全 8 主题与半透明 3D 透底，且免疫 100% 缩放密集汉字+描边劫持中值）
    let col_bg = compute_condition_col_bg(text_rgba);

    // 2. 依据极性提示选择物理单侧前景通道（绝不用双边 abs 把字体 core 与 2px 描边混成实心块）：
    //    - LightOnDark：先测 LightOnDark，再测 BrightChromaCore（剥离经典蓝/深底上的棕描边）
    //    - DarkOnLight：测 DarkOnLight（深字白边）与 BrightChromaCore（浅底高色度字深棕边）
    //    - AutoBlind：三通道均测试，取封闭词表 ZNCC 最高者
    let channels: &[ForegroundChannel] = match polarity {
        TextPolarity::LightOnDark => &[
            ForegroundChannel::LightOnDark,
            ForegroundChannel::BrightChromaCore,
        ],
        TextPolarity::DarkOnLight => &[
            ForegroundChannel::DarkOnLight,
            ForegroundChannel::BrightChromaCore,
        ],
        TextPolarity::AutoBlind => &[
            ForegroundChannel::LightOnDark,
            ForegroundChannel::DarkOnLight,
            ForegroundChannel::BrightChromaCore,
        ],
    };

    let mut sig = vec![0.0f32; w_usize * h_usize];
    let mut best: Option<(f32, ConditionTextAnalysis)> = None;

    for &ch in channels {
        let peak = fill_channel_signal(text_rgba, &col_bg, ch, &mut sig);
        if peak < 40.0 {
            continue;
        }
        if let Some(cand) = score_signal_against_bank(&sig, w_usize, h_usize, peak, &bank) {
            // 结合 Top-1 ZNCC 与 Top-1/Top-2 区分边际挑选最锐利的前景通道，
            // 避免描边黏连通道把所有同字数模板都拉成相近中等分而压过真正清晰去描边的通道。
            let top = cand.top_candidate.score;
            let sec = cand
                .second_candidate
                .as_ref()
                .map_or(0.0, |c| c.score.max(0.0));
            let quality = top + 0.5 * (top - sec).max(0.0);
            if best.as_ref().is_none_or(|(bq, _)| quality > *bq) {
                let high_conf_hit = top >= 0.78 && (top - sec) >= 0.15;
                best = Some((quality, cand));
                if high_conf_hit {
                    break;
                }
            }
        }
    }

    best.map(|(_, a)| a)
}

/// 从 ROI 顶部与底部边缘行按水平局部窗口取逐通道中值估计每列背景 RGB。
/// 相比整块 2D 中值，在 100% UI 缩放下即使密集汉字（如「强韧」「高品质」）连同描边覆盖 ROI
/// 70%+ 高度，背景估计也绝不会被字形像素劫持，同时精准跟踪横向 3D 透底色阶变化。
fn compute_condition_col_bg(roi: &RgbaImage) -> Vec<[f32; 3]> {
    let (w_u, h_u) = roi.dimensions();
    let w = w_u as usize;
    let h = h_u as usize;
    let raw = roi.as_raw();

    let border_rows = (h / 10).clamp(1, 3);
    let rad_x = (h / 3).clamp(4, 12);
    let mut col_bg = vec![[0.0f32; 3]; w];
    let mut rs = [0u8; 160];
    let mut gs = [0u8; 160];
    let mut bs = [0u8; 160];

    for (x, slot) in col_bg.iter_mut().enumerate() {
        let x0 = x.saturating_sub(rad_x);
        let x1 = (x + rad_x).min(w - 1);
        let mut n = 0usize;
        for y in (0..border_rows).chain(h.saturating_sub(border_rows)..h) {
            let row_off = y * w * 4;
            for sx in x0..=x1 {
                if n >= 160 {
                    break;
                }
                let off = row_off + sx * 4;
                rs[n] = raw[off];
                gs[n] = raw[off + 1];
                bs[n] = raw[off + 2];
                n += 1;
            }
        }
        if n > 0 {
            let mid = n / 2;
            *slot = [
                f32::from(*rs[..n].select_nth_unstable(mid).1),
                f32::from(*gs[..n].select_nth_unstable(mid).1),
                f32::from(*bs[..n].select_nth_unstable(mid).1),
            ];
        }
    }

    col_bg
}

fn fill_channel_signal(
    roi: &RgbaImage,
    col_bg: &[[f32; 3]],
    channel: ForegroundChannel,
    out: &mut [f32],
) -> f32 {
    let (w_u, h_u) = roi.dimensions();
    let w = w_u as usize;
    let h = h_u as usize;
    let raw = roi.as_raw();
    let mut peak = 0.0f32;

    for y in 0..h {
        let row_off = y * w * 4;
        let dst_row = y * w;
        for x in 0..w {
            let [br, bg, bb] = col_bg[x];
            let off = row_off + x * 4;
            let r = f32::from(raw[off]);
            let g = f32::from(raw[off + 1]);
            let b = f32::from(raw[off + 2]);
            let v = match channel {
                ForegroundChannel::LightOnDark => (r - br).max(g - bg).max(b - bb).max(0.0),
                ForegroundChannel::DarkOnLight => (br - r).max(bg - g).max(bb - b).max(0.0),
                ForegroundChannel::BrightChromaCore => {
                    let px_max = r.max(g).max(b);
                    let px_min = r.min(g).min(b);
                    let bg_max = br.max(bg).max(bb);
                    let bg_min = br.min(bg).min(bb);
                    let chroma_ex = ((px_max - px_min) - (bg_max - bg_min)).max(0.0);
                    let bright_gate = ((px_max - (bg_max - 52.0)) / 36.0).clamp(0.0, 1.0);
                    chroma_ex * bright_gate
                }
            };
            out[dst_row + x] = v;
            if v > peak {
                peak = v;
            }
        }
    }
    peak
}

fn score_signal_against_bank(
    sig: &[f32],
    w_usize: usize,
    h_usize: usize,
    peak_sig: f32,
    bank: &TemplateBank,
) -> Option<ConditionTextAnalysis> {
    let thr = (peak_sig * 0.36).max(30.0);
    let mut row_counts = vec![0usize; h_usize];
    for (y, row_cnt) in row_counts.iter_mut().enumerate() {
        let mut cnt = 0usize;
        let row = y * w_usize;
        for x in 0..w_usize {
            if sig[row + x] >= thr {
                cnt += 1;
            }
        }
        *row_cnt = cnt;
    }

    let (band_y0, band_y1) = find_dominant_row_band(&row_counts)?;
    let band_h = (band_y1 - band_y0 + 1) as f32;
    if band_h < 6.0 {
        return None;
    }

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

    let (min_x, max_x) = find_text_horizontal_bounds(&col_counts, band_h)?;

    let mut best_y0 = band_y1;
    let mut best_y1 = band_y0;
    for y in band_y0..=band_y1 {
        let row = y * w_usize;
        for x in min_x..=max_x {
            if sig[row + x] >= thr {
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

    let aspect_ratio = bbox_w as f32 / bbox_h as f32;
    let block_count = count_cjk_glyph_blocks(&col_counts[min_x..=max_x], line_h);
    let ratio_est = estimate_chars_from_aspect(aspect_ratio);
    let estimated_char_count = if block_count == ratio_est {
        ratio_est
    } else if (i16::from(block_count) - i16::from(ratio_est)).abs() == 1 {
        let dist_to_ratio_center = (aspect_ratio - f32::from(ratio_est) * 1.02).abs();
        if dist_to_ratio_center <= 0.30 {
            ratio_est
        } else {
            block_count.clamp(1, 5)
        }
    } else {
        ratio_est
    };

    // 构造紧致包围盒归一化灰度图 [0..1]（柔和抑制底噪残余，不破坏 100% 缩放小字笔画）
    let bw = bbox_w as usize;
    let bh = bbox_h as usize;
    let mut crop_gray = vec![0.0f32; bw * bh];
    let floor_frac = 0.22f32;
    for dy in 0..bh {
        let row = (best_y0 + dy) * w_usize;
        for dx in 0..bw {
            let v = sig[row + min_x + dx] / peak_sig;
            crop_gray[dy * bw + dx] = if v > floor_frac {
                ((v - floor_frac) / (1.0 - floor_frac)).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }

    // 按模板自身尺寸缓存双线性重采样结果，每帧仅对去重后的若干宽度重采样一次
    let mut resampled: Vec<((usize, usize), Vec<f32>)> = Vec::with_capacity(6);
    let mut condition_template_scores = [0.0f32; 11];
    let mut scored: Vec<(CraftCondition, &'static str, f32)> =
        Vec::with_capacity(bank.templates.len());

    for tmpl in &bank.templates {
        let ar_diff = (aspect_ratio - tmpl.template.aspect_ratio).abs();
        if ar_diff > 1.35 {
            continue;
        }
        let dims = (tmpl.template.width, tmpl.template.height);
        let obs_vec = if let Some(pos) = resampled.iter().position(|(d, _)| *d == dims) {
            &resampled[pos].1
        } else {
            let v = resample_bilinear(&crop_gray, bw, bh, dims.0, dims.1);
            resampled.push((dims, v));
            &resampled.last().unwrap().1
        };
        let raw_zncc = best_shift_zncc(obs_vec, &tmpl.template.norm_pixels, dims.0, dims.1);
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
    let &(top_cond, top_label, top_score) = scored.first()?;
    let top_candidate = ConditionTextCandidate {
        condition: top_cond,
        label: top_label.to_string(),
        score: top_score,
    };
    let second_candidate = scored
        .get(1)
        .map(|&(cond, label, score)| ConditionTextCandidate {
            condition: cond,
            label: label.to_string(),
            score,
        });

    Some(ConditionTextAnalysis {
        estimated_char_count,
        block_count,
        aspect_ratio,
        bbox_size: (bbox_w, bbox_h),
        top_candidate,
        second_candidate,
        condition_template_scores,
    })
}

/// 纯原生 `ChnAXIS` 状态文字分类器（默认盲极性 `TextPolarity::AutoBlind`）。
/// 无原生字库、前景未检出或最佳模板 ZNCC 低于 [`MIN_CONDITION_TEXT_ZNCC`] 时严格 fail-closed 返回 `None`。
pub fn classify_condition_text(
    text_rgba: &RgbaImage,
    text_hint: Option<&ConditionTextHint>,
) -> Option<ConditionClassification> {
    classify_condition_text_with_polarity(text_rgba, text_hint, TextPolarity::AutoBlind)
}

/// 支持 L1 1-bit 极性位 [`TextPolarity`] 的全 8 主题纯原生 `ChnAXIS` 状态文字分类器。
pub fn classify_condition_text_with_polarity(
    text_rgba: &RgbaImage,
    text_hint: Option<&ConditionTextHint>,
    polarity: TextPolarity,
) -> Option<ConditionClassification> {
    let text = analyze_condition_text_with_polarity(text_rgba, polarity);

    if let Some(analysis) = text
        && analysis.top_candidate.score >= MIN_CONDITION_TEXT_ZNCC
    {
        let top_cond = analysis.top_candidate.condition;
        let top_score = analysis.top_candidate.score;
        let second_score = analysis
            .second_candidate
            .as_ref()
            .map_or(0.0, |c| c.score.max(0.0));
        let margin = (top_score - second_score).max(0.0);
        let mut conf = (0.48 + top_score * 0.44 + margin * 0.35).clamp(0.45, 0.99);
        let mut chosen = top_cond;

        if let Some(hint) = text_hint
            && let Some(hint_cond) = hint.parsed
        {
            if hint_cond == top_cond {
                conf = (conf.max(hint.confidence) + 0.05).clamp(0.45, 0.99);
            } else if hint.confidence >= conf + 0.15 {
                chosen = hint_cond;
                conf = (hint.confidence * 0.92).clamp(0.45, 0.99);
            }
        }

        return Some(ConditionClassification {
            condition: chosen,
            confidence: conf,
            text: Some(analysis),
        });
    }

    if let Some(hint) = text_hint
        && let Some(hint_cond) = hint.parsed
        && hint.confidence >= 0.50
    {
        return Some(ConditionClassification {
            condition: hint_cond,
            confidence: hint.confidence.clamp(0.50, 0.99),
            text: None,
        });
    }

    None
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
// 文字行检测、字块计数与封闭词表 ChnAXIS 模板库（按字体代际热缓存）
// ═══════════════════════════════════════════════════════════

fn find_dominant_row_band(row_counts: &[usize]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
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
    template: TextTemplate,
}

struct TemplateBank {
    templates: Vec<ConditionTemplate>,
}

static TEMPLATE_BANK: FontGenCache<TemplateBank> = FontGenCache::new();

fn get_template_bank() -> Option<Arc<TemplateBank>> {
    TEMPLATE_BANK.get_or_build(build_template_bank)
}

fn build_template_bank(font: &dyn BitmapTextFont) -> Option<TemplateBank> {
    const TEMPLATE_H: usize = 16;
    let mut templates = Vec::with_capacity(CONDITION_VOCAB.len());
    for entry in CONDITION_VOCAB {
        if let Some(template) = TextTemplate::rasterize(font, entry.label, TEMPLATE_H) {
            templates.push(ConditionTemplate {
                condition: entry.condition,
                label: entry.label,
                template,
            });
        }
    }
    if templates.len() >= 11 {
        Some(TemplateBank { templates })
    } else {
        None
    }
}
