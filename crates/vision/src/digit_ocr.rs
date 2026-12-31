//! 新一代 FF14 连续灰度/紧致描边 + 零分配生成式 L2 1D-DP 数字 OCR 引擎。
//!
//! 链路分层：
//! 1. **连续前景信号提取**：
//!    - `Panel(TextPolarity)`：全 8 主题统一 L1 1D 块列中值背景减除（`P6`/`P1b`）`[0.0, 1.0]`，
//!      保留抗锯齿灰度与字间谷底；
//!    - `HudOverlay`：紧致 `r = 2..3px` 暗描边脊线 + 局部均值超额 + 3×3 笔画厚度恢复，
//!      根治纯白/亮灰 3D 地板吞字与 `5`/`6` 空腔粘连；
//! 2. **字族分流模板库**（[`crate::font_bank`]）：
//!    - 优先本机游戏 SqPack 只读提取原生 `TrumpGothic` / `Meidinger` / `AXIS`；
//!    - 无游戏目录或 CI 环境自动回退零版权离线规范原型；
//! 3. **零分配生成式 L2 1D-DP 解码**（`H = 16`）：
//!    - 无需硬二值化与连通域硬切分，原生切开负字距双点粘连（如黄字 `30/60`）与 `60%~90%` 小缩放桥接；
//!    - 热路径使用基模板（~1ms / 5-ROI 帧），低置信时自动触发 `w±1` 精搜；
//!    - 顺手产出单字位 Top-2 备选候选集，供耐久方块与紫色 CP 条做物理多源交叉校验。

use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::ValuePair;
use crate::condition::rgb_to_hsv;
pub use crate::font_bank::DigitFontFamily;
use crate::font_bank::{CANON_H, FamilyBank, FontBank, GlyphTemplate, active_font_bank};
use crate::primitives::{
    PanelBgMode, TextPolarity, UnsignedGradTemplate, extract_panel_text_foreground,
    unsigned_gradient_orientation_score,
};
use crate::text_match::resample_bilinear;

/// 数值读取模式：区分面板内部数字（全 8 主题统一 L1 管线）与叠加在 3D 画面上的 HUD 数字
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DigitReadMode {
    /// 面板内通用数字（兼容旧调用方，等价于 `Panel(TextPolarity::AutoBlind)` 全盲全主题提取）
    #[deprecated(note = "use DigitReadMode::Panel(polarity)")]
    DarkPanel,
    /// 全 8 主题统一面板数字模式（携带可选 1-bit L1 极性提示 `P6`，`AutoBlind` 时退化为 `P1b`）
    Panel(TextPolarity),
    /// `_ParameterWidget` 等叠加在 3D 场景上的带暗描边高亮白字（如 CP 数值、内静角标）
    HudOverlay,
}

/// 单 ROI 数字串识别输出（保持历史公开字段兼容）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigitReadResult {
    pub text: String,
    pub confidence: f32,
    pub glyph_count: usize,
}

/// DP 解码产出的单字位备选候选（供物理多源交叉校验纠偏）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigitAltCandidate {
    pub text: String,
    /// 与 Top-1 的余弦分差（越小越接近 Top-1）
    pub margin: f32,
}

/// 包含 Top-2 备选候选的详细数字串识别输出
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigitReadDetailed {
    pub text: String,
    pub confidence: f32,
    pub glyph_count: usize,
    pub alternatives: Vec<DigitAltCandidate>,
    /// 内部生成式 L2 DP 总目标得分（用于跨字族 / 精搜结果精确择优）
    #[serde(skip)]
    pub(crate) dp_gain: f32,
    /// 已放置字形解释的总前景能量占比 `[0.0, 1.0]`（防止单竖杠 `'1'` 窃取 `'7'`/`'4'` 半边而漏算未解释笔画）
    #[serde(skip)]
    pub(crate) coverage: f32,
}

/// 指定字族的无符号整数识别输出（含备选候选值）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UintReadResult {
    pub value: u32,
    pub confidence: f32,
    pub alternatives: Vec<u32>,
}

/// 指定字族的分数对识别输出（含备选候选对）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractionReadResult {
    pub pair: ValuePair,
    pub confidence: f32,
    pub alternatives: Vec<ValuePair>,
}

/// 从 ROI 裁剪图像中识别单个无符号整数（向后兼容旧签名，自动跨字族择优）
pub fn read_uint(roi: &RgbaImage, mode: DigitReadMode) -> Option<(u32, f32)> {
    let res = read_uint_with_family(roi, mode, DigitFontFamily::Auto)?;
    Some((res.value, res.confidence))
}

/// 从 ROI 裁剪图像中按指定字族识别无符号整数并返回 Top-2 备选候选
pub fn read_uint_with_family(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
) -> Option<UintReadResult> {
    read_uint_with_bank(roi, mode, family, &active_font_bank())
}

/// 从 ROI 裁剪图像中按指定字族识别无符号整数并返回 Top-2 备选候选及前景能量解释率 `coverage`
pub(crate) fn read_uint_with_family_and_coverage(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
) -> Option<(UintReadResult, f32)> {
    read_uint_with_bank_and_coverage(roi, mode, family, &active_font_bank())
}

/// 使用显式模板库按指定字族识别无符号整数（供原生/离线隔离测试调用）
pub fn read_uint_with_bank(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
    bank: &FontBank,
) -> Option<UintReadResult> {
    read_uint_with_bank_and_coverage(roi, mode, family, bank).map(|(res, _)| res)
}

fn read_uint_with_bank_and_coverage(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
    bank: &FontBank,
) -> Option<(UintReadResult, f32)> {
    let detailed = read_digit_string_with_bank(roi, mode, false, false, family, bank)?;
    let value = parse_uint_text(&detailed.text)?;
    let mut alternatives = Vec::new();
    for alt in &detailed.alternatives {
        if let Some(v) = parse_uint_text(&alt.text)
            && v != value
            && !alternatives.contains(&v)
        {
            alternatives.push(v);
        }
    }
    Some((
        UintReadResult {
            value,
            confidence: detailed.confidence,
            alternatives,
        },
        detailed.coverage,
    ))
}

/// 使用斜体常规字族（右倾 `AXIS` + 直立 `Regular` 兜底）识别无符号整数（如 FF14「内静」斜体堆叠角标）
pub fn read_uint_italic_regular(roi: &RgbaImage, mode: DigitReadMode) -> Option<UintReadResult> {
    read_uint_italic_regular_with_bank(roi, mode, &active_font_bank())
}

/// 使用显式模板库以斜体常规字族（右倾 `AXIS` + 直立 `Regular` 兜底）识别无符号整数
pub fn read_uint_italic_regular_with_bank(
    roi: &RgbaImage,
    mode: DigitReadMode,
    bank: &FontBank,
) -> Option<UintReadResult> {
    let (w, h) = roi.dimensions();
    if w < 4 || h < 6 {
        return None;
    }
    let (strip, sw) = extract_canonical_strip(roi, mode, false)?;
    let (col_sq, sq_prefix) = precompute_strip_energy(&strip, sw);

    let italic = decode_family_with_refine(
        &strip,
        sw,
        &col_sq,
        &sq_prefix,
        false,
        false,
        &bank.regular_italic,
        false,
    );
    let detailed = if is_confident_decode(&italic, false, false, 0.82, 0.62) {
        italic?
    } else {
        let upright = decode_family_with_refine(
            &strip,
            sw,
            &col_sq,
            &sq_prefix,
            false,
            false,
            &bank.regular,
            false,
        );
        pick_better_decode(italic, upright, false, false)?
    };
    let value = parse_uint_text(&detailed.text)?;
    let mut alternatives = Vec::new();
    for alt in &detailed.alternatives {
        if let Some(v) = parse_uint_text(&alt.text)
            && v != value
            && !alternatives.contains(&v)
        {
            alternatives.push(v);
        }
    }
    Some(UintReadResult {
        value,
        confidence: detailed.confidence,
        alternatives,
    })
}

/// 从 ROI 裁剪图像中识别 `当前 / 上限` 分数对（向后兼容旧签名，自动跨字族择优）
pub fn read_fraction(roi: &RgbaImage, mode: DigitReadMode) -> Option<(ValuePair, f32)> {
    let res = read_fraction_with_family(roi, mode, DigitFontFamily::Auto)?;
    Some((res.pair, res.confidence))
}

/// 从 ROI 裁剪图像中按指定字族识别 `当前 / 上限` 分数对并返回 Top-2 备选候选
pub fn read_fraction_with_family(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
) -> Option<FractionReadResult> {
    read_fraction_with_bank(roi, mode, family, &active_font_bank())
}

/// 从 ROI 裁剪图像中按指定字族识别分数对并返回 Top-2 备选候选及前景能量解释率 `coverage`
pub(crate) fn read_fraction_with_family_and_coverage(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
) -> Option<(FractionReadResult, f32)> {
    read_fraction_with_bank_and_coverage(roi, mode, family, &active_font_bank())
}

/// 使用显式模板库按指定字族识别分数对（供原生/离线隔离测试调用）
pub fn read_fraction_with_bank(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
    bank: &FontBank,
) -> Option<FractionReadResult> {
    read_fraction_with_bank_and_coverage(roi, mode, family, bank).map(|(res, _)| res)
}

fn read_fraction_with_bank_and_coverage(
    roi: &RgbaImage,
    mode: DigitReadMode,
    family: DigitFontFamily,
    bank: &FontBank,
) -> Option<(FractionReadResult, f32)> {
    let detailed = read_digit_string_with_bank(roi, mode, true, false, family, bank)?;
    let pair = parse_fraction_text(&detailed.text)?;
    let mut alternatives = Vec::new();
    for alt in &detailed.alternatives {
        if let Some(p) = parse_fraction_text(&alt.text)
            && p != pair
            && !alternatives.contains(&p)
        {
            alternatives.push(p);
        }
    }
    Some((
        FractionReadResult {
            pair,
            confidence: detailed.confidence,
            alternatives,
        },
        detailed.coverage,
    ))
}

/// 从 ROI 裁剪图像中识别 `MM:SS` 倒计时（如 `04:30`、`00:45`、`12:00`），返回 `(总秒数, 置信度)`。
/// 要求存在有效冒号分隔符且秒数位于 `0..60`。
pub fn read_mmss(roi: &RgbaImage, mode: DigitReadMode) -> Option<(u32, f32)> {
    let res = read_digit_string_with_delimiters(roi, mode, false, true)?;
    let total_secs = parse_mmss_text(&res.text)?;
    Some((total_secs, res.confidence))
}

/// 从 ROI 裁剪图像中识别由 `0-9`（及可选 `/`）组成的紧凑文本（自动忽略底部千分位逗号 `,`）
pub fn read_digit_string(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
) -> Option<DigitReadResult> {
    read_digit_string_with_delimiters(roi, mode, allow_slash, false)
}

/// 从 ROI 裁剪图像中识别由 `0-9`（及可选 `/`、`:`）组成的紧凑文本（自动忽略底部千分位逗号 `,`）
pub fn read_digit_string_with_delimiters(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
    allow_colon: bool,
) -> Option<DigitReadResult> {
    let d =
        read_digit_string_with_family(roi, mode, allow_slash, allow_colon, DigitFontFamily::Auto)?;
    Some(DigitReadResult {
        text: d.text,
        confidence: d.confidence,
        glyph_count: d.glyph_count,
    })
}

/// 按指定字族识别数字串并返回 Top-2 备选候选
pub fn read_digit_string_with_family(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
    allow_colon: bool,
    family: DigitFontFamily,
) -> Option<DigitReadDetailed> {
    read_digit_string_with_bank(
        roi,
        mode,
        allow_slash,
        allow_colon,
        family,
        &active_font_bank(),
    )
}

/// 使用显式模板库按指定字族识别数字串（零全局状态依赖，供原生/离线对比单测使用）
pub fn read_digit_string_with_bank(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
    allow_colon: bool,
    family: DigitFontFamily,
    bank: &FontBank,
) -> Option<DigitReadDetailed> {
    let (w, h) = roi.dimensions();
    if w < 4 || h < 6 {
        return None;
    }

    let (strip, sw) = extract_canonical_strip(roi, mode, allow_slash)?;
    let (col_sq, sq_prefix) = precompute_strip_energy(&strip, sw);

    let decoded = match family {
        DigitFontFamily::Condensed => {
            let primary = decode_family_with_refine(
                &strip,
                sw,
                &col_sq,
                &sq_prefix,
                allow_slash,
                allow_colon,
                &bank.condensed,
                false,
            );
            if is_confident_decode(&primary, allow_slash, allow_colon, 0.89, 0.65) {
                primary
            } else {
                let fb1 = decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    &bank.blocky_condensed,
                    true,
                );
                let best = pick_better_decode(primary, fb1, allow_slash, allow_colon);
                let fb2 = decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    &bank.blocky_regular,
                    true,
                );
                pick_better_decode(best, fb2, allow_slash, allow_colon)
            }
        }
        DigitFontFamily::Regular => {
            let primary = decode_family_with_refine(
                &strip,
                sw,
                &col_sq,
                &sq_prefix,
                allow_slash,
                allow_colon,
                &bank.regular,
                false,
            );
            if is_confident_decode(&primary, allow_slash, allow_colon, 0.76, 0.65) {
                primary
            } else {
                let fb = decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    &bank.blocky_regular,
                    true,
                );
                pick_better_decode(primary, fb, allow_slash, allow_colon)
            }
        }
        DigitFontFamily::Geometric => {
            let primary = if mode == DigitReadMode::HudOverlay {
                // `_ParameterWidget` CP 数字为轻微右倾 `Meidinger`，合成 HUD 测试为直立几何体；
                // 优先斜体热路径，仅在低置信时与直立版择优
                let it = decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    &bank.geometric_italic,
                    false,
                );
                if is_confident_decode(&it, allow_slash, allow_colon, 0.80, 0.52) {
                    it
                } else {
                    let up = decode_family_with_refine(
                        &strip,
                        sw,
                        &col_sq,
                        &sq_prefix,
                        allow_slash,
                        allow_colon,
                        &bank.geometric,
                        false,
                    );
                    pick_better_decode(it, up, allow_slash, allow_colon)
                }
            } else {
                decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    &bank.geometric,
                    false,
                )
            };
            if is_confident_decode(&primary, allow_slash, allow_colon, 0.72, 0.52) {
                primary
            } else {
                let fb_wide = decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    &bank.blocky_wide,
                    true,
                );
                let primary_is_clean = |d: &DigitReadDetailed| -> bool {
                    d.coverage >= 0.60
                        && d.confidence >= 0.55
                        && (!allow_slash || parse_fraction_text(&d.text).is_some())
                        && (!allow_colon || d.text.contains(':'))
                };
                let best_wide = match (&primary, &fb_wide) {
                    (Some(p), Some(f)) if primary_is_clean(p) && f.glyph_count > p.glyph_count => {
                        primary
                    }
                    _ => pick_better_decode(primary, fb_wide, allow_slash, allow_colon),
                };
                if !allow_slash
                    || is_confident_decode(&best_wide, allow_slash, allow_colon, 0.72, 0.65)
                {
                    best_wide
                } else {
                    let fb_reg = decode_family_with_refine(
                        &strip,
                        sw,
                        &col_sq,
                        &sq_prefix,
                        allow_slash,
                        allow_colon,
                        &bank.blocky_regular,
                        true,
                    );
                    pick_better_decode(best_wide, fb_reg, allow_slash, allow_colon)
                }
            }
        }
        DigitFontFamily::Auto => {
            let mut best: Option<DigitReadDetailed> = None;
            let families: [&FamilyBank; 4] = if mode == DigitReadMode::HudOverlay {
                [
                    &bank.geometric_italic,
                    &bank.regular,
                    &bank.geometric,
                    &bank.condensed,
                ]
            } else {
                [
                    &bank.regular,
                    &bank.condensed,
                    &bank.geometric,
                    &bank.geometric_italic,
                ]
            };
            let limit = if mode == DigitReadMode::HudOverlay {
                4
            } else {
                3
            };
            for fb in &families[..limit] {
                let cand = decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    fb,
                    false,
                );
                best = pick_better_decode(best, cand, allow_slash, allow_colon);
            }
            for fb in [
                &bank.blocky_regular,
                &bank.blocky_condensed,
                &bank.blocky_wide,
            ] {
                let cand = decode_family_with_refine(
                    &strip,
                    sw,
                    &col_sq,
                    &sq_prefix,
                    allow_slash,
                    allow_colon,
                    fb,
                    true,
                );
                best = pick_better_decode(best, cand, allow_slash, allow_colon);
            }
            best
        }
    };

    // Gray-zone Steger P4+M4b unsigned gradient orientation arbitration for single-digit /
    // tight-margin low-confidence panel decodes (e.g. red text on translucent dark-green split).
    if mode != DigitReadMode::HudOverlay
        && let Some(mut res) = decoded
    {
        if res.glyph_count == 1
            && !allow_slash
            && !allow_colon
            && (res.confidence < 0.72 || res.alternatives.first().is_some_and(|a| a.margin < 0.04))
        {
            maybe_rescore_single_digit_grad_ori(roi, &mut res, family, bank);
        }
        return Some(res);
    }

    decoded
}

/// Secondary gray-zone arbiter using same-scale Steger `P4 + M4b` unsigned gradient orientation
/// correlation on single-digit ROIs when 1D-DP primary decode is uncertain or has a razor-thin margin.
fn maybe_rescore_single_digit_grad_ori(
    roi: &RgbaImage,
    res: &mut DigitReadDetailed,
    family: DigitFontFamily,
    bank: &FontBank,
) {
    let fb = match family {
        DigitFontFamily::Condensed => &bank.condensed,
        DigitFontFamily::Geometric => &bank.geometric,
        DigitFontFamily::Regular | DigitFontFamily::Auto => &bank.regular,
    };
    let Some(top_ch) = res.text.chars().next() else {
        return;
    };
    let mut cands: Vec<char> = vec![top_ch];
    for alt in &res.alternatives {
        if alt.text.chars().count() == 1
            && let Some(ch) = alt.text.chars().next()
            && ch.is_ascii_digit()
            && !cands.contains(&ch)
        {
            cands.push(ch);
        }
    }
    if cands.len() < 2 {
        return;
    }

    let mut scored: Vec<(char, f32)> = Vec::with_capacity(cands.len());
    for &ch in &cands {
        let Some(tmpl) = fb.base_digits.iter().find(|t| t.ch == ch) else {
            continue;
        };
        let Some(g_tmpl) = UnsignedGradTemplate::from_gray(&tmpl.raw, tmpl.w, CANON_H) else {
            continue;
        };
        let sc = unsigned_gradient_orientation_score(roi, &g_tmpl);
        scored.push((ch, sc));
    }
    if scored.len() < 2 {
        return;
    }
    let top_sc = scored[0].1;
    let mut best_idx = 0usize;
    for (i, &(_, sc)) in scored.iter().enumerate().skip(1) {
        if sc > scored[best_idx].1 {
            best_idx = i;
        }
    }
    // Only override DP when P4+M4b shows a decisive margin (>= +0.08) over the original top-1
    if best_idx != 0 && scored[best_idx].1 >= top_sc + 0.08 && scored[best_idx].1 >= 0.55 {
        let old_text = res.text.clone();
        res.text = scored[best_idx].0.to_string();
        res.confidence = res.confidence.max(scored[best_idx].1);
        res.alternatives.retain(|a| a.text != res.text);
        res.alternatives.insert(
            0,
            DigitAltCandidate {
                text: old_text,
                margin: (scored[best_idx].1 - top_sc).max(0.01),
            },
        );
    }
}

fn is_confident_decode(
    res: &Option<DigitReadDetailed>,
    allow_slash: bool,
    allow_colon: bool,
    min_conf: f32,
    min_cov: f32,
) -> bool {
    let Some(r) = res else {
        return false;
    };
    if r.confidence < min_conf || r.coverage < min_cov {
        return false;
    }
    if allow_slash && parse_fraction_text(&r.text).is_none() {
        return false;
    }
    if allow_colon && !r.text.contains(':') {
        return false;
    }
    true
}

fn pick_better_decode(
    a: Option<DigitReadDetailed>,
    b: Option<DigitReadDetailed>,
    allow_slash: bool,
    allow_colon: bool,
) -> Option<DigitReadDetailed> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(da), Some(db)) => {
            let sa = decode_selection_score(&da, allow_slash, allow_colon);
            let sb = decode_selection_score(&db, allow_slash, allow_colon);
            if sb > sa { Some(db) } else { Some(da) }
        }
    }
}

fn decode_selection_score(d: &DigitReadDetailed, allow_slash: bool, allow_colon: bool) -> f32 {
    let mut score = d.dp_gain;
    if allow_slash && parse_fraction_text(&d.text).is_some() {
        score += 1000.0;
    }
    if allow_colon && d.text.contains(':') {
        score += 1000.0;
    }
    score
}

fn parse_uint_text(text: &str) -> Option<u32> {
    let digits: String = text.chars().filter(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u32>().ok()
}

fn parse_fraction_text(text: &str) -> Option<ValuePair> {
    let (lhs, rhs) = text.split_once('/')?;
    if rhs.contains('/') {
        return None;
    }
    let lhs_digits: String = lhs.chars().filter(char::is_ascii_digit).collect();
    let rhs_digits: String = rhs.chars().filter(char::is_ascii_digit).collect();
    if lhs_digits.is_empty() || rhs_digits.is_empty() {
        return None;
    }
    let cur = lhs_digits.parse::<u32>().ok()?;
    let max = rhs_digits.parse::<u32>().ok()?;
    Some(ValuePair::new(cur, max))
}

fn parse_mmss_text(text: &str) -> Option<u32> {
    let (lhs, rhs) = text.split_once(':')?;
    if rhs.contains(':') {
        return None;
    }
    let min_digits: String = lhs.chars().filter(char::is_ascii_digit).collect();
    let sec_digits: String = rhs.chars().filter(char::is_ascii_digit).collect();
    if min_digits.is_empty() || sec_digits.len() != 2 {
        return None;
    }
    let mins = min_digits.parse::<u32>().ok()?;
    let secs = sec_digits.parse::<u32>().ok()?;
    if secs >= 60 {
        return None;
    }
    mins.checked_mul(60)?.checked_add(secs)
}

// ═══════════════════════════════════════════════════════════
// Step 1: 连续前景信号提取（L1 全主题 Panel + 紧致描边 HudOverlay）
// ═══════════════════════════════════════════════════════════

struct GrayMap {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl GrayMap {
    #[inline]
    fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }
}

#[allow(deprecated)]
fn extract_continuous_signal(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
) -> Option<GrayMap> {
    match mode {
        DigitReadMode::DarkPanel => extract_panel_signal(roi, TextPolarity::AutoBlind, allow_slash),
        DigitReadMode::Panel(polarity) => extract_panel_signal(roi, polarity, allow_slash),
        DigitReadMode::HudOverlay => extract_hud_overlay_signal(roi),
    }
}

fn extract_panel_signal(
    roi: &RgbaImage,
    polarity: TextPolarity,
    allow_slash: bool,
) -> Option<GrayMap> {
    let fg = extract_panel_text_foreground(roi, PanelBgMode::BlockColMedian1D, polarity)?;
    let w = fg.width;
    let h = fg.height;
    let len = w * h;
    if w < 4 || h < 6 || len == 0 {
        return None;
    }

    let mut diffs = fg.data;
    let mut sorted = diffs.clone();
    let p99_idx = (len * 99) / 100;
    let p98_idx = (len * 98) / 100;
    let p99 = *sorted.select_nth_unstable_by(p99_idx, f32::total_cmp).1;
    let p98 = *sorted.select_nth_unstable_by(p98_idx, f32::total_cmp).1;
    let peak = p99.max(p98);
    if peak < 30.0 {
        return None;
    }

    // 分数模式（如耐久左浅青/亮黄、右灰白）：在活动文本跨度中点做 `/` 左右温和局部峰值均衡
    // （上限 1.25×，3px 过渡带），避免左侧高亮峰值在全局归一化中把右侧数字压暗发虚。
    if allow_slash && w >= 24 {
        let active_thr = peak * 0.25;
        let mut tx0 = w;
        let mut tx1 = 0usize;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                if diffs[row + x] >= active_thr {
                    tx0 = tx0.min(x);
                    tx1 = tx1.max(x);
                }
            }
        }
        if tx1 > tx0 + 16 {
            let split_x = (tx0 + tx1) / 2;
            let margin = ((tx1 - tx0) / 16).max(2);
            let mut left_vals = Vec::with_capacity(len / 2);
            let mut right_vals = Vec::with_capacity(len / 2);
            for y in 0..h {
                let row = y * w;
                for x in tx0..=tx1 {
                    let v = diffs[row + x];
                    if x + margin < split_x {
                        left_vals.push(v);
                    } else if x > split_x + margin {
                        right_vals.push(v);
                    }
                }
            }
            if left_vals.len() >= 16 && right_vals.len() >= 16 {
                let l_idx = (left_vals.len() * 98) / 100;
                let r_idx = (right_vals.len() * 98) / 100;
                let peak_l = *left_vals.select_nth_unstable_by(l_idx, f32::total_cmp).1;
                let peak_r = *right_vals.select_nth_unstable_by(r_idx, f32::total_cmp).1;
                if peak_l >= 30.0 && peak_r >= 30.0 {
                    let gain_l = if peak_r > peak_l * 1.04 {
                        (peak_r / peak_l).clamp(1.0, 1.25)
                    } else {
                        1.0
                    };
                    let gain_r = if peak_l > peak_r * 1.04 {
                        (peak_l / peak_r).clamp(1.0, 1.25)
                    } else {
                        1.0
                    };
                    if gain_l > 1.0 || gain_r > 1.0 {
                        let ramp = 2.0f32;
                        for y in 0..h {
                            let row = y * w;
                            for x in 0..w {
                                let t = ((x as f32 - split_x as f32) / ramp + 0.5).clamp(0.0, 1.0);
                                let mult = gain_l * (1.0 - t) + gain_r * t;
                                diffs[row + x] *= mult;
                            }
                        }
                    }
                }
            }
        }
    }

    let floor = (peak * 0.12).min(15.0);
    let denom = (peak - floor).max(1.0);
    for d in &mut diffs {
        *d = ((*d - floor) / denom).clamp(0.0, 1.0);
    }
    let mut map = GrayMap { w, h, data: diffs };
    suppress_edge_vertical_borders(&mut map);
    Some(map)
}

/// 掩蔽 ROI 左右最外缘贯通全高的细竖边框线（例如收藏品品质内框右侧的金色竖线或窗口外侧金边）。
///
/// 判定不变量（绝不误伤紧贴边缘的真实数字 `1`）：
/// 1. 仅当 ROI 内部区域的顶/底留白带确实干净（非紧贴裁切）时触发；
/// 2. 只有同时贯通顶部留白、底部留白且全高激活率 `>= 0.80` 的边缘列才被视为边框线；
///    真实数字 `1` 仅存在于数字文本带内、上下留白处接近 `0`，因此绝对不受影响。
fn suppress_edge_vertical_borders(map: &mut GrayMap) {
    let w = map.w;
    let h = map.h;
    if w < 16 || h < 12 {
        return;
    }
    let edge_span = (w / 10).clamp(3, 12);
    if edge_span * 2 + 4 >= w {
        return;
    }
    let margin_h = (h / 8).clamp(2, 5);
    let active_thr = 0.14f32;

    // 1. 检查内部区域顶/底留白带是否干净（排除紧贴字形裁切的无留白 ROI）
    let inner_x0 = edge_span;
    let inner_x1 = w - edge_span;
    let inner_w = inner_x1 - inner_x0;
    let mut top_inner_active = 0usize;
    let mut bot_inner_active = 0usize;
    for x in inner_x0..inner_x1 {
        for y in 0..margin_h {
            if map.get(x, y) >= active_thr {
                top_inner_active += 1;
            }
        }
        for y in (h - margin_h)..h {
            if map.get(x, y) >= active_thr {
                bot_inner_active += 1;
            }
        }
    }
    let margin_cells = (inner_w * margin_h).max(1) as f32;
    if (top_inner_active as f32 / margin_cells) >= 0.12
        || (bot_inner_active as f32 / margin_cells) >= 0.12
    {
        return;
    }

    let col_stats = |m: &GrayMap, x: usize| -> (f32, f32, f32) {
        let mut all_act = 0usize;
        let mut top_act = 0usize;
        let mut bot_act = 0usize;
        for y in 0..h {
            if m.get(x, y) >= active_thr {
                all_act += 1;
                if y < margin_h {
                    top_act += 1;
                }
                if y >= h - margin_h {
                    bot_act += 1;
                }
            }
        }
        (
            all_act as f32 / h as f32,
            top_act as f32 / margin_h as f32,
            bot_act as f32 / margin_h as f32,
        )
    };
    let is_border_col = |(all_r, top_r, bot_r): (f32, f32, f32)| -> bool {
        all_r >= 0.80 && top_r >= 0.65 && bot_r >= 0.65
    };
    let is_border_fringe = |(all_r, top_r, bot_r): (f32, f32, f32)| -> bool {
        all_r >= 0.50 && top_r >= 0.50 && bot_r >= 0.50
    };

    // 2. 右边缘贯通竖边框检测：一旦发现边框列，清零该列直至右边界，并向内清零 1px 抗锯齿晕边
    let mut right_cut: Option<usize> = None;
    for x in (w - edge_span)..w {
        if is_border_col(col_stats(map, x)) {
            let mut cut = x;
            while cut > inner_x0 && is_border_fringe(col_stats(map, cut - 1)) {
                cut -= 1;
            }
            right_cut = Some(cut);
            break;
        }
    }
    if let Some(cut_x) = right_cut {
        for y in 0..h {
            let row = y * w;
            for x in cut_x..w {
                map.data[row + x] = 0.0;
            }
        }
    }

    // 3. 左边缘贯通竖边框检测：同理清零左边界至该列及 1px 内侧抗锯齿晕边
    let mut left_cut: Option<usize> = None;
    for x in (0..edge_span).rev() {
        if is_border_col(col_stats(map, x)) {
            let mut cut = x;
            while cut + 1 < inner_x1 && is_border_fringe(col_stats(map, cut + 1)) {
                cut += 1;
            }
            left_cut = Some(cut);
            break;
        }
    }
    if let Some(cut_x) = left_cut {
        for y in 0..h {
            let row = y * w;
            for x in 0..=cut_x {
                map.data[row + x] = 0.0;
            }
        }
    }
}

/// 紧致半径 `r = 2..3px` 暗描边脊线 + 局部均值超额 + 3×3 笔画厚度恢复
/// 彻底隔离纯白/亮灰 3D 地板与 `5`/`6` 空腔误吸，同时完全兼容暗底 HUD 白字。
fn extract_hud_overlay_signal(roi: &RgbaImage) -> Option<GrayMap> {
    let (w_u, h_u) = roi.dimensions();
    let w = w_u as usize;
    let h = h_u as usize;
    let len = w * h;
    if w < 6 || h < 6 || len == 0 {
        return None;
    }

    let mut luma = vec![0.0f32; len];
    let mut sat = vec![0.0f32; len];
    let mut white_lumas = Vec::with_capacity(len / 2);
    for y in 0..h {
        for x in 0..w {
            let p = roi.get_pixel(x as u32, y as u32);
            let r = f32::from(p[0]);
            let g = f32::from(p[1]);
            let b = f32::from(p[2]);
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let s = if mx > 1.0 { (mx - mn) / mx } else { 0.0 };
            let idx = y * w + x;
            luma[idx] = l;
            sat[idx] = s;
            if s <= 0.25 && l >= 170.0 {
                white_lumas.push(l);
            }
        }
    }
    if white_lumas.len() < 6 {
        return None;
    }
    let p98_idx = (white_lumas.len() * 98) / 100;
    let peak_white = *white_lumas
        .select_nth_unstable_by(p98_idx, f32::total_cmp)
        .1;
    if peak_white < 188.0 {
        return None;
    }

    // O(1) 局部均值积分图
    let stride = w + 1;
    let mut sat_l = vec![0.0f32; (h + 1) * stride];
    for y in 0..h {
        let mut acc = 0.0f32;
        let row_prev = y * stride;
        let row_cur = (y + 1) * stride;
        for x in 0..w {
            acc += luma[y * w + x];
            sat_l[row_cur + x + 1] = sat_l[row_prev + x + 1] + acc;
        }
    }
    let box_mean = |x: usize, y: usize, r: usize| -> f32 {
        let x0 = x.saturating_sub(r);
        let y0 = y.saturating_sub(r);
        let x1 = (x + r + 1).min(w);
        let y1 = (y + r + 1).min(h);
        let sum = sat_l[y1 * stride + x1] + sat_l[y0 * stride + x0]
            - sat_l[y0 * stride + x1]
            - sat_l[y1 * stride + x0];
        sum / ((x1 - x0) * (y1 - y0)) as f32
    };

    // 紧致半径 `r = 2..3px`（严禁拉到 4px+ 导致空腔中心被误激发）
    let rad = ((h as f32 * 0.105).round() as i32).clamp(2, 3);
    let r_mean = (rad as usize + 1).min(4);
    let min_dir = |x: usize, y: usize, dx: i32, dy: i32| -> f32 {
        let mut m = 255.0f32;
        for s in 1..=rad {
            let nx = x as i32 + dx * s;
            let ny = y as i32 + dy * s;
            if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                break;
            }
            let v = luma[ny as usize * w + nx as usize];
            if v < m {
                m = v;
            }
        }
        m
    };

    let luma_floor = (peak_white - 29.0).max(178.0);
    let mut raw = vec![0.0f32; len];
    let mut nz = Vec::with_capacity(len / 4);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let l = luma[idx];
            if l < luma_floor || sat[idx] > 0.25 {
                continue;
            }
            let excess = (l - box_mean(x, y, r_mean)).max(0.0);
            if excess < 6.0 {
                continue;
            }
            let dl = (l - min_dir(x, y, -1, 0)).max(0.0);
            let dr = (l - min_dir(x, y, 1, 0)).max(0.0);
            let du = (l - min_dir(x, y, 0, -1)).max(0.0);
            let dd = (l - min_dir(x, y, 0, 1)).max(0.0);
            let ridge = dl.min(dr).max(du.min(dd));
            let max_drop = dl.max(dr).max(du).max(dd);
            if ridge >= 14.0 || (max_drop >= 30.0 && excess >= 12.0) {
                let sc = ridge.min(46.0) * 0.70 + excess.min(34.0) * 0.90;
                raw[idx] = sc;
                nz.push(sc);
            }
        }
    }
    if nz.len() < 6 {
        return None;
    }
    let p85_idx = (nz.len() * 85) / 100;
    let p85 = (*nz.select_nth_unstable_by(p85_idx, f32::total_cmp).1).clamp(18.0, 50.0);
    let fl = (p85 * 0.22).clamp(4.0, 12.0);
    let den = (p85 - fl).max(6.0);
    for v in &mut raw {
        *v = ((*v - fl) / den).clamp(0.0, 1.0);
    }

    // 3×3 十字笔画厚度恢复（保留中心脊线并平滑恢复 1px 笔画主体宽度）
    let mut restored = raw.clone();
    for y in 0..h {
        for x in 0..w {
            let mut m = raw[y * w + x];
            if x > 0 {
                m = m.max(raw[y * w + x - 1] * 0.65);
            }
            if x + 1 < w {
                m = m.max(raw[y * w + x + 1] * 0.65);
            }
            if y > 0 {
                m = m.max(raw[(y - 1) * w + x] * 0.65);
            }
            if y + 1 < h {
                m = m.max(raw[(y + 1) * w + x] * 0.65);
            }
            restored[y * w + x] = if m < 0.32 { 0.0 } else { m };
        }
    }
    Some(GrayMap {
        w,
        h,
        data: restored,
    })
}

/// 定位主文本垂直带（先剔除宽 ROI 中的实心水平进度条残片，再按前景能量完整保留字形顶底横杠；
/// 当 `allow_slash == true` 时，裁去上下超出数字本体的孤立 `/` 细尖端，避免把数字高度压扁 20%）
fn find_text_band_y(g: &GrayMap, allow_slash: bool) -> Option<(usize, usize)> {
    let mut row_fg = vec![0.0f32; g.h];
    let mut row_edge = vec![0.0f32; g.h];
    let mut row_runs = vec![0usize; g.h];
    let mut max_fg = 0.0f32;

    for y in 0..g.h {
        let mut fg = 0.0f32;
        let mut edge = 0.0f32;
        let mut filled = 0usize;
        let mut runs = 0usize;
        let mut in_run = false;
        let mut prev = 0.0f32;
        for x in 0..g.w {
            let v = g.get(x, y);
            if v >= 0.22 {
                fg += v;
                filled += 1;
                if !in_run {
                    runs += 1;
                    in_run = true;
                }
            } else {
                in_run = false;
            }
            if x > 0 {
                edge += (v - prev).abs();
            }
            prev = v;
        }
        // 宽 ROI 中的整行实心水平细条（高填充率 + 极少水平跳变）直接抑制，不影响字形自身的顶底横杠
        let fill_ratio = filled as f32 / g.w.max(1) as f32;
        let is_solid_bar_row = g.w >= 32 && fill_ratio > 0.72 && edge < 3.5;
        if !is_solid_bar_row {
            row_fg[y] = fg;
            row_edge[y] = edge;
            row_runs[y] = runs;
            if fg > max_fg {
                max_fg = fg;
            }
        }
    }
    if max_fg < 0.75 {
        return None;
    }

    let thr = (max_fg * 0.08).max(0.35);
    let mut best = (0usize, 0usize, 0.0f32);
    let mut y = 0usize;
    while y < g.h {
        if row_fg[y] >= thr {
            let a = y;
            let mut fg_sum = 0.0f32;
            let mut edge_sum = 0.0f32;
            while y < g.h && row_fg[y] >= thr {
                fg_sum += row_fg[y];
                edge_sum += row_edge[y];
                y += 1;
            }
            let b = y - 1;
            if b - a + 1 >= 5 {
                let band_score = fg_sum * 0.65 + edge_sum * 0.35;
                if band_score > best.2 {
                    best = (a, b, band_score);
                }
            }
        } else {
            y += 1;
        }
    }
    if best.2 <= 0.0 {
        return None;
    }
    let (mut y0, mut y1, _) = best;
    while y0 > 0 && row_fg[y0 - 1] >= max_fg * 0.07 {
        y0 -= 1;
    }
    while y1 + 1 < g.h && row_fg[y1 + 1] >= max_fg * 0.07 {
        y1 += 1;
    }
    // 分数串（如 `40 / 40`、`35 / 35`）中的斜杠 `/` 在原生 FFXIV 字形里比数字上下各高出 10–15%。
    // 仅含斜杠尖端的顶/底行只有 1 条极窄前景段且能量极低；裁去这些孤立尖端行可让数字本体 100% 占满 CANON_H。
    if allow_slash && y1 >= y0 + 8 {
        let slash_tip_max_fg = max_fg * 0.24;
        while y1 >= y0 + 8 && row_runs[y0] <= 1 && row_fg[y0] < slash_tip_max_fg {
            y0 += 1;
        }
        while y1 >= y0 + 8 && row_runs[y1] <= 1 && row_fg[y1] < slash_tip_max_fg {
            y1 -= 1;
        }
    }
    Some((y0, y1))
}

fn extract_canonical_strip(
    roi: &RgbaImage,
    mode: DigitReadMode,
    allow_slash: bool,
) -> Option<(Vec<f32>, usize)> {
    let g = extract_continuous_signal(roi, mode, allow_slash)?;
    let (y0, y1) = find_text_band_y(&g, allow_slash)?;
    let band_h = y1 - y0 + 1;

    let mut min_x = g.w;
    let mut max_x = 0usize;
    for y in y0..=y1 {
        for x in 0..g.w {
            if g.get(x, y) >= 0.22 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
    }
    if min_x >= max_x {
        return None;
    }
    let pad = 2usize;
    let x0 = min_x.saturating_sub(pad);
    let x1 = (max_x + pad).min(g.w - 1);
    let band_w = x1 - x0 + 1;

    let mut band = vec![0.0f32; band_w * band_h];
    for yy in 0..band_h {
        for xx in 0..band_w {
            band[yy * band_w + xx] = g.get(x0 + xx, y0 + yy);
        }
    }
    let sw_core = ((band_w as f32 / band_h as f32) * CANON_H as f32)
        .round()
        .max(4.0) as usize;
    let core = resample_bilinear(&band, band_w, band_h, sw_core, CANON_H);
    // 左右各补 3 列安全空白边，确保首尾居中的窄 `'1'` 永远不会触及边界截断
    let pad_cols = 3usize;
    let sw = sw_core + pad_cols * 2;
    let mut strip = vec![0.0f32; sw * CANON_H];
    for y in 0..CANON_H {
        let src_row = y * sw_core;
        let dst_row = y * sw + pad_cols;
        strip[dst_row..dst_row + sw_core].copy_from_slice(&core[src_row..src_row + sw_core]);
    }
    Some((strip, sw))
}

fn precompute_strip_energy(strip: &[f32], sw: usize) -> (Vec<f32>, Vec<f32>) {
    let mut col_sq = vec![0.0f32; sw];
    let mut sq_prefix = vec![0.0f32; sw + 1];
    for x in 0..sw {
        let mut s = 0.0f32;
        for y in 0..CANON_H {
            let v = strip[y * sw + x];
            s += v * v;
        }
        col_sq[x] = s;
        sq_prefix[x + 1] = sq_prefix[x] + s;
    }
    (col_sq, sq_prefix)
}

// ═══════════════════════════════════════════════════════════
// Step 2: 零分配生成式 L2 1D-DP 解码器（H = 16）
// ═══════════════════════════════════════════════════════════

#[derive(Clone, Copy)]
struct DpNode {
    gain: f32,
    recon: f32,
    prev_x: u16,
    ch: u8,
    w: u8,
    cos: f32,
}

/// 先跑基模板热路径；仅当低置信或缺失必需分隔符时触发 `w±1` 精搜
#[allow(clippy::too_many_arguments)]
fn decode_family_with_refine(
    strip: &[f32],
    sw: usize,
    col_sq: &[f32],
    sq_prefix: &[f32],
    allow_slash: bool,
    allow_colon: bool,
    family: &FamilyBank,
    check_coverage_refine: bool,
) -> Option<DigitReadDetailed> {
    let base_tpls = family.select_templates(allow_slash, allow_colon, false);
    let base_res = decode_dp_pass(
        strip,
        sw,
        col_sq,
        sq_prefix,
        allow_slash,
        allow_colon,
        base_tpls,
        &family.expanded_no_delim,
    );

    let needs_refine = match &base_res {
        None => true,
        Some(r) => {
            r.confidence < 0.78
                || (check_coverage_refine && r.coverage < 0.88)
                || (allow_slash && parse_fraction_text(&r.text).is_none())
                || (allow_colon && !r.text.contains(':'))
        }
    };

    if !needs_refine {
        return base_res;
    }

    let exp_tpls = family.select_templates(allow_slash, allow_colon, true);
    let exp_res = decode_dp_pass(
        strip,
        sw,
        col_sq,
        sq_prefix,
        allow_slash,
        allow_colon,
        exp_tpls,
        &family.expanded_no_delim,
    );
    pick_better_decode(base_res, exp_res, allow_slash, allow_colon)
}

#[allow(clippy::too_many_arguments)]
fn decode_dp_pass(
    strip: &[f32],
    sw: usize,
    col_sq: &[f32],
    sq_prefix: &[f32],
    allow_slash: bool,
    allow_colon: bool,
    templates: &[GlyphTemplate],
    base_digits: &[GlyphTemplate],
) -> Option<DigitReadDetailed> {
    if sw < 3 {
        return None;
    }

    let neg = DpNode {
        gain: f32::NEG_INFINITY,
        recon: 0.0,
        prev_x: 0,
        ch: 0,
        w: 0,
        cos: 0.0,
    };
    // 两状态 DP：state 0 = 尚未出现主分隔符（`/` 或 `:`）；state 1 = 已出现主分隔符
    let mut dp = vec![[neg; 2]; sw + 1];
    dp[0][0] = DpNode {
        gain: 0.0,
        recon: 0.0,
        prev_x: 0,
        ch: 0,
        w: 0,
        cos: 0.0,
    };

    let has_delim_mode = allow_slash || allow_colon;
    let delim_ch: char = if allow_slash {
        '/'
    } else if allow_colon {
        ':'
    } else {
        '\0'
    };

    let lambda_char = 3.2f32;
    let lambda_slash = 1.1f32;
    let lambda_colon = 0.40f32;
    let lambda_comma = 0.6f32;

    for x in 0..sw {
        let s0 = dp[x][0].gain;
        let s1 = dp[x][1].gain;
        if s0 > dp[x + 1][0].gain {
            dp[x + 1][0] = DpNode {
                gain: s0,
                recon: 0.0,
                prev_x: x as u16,
                ch: 0,
                w: 1,
                cos: 0.0,
            };
        }
        if s1 > dp[x + 1][1].gain {
            dp[x + 1][1] = DpNode {
                gain: s1,
                recon: 0.0,
                prev_x: x as u16,
                ch: 0,
                w: 1,
                cos: 0.0,
            };
        }
        if s0 == f32::NEG_INFINITY && s1 == f32::NEG_INFINITY {
            continue;
        }
        // 热路径加速：跳过连续两列完全空白的起点
        if col_sq[x] < 0.05 && (x + 1 >= sw || col_sq[x + 1] < 0.05) {
            continue;
        }

        let remain = sw - x;
        for t in templates {
            let tw = t.w;
            if tw > remain {
                continue;
            }
            // 除 `1` 外的任意数字在水平中轴列必有连通笔画，严禁跨越空白字距将 `11` 误合为单个宽数字
            if t.ch.is_ascii_digit() && t.ch != '1' && tw >= 4 && col_sq[x + tw / 2] < 0.08 {
                continue;
            }
            let patch_sq = sq_prefix[x + tw] - sq_prefix[x];
            let min_energy_ratio = if t.ch == ':' || t.ch == ',' {
                0.08
            } else {
                0.14
            };
            if patch_sq < t.l2_sq * min_energy_ratio {
                continue;
            }

            let mut dot0 = 0.0f32;
            for y in 0..CANON_H {
                let row = y * sw + x;
                let trow = y * tw;
                for dx in 0..tw {
                    dot0 += strip[row + dx] * t.raw[trow + dx];
                }
            }
            let inv_norm = t.inv_l2 / patch_sq.sqrt().max(1e-5);
            let cos0 = dot0 * inv_norm;
            if cos0 < 0.44 {
                continue;
            }

            let mut best_dot = dot0;
            if cos0 < 0.88 {
                for sy in [-1i32, 1i32] {
                    let mut d = 0.0f32;
                    let y_lo = usize::from(sy < 0);
                    let y_hi = if sy > 0 { CANON_H - 1 } else { CANON_H };
                    for y in y_lo..y_hi {
                        let row = (y as i32 + sy) as usize * sw + x;
                        let trow = y * tw;
                        for dx in 0..tw {
                            d += strip[row + dx] * t.raw[trow + dx];
                        }
                    }
                    if d > best_dot {
                        best_dot = d;
                    }
                }
            }

            let cos_sim = best_dot * inv_norm;
            let min_cos = match t.ch {
                ',' => 0.62,
                ':' => 0.48,
                '/' => 0.54,
                _ => 0.56,
            };
            if cos_sim < min_cos {
                continue;
            }

            let alpha = (best_dot * t.inv_l2_sq).clamp(0.25, 1.30);
            let recon_gain = 2.0 * alpha * best_dot - alpha * alpha * t.l2_sq;
            let penalty = match t.ch {
                ',' => lambda_comma,
                ':' => lambda_colon,
                '/' => lambda_slash,
                _ => lambda_char,
            };
            let bonus = match t.ch {
                ',' => (cos_sim - 0.72) * 1.2,
                ':' => (cos_sim - 0.58) * 3.0,
                _ => (cos_sim - 0.70) * 4.5,
            };
            let gain = recon_gain - penalty + bonus;
            if gain <= 0.0 {
                continue;
            }

            let nx = x + tw;
            let ch_b = t.ch as u8;
            if has_delim_mode && t.ch == delim_ch {
                if s0 != f32::NEG_INFINITY {
                    let ng = s0 + gain;
                    if ng > dp[nx][1].gain {
                        dp[nx][1] = DpNode {
                            gain: ng,
                            recon: recon_gain,
                            prev_x: x as u16,
                            ch: ch_b,
                            w: tw as u8,
                            cos: cos_sim,
                        };
                    }
                }
            } else {
                if s0 != f32::NEG_INFINITY {
                    let ng = s0 + gain;
                    if ng > dp[nx][0].gain {
                        dp[nx][0] = DpNode {
                            gain: ng,
                            recon: recon_gain,
                            prev_x: x as u16,
                            ch: ch_b,
                            w: tw as u8,
                            cos: cos_sim,
                        };
                    }
                }
                if s1 != f32::NEG_INFINITY {
                    let ng = s1 + gain;
                    if ng > dp[nx][1].gain {
                        dp[nx][1] = DpNode {
                            gain: ng,
                            recon: recon_gain,
                            prev_x: x as u16,
                            ch: ch_b,
                            w: tw as u8,
                            cos: cos_sim,
                        };
                    }
                }
            }
        }
    }

    let mut st = if has_delim_mode && dp[sw][1].gain > dp[sw][0].gain - 0.5 {
        1
    } else {
        0
    };
    if dp[sw][st].gain == f32::NEG_INFINITY {
        st = 1 - st;
    }
    if dp[sw][st].gain == f32::NEG_INFINITY {
        return None;
    }

    let final_gain = dp[sw][st].gain;
    let mut total_recon = 0.0f32;
    let mut glyphs: Vec<(char, usize, usize, f32)> = Vec::new();
    let mut cur_x = sw;
    let mut cur_st = st;
    while cur_x > 0 {
        let node = dp[cur_x][cur_st];
        if node.ch != 0 {
            let c = node.ch as char;
            total_recon += node.recon.max(0.0);
            if c != ',' {
                glyphs.push((c, node.prev_x as usize, node.w as usize, node.cos));
            }
            if has_delim_mode && c == delim_ch {
                cur_st = 0;
            }
        }
        cur_x = node.prev_x as usize;
    }
    if glyphs.is_empty() {
        return None;
    }
    glyphs.reverse();

    let text: String = glyphs.iter().map(|g| g.0).collect();
    let glyph_count = glyphs.len();
    let avg_cos = (glyphs.iter().map(|g| g.3).sum::<f32>() / glyph_count as f32).clamp(0.0, 1.0);
    let total_sq = sq_prefix[sw].max(1e-5);
    let coverage = (total_recon / total_sq).clamp(0.0, 1.0);

    // 计算单字位 Top-2 备选候选（零堆分配：直接命中预展开宽度的模板，耗时 < 5 µs）
    let mut alternatives = Vec::new();
    for (gi, &(orig_c, gx, gw, orig_cos)) in glyphs.iter().enumerate() {
        if !orig_c.is_ascii_digit() || gx + gw > sw {
            continue;
        }
        let patch_sq = sq_prefix[gx + gw] - sq_prefix[gx];
        let pnorm = patch_sq.sqrt().max(1e-5);
        let mut best_alt: Option<(char, f32)> = None;
        for t in base_digits {
            if t.ch == orig_c || !t.ch.is_ascii_digit() || t.w != gw {
                continue;
            }
            let mut dot = 0.0f32;
            for y in 0..CANON_H {
                let row = y * sw + gx;
                let trow = y * gw;
                for dx in 0..gw {
                    dot += strip[row + dx] * t.raw[trow + dx];
                }
            }
            let c = dot * t.inv_l2 / pnorm;
            if c >= orig_cos - 0.16 && best_alt.is_none_or(|b| c > b.1) {
                best_alt = Some((t.ch, c));
            }
        }
        if let Some((ac, acos)) = best_alt {
            let mut chars: Vec<char> = text.chars().collect();
            chars[gi] = ac;
            let alt_text: String = chars.into_iter().collect();
            let margin = (orig_cos - acos).max(0.0);
            if !alternatives
                .iter()
                .any(|a: &DigitAltCandidate| a.text == alt_text)
            {
                alternatives.push(DigitAltCandidate {
                    text: alt_text,
                    margin,
                });
            }
        }
    }
    alternatives.sort_by(|a, b| a.margin.total_cmp(&b.margin));

    Some(DigitReadDetailed {
        text,
        confidence: avg_cos,
        glyph_count,
        alternatives,
        dp_gain: final_gain,
        coverage,
    })
}

// ═══════════════════════════════════════════════════════════
// Public Binary / Connected-Component Helpers (Preserved API)
// ═══════════════════════════════════════════════════════════

/// 前景 8-邻域连通域包围盒（供 ROI 垂直对齐评估及外部工具复用）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectedComponent {
    pub min_x: usize,
    pub max_x: usize,
    pub min_y: usize,
    pub max_y: usize,
    pub area: usize,
}

impl ConnectedComponent {
    pub fn width(&self) -> usize {
        self.max_x - self.min_x + 1
    }

    pub fn height(&self) -> usize {
        self.max_y - self.min_y + 1
    }

    pub fn center_y(&self) -> f32 {
        (self.min_y + self.max_y) as f32 * 0.5
    }
}

/// 将 ROI 裁剪图二值化为前景掩码（`0` 背景 / `1` 前景，保留公开 API 供版式对齐评估与工具使用）
#[allow(deprecated)]
pub fn binarize_roi(roi: &RgbaImage, mode: DigitReadMode) -> Option<Vec<u8>> {
    let (w, h) = roi.dimensions();
    let len = (w as usize) * (h as usize);
    if len == 0 {
        return None;
    }

    match mode {
        DigitReadMode::DarkPanel | DigitReadMode::Panel(_) => {
            let polarity = match mode {
                DigitReadMode::Panel(p) => p,
                _ => TextPolarity::AutoBlind,
            };
            let sig = extract_panel_signal(roi, polarity, false)?;
            let mut mask = vec![0u8; len];
            let mut fg = 0usize;
            for (i, &v) in sig.data.iter().enumerate() {
                if v >= 0.34 {
                    mask[i] = 1;
                    fg += 1;
                }
            }
            (fg >= 4).then_some(mask)
        }
        DigitReadMode::HudOverlay => {
            let sig = extract_hud_overlay_signal(roi).or_else(|| {
                // 极端无描边合成图兜底
                let mut data = vec![0.0f32; len];
                let mut cnt = 0usize;
                for (i, p) in roi.pixels().enumerate() {
                    let (_, s, v) = rgb_to_hsv(p[0], p[1], p[2]);
                    if v >= 0.78 && s <= 0.24 {
                        data[i] = 1.0;
                        cnt += 1;
                    }
                }
                (cnt >= 4).then_some(GrayMap {
                    w: w as usize,
                    h: h as usize,
                    data,
                })
            })?;
            let mut mask = vec![0u8; len];
            let mut fg = 0usize;
            for (i, &v) in sig.data.iter().enumerate() {
                if v >= 0.36 {
                    mask[i] = 1;
                    fg += 1;
                }
            }
            (fg >= 4).then_some(mask)
        }
    }
}

/// 提取前景 8-邻域连通域（过滤极小噪点，默认最小面积 5、最小尺寸 2×5）
pub fn extract_components(mask: &[u8], w: usize, h: usize) -> Vec<ConnectedComponent> {
    extract_components_min(mask, w, h, 5, 2, 5)
}

/// 按自定义面积与最小宽高提取前景 8-邻域连通域
pub fn extract_components_min(
    mask: &[u8],
    w: usize,
    h: usize,
    min_area: usize,
    min_w: usize,
    min_h: usize,
) -> Vec<ConnectedComponent> {
    let mut visited = vec![false; w * h];
    let mut comps = Vec::new();
    let mut stack = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if mask[idx] == 0 || visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut area = 0usize;

            while let Some((cx, cy)) = stack.pop() {
                area += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let y_lo = cy.saturating_sub(1);
                let y_hi = (cy + 1).min(h - 1);
                let x_lo = cx.saturating_sub(1);
                let x_hi = (cx + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    for nx in x_lo..=x_hi {
                        let nidx = ny * w + nx;
                        if mask[nidx] != 0 && !visited[nidx] {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }

            let cw = max_x - min_x + 1;
            let ch = max_y - min_y + 1;
            if area >= min_area && cw >= min_w && ch >= min_h && cw < w.saturating_mul(95) / 100 {
                comps.push(ConnectedComponent {
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    area,
                });
            }
        }
    }

    comps.sort_by_key(|c| c.min_x);
    comps
}

/// 选择占主导地位的水平文本行连通域
pub fn select_dominant_line(comps: &[ConnectedComponent], roi_h: usize) -> Vec<ConnectedComponent> {
    if comps.is_empty() {
        return Vec::new();
    }
    let min_h = ((roi_h as f32 * 0.22).round() as usize).clamp(5, 10);
    let max_h = (roi_h as f32 * 0.96).ceil() as usize;
    let candidates: Vec<ConnectedComponent> = comps
        .iter()
        .copied()
        .filter(|c| {
            let ch = c.height();
            let cw = c.width();
            ch >= min_h && ch <= max_h && (cw as f32 / ch as f32) <= 4.5
        })
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }

    let mut best_group: Vec<ConnectedComponent> = Vec::new();
    let mut best_score = 0usize;
    for anchor in &candidates {
        let ay = anchor.center_y();
        let ah = anchor.height() as f32;
        let tol = (ah * 0.45).max(3.5);
        let group: Vec<ConnectedComponent> = candidates
            .iter()
            .copied()
            .filter(|c| {
                let h_ratio = c.height() as f32 / ah.max(1.0);
                (c.center_y() - ay).abs() <= tol && (0.55..=1.55).contains(&h_ratio)
            })
            .collect();
        let score: usize = group.iter().map(|c| c.area).sum();
        if score > best_score {
            best_score = score;
            best_group = group;
        }
    }
    best_group.sort_by_key(|c| c.min_x);
    best_group
}

/// 在明显过宽的连通域垂直投影谷底尝试切分粘连字符（保留公开辅助 API）
pub fn split_wide_components(
    mask: &[u8],
    img_w: usize,
    comps: Vec<ConnectedComponent>,
) -> Vec<ConnectedComponent> {
    if comps.is_empty() {
        return comps;
    }
    let mut widths: Vec<usize> = comps.iter().map(ConnectedComponent::width).collect();
    widths.sort_unstable();
    let ref_w = widths[widths.len() / 2].max(4);

    let mut out = Vec::with_capacity(comps.len());
    for comp in comps {
        let cw = comp.width();
        let ch = comp.height();
        if cw > (ref_w * 3) / 2 && cw as f32 > ch as f32 * 1.15 {
            let mut best_dx = None;
            let mut best_val = usize::MAX;
            let lo = (cw / 4).max(2);
            let hi = (cw * 3 / 4).min(cw.saturating_sub(2));
            for dx in lo..=hi {
                let x = comp.min_x + dx;
                let mut cnt = 0usize;
                for y in comp.min_y..=comp.max_y {
                    if mask[y * img_w + x] != 0 {
                        cnt += 1;
                    }
                }
                if cnt < best_val {
                    best_val = cnt;
                    best_dx = Some(dx);
                }
            }
            if let Some(dx) = best_dx
                && best_val <= (ch / 3).max(2)
            {
                let split_x = comp.min_x + dx;
                let left = ConnectedComponent {
                    min_x: comp.min_x,
                    max_x: split_x.saturating_sub(1),
                    min_y: comp.min_y,
                    max_y: comp.max_y,
                    area: comp.area / 2,
                };
                let right = ConnectedComponent {
                    min_x: split_x + 1,
                    max_x: comp.max_x,
                    min_y: comp.min_y,
                    max_y: comp.max_y,
                    area: comp.area - comp.area / 2,
                };
                if left.min_x <= left.max_x {
                    out.push(left);
                }
                if right.min_x <= right.max_x {
                    out.push(right);
                }
                continue;
            }
        }
        out.push(comp);
    }
    out.sort_by_key(|c| c.min_x);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font_bank::offline_font_bank;
    use crate::text_match::resample_bilinear;
    use image::Rgba;

    #[allow(clippy::too_many_arguments)]
    fn draw_glyph(
        img: &mut RgbaImage,
        ch: char,
        x0: u32,
        y0: u32,
        gw: u32,
        gh: u32,
        thick: u32,
        fg: Rgba<u8>,
    ) {
        let mut rect = |rx: u32, ry: u32, rw: u32, rh: u32| {
            for y in ry..(ry + rh).min(img.height()) {
                for x in rx..(rx + rw).min(img.width()) {
                    img.put_pixel(x, y, fg);
                }
            }
        };
        let t = thick.max(1);
        let mid_y = y0 + gh / 2 - t / 2;
        let top_h = (gh / 2).max(t);
        let bot_h = gh.saturating_sub(gh / 2).max(t);
        match ch {
            '0' => {
                rect(x0, y0, gw, t);
                rect(x0, y0 + gh - t, gw, t);
                rect(x0, y0, t, gh);
                rect(x0 + gw - t, y0, t, gh);
            }
            '1' => {
                let cx = x0 + gw / 2 - t / 2;
                rect(cx, y0, t, gh);
            }
            '2' => {
                rect(x0, y0, gw, t);
                rect(x0 + gw - t, y0, t, top_h);
                rect(x0, mid_y, gw, t);
                rect(x0, mid_y, t, bot_h);
                rect(x0, y0 + gh - t, gw, t);
            }
            '3' => {
                rect(x0, y0, gw, t);
                rect(x0, mid_y, gw, t);
                rect(x0, y0 + gh - t, gw, t);
                rect(x0 + gw - t, y0, t, gh);
            }
            '4' => {
                rect(x0, y0, t, top_h + t);
                rect(x0, mid_y, gw, t);
                rect(x0 + gw - t, y0, t, gh);
            }
            '5' => {
                rect(x0, y0, gw, t);
                rect(x0, y0, t, top_h);
                rect(x0, mid_y, gw, t);
                rect(x0 + gw - t, mid_y, t, bot_h);
                rect(x0, y0 + gh - t, gw, t);
            }
            '6' => {
                rect(x0, y0, gw, t);
                rect(x0, y0, t, gh);
                rect(x0, mid_y, gw, t);
                rect(x0 + gw - t, mid_y, t, bot_h);
                rect(x0, y0 + gh - t, gw, t);
            }
            '7' => {
                rect(x0, y0, gw, t);
                rect(x0 + gw - t, y0, t, gh);
            }
            '8' => {
                rect(x0, y0, gw, t);
                rect(x0, mid_y, gw, t);
                rect(x0, y0 + gh - t, gw, t);
                rect(x0, y0, t, gh);
                rect(x0 + gw - t, y0, t, gh);
            }
            '9' => {
                rect(x0, y0, gw, t);
                rect(x0, y0, t, top_h + t);
                rect(x0, mid_y, gw, t);
                rect(x0 + gw - t, y0, t, gh);
                rect(x0, y0 + gh - t, gw, t);
            }
            '/' => {
                for dy in 0..gh {
                    let fx = (gw.saturating_sub(t)) as f32 * (1.0 - dy as f32 / gh.max(1) as f32);
                    rect(x0 + fx.round() as u32, y0 + dy, t, 1);
                }
            }
            ',' => {
                let cw = t.max(2);
                let cy = y0 + gh.saturating_sub(t * 2);
                rect(x0 + gw / 2, cy, cw, t);
                rect(x0 + (gw / 2).saturating_sub(1), cy + t, cw, t);
            }
            ':' => {
                let dot = (t + 1).max(2);
                let cx = x0 + gw / 2 - dot / 2;
                rect(cx, y0 + gh / 4, dot, dot);
                rect(cx, y0 + (gh * 3) / 4 - dot, dot, dot);
            }
            _ => {}
        }
    }

    fn render_colored_segments(
        segments: &[(&str, Rgba<u8>)],
        bg: Rgba<u8>,
        scale_pct: u32,
    ) -> RgbaImage {
        let gh = ((12 * scale_pct) / 100).max(10);
        let gw_digit = ((8 * scale_pct) / 100).max(6);
        let gw_one = ((3 * scale_pct) / 100).max(2);
        let gw_punct = ((4 * scale_pct) / 100).max(3);
        let thick = ((2 * scale_pct) / 100).max(1);
        let gap = ((3 * scale_pct) / 100).max(2);
        let pad = ((6 * scale_pct) / 100).max(4);

        let mut total_w = pad * 2;
        for (text, _) in segments {
            for ch in text.chars() {
                total_w += match ch {
                    ' ' => gap * 2,
                    '1' => gw_one + gap,
                    ',' | ':' => gw_punct + gap,
                    '/' => gw_digit + gap,
                    _ => gw_digit + gap,
                };
            }
        }
        let mut img = RgbaImage::from_pixel(total_w, gh + pad * 2, bg);
        let mut x = pad;
        for (text, fg) in segments {
            for ch in text.chars() {
                if ch == ' ' {
                    x += gap * 2;
                    continue;
                }
                let gw = match ch {
                    '1' => gw_one,
                    ',' | ':' => gw_punct,
                    _ => gw_digit,
                };
                draw_glyph(&mut img, ch, x, pad, gw, gh, thick, *fg);
                x += gw + gap;
            }
        }
        img
    }

    fn render_ttf_segments(
        segments: &[(&str, Rgba<u8>)],
        px_size: f32,
        bg: Rgba<u8>,
    ) -> Option<RgbaImage> {
        let bank = offline_font_bank();
        let templates = &bank.regular.base_with_slash;
        let colon_tmpl = bank.regular.base_with_colon.iter().find(|t| t.ch == ':')?;
        let target_h = (px_size * 0.72).round().max(10.0) as usize;
        let gap = (px_size * 0.08).round().max(1.0) as usize;
        let space_w = (px_size * 0.30).round().max(3.0) as usize;
        let pad_x = 10usize;
        let pad_y = 8usize;

        let mut glyphs: Vec<(usize, usize, Vec<f32>, Rgba<u8>)> = Vec::new();
        let mut total_w = pad_x * 2;
        for (text, fg) in segments {
            for ch in text.chars() {
                if ch == ' ' {
                    total_w += space_w;
                    glyphs.push((space_w, 0, Vec::new(), *fg));
                    continue;
                }
                let tmpl = if ch == ':' {
                    colon_tmpl
                } else {
                    templates.iter().find(|t| t.ch == ch)?
                };
                let tw = ((tmpl.w as f32 / crate::font_bank::CANON_H as f32) * target_h as f32)
                    .round()
                    .max(2.0) as usize;
                let resampled =
                    resample_bilinear(&tmpl.raw, tmpl.w, crate::font_bank::CANON_H, tw, target_h);
                total_w += tw + gap;
                glyphs.push((tw, target_h, resampled, *fg));
            }
        }
        let w = total_w.max(24) as u32;
        let h = (target_h + pad_y * 2).max(20) as u32;
        let mut img = RgbaImage::from_pixel(w, h, bg);
        let mut pen_x = pad_x;
        for (gw, gh, buf, fg) in glyphs {
            if gh == 0 {
                pen_x += gw;
                continue;
            }
            for dy in 0..gh {
                for dx in 0..gw {
                    let a = buf[dy * gw + dx].clamp(0.0, 1.0);
                    if a <= 0.01 {
                        continue;
                    }
                    let px = img.get_pixel_mut((pen_x + dx) as u32, (pad_y + dy) as u32);
                    for c in 0..3 {
                        let blended = f32::from(px[c]) * (1.0 - a) + f32::from(fg[c]) * a;
                        px[c] = blended.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
            pen_x += gw + gap;
        }
        Some(img)
    }

    #[test]
    fn reads_thousand_commas_and_high_saturation_colored_numbers() {
        let dark_gray = Rgba([38, 38, 42, 255]);
        let dark_navy = Rgba([26, 40, 66, 255]);
        let white = Rgba([238, 240, 244, 255]);
        let bright_red = Rgba([248, 62, 62, 255]);
        let deep_red = Rgba([205, 48, 48, 255]);
        let bright_yellow = Rgba([252, 218, 68, 255]);
        let bright_green = Rgba([78, 236, 118, 255]);

        for scale in [100u32, 150, 200] {
            for (bg, fg) in [
                (dark_gray, bright_red),
                (dark_navy, bright_red),
                (dark_navy, deep_red),
            ] {
                let img = render_colored_segments(&[("8,000", fg)], bg, scale);
                let (val, conf) = read_uint(&img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .unwrap_or_else(|| panic!("red 8,000 failed at scale={scale}%"));
                assert_eq!(val, 8000, "scale={scale}%");
                assert!(conf > 0.55);
            }

            let yellow_img = render_colored_segments(&[("2,400", bright_yellow)], dark_navy, scale);
            assert_eq!(
                read_uint(&yellow_img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .map(|(v, _)| v),
                Some(2400)
            );
            let green_img = render_colored_segments(&[("3,313", bright_green)], dark_gray, scale);
            assert_eq!(
                read_uint(&green_img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .map(|(v, _)| v),
                Some(3313)
            );

            let credit_img =
                render_colored_segments(&[("3,313 / 30,000", white)], dark_gray, scale);
            let (credit_pair, _) =
                read_fraction(&credit_img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .unwrap_or_else(|| panic!("3,313 / 30,000 failed at scale={scale}%"));
            assert_eq!(credit_pair, ValuePair::new(3313, 30000));

            let research_img =
                render_colored_segments(&[("7,323 / 7,900", white)], dark_navy, scale);
            let (research_pair, _) =
                read_fraction(&research_img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .unwrap_or_else(|| panic!("7,323 / 7,900 failed at scale={scale}%"));
            assert_eq!(research_pair, ValuePair::new(7323, 7900));

            let capped_img = render_colored_segments(
                &[("8,000", bright_red), (" / 7,900", white)],
                dark_navy,
                scale,
            );
            let (capped_pair, _) =
                read_fraction(&capped_img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .unwrap_or_else(|| {
                        panic!("mixed red/white 8,000 / 7,900 failed at scale={scale}%")
                    });
            assert_eq!(capped_pair, ValuePair::new(8000, 7900));
        }

        for px_size in [18.0f32, 24.0, 30.0] {
            if let Some(img) = render_ttf_segments(
                &[("8,000", bright_red), (" / 7,900", white)],
                px_size,
                dark_navy,
            ) {
                let (pair, _) = read_fraction(&img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .unwrap_or_else(|| panic!("TTF red 8,000 / 7,900 failed at {px_size}px"));
                assert_eq!(pair, ValuePair::new(8000, 7900), "px_size={px_size}");
            }
            if let Some(img) = render_ttf_segments(&[("3,313 / 30,000", white)], px_size, dark_gray)
            {
                let (pair, _) = read_fraction(&img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .unwrap_or_else(|| panic!("TTF 3,313 / 30,000 failed at {px_size}px"));
                assert_eq!(pair, ValuePair::new(3313, 30000), "px_size={px_size}");
            }
            if let Some(img) = render_ttf_segments(&[("2,400", bright_yellow)], px_size, dark_navy)
            {
                let (val, _) = read_uint(&img, DigitReadMode::Panel(TextPolarity::AutoBlind))
                    .unwrap_or_else(|| panic!("TTF 2,400 failed at {px_size}px"));
                assert_eq!(val, 2400, "px_size={px_size}");
            }
        }
    }

    #[test]
    fn reads_mmss_countdown_with_colon_and_rejects_invalid_inputs() {
        let dark_gray = Rgba([38, 38, 42, 255]);
        let dark_navy = Rgba([26, 40, 66, 255]);
        let white = Rgba([238, 240, 244, 255]);
        let bright_red = Rgba([248, 66, 66, 255]);
        let bright_yellow = Rgba([252, 218, 68, 255]);
        let mode = DigitReadMode::Panel(TextPolarity::AutoBlind);

        for scale in [100u32, 150, 200] {
            for (text, fg, bg, expected_secs) in [
                ("04:30", white, dark_gray, 270u32),
                ("00:00", bright_red, dark_navy, 0u32),
                ("12:59", bright_yellow, dark_navy, 779u32),
                ("5:07", white, dark_gray, 307u32),
            ] {
                let img = render_colored_segments(&[(text, fg)], bg, scale);
                let raw = read_digit_string_with_delimiters(&img, mode, false, true)
                    .unwrap_or_else(|| {
                        panic!("raw colon string failed for {text} at scale={scale}%")
                    });
                assert_eq!(raw.text, text, "scale={scale}%");

                let (secs, conf) = read_mmss(&img, mode)
                    .unwrap_or_else(|| panic!("read_mmss failed for {text} at scale={scale}%"));
                assert_eq!(secs, expected_secs, "text={text}, scale={scale}%");
                assert!(conf > 0.55);
            }

            let plain_num = render_colored_segments(&[("2400", white)], dark_gray, scale);
            assert!(read_mmss(&plain_num, mode).is_none());

            let invalid_sec = render_colored_segments(&[("04:75", white)], dark_gray, scale);
            assert!(read_mmss(&invalid_sec, mode).is_none());
        }

        for px_size in [18.0f32, 24.0, 30.0] {
            if let Some(img) = render_ttf_segments(&[("04:30", bright_yellow)], px_size, dark_navy)
            {
                let raw = read_digit_string_with_delimiters(&img, mode, false, true)
                    .unwrap_or_else(|| panic!("TTF raw 04:30 failed at {px_size}px"));
                assert_eq!(raw.text, "04:30", "TTF raw text mismatch at {px_size}px");
                let (secs, _) = read_mmss(&img, mode)
                    .unwrap_or_else(|| panic!("TTF 04:30 failed at {px_size}px"));
                assert_eq!(secs, 270, "px_size={px_size}");
            }
        }
    }

    #[test]
    fn public_binarize_and_component_helpers_work_consistently() {
        let img = render_colored_segments(
            &[("04:30", Rgba([248, 62, 62, 255]))],
            Rgba([26, 40, 66, 255]),
            150,
        );
        let (w, h) = img.dimensions();
        let mask = binarize_roi(&img, DigitReadMode::Panel(TextPolarity::AutoBlind))
            .expect("binarize_roi");
        assert_eq!(mask.len(), (w * h) as usize);

        let comps = extract_components(&mask, w as usize, h as usize);
        let line = select_dominant_line(&comps, h as usize);
        let split = split_wide_components(&mask, w as usize, line);
        assert_eq!(split.len(), 4, "04:30 has 4 digit components");

        let all_small = extract_components_min(&mask, w as usize, h as usize, 2, 1, 1);
        assert!(
            all_small.len() >= 6,
            "4 digits + 2 colon dots expected, got {}",
            all_small.len()
        );
    }

    #[test]
    fn reads_small_digits_inside_tall_padded_roi_and_ignores_thin_bars() {
        let dark_navy = Rgba([26, 40, 66, 255]);
        let white = Rgba([238, 240, 244, 255]);
        let bright_red = Rgba([248, 62, 62, 255]);
        let bright_yellow = Rgba([252, 218, 68, 255]);
        let mode = DigitReadMode::Panel(TextPolarity::AutoBlind);

        let pad_vertical = |src: &RgbaImage, extra_top: u32, extra_bot: u32, bg: Rgba<u8>| {
            let (w, h) = src.dimensions();
            let mut out = RgbaImage::from_pixel(w, h + extra_top + extra_bot, bg);
            for y in 0..h {
                for x in 0..w {
                    out.put_pixel(x, y + extra_top, *src.get_pixel(x, y));
                }
            }
            out
        };

        let raw_frac = render_colored_segments(
            &[("8,000", bright_red), (" / 7,900", white)],
            dark_navy,
            100,
        );
        let mut padded_frac = pad_vertical(&raw_frac, 16, 14, dark_navy);
        for y in 2..8 {
            for x in 6..padded_frac.width().saturating_sub(6) {
                padded_frac.put_pixel(x, y, white);
            }
        }
        let (pair, _) =
            read_fraction(&padded_frac, mode).expect("padded fraction with top bar must parse");
        assert_eq!(pair, ValuePair::new(8000, 7900));

        let raw_mmss = render_colored_segments(&[("04:30", bright_yellow)], dark_navy, 100);
        let padded_mmss = pad_vertical(&raw_mmss, 16, 14, dark_navy);
        let raw = read_digit_string_with_delimiters(&padded_mmss, mode, false, true)
            .expect("padded mmss raw text");
        assert_eq!(raw.text, "04:30");
        assert_eq!(read_mmss(&padded_mmss, mode).map(|(s, _)| s), Some(270));

        for px_size in [16.0f32, 18.0] {
            if let Some(img) = render_ttf_segments(
                &[("8,000", bright_red), (" / 7,900", white)],
                px_size,
                dark_navy,
            ) {
                let tall = pad_vertical(&img, 8, 8, dark_navy);
                let (pair, _) = read_fraction(&tall, mode)
                    .unwrap_or_else(|| panic!("tall padded TTF fraction failed at {px_size}px"));
                assert_eq!(pair, ValuePair::new(8000, 7900), "px_size={px_size}");
            }
            if let Some(img) = render_ttf_segments(&[("04:30", bright_yellow)], px_size, dark_navy)
            {
                let tall = pad_vertical(&img, 8, 8, dark_navy);
                let raw = read_digit_string_with_delimiters(&tall, mode, false, true)
                    .unwrap_or_else(|| panic!("tall padded TTF 04:30 failed at {px_size}px"));
                assert_eq!(raw.text, "04:30", "px_size={px_size}");
            }
        }
    }

    #[test]
    fn condensed_100pct_and_all_scales_distinguish_2_and_3_from_1() {
        let bg = Rgba([44, 44, 48, 255]);
        let fg = Rgba([228, 228, 224, 255]);
        let bank = offline_font_bank();

        let draw_condensed_digit =
            |img: &mut RgbaImage, ch: char, x0: u32, y0: u32, gw: u32, gh: u32, thick: u32| {
                let mut px = |x: u32, y: u32| {
                    if x < img.width() && y < img.height() {
                        img.put_pixel(x, y, fg);
                    }
                };
                match ch {
                    '2' => {
                        let t = thick.max(1);
                        for dy in 0..t {
                            for dx in 1..gw.saturating_sub(1).max(2) {
                                px(x0 + dx, y0 + dy);
                            }
                        }
                        let arc_end = y0 + (gh * 2) / 5;
                        for y in (y0 + 1)..=arc_end {
                            for dt in 0..t {
                                px(x0 + gw.saturating_sub(1 + dt), y);
                            }
                        }
                        let diag_end = y0 + gh.saturating_sub(t);
                        let diag_span = diag_end.saturating_sub(arc_end).max(1);
                        for y in arc_end..diag_end {
                            let frac = (y - arc_end) as f32 / diag_span as f32;
                            let diag_x =
                                x0 + ((1.0 - frac) * gw.saturating_sub(t) as f32).round() as u32;
                            for dt in 0..t {
                                px(diag_x + dt, y);
                            }
                        }
                        for dy in 0..t {
                            for dx in 0..gw {
                                px(x0 + dx, y0 + gh.saturating_sub(t) + dy);
                            }
                        }
                    }
                    '3' => {
                        let t = thick.max(1);
                        let mid_y = y0 + gh / 2;
                        for dy in 0..t {
                            for dx in 1..gw.saturating_sub(1).max(2) {
                                px(x0 + dx, y0 + dy);
                                px(x0 + dx, y0 + gh.saturating_sub(t) + dy);
                            }
                        }
                        for dy in 0..t {
                            for dx in (gw / 3)..gw {
                                px(x0 + dx, mid_y.saturating_sub(t / 2) + dy);
                            }
                        }
                        for y in (y0 + 1)..(y0 + gh.saturating_sub(1)) {
                            for dt in 0..t {
                                px(x0 + gw.saturating_sub(1 + dt), y);
                            }
                        }
                    }
                    '1' => draw_glyph(img, '1', x0, y0, gw, gh, thick.max(2), fg),
                    _ => draw_glyph(img, ch, x0, y0, gw, gh, thick, fg),
                }
            };

        for &(label, normal_w, one_w, slash_w, gh, thick) in &[
            ("60%", 5u32, 2u32, 4u32, 12u32, 1u32),
            ("80%", 5, 2, 4, 14, 1),
            ("100%-5x16", 5, 2, 5, 16, 1),
            ("100%-6x18", 6, 3, 5, 18, 1),
            ("100%-6x19", 6, 3, 5, 19, 1),
            ("100%-7x22", 7, 3, 6, 22, 1),
            ("120%", 7, 3, 6, 21, 2),
            ("150%", 10, 4, 8, 27, 2),
            ("200%", 13, 6, 10, 36, 2),
        ] {
            let render_line = |text: &str| -> RgbaImage {
                let gap = if gh >= 24 { 3 } else { 2 };
                let pad = 6u32;
                let total_w = pad * 2
                    + text
                        .chars()
                        .map(|c| {
                            let cw = match c {
                                '1' => one_w,
                                '/' => slash_w,
                                _ => normal_w,
                            };
                            cw + gap
                        })
                        .sum::<u32>();
                let mut img = RgbaImage::from_pixel(total_w, gh + pad * 2, bg);
                let mut cur_x = pad;
                for ch in text.chars() {
                    let gw = match ch {
                        '1' => one_w,
                        '/' => slash_w,
                        _ => normal_w,
                    };
                    draw_condensed_digit(&mut img, ch, cur_x, pad, gw, gh, thick);
                    cur_x += gw + gap;
                }
                img
            };

            for (text, expected_cur, expected_max) in [
                ("0/12300", 0u32, 12300u32),
                ("903/2500", 903, 2500),
                ("903/10500", 903, 10500),
                ("1234/56789", 1234, 56789),
                ("23/32", 23, 32),
                ("11/11", 11, 11),
            ] {
                let roi = render_line(text);
                let res = read_fraction_with_bank(
                    &roi,
                    DigitReadMode::Panel(TextPolarity::AutoBlind),
                    DigitFontFamily::Condensed,
                    bank,
                )
                .unwrap_or_else(|| panic!("{label} `{text}` returned None"));
                assert_eq!(
                    res.pair,
                    ValuePair::new(expected_cur, expected_max),
                    "{label}: `{text}` misread as {}/{}",
                    res.pair.current,
                    res.pair.max
                );
            }

            let all_digits = render_line("0123456789");
            let res = read_digit_string_with_bank(
                &all_digits,
                DigitReadMode::Panel(TextPolarity::AutoBlind),
                false,
                false,
                DigitFontFamily::Condensed,
                bank,
            )
            .unwrap_or_else(|| panic!("{label} 0123456789 returned None"));
            assert_eq!(res.text, "0123456789", "{label}: 0..9 mismatch");
        }
    }
}
