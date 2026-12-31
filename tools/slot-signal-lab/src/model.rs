use std::collections::VecDeque;

use craft_sim::{DoHJob, ExpertAction};
use ffprofile::PixelRect;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use vision::{
    IconAvailabilityAssessment, IconAvailabilityConfig, IconAvailabilityState, IconLuminanceChroma,
    IconSampleRegionKind, IconSignalSample, SPECIALIST_AVAILABILITY_ACTIONS,
    classify_icon_against_baseline, classify_icon_cold_start, sanitize_bright_reference_gain,
    shipped_icon_reference, update_self_baseline_guarded,
};

/// Consecutive identical non-`Unknown` frames required before committing the debounced state
/// (matches `SPECIALIST_AVAILABILITY_DEBOUNCE_FRAMES` in `icexiv-craft-helper`).
pub const DEBOUNCE_REQUIRED_FRAMES: u8 = 3;

/// Active data source for the lab dashboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataSourceMode {
    #[default]
    Live,
    Sim,
    Replay,
}

impl DataSourceMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Live => "实机采集",
            Self::Sim => "模拟演示",
            Self::Replay => "离线回放",
        }
    }
}

/// Quick category filter in the left slot selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SlotFilter {
    #[default]
    Specialist,
    Cosmic,
    All,
}

impl SlotFilter {
    pub const ALL: [Self; 3] = [Self::Specialist, Self::Cosmic, Self::All];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Specialist => "专家与绝技",
            Self::Cosmic => "宇宙技能",
            Self::All => "全部",
        }
    }
}

/// Unique identifier for a hotbar or `_ActionContents` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlotKey {
    /// `0..=9` for Hotbar 1–10; `255` for `_ActionContents` duty action widget.
    pub bar: u8,
    /// `0..=11` for Hotbar slots 1–12; `0..=1` for `_ActionContents` left/right slot.
    pub slot: u8,
    pub is_duty_action: bool,
}

impl SlotKey {
    pub const fn hotbar(bar: u8, slot: u8) -> Self {
        Self {
            bar,
            slot,
            is_duty_action: false,
        }
    }

    pub const fn duty(slot: u8) -> Self {
        Self {
            bar: 255,
            slot,
            is_duty_action: true,
        }
    }

    pub fn display_code(self) -> String {
        if self.is_duty_action {
            format!("任务-{}", self.slot + 1)
        } else {
            format!("H{}-{:02}", self.bar + 1, self.slot + 1)
        }
    }
}

/// Descriptor for an enumerated hotbar or `_ActionContents` slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotDescriptor {
    pub key: SlotKey,
    pub job: DoHJob,
    pub action: Option<ExpertAction>,
    pub action_name: String,
    pub shortcut: Option<String>,
    pub alpha: u8,
    pub rect: Option<PixelRect>,
    pub region_kind: IconSampleRegionKind,
    pub hud_visible: bool,
}

impl SlotDescriptor {
    pub fn matches_filter(&self, filter: SlotFilter, bar_filter: Option<u8>) -> bool {
        if let Some(bar) = bar_filter
            && self.key.bar != bar
        {
            return false;
        }
        match filter {
            SlotFilter::Specialist => self
                .action
                .is_some_and(|a| SPECIALIST_AVAILABILITY_ACTIONS.contains(&a)),
            SlotFilter::Cosmic => {
                self.key.is_duty_action
                    || matches!(
                        self.action,
                        Some(ExpertAction::StellarSteadyHand | ExpertAction::MaterialMiracle)
                    )
            }
            SlotFilter::All => true,
        }
    }
}

/// Five preset one-click event tags (hotkeys `1`–`5`) for ground-truth waveform annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventTagKind {
    BrightNormal,
    BrightHover,
    DisabledNormal,
    DisabledHover,
    TranslucentOrOccluded,
}

impl EventTagKind {
    pub const ALL: [Self; 5] = [
        Self::BrightNormal,
        Self::BrightHover,
        Self::DisabledNormal,
        Self::DisabledHover,
        Self::TranslucentOrOccluded,
    ];

    pub const fn hotkey_digit(self) -> u8 {
        match self {
            Self::BrightNormal => 1,
            Self::BrightHover => 2,
            Self::DisabledNormal => 3,
            Self::DisabledHover => 4,
            Self::TranslucentOrOccluded => 5,
        }
    }

    pub const fn label_cn(self) -> &'static str {
        match self {
            Self::BrightNormal => "亮态正常",
            Self::BrightHover => "亮态悬停",
            Self::DisabledNormal => "置灰正常",
            Self::DisabledHover => "置灰悬停",
            Self::TranslucentOrOccluded => "半透明/遮挡",
        }
    }

    pub const fn short_label_cn(self) -> &'static str {
        match self {
            Self::BrightNormal => "亮态",
            Self::BrightHover => "亮悬停",
            Self::DisabledNormal => "置灰",
            Self::DisabledHover => "灰悬停",
            Self::TranslucentOrOccluded => "半透/挡",
        }
    }
}

/// Basis explaining which branch of `icon_availability` produced the raw verdict.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssessmentBasis {
    SelfBaseline,
    ColdStart,
    TranslucentGuarded,
    GcdSuppressed,
    #[default]
    Unavailable,
}

impl AssessmentBasis {
    pub const fn label_cn(self) -> &'static str {
        match self {
            Self::SelfBaseline => "自基线",
            Self::ColdStart => "冷启动",
            Self::TranslucentGuarded => "半透明保护",
            Self::GcdSuppressed => "GCD 抑制",
            Self::Unavailable => "无参考/越界",
        }
    }
}

/// Serialized sample feature block for each frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordedSampleFeatures {
    pub mean_v: f32,
    pub p90_v: f32,
    pub p10_v: f32,
    pub mean_chroma: f32,
    pub p90_chroma: f32,
    pub chroma_over_v: f32,
    pub sample_count: u32,
}

impl From<IconSignalSample> for RecordedSampleFeatures {
    fn from(s: IconSignalSample) -> Self {
        Self {
            mean_v: s.base.mean_v,
            p90_v: s.base.p90_v,
            p10_v: s.p10_v,
            mean_chroma: s.base.mean_chroma,
            p90_chroma: s.base.p90_chroma,
            chroma_over_v: s.chroma_over_v(),
            sample_count: s.base.sample_count,
        }
    }
}

impl RecordedSampleFeatures {
    /// Reconstruct an [`IconSignalSample`] (including `p10_v`) for offline replay recomputation.
    pub fn to_icon_signal(self) -> IconSignalSample {
        IconSignalSample {
            base: IconLuminanceChroma {
                mean_v: self.mean_v,
                p90_v: self.p90_v,
                p10_v: self.p10_v,
                mean_chroma: self.mean_chroma,
                p90_chroma: self.p90_chroma,
                sample_count: self.sample_count,
            },
            p10_v: self.p10_v,
        }
    }
}

/// Serialized ratio block for each frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordedRatios {
    pub v_ratio: Option<f32>,
    pub chroma_ratio: Option<f32>,
    pub p90_v_ratio: Option<f32>,
    pub p90_chroma_ratio: Option<f32>,
    pub bright_reference_gain: Option<f32>,
    /// Physical de-veiled state gain `g_hat = s / (1 - alpha_hat)` (Bright ≈ 1.0, Disabled ≈ 0.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g_hat: Option<f32>,
    /// Physical de-veiled hover/click white-veil blend factor `alpha_hat ∈ [0.0, 0.65]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_hat: Option<f32>,
}

/// Compact summary for the optional compare slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareTelemetry {
    pub slot: SlotDescriptor,
    pub sample: RecordedSampleFeatures,
    pub ratios: RecordedRatios,
    pub self_baseline: Option<IconLuminanceChroma>,
    pub raw_state: IconAvailabilityState,
    pub raw_confidence: f32,
    pub debounced_state: IconAvailabilityState,
}

/// Single frame record stored in the rolling ring buffer and serialized as one JSONL line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalSamplePoint {
    pub schema_version: u32,
    pub seq: u64,
    pub timestamp_ms: u64,
    pub elapsed_s: f64,
    pub source: String,
    pub slot: SlotDescriptor,
    pub sample: RecordedSampleFeatures,
    pub ratios: RecordedRatios,
    pub self_baseline: Option<IconLuminanceChroma>,
    pub shipped_bright: Option<IconLuminanceChroma>,
    pub raw_assessment: IconAvailabilityAssessment,
    pub debounced_state: IconAvailabilityState,
    pub debounce_streak: u8,
    pub gcd_active: bool,
    pub basis: AssessmentBasis,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare: Option<CompareTelemetry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub event_tags: Vec<EventTagKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop_png_base64: Option<String>,
}

/// Result of advancing a single-slot tracker by one sample frame.
#[derive(Debug, Clone)]
pub struct TrackerStepOutput {
    pub sample: RecordedSampleFeatures,
    pub ratios: RecordedRatios,
    pub self_baseline: Option<IconLuminanceChroma>,
    pub shipped_bright: Option<IconLuminanceChroma>,
    pub raw_assessment: IconAvailabilityAssessment,
    pub debounced_state: IconAvailabilityState,
    pub debounce_streak: u8,
    pub basis: AssessmentBasis,
}

/// Single-slot availability tracker mirroring `HotbarSpecialistAvailabilityDetector` + 3-frame
/// debouncer identically without altering `vision::icon_availability`.
#[derive(Debug, Clone)]
pub struct SingleSlotTracker {
    config: IconAvailabilityConfig,
    self_baseline: Option<IconLuminanceChroma>,
    last_state: Option<IconAvailabilityState>,
    bright_samples: u32,
    pending_debounce: Option<(IconAvailabilityState, u8)>,
    debounced_state: IconAvailabilityState,
}

impl Default for SingleSlotTracker {
    fn default() -> Self {
        Self::new(IconAvailabilityConfig::default())
    }
}

impl SingleSlotTracker {
    pub fn new(config: IconAvailabilityConfig) -> Self {
        Self {
            config,
            self_baseline: None,
            last_state: None,
            bright_samples: 0,
            pending_debounce: None,
            debounced_state: IconAvailabilityState::Unknown,
        }
    }

    pub fn reset(&mut self) {
        self.self_baseline = None;
        self.last_state = None;
        self.bright_samples = 0;
        self.pending_debounce = None;
        self.debounced_state = IconAvailabilityState::Unknown;
    }

    /// Observe one sampled slot feature frame using the exact same `vision::icon_availability`
    /// classification calls and baseline update rules as `HotbarSpecialistAvailabilityDetector`.
    pub fn observe(
        &mut self,
        slot: &SlotDescriptor,
        signal: IconSignalSample,
        bright_reference_gain: Option<f32>,
        gcd_active: bool,
    ) -> TrackerStepOutput {
        let sample_features = RecordedSampleFeatures::from(signal);
        let shipped_ref = slot
            .action
            .and_then(|a| shipped_icon_reference(a, slot.region_kind));
        let shipped_bright = shipped_ref.map(|r| r.bright);

        if gcd_active {
            let target = self.self_baseline.or_else(|| {
                shipped_bright
                    .map(|b| b.scaled(sanitize_bright_reference_gain(bright_reference_gain)))
            });
            // Compute read-only g_hat / alpha_hat during GCD for oscilloscope continuity without
            // mutating baseline, last_state, or debounced verdict.
            let diag_assess = if let Some(base) = self.self_baseline {
                classify_icon_against_baseline(signal.base, base, self.last_state, &self.config)
            } else if let Some(reference) = shipped_ref {
                classify_icon_cold_start(
                    signal.base,
                    reference,
                    slot.alpha,
                    bright_reference_gain,
                    self.last_state,
                    &self.config,
                )
            } else {
                IconAvailabilityAssessment::default()
            };
            let mut ratios =
                compute_ratios(signal.base, target, bright_reference_gain, &self.config);
            ratios.g_hat = diag_assess.state_gain;
            ratios.alpha_hat = diag_assess.veil_alpha;
            return TrackerStepOutput {
                sample: sample_features,
                ratios,
                self_baseline: self.self_baseline,
                shipped_bright,
                raw_assessment: IconAvailabilityAssessment::default(),
                debounced_state: self.debounced_state,
                debounce_streak: self.pending_debounce.map_or(0, |(_, s)| s),
                basis: AssessmentBasis::GcdSuppressed,
            };
        }

        let (assessment, basis, target_used) = if let Some(base) = self.self_baseline {
            let a =
                classify_icon_against_baseline(signal.base, base, self.last_state, &self.config);
            (a, AssessmentBasis::SelfBaseline, Some(base))
        } else if let Some(reference) = shipped_ref {
            if slot.alpha < self.config.min_opaque_alpha_for_cold_start {
                (
                    IconAvailabilityAssessment::default(),
                    AssessmentBasis::TranslucentGuarded,
                    Some(
                        reference
                            .bright
                            .scaled(sanitize_bright_reference_gain(bright_reference_gain)),
                    ),
                )
            } else {
                let a = classify_icon_cold_start(
                    signal.base,
                    reference,
                    slot.alpha,
                    bright_reference_gain,
                    self.last_state,
                    &self.config,
                );
                let scaled = reference
                    .bright
                    .scaled(sanitize_bright_reference_gain(bright_reference_gain));
                (a, AssessmentBasis::ColdStart, Some(scaled))
            }
        } else if signal.base.mean_v >= self.config.min_valid_baseline_v {
            // For arbitrary non-shipped hotbar actions (e.g. BasicSynthesis / Observe),
            // bootstrap self-baseline from the first valid frame so the user can inspect any slot.
            self.self_baseline = Some(signal.base);
            self.last_state = Some(IconAvailabilityState::Bright);
            self.bright_samples = 1;
            let a = classify_icon_against_baseline(
                signal.base,
                signal.base,
                self.last_state,
                &self.config,
            );
            (a, AssessmentBasis::SelfBaseline, Some(signal.base))
        } else {
            (
                IconAvailabilityAssessment::default(),
                AssessmentBasis::Unavailable,
                None,
            )
        };

        let mut ratios = compute_ratios(
            signal.base,
            target_used,
            bright_reference_gain,
            &self.config,
        );
        ratios.g_hat = assessment.state_gain;
        ratios.alpha_hat = assessment.veil_alpha;

        if assessment.state != IconAvailabilityState::Unknown {
            self.last_state = Some(assessment.state);
        }

        // Exact mirror of `HotbarSpecialistAvailabilityDetector::observe_frame` guarded baseline rule.
        if update_self_baseline_guarded(
            &mut self.self_baseline,
            signal.base,
            assessment,
            shipped_ref,
            bright_reference_gain,
            &self.config,
        ) {
            self.bright_samples = self.bright_samples.saturating_add(1);
        }

        // Exact 3-frame debouncer matching `icexiv-craft-helper/src/runtime.rs`.
        let streak = if assessment.state == IconAvailabilityState::Unknown {
            self.pending_debounce = None;
            0
        } else {
            let next_streak = match self.pending_debounce {
                Some((prev, n)) if prev == assessment.state => n.saturating_add(1),
                _ => 1,
            };
            self.pending_debounce = Some((assessment.state, next_streak));
            if next_streak >= DEBOUNCE_REQUIRED_FRAMES {
                self.debounced_state = assessment.state;
            }
            next_streak
        };

        TrackerStepOutput {
            sample: sample_features,
            ratios,
            self_baseline: self.self_baseline,
            shipped_bright,
            raw_assessment: assessment,
            debounced_state: self.debounced_state,
            debounce_streak: streak,
            basis,
        }
    }
}

pub fn compute_ratios(
    sample: IconLuminanceChroma,
    target: Option<IconLuminanceChroma>,
    bright_reference_gain: Option<f32>,
    cfg: &IconAvailabilityConfig,
) -> RecordedRatios {
    let Some(target) = target else {
        return RecordedRatios {
            bright_reference_gain,
            ..Default::default()
        };
    };
    if sample.sample_count == 0 || target.mean_v < cfg.min_valid_baseline_v {
        return RecordedRatios {
            bright_reference_gain,
            ..Default::default()
        };
    }

    let v_ratio = Some((sample.mean_v / target.mean_v).clamp(0.0, 2.5));
    let chroma_ratio = if target.mean_chroma >= cfg.min_chroma_for_check {
        Some((sample.mean_chroma / target.mean_chroma).clamp(0.0, 2.5))
    } else {
        None
    };
    let p90_v_ratio = if target.p90_v >= cfg.min_valid_baseline_v {
        Some((sample.p90_v / target.p90_v).clamp(0.0, 2.5))
    } else {
        None
    };
    let p90_chroma_ratio = if target.p90_chroma >= cfg.min_chroma_for_check {
        Some((sample.p90_chroma / target.p90_chroma).clamp(0.0, 2.5))
    } else {
        None
    };

    RecordedRatios {
        v_ratio,
        chroma_ratio,
        p90_v_ratio,
        p90_chroma_ratio,
        bright_reference_gain,
        g_hat: None,
        alpha_hat: None,
    }
}

/// Bounded ring buffer (unlimited capacity when `max_len == None`, e.g. offline replay).
#[derive(Debug, Clone)]
pub struct SignalRingBuffer {
    samples: VecDeque<SignalSamplePoint>,
    max_len: Option<usize>,
}

impl SignalRingBuffer {
    pub fn with_capacity(max_len: Option<usize>) -> Self {
        let cap = max_len.unwrap_or(512).min(4096);
        Self {
            samples: VecDeque::with_capacity(cap),
            max_len,
        }
    }

    pub fn push(&mut self, point: SignalSamplePoint) {
        if let Some(limit) = self.max_len {
            while self.samples.len() >= limit {
                self.samples.pop_front();
            }
        }
        self.samples.push_back(point);
    }

    pub fn clear(&mut self) {
        self.samples.clear();
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn iter(&self) -> std::collections::vec_deque::Iter<'_, SignalSamplePoint> {
        self.samples.iter()
    }

    pub fn back(&self) -> Option<&SignalSamplePoint> {
        self.samples.back()
    }

    pub fn back_mut(&mut self) -> Option<&mut SignalSamplePoint> {
        self.samples.back_mut()
    }

    pub fn front(&self) -> Option<&SignalSamplePoint> {
        self.samples.front()
    }

    pub fn set_max_len(&mut self, max_len: Option<usize>) {
        self.max_len = max_len;
        if let Some(limit) = max_len {
            while self.samples.len() > limit {
                self.samples.pop_front();
            }
        }
    }
}

/// Crop a rectangular region from `frame` safely (clamped to bounds), returning `None` if empty.
pub fn crop_slot_rgba(frame: &RgbaImage, rect: PixelRect) -> Option<RgbaImage> {
    let (fw, fh) = frame.dimensions();
    if fw == 0 || fh == 0 {
        return None;
    }
    let clamped = rect.clamp_to_frame(fw, fh);
    let x0 = clamped.x.floor() as u32;
    let y0 = clamped.y.floor() as u32;
    let w = clamped.width.round().max(0.0) as u32;
    let h = clamped.height.round().max(0.0) as u32;
    if w == 0 || h == 0 || x0 >= fw || y0 >= fh {
        return None;
    }
    let cw = w.min(fw - x0);
    let ch = h.min(fh - y0);
    let mut out = RgbaImage::new(cw, ch);
    for y in 0..ch {
        for x in 0..cw {
            out.put_pixel(x, y, *frame.get_pixel(x0 + x, y0 + y));
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use craft_sim::{DoHJob, ExpertAction};
    use vision::{IconLuminanceChroma, IconSignalSample};

    use super::*;

    #[test]
    fn single_slot_tracker_three_frame_debounce_and_unknown_reset() {
        let slot = SlotDescriptor {
            key: SlotKey::hotbar(1, 2),
            job: DoHJob::Wvr,
            action: Some(ExpertAction::CarefulObservation),
            action_name: "设计变动".to_string(),
            shortcut: Some("F2".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        };
        let bright = IconSignalSample {
            base: IconLuminanceChroma {
                mean_v: 0.64,
                p90_v: 0.96,
                p10_v: 0.15,
                mean_chroma: 0.193,
                p90_chroma: 0.45,
                sample_count: 1575,
            },
            p10_v: 0.15,
        };
        let dim = IconSignalSample {
            base: IconLuminanceChroma {
                mean_v: 0.32,
                p90_v: 0.48,
                p10_v: 0.075,
                mean_chroma: 0.096,
                p90_chroma: 0.225,
                sample_count: 1575,
            },
            p10_v: 0.075,
        };

        let mut tracker = SingleSlotTracker::default();
        // Frames 1 & 2: Bright raw, debounced still Unknown until 3rd consecutive Bright
        let o1 = tracker.observe(&slot, bright, Some(1.0), false);
        assert_eq!(o1.raw_assessment.state, IconAvailabilityState::Bright);
        assert_eq!(o1.debounced_state, IconAvailabilityState::Unknown);
        assert_eq!(o1.debounce_streak, 1);

        let o2 = tracker.observe(&slot, bright, Some(1.0), false);
        assert_eq!(o2.debounced_state, IconAvailabilityState::Unknown);
        assert_eq!(o2.debounce_streak, 2);

        let o3 = tracker.observe(&slot, bright, Some(1.0), false);
        assert_eq!(o3.debounced_state, IconAvailabilityState::Bright);
        assert_eq!(o3.debounce_streak, 3);

        // Two Disabled frames do not yet flip debounced away from Bright
        let d1 = tracker.observe(&slot, dim, Some(1.0), false);
        assert_eq!(d1.raw_assessment.state, IconAvailabilityState::Disabled);
        assert_eq!(d1.debounced_state, IconAvailabilityState::Bright);
        assert_eq!(d1.debounce_streak, 1);

        let d2 = tracker.observe(&slot, dim, Some(1.0), false);
        assert_eq!(d2.debounced_state, IconAvailabilityState::Bright);
        assert_eq!(d2.debounce_streak, 2);

        // Third consecutive Disabled frame commits Disabled
        let d3 = tracker.observe(&slot, dim, Some(1.0), false);
        assert_eq!(d3.debounced_state, IconAvailabilityState::Disabled);
        assert_eq!(d3.debounce_streak, 3);
    }
}
