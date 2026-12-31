use craft_sim::{DoHJob, ExpertAction};
use ffprofile::PixelRect;
use image::{Rgba, RgbaImage};
use vision::{IconSampleRegionKind, sample_icon_signal};

use crate::model::{
    CompareTelemetry, EventTagKind, SignalSamplePoint, SingleSlotTracker, SlotDescriptor, SlotKey,
};

/// Multi-phase simulation phase definitions illustrating the exact real-world signal patterns
/// (bright normal -> bright hover white-veil poisoning -> bright recovery -> 0.50x disabled ->
/// disabled hover white-veil lift).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimPhase {
    BrightNormal,
    BrightHoverPoison,
    BrightAfterPoison,
    DisabledNormal,
    DisabledHoverLift,
}

impl SimPhase {
    pub const CYCLE_SECS: f64 = 36.0;

    pub fn at(elapsed_s: f64) -> Self {
        let t = elapsed_s.rem_euclid(Self::CYCLE_SECS);
        if t < 8.0 {
            Self::BrightNormal
        } else if t < 15.0 {
            Self::BrightHoverPoison
        } else if t < 20.0 {
            Self::BrightAfterPoison
        } else if t < 28.0 {
            Self::DisabledNormal
        } else {
            Self::DisabledHoverLift
        }
    }

    pub const fn label_cn(self) -> &'static str {
        match self {
            Self::BrightNormal => "阶段1 · 正常亮态",
            Self::BrightHoverPoison => "阶段2 · 亮态悬停 (去白膜)",
            Self::BrightAfterPoison => "阶段3 · 悬停离开 (零漂移)",
            Self::DisabledNormal => "阶段4 · 无悬停 0.50× 置灰",
            Self::DisabledHoverLift => "阶段5 · 置灰悬停 (稳态判暗)",
        }
    }
}

/// Curated realistic FFXIV DoH hotbar + `_ActionContents` slot catalog for `--sim` mode.
pub fn sim_slot_catalog(job: DoHJob) -> Vec<SlotDescriptor> {
    vec![
        SlotDescriptor {
            key: SlotKey::hotbar(1, 2),
            job,
            action: Some(ExpertAction::CarefulObservation),
            action_name: ExpertAction::CarefulObservation.name_cn().to_string(),
            shortcut: Some("F2".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(1, 3),
            job,
            action: Some(ExpertAction::HeartAndSoul),
            action_name: ExpertAction::HeartAndSoul.name_cn().to_string(),
            shortcut: Some("F3".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(1, 4),
            job,
            action: Some(ExpertAction::QuickInnovation),
            action_name: ExpertAction::QuickInnovation.name_cn().to_string(),
            shortcut: Some("F4".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(1, 5),
            job,
            action: Some(ExpertAction::TrainedPerfection),
            action_name: ExpertAction::TrainedPerfection.name_cn().to_string(),
            shortcut: Some("F5".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::duty(0),
            job,
            action: Some(ExpertAction::StellarSteadyHand),
            action_name: "宇宙稳手 (任务指令1)".to_string(),
            shortcut: Some("Alt+1".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::DutyActionBody,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(2, 0),
            job,
            action: Some(ExpertAction::MaterialMiracle),
            action_name: ExpertAction::MaterialMiracle.name_cn().to_string(),
            shortcut: Some("Alt+2".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(0, 0),
            job,
            action: Some(ExpertAction::BasicSynthesis),
            action_name: ExpertAction::BasicSynthesis.name_cn().to_string(),
            shortcut: Some("1".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(0, 1),
            job,
            action: Some(ExpertAction::Innovation),
            action_name: ExpertAction::Innovation.name_cn().to_string(),
            shortcut: Some("2".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(0, 2),
            job,
            action: Some(ExpertAction::Veneration),
            action_name: ExpertAction::Veneration.name_cn().to_string(),
            shortcut: Some("3".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
        SlotDescriptor {
            key: SlotKey::hotbar(3, 0),
            job,
            action: Some(ExpertAction::CarefulObservation),
            action_name: "设计变动 (半透明副栏)".to_string(),
            shortcut: None,
            alpha: 165,
            rect: Some(PixelRect::new(0.0, 0.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        },
    ]
}

/// Deterministic multi-phase slot simulator synthesizing realistic 56×56 RGBA slot icons and
/// running them through the exact `vision::sample_icon_signal` + `SingleSlotTracker` pipeline.
pub struct SimGenerator {
    seq: u64,
    elapsed_s: f64,
    base_timestamp_ms: u64,
    last_phase: Option<SimPhase>,
}

impl Default for SimGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl SimGenerator {
    pub fn new() -> Self {
        Self {
            seq: 0,
            elapsed_s: 0.0,
            base_timestamp_ms: 1_798_500_000_000,
            last_phase: None,
        }
    }

    pub fn reset(&mut self) {
        self.seq = 0;
        self.elapsed_s = 0.0;
        self.last_phase = None;
    }

    pub fn current_phase(&self) -> SimPhase {
        SimPhase::at(self.elapsed_s)
    }

    /// Generate the next simulated frame at `elapsed_s += dt_s`, returning the sampled telemetry
    /// point plus the synthetic primary and optional compare RGBA slot crops.
    pub fn step(
        &mut self,
        dt_s: f64,
        primary_slot: &SlotDescriptor,
        primary_tracker: &mut SingleSlotTracker,
        compare_slot: Option<&SlotDescriptor>,
        compare_tracker: &mut SingleSlotTracker,
    ) -> (SignalSamplePoint, RgbaImage, Option<RgbaImage>) {
        self.seq = self.seq.saturating_add(1);
        self.elapsed_s += dt_s;
        let phase = SimPhase::at(self.elapsed_s);
        let t_cycle = self.elapsed_s.rem_euclid(SimPhase::CYCLE_SECS);

        // Emit automatic phase boundary event tags on first pass of each phase
        let mut auto_tags = Vec::new();
        if self.last_phase != Some(phase) {
            match phase {
                SimPhase::BrightNormal => auto_tags.push(EventTagKind::BrightNormal),
                SimPhase::BrightHoverPoison => auto_tags.push(EventTagKind::BrightHover),
                SimPhase::BrightAfterPoison => {}
                SimPhase::DisabledNormal => auto_tags.push(EventTagKind::DisabledNormal),
                SimPhase::DisabledHoverLift => auto_tags.push(EventTagKind::DisabledHover),
            }
            self.last_phase = Some(phase);
        }

        // Smooth hover envelope inside hover phases (0.3s ramp in/out)
        let hover_veil = match phase {
            SimPhase::BrightHoverPoison => {
                let local = t_cycle - 8.0;
                let ramp = (local / 0.35).clamp(0.0, 1.0) * ((7.0 - local) / 0.35).clamp(0.0, 1.0);
                0.24 * ramp as f32
            }
            SimPhase::DisabledHoverLift => {
                let local = t_cycle - 28.0;
                let ramp = (local / 0.35).clamp(0.0, 1.0) * ((8.0 - local) / 0.35).clamp(0.0, 1.0);
                0.34 * ramp as f32
            }
            _ => 0.0,
        };
        let is_disabled = matches!(
            phase,
            SimPhase::DisabledNormal | SimPhase::DisabledHoverLift
        );

        let jitter = deterministic_micro_noise(self.seq, 0);
        let gain = 1.01 + 0.008 * (self.elapsed_s * 0.4).sin() as f32;

        let primary_crop = synthesize_slot_icon_crop(
            primary_slot.action,
            primary_slot.region_kind,
            is_disabled,
            hover_veil,
            primary_slot.alpha,
            jitter,
        );
        let slot_rect = PixelRect::new(0.0, 0.0, 56.0, 56.0);
        let primary_sig =
            sample_icon_signal(&primary_crop, slot_rect, primary_slot.region_kind.region())
                .expect("synthetic 56x56 icon always fits ROI");
        let primary_out = primary_tracker.observe(primary_slot, primary_sig, Some(gain), false);

        let mut compare_crop_out = None;
        let compare_telemetry = if let Some(cmp_slot) = compare_slot {
            // Compare slot stays bright during phases 1-3, dims during phases 4-5 WITHOUT hover
            // so the user can visually contrast hovered-disabled vs clean-disabled!
            let cmp_disabled = matches!(
                phase,
                SimPhase::DisabledNormal | SimPhase::DisabledHoverLift
            );
            let cmp_jitter = deterministic_micro_noise(self.seq, 17);
            let cmp_crop = synthesize_slot_icon_crop(
                cmp_slot.action,
                cmp_slot.region_kind,
                cmp_disabled,
                0.0,
                cmp_slot.alpha,
                cmp_jitter,
            );
            let cmp_sig = sample_icon_signal(&cmp_crop, slot_rect, cmp_slot.region_kind.region())
                .expect("synthetic compare icon fits ROI");
            let cmp_out = compare_tracker.observe(cmp_slot, cmp_sig, Some(gain), false);
            compare_crop_out = Some(cmp_crop);
            Some(CompareTelemetry {
                slot: cmp_slot.clone(),
                sample: cmp_out.sample,
                ratios: cmp_out.ratios,
                self_baseline: cmp_out.self_baseline,
                raw_state: cmp_out.raw_assessment.state,
                raw_confidence: cmp_out.raw_assessment.confidence,
                debounced_state: cmp_out.debounced_state,
            })
        } else {
            None
        };

        let point = SignalSamplePoint {
            schema_version: 1,
            seq: self.seq,
            timestamp_ms: self.base_timestamp_ms + (self.elapsed_s * 1000.0).round() as u64,
            elapsed_s: self.elapsed_s,
            source: "sim".to_string(),
            slot: primary_slot.clone(),
            sample: primary_out.sample,
            ratios: primary_out.ratios,
            self_baseline: primary_out.self_baseline,
            shipped_bright: primary_out.shipped_bright,
            raw_assessment: primary_out.raw_assessment,
            debounced_state: primary_out.debounced_state,
            debounce_streak: primary_out.debounce_streak,
            gcd_active: false,
            basis: primary_out.basis,
            compare: compare_telemetry,
            event_tags: auto_tags,
            crop_png_base64: None,
        };

        (point, primary_crop, compare_crop_out)
    }
}

fn deterministic_micro_noise(seq: u64, salt: u64) -> f32 {
    let mut x = seq
        .wrapping_mul(6364136223846793005)
        .wrapping_add(salt.wrapping_mul(1442695040888963407) | 1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    let unit = ((x & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
    unit * 0.008
}

/// Synthesize a crisp 56×56 RGBA FFXIV-style skill icon crop whose `HOTBAR_INNER` /
/// `DUTY_ACTION_BODY` statistics realistically match `shipped_icon_reference`, with:
/// - Gold/dark outer slot bevel frame,
/// - Top-left bright shortcut glyphs & bottom-left pink CP text (outside `HOTBAR_INNER`),
/// - Rich dark-floor + midtone + glowing emblem highlights inside the ROI,
/// - Authentic `0.50× MultiplyRGB` darkening when `is_disabled == true`,
/// - Realistic translucent white hover veil (`hover_veil ∈ 0..0.45`) lifting dark floor `p10_v`.
pub fn synthesize_slot_icon_crop(
    action: Option<ExpertAction>,
    region_kind: IconSampleRegionKind,
    is_disabled: bool,
    hover_veil: f32,
    alpha: u8,
    micro_jitter: f32,
) -> RgbaImage {
    let size = 56u32;
    let mut img = RgbaImage::new(size, size);

    // Choose icon palette closely approximating the real sqpack _hr1 textures
    let (bg_dark, mid_tone, highlight, accent): ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) =
        match action {
            // 设计变动: deep navy floor + vivid sapphire-parchment midtone + golden emblem (mean_v≈0.62, chroma≈0.22)
            Some(ExpertAction::CarefulObservation) => (
                [30.0, 34.0, 44.0],
                [122.0, 156.0, 196.0],
                [238.0, 214.0, 144.0],
                [96.0, 154.0, 214.0],
            ),
            // 专心致志: dark burgundy floor + amber-gold flame core (mean_v≈0.53, chroma≈0.20)
            Some(ExpertAction::HeartAndSoul) => (
                [28.0, 22.0, 26.0],
                [132.0, 96.0, 82.0],
                [254.0, 212.0, 136.0],
                [210.0, 88.0, 74.0],
            ),
            // 快速改革: deep teal + vivid amber/orange spark (mean_v≈0.68, chroma≈0.42)
            Some(ExpertAction::QuickInnovation) => (
                [30.0, 42.0, 56.0],
                [188.0, 126.0, 54.0],
                [254.0, 222.0, 92.0],
                [238.0, 152.0, 48.0],
            ),
            // 工匠的绝技: bright azure + golden anvil star (mean_v≈0.75, chroma≈0.44)
            Some(ExpertAction::TrainedPerfection) => (
                [36.0, 58.0, 82.0],
                [198.0, 156.0, 76.0],
                [248.0, 232.0, 128.0],
                [92.0, 198.0, 244.0],
            ),
            // 宇宙稳手: starlight indigo + silver/gold hand crest (mean_v≈0.60, chroma≈0.24)
            Some(ExpertAction::StellarSteadyHand) => (
                [26.0, 34.0, 54.0],
                [142.0, 152.0, 192.0],
                [236.0, 226.0, 178.0],
                [112.0, 182.0, 242.0],
            ),
            // 奇迹之材: emerald + vivid cyan/gold crystal (mean_v≈0.80, chroma≈0.40)
            Some(ExpertAction::MaterialMiracle) => (
                [32.0, 56.0, 54.0],
                [168.0, 212.0, 134.0],
                [252.0, 242.0, 142.0],
                [88.0, 224.0, 196.0],
            ),
            _ => (
                [34.0, 36.0, 44.0],
                [148.0, 134.0, 108.0],
                [234.0, 214.0, 162.0],
                [118.0, 152.0, 198.0],
            ),
        };

    let mult = if is_disabled { 0.50 } else { 1.0 };
    let veil = hover_veil.clamp(0.0, 0.50);
    let alpha_frac = f32::from(alpha) / 255.0;
    // Simulated 3D background bleed for translucent bars (warm dungeon floor)
    let scene_bleed = [108.0f32, 92.0, 74.0];

    let cx = (size as f32 - 1.0) * 0.5;
    let cy = (size as f32 - 1.0) * 0.5;

    for y in 0..size {
        for x in 0..size {
            let fx = x as f32;
            let fy = y as f32;
            let dx = (fx - cx) / 22.0;
            let dy = (fy - cy) / 22.0;
            let dist = (dx * dx + dy * dy).sqrt();

            let mut rgb = if x < 3 || y < 3 || x >= size - 3 || y >= size - 3 {
                // Classic FFXIV gold-bronze beveled slot border
                if x == 0 || y == 0 || x == size - 1 || y == size - 1 {
                    [28.0, 24.0, 20.0]
                } else {
                    [172.0, 148.0, 104.0]
                }
            } else {
                // Layered icon composition inside HOTBAR_INNER:
                // - ~25% dark background floor (`dist >= 0.54` outside emblem) -> authentic ~0.14 p10_v
                // - luminous central emblem (`dist < 0.28` or crisp inner ring) -> ~0.95 p90_v
                // - colored midtone/accent body -> authentic mean_v & mean_chroma matching shipped refs
                let ring = (dist - 0.44).abs();
                let diag = ((dx + dy) * 0.72).abs();
                if dist < 0.25 || (ring < 0.065 && dy < 0.22) {
                    highlight
                } else if dist < 0.52 && diag < 0.22 {
                    accent
                } else if dist < 0.56 {
                    let t = ((dist - 0.25) / 0.31).clamp(0.0, 1.0);
                    [
                        mid_tone[0] * (1.0 - 0.28 * t) + accent[0] * (0.28 * t),
                        mid_tone[1] * (1.0 - 0.28 * t) + accent[1] * (0.28 * t),
                        mid_tone[2] * (1.0 - 0.28 * t) + accent[2] * (0.28 * t),
                    ]
                } else {
                    // Dark background floor visible inside ROI corners -> yields authentic ~0.13-0.16 p10_v
                    bg_dark
                }
            };

            // Apply 0.50x MultiplyRGB on disabled state
            for c in &mut rgb {
                *c = (*c * mult * (1.0 + micro_jitter)).clamp(0.0, 255.0);
            }

            // Apply translucent bar scene bleed when alpha < 255
            if alpha < 255 {
                for i in 0..3 {
                    rgb[i] = rgb[i] * alpha_frac + scene_bleed[i] * (1.0 - alpha_frac);
                }
            }

            // Apply linear affine white mouse-hover veil inside the frame border matching real
            // FFXIV DX11 hover blending: I_obs = (1 - alpha) * (g * I_0) + alpha * W (W ≈ 250/255).
            if veil > 0.001 && x >= 3 && y >= 3 && x < size - 3 && y < size - 3 {
                let sheen = (1.0 - (fy / size as f32) * 0.08).clamp(0.90, 1.0);
                let eff_alpha = (veil * sheen).clamp(0.0, 0.50);
                for c in &mut rgb {
                    *c = (*c * (1.0 - eff_alpha) + 250.0 * eff_alpha).clamp(0.0, 255.0);
                }
            }

            // Top-left crisp white shortcut text ("F2") outside HOTBAR_INNER
            if region_kind == IconSampleRegionKind::HotbarInner
                && (5..14).contains(&y)
                && (5..17).contains(&x)
                && ((x == 6 && (6..13).contains(&y))
                    || (y == 6 && (6..11).contains(&x))
                    || (y == 9 && (6..10).contains(&x))
                    || (x == 13 && (6..13).contains(&y))
                    || (y == 12 && (12..16).contains(&x)))
            {
                rgb = [245.0, 248.0, 255.0];
            }

            // Bottom-left pink CP cost indicator outside HOTBAR_INNER
            if region_kind == IconSampleRegionKind::HotbarInner
                && (43..51).contains(&y)
                && (5..18).contains(&x)
                && ((x == 7 && (44..50).contains(&y))
                    || (x == 12 && (44..50).contains(&y))
                    || (y == 44 && (7..15).contains(&x))
                    || (y == 49 && (7..15).contains(&x)))
            {
                rgb = [252.0, 146.0, 224.0];
            }

            // Bottom-right duty charge badge "2/2" outside DUTY_ACTION_BODY exclusion
            if region_kind == IconSampleRegionKind::DutyActionBody
                && (38..50).contains(&y)
                && (32..50).contains(&x)
                && ((x == 35 || x == 45) && (40..48).contains(&y)
                    || (y == 40 || y == 47) && (35..46).contains(&x))
            {
                rgb = [250.0, 246.0, 220.0];
            }

            img.put_pixel(
                x,
                y,
                Rgba([
                    rgb[0].round() as u8,
                    rgb[1].round() as u8,
                    rgb[2].round() as u8,
                    255,
                ]),
            );
        }
    }

    img
}

#[cfg(test)]
mod tests {
    use craft_sim::DoHJob;
    use vision::IconAvailabilityState;

    use super::*;
    use crate::model::SingleSlotTracker;

    #[test]
    fn sim_multi_phase_deveiling_prevents_hover_poisoning_and_preserves_disabled_hover() {
        let slots = sim_slot_catalog(DoHJob::Wvr);
        let primary = &slots[0];
        let compare = &slots[1];
        let mut pri_tracker = SingleSlotTracker::default();
        let mut cmp_tracker = SingleSlotTracker::default();
        let mut sim = SimGenerator::new();

        let mut points = Vec::new();
        for _ in 0..360 {
            let (pt, _, _) = sim.step(
                0.1,
                primary,
                &mut pri_tracker,
                Some(compare),
                &mut cmp_tracker,
            );
            points.push(pt);
        }

        // Phase 1 (t=4s): normal bright, low p10_v dark floor, g_hat ≈ 1.0, alpha_hat ≈ 0.0
        let p_bright = &points[40];
        assert_eq!(p_bright.raw_assessment.state, IconAvailabilityState::Bright);
        assert_eq!(p_bright.debounced_state, IconAvailabilityState::Bright);
        assert!(
            p_bright.sample.p10_v < 0.25,
            "normal bright p10_v={}",
            p_bright.sample.p10_v
        );
        assert!(p_bright.ratios.g_hat.expect("g_hat") >= 0.90);
        assert!(p_bright.ratios.alpha_hat.expect("alpha_hat") <= 0.06);

        // Phase 2 (t=12s): bright hover lifts p10_v & alpha_hat, stays Bright, ZERO baseline drift!
        let p_bhover = &points[120];
        assert_eq!(p_bhover.raw_assessment.state, IconAvailabilityState::Bright);
        assert_eq!(p_bhover.debounced_state, IconAvailabilityState::Bright);
        assert!(
            p_bhover.sample.p10_v > p_bright.sample.p10_v + 0.12,
            "bright hover must lift p10_v: normal={}, hover={}",
            p_bright.sample.p10_v,
            p_bhover.sample.p10_v
        );
        assert!(
            p_bhover.ratios.alpha_hat.expect("alpha_hat") > 0.16,
            "bright hover must register alpha_hat: {:?}",
            p_bhover.ratios.alpha_hat
        );
        let base_normal = p_bright.self_baseline.expect("normal baseline").mean_v;
        let base_during_hover = p_bhover.self_baseline.expect("hover baseline").mean_v;
        assert!(
            (base_during_hover - base_normal).abs() < 0.015,
            "bright hover must NOT poison self_baseline: {base_normal} -> {base_during_hover}"
        );

        // Phase 4 (t=24s): clean 0.50x disabled
        let p_dim = &points[240];
        assert_eq!(p_dim.raw_assessment.state, IconAvailabilityState::Disabled);
        assert_eq!(p_dim.debounced_state, IconAvailabilityState::Disabled);
        assert!(p_dim.ratios.g_hat.expect("g_hat") <= 0.58);
        assert!(
            p_dim.sample.p10_v < 0.18,
            "clean disabled p10_v={}",
            p_dim.sample.p10_v
        );

        // Phase 5 (t=31.2s): disabled hover lifts p10_v & v_ratio, yet g_hat stays ≈ 0.50 (Disabled!)
        let p_dhover = &points[312];
        assert!(
            p_dhover.sample.p10_v > p_dim.sample.p10_v + 0.15,
            "disabled hover must lift p10_v: dim={}, dhover={}",
            p_dim.sample.p10_v,
            p_dhover.sample.p10_v
        );
        assert!(
            p_dhover.ratios.v_ratio.unwrap_or(0.0) > p_dim.ratios.v_ratio.unwrap_or(0.0) + 0.15,
            "disabled hover must lift raw v_ratio"
        );
        assert!(
            p_dhover.ratios.alpha_hat.expect("alpha_hat") > 0.22,
            "disabled hover must register alpha_hat: {:?}",
            p_dhover.ratios.alpha_hat
        );
        assert!(
            p_dhover.ratios.g_hat.expect("g_hat") <= 0.65,
            "disabled hover g_hat must remain <= 0.65: {:?}",
            p_dhover.ratios.g_hat
        );
        assert_eq!(
            p_dhover.raw_assessment.state,
            IconAvailabilityState::Disabled
        );
        assert_eq!(p_dhover.debounced_state, IconAvailabilityState::Disabled);
    }
}
