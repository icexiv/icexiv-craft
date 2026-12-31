use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use image::{ImageFormat, RgbaImage};

use crate::model::{SignalSamplePoint, SingleSlotTracker, SlotDescriptor};

/// Default recording path inside the OS temp directory (never touches `~/.config/icexiv-craft-helper`).
pub fn default_recording_path() -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    std::env::temp_dir()
        .join("slot-signal-lab")
        .join(format!("slot-signal-{ts}.jsonl"))
}

/// Streaming line-oriented JSONL recorder for frame-by-frame slot signal telemetry.
pub struct JsonlRecorder {
    path: PathBuf,
    writer: BufWriter<File>,
    frame_count: u64,
}

impl JsonlRecorder {
    pub fn create(path: PathBuf) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("create recording directory {}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("open recording file {}", path.display()))?;
        Ok(Self {
            path,
            writer: BufWriter::new(file),
            frame_count: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    pub fn write_point(&mut self, point: &SignalSamplePoint) -> Result<()> {
        let line = serde_json::to_string(point).context("serialize SignalSamplePoint")?;
        writeln!(self.writer, "{line}").context("write JSONL record")?;
        self.writer.flush().context("flush JSONL record")?;
        self.frame_count = self.frame_count.saturating_add(1);
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush().context("flush JSONL recorder")
    }
}

/// Loaded offline replay bundle parsed from a `.jsonl` recording.
#[derive(Debug, Clone)]
pub struct LoadedRecording {
    pub path: PathBuf,
    pub points: Vec<SignalSamplePoint>,
    pub slots: Vec<SlotDescriptor>,
    pub primary_slot: Option<SlotDescriptor>,
    pub compare_slot: Option<SlotDescriptor>,
    pub latest_crop: Option<RgbaImage>,
}

/// Load a `.jsonl` signal recording for offline waveform inspection.
pub fn load_jsonl_recording(path: &Path) -> Result<LoadedRecording> {
    let file =
        File::open(path).with_context(|| format!("open JSONL recording {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut points = Vec::new();
    let mut slots: Vec<SlotDescriptor> = Vec::new();
    let mut primary_slot: Option<SlotDescriptor> = None;
    let mut compare_slot: Option<SlotDescriptor> = None;
    let mut latest_crop: Option<RgbaImage> = None;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("read line {} of {}", line_idx + 1, path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let point: SignalSamplePoint = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSONL line {} of {}", line_idx + 1, path.display()))?;

        if primary_slot.is_none() {
            primary_slot = Some(point.slot.clone());
        }
        if !slots.iter().any(|s| s.key == point.slot.key) {
            slots.push(point.slot.clone());
        }
        if let Some(ref cmp) = point.compare {
            if compare_slot.is_none() {
                compare_slot = Some(cmp.slot.clone());
            }
            if !slots.iter().any(|s| s.key == cmp.slot.key) {
                slots.push(cmp.slot.clone());
            }
        }
        if let Some(ref b64) = point.crop_png_base64
            && let Ok(img) = decode_crop_png_base64(b64)
        {
            latest_crop = Some(img);
        }
        points.push(point);
    }

    if points.is_empty() {
        anyhow::bail!("JSONL 文件 {} 中没有有效采样帧", path.display());
    }

    // Backwards-compatible offline recomputation: legacy JSONL recordings without `g_hat` /
    // `alpha_hat` are replayed through the current de-veiling tracker so offline inspection shows
    // live `g_hat`, `alpha_hat`, unpoisoned `self_baseline`, and updated states.
    recompute_legacy_recording_if_needed(&mut points);

    Ok(LoadedRecording {
        path: path.to_path_buf(),
        points,
        slots,
        primary_slot,
        compare_slot,
        latest_crop,
    })
}

/// Recompute `g_hat`, `alpha_hat`, `self_baseline`, and states for legacy recordings that predate
/// the physical de-veiling model (i.e. when no frame carries `ratios.g_hat` / `state_gain`).
pub fn recompute_legacy_recording_if_needed(points: &mut [SignalSamplePoint]) -> bool {
    let has_deveil_fields = points
        .iter()
        .any(|p| p.ratios.g_hat.is_some() || p.raw_assessment.state_gain.is_some());
    if has_deveil_fields {
        return false;
    }

    let mut primary_tracker = SingleSlotTracker::default();
    let mut compare_tracker = SingleSlotTracker::default();
    let mut last_primary_key = None;
    let mut last_compare_key = None;

    for pt in points.iter_mut() {
        if last_primary_key != Some(pt.slot.key) {
            primary_tracker.reset();
            last_primary_key = Some(pt.slot.key);
        }
        let pri_sig = pt.sample.to_icon_signal();
        let pri_out = primary_tracker.observe(
            &pt.slot,
            pri_sig,
            pt.ratios.bright_reference_gain,
            pt.gcd_active,
        );
        pt.ratios = pri_out.ratios;
        pt.self_baseline = pri_out.self_baseline;
        pt.shipped_bright = pri_out.shipped_bright;
        pt.raw_assessment = pri_out.raw_assessment;
        pt.debounced_state = pri_out.debounced_state;
        pt.debounce_streak = pri_out.debounce_streak;
        pt.basis = pri_out.basis;

        if let Some(ref mut cmp) = pt.compare {
            if last_compare_key != Some(cmp.slot.key) {
                compare_tracker.reset();
                last_compare_key = Some(cmp.slot.key);
            }
            let cmp_sig = cmp.sample.to_icon_signal();
            let cmp_out = compare_tracker.observe(
                &cmp.slot,
                cmp_sig,
                cmp.ratios.bright_reference_gain,
                pt.gcd_active,
            );
            cmp.ratios = cmp_out.ratios;
            cmp.self_baseline = cmp_out.self_baseline;
            cmp.raw_state = cmp_out.raw_assessment.state;
            cmp.raw_confidence = cmp_out.raw_assessment.confidence;
            cmp.debounced_state = cmp_out.debounced_state;
        }
    }
    true
}

/// Encode a small RGBA slot crop as a compact PNG + RFC 4648 base64 string.
pub fn encode_crop_png_base64(img: &RgbaImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .context("encode slot crop PNG")?;
    Ok(base64_encode(buf.get_ref()))
}

/// Decode a base64-encoded PNG slot crop back into an [`RgbaImage`].
pub fn decode_crop_png_base64(b64: &str) -> Result<RgbaImage> {
    let bytes = base64_decode(b64)?;
    let dyn_img =
        image::load_from_memory_with_format(&bytes, ImageFormat::Png).context("decode PNG crop")?;
    Ok(dyn_img.to_rgba8())
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        anyhow::bail!("invalid base64 length {}", clean.len());
    }
    let decode_char = |c: u8| -> Result<u8> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => anyhow::bail!("invalid base64 character {}", c as char),
        }
    };

    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = u32::from(decode_char(chunk[0])?);
        let b = u32::from(decode_char(chunk[1])?);
        let c_pad = chunk[2] == b'=';
        let d_pad = chunk[3] == b'=';
        let c = if c_pad {
            0
        } else {
            u32::from(decode_char(chunk[2])?)
        };
        let d = if d_pad {
            0
        } else {
            u32::from(decode_char(chunk[3])?)
        };
        let triple = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((triple >> 16) & 0xFF) as u8);
        if !c_pad {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if !d_pad {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use craft_sim::{DoHJob, ExpertAction};
    use ffprofile::PixelRect;
    use image::Rgba;
    use vision::{
        IconAvailabilityAssessment, IconAvailabilityState, IconLuminanceChroma,
        IconSampleRegionKind,
    };

    use super::*;
    use crate::model::{
        AssessmentBasis, CompareTelemetry, EventTagKind, RecordedRatios, RecordedSampleFeatures,
        SlotKey,
    };

    #[test]
    fn jsonl_record_and_replay_roundtrip_preserves_metrics_events_and_crops() {
        let dir = std::env::temp_dir().join(format!("slot-signal-lab-test-{}", std::process::id()));
        let path = dir.join("roundtrip.jsonl");
        let _ = fs::remove_file(&path);

        let primary_slot = SlotDescriptor {
            key: SlotKey::hotbar(1, 2),
            job: DoHJob::Wvr,
            action: Some(ExpertAction::CarefulObservation),
            action_name: "设计变动".to_string(),
            shortcut: Some("F2".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(120.0, 640.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        };
        let compare_slot = SlotDescriptor {
            key: SlotKey::hotbar(1, 3),
            job: DoHJob::Wvr,
            action: Some(ExpertAction::HeartAndSoul),
            action_name: "专心致志".to_string(),
            shortcut: Some("F3".to_string()),
            alpha: 255,
            rect: Some(PixelRect::new(182.0, 640.0, 56.0, 56.0)),
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible: true,
        };

        let mut crop = RgbaImage::from_pixel(16, 16, Rgba([164, 132, 96, 255]));
        crop.put_pixel(4, 5, Rgba([255, 255, 255, 255]));
        let crop_b64 = encode_crop_png_base64(&crop).expect("encode crop");

        let p0 = SignalSamplePoint {
            schema_version: 1,
            seq: 1,
            timestamp_ms: 1_700_000_000_100,
            elapsed_s: 0.1,
            source: "sim".to_string(),
            slot: primary_slot.clone(),
            sample: RecordedSampleFeatures {
                mean_v: 0.640,
                p90_v: 0.960,
                p10_v: 0.145,
                mean_chroma: 0.193,
                p90_chroma: 0.451,
                chroma_over_v: 0.3016,
                sample_count: 1575,
            },
            ratios: RecordedRatios {
                v_ratio: Some(1.0),
                chroma_ratio: Some(1.0),
                p90_v_ratio: Some(1.0),
                p90_chroma_ratio: Some(1.0),
                bright_reference_gain: Some(1.02),
                g_hat: Some(1.0),
                alpha_hat: Some(0.0),
            },
            self_baseline: Some(IconLuminanceChroma {
                mean_v: 0.640,
                p90_v: 0.960,
                p10_v: 0.145,
                mean_chroma: 0.193,
                p90_chroma: 0.451,
                sample_count: 1575,
            }),
            shipped_bright: Some(IconLuminanceChroma {
                mean_v: 0.6405,
                p90_v: 0.9647,
                p10_v: 0.1294,
                mean_chroma: 0.1927,
                p90_chroma: 0.4549,
                sample_count: 1575,
            }),
            raw_assessment: IconAvailabilityAssessment {
                state: IconAvailabilityState::Bright,
                v_ratio: Some(1.0),
                chroma_ratio: Some(1.0),
                state_gain: Some(1.0),
                veil_alpha: Some(0.0),
                confidence: 0.96,
            },
            debounced_state: IconAvailabilityState::Bright,
            debounce_streak: 3,
            gcd_active: false,
            basis: AssessmentBasis::SelfBaseline,
            compare: Some(CompareTelemetry {
                slot: compare_slot.clone(),
                sample: RecordedSampleFeatures {
                    mean_v: 0.530,
                    p90_v: 0.990,
                    p10_v: 0.112,
                    mean_chroma: 0.200,
                    p90_chroma: 0.452,
                    chroma_over_v: 0.377,
                    sample_count: 1575,
                },
                ratios: RecordedRatios {
                    v_ratio: Some(1.0),
                    chroma_ratio: Some(1.0),
                    p90_v_ratio: Some(1.0),
                    p90_chroma_ratio: Some(1.0),
                    bright_reference_gain: Some(1.02),
                    g_hat: Some(1.0),
                    alpha_hat: Some(0.0),
                },
                self_baseline: None,
                raw_state: IconAvailabilityState::Bright,
                raw_confidence: 0.95,
                debounced_state: IconAvailabilityState::Bright,
            }),
            event_tags: vec![EventTagKind::BrightNormal],
            crop_png_base64: Some(crop_b64),
        };

        let mut p1 = p0.clone();
        p1.seq = 2;
        p1.elapsed_s = 8.2;
        p1.sample.p10_v = 0.418;
        p1.sample.mean_v = 0.778;
        p1.event_tags = vec![
            EventTagKind::BrightHover,
            EventTagKind::TranslucentOrOccluded,
        ];
        p1.crop_png_base64 = None;

        {
            let mut rec = JsonlRecorder::create(path.clone()).expect("create recorder");
            rec.write_point(&p0).expect("write p0");
            rec.write_point(&p1).expect("write p1");
            assert_eq!(rec.frame_count(), 2);
        }

        let loaded = load_jsonl_recording(&path).expect("load jsonl");
        assert_eq!(loaded.points.len(), 2);
        assert_eq!(loaded.points[0], p0);
        assert_eq!(loaded.points[1], p1);
        assert_eq!(
            loaded.points[0].event_tags,
            vec![EventTagKind::BrightNormal]
        );
        assert_eq!(
            loaded.points[1].event_tags,
            vec![
                EventTagKind::BrightHover,
                EventTagKind::TranslucentOrOccluded
            ]
        );
        assert_eq!(loaded.primary_slot, Some(primary_slot));
        assert_eq!(loaded.compare_slot, Some(compare_slot));
        let decoded_crop = loaded.latest_crop.expect("decoded crop");
        assert_eq!(decoded_crop.dimensions(), (16, 16));
        assert_eq!(decoded_crop.get_pixel(4, 5).0, [255, 255, 255, 255]);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn legacy_jsonl_without_g_hat_or_alpha_hat_recomputes_deveil_metrics_on_load() {
        let dir = std::env::temp_dir().join(format!(
            "slot-signal-lab-legacy-test-{}",
            std::process::id()
        ));
        let path = dir.join("legacy.jsonl");
        let _ = fs::remove_file(&path);
        fs::create_dir_all(&dir).expect("mkdir");

        // Legacy schema v1 lines (without g_hat / alpha_hat / state_gain / veil_alpha / p10_v in self_baseline)
        // covering pre-craft dark (gain=0.55), bright, bright+hover, and dark+hover.
        let mk_line = |seq: u64,
                       t: f64,
                       gain: f32,
                       v: f32,
                       p90: f32,
                       p10: f32,
                       c: f32,
                       p90c: f32| {
            format!(
                concat!(
                    r#"{{"schema_version":1,"seq":{seq},"timestamp_ms":1700000000000,"elapsed_s":{t},"source":"live","#,
                    r#""slot":{{"key":{{"bar":3,"slot":5,"is_duty_action":false}},"job":"Wvr","action":"CarefulObservation","action_name":"设计变动","shortcut":"B","alpha":255,"rect":{{"x":0.0,"y":0.0,"width":60.0,"height":60.0}},"region_kind":"HotbarInner","hud_visible":true}},"#,
                    r#""sample":{{"mean_v":{v},"p90_v":{p90},"p10_v":{p10},"mean_chroma":{c},"p90_chroma":{p90c},"chroma_over_v":0.3,"sample_count":1050}},"#,
                    r#""ratios":{{"v_ratio":1.0,"chroma_ratio":1.0,"p90_v_ratio":1.0,"p90_chroma_ratio":1.0,"bright_reference_gain":{gain}}},"#,
                    r#""self_baseline":{{"mean_v":{v},"p90_v":{p90},"mean_chroma":{c},"p90_chroma":{p90c},"sample_count":1050}},"#,
                    r#""shipped_bright":{{"mean_v":0.6405,"p90_v":0.9647,"mean_chroma":0.1927,"p90_chroma":0.4549,"sample_count":1575}},"#,
                    r#""raw_assessment":{{"state":"Bright","v_ratio":1.0,"chroma_ratio":1.0,"confidence":0.97}},"#,
                    r#""debounced_state":"Bright","debounce_streak":3,"gcd_active":false,"basis":"self_baseline"}}"#
                ),
                seq = seq,
                t = t,
                v = v,
                p90 = p90,
                p10 = p10,
                c = c,
                p90c = p90c,
                gain = gain,
            )
        };

        let lines = [
            // 0: pre-craft dark with bogus 0.55 gain -> must recompute as Disabled, self_baseline = None
            mk_line(1, 0.1, 0.55, 0.3202, 0.4902, 0.0784, 0.1049, 0.2510),
            // 1: normal bright -> Bright, establishes self_baseline
            mk_line(2, 0.2, 0.9794, 0.6305, 0.9490, 0.1569, 0.2099, 0.5020),
            // 2: bright + hover -> Bright, alpha_hat ≈ 0.26, self_baseline unchanged
            mk_line(3, 0.3, 0.9794, 0.7265, 0.9608, 0.3725, 0.1573, 0.3765),
            // 3: dark + hover -> Disabled, g_hat ≈ 0.52, alpha_hat ≈ 0.26
            mk_line(4, 0.4, 0.9794, 0.4961, 0.6235, 0.3137, 0.0797, 0.1922),
        ];
        fs::write(&path, lines.join("\n") + "\n").expect("write legacy jsonl");

        let loaded = load_jsonl_recording(&path).expect("load legacy jsonl");
        assert_eq!(loaded.points.len(), 4);

        // Frame 0: pre-craft dark -> Disabled, no baseline poisoning
        assert_eq!(
            loaded.points[0].raw_assessment.state,
            IconAvailabilityState::Disabled
        );
        assert!(loaded.points[0].self_baseline.is_none());
        assert!(loaded.points[0].ratios.g_hat.expect("g_hat") < 0.60);

        // Frame 1: clean bright -> Bright, establishes baseline
        assert_eq!(
            loaded.points[1].raw_assessment.state,
            IconAvailabilityState::Bright
        );
        let base_v = loaded.points[1].self_baseline.expect("baseline").mean_v;
        assert!((base_v - 0.6305).abs() < 1e-3);

        // Frame 2: bright + hover -> Bright, alpha_hat ≈ 0.26, baseline untouched
        assert_eq!(
            loaded.points[2].raw_assessment.state,
            IconAvailabilityState::Bright
        );
        assert!(loaded.points[2].ratios.alpha_hat.expect("alpha") > 0.20);
        assert!((loaded.points[2].self_baseline.expect("baseline").mean_v - base_v).abs() < 1e-5);

        // Frame 3: disabled + hover -> Disabled, g_hat ≈ 0.52, alpha_hat ≈ 0.26
        assert_eq!(
            loaded.points[3].raw_assessment.state,
            IconAvailabilityState::Disabled
        );
        let g3 = loaded.points[3].ratios.g_hat.expect("g_hat");
        let a3 = loaded.points[3].ratios.alpha_hat.expect("alpha_hat");
        assert!(g3 > 0.45 && g3 < 0.60, "expected g_hat ≈ 0.52, got {g3}");
        assert!(
            a3 > 0.20 && a3 < 0.32,
            "expected alpha_hat ≈ 0.26, got {a3}"
        );

        let _ = fs::remove_file(&path);
    }
}
