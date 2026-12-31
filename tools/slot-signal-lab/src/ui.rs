use std::path::PathBuf;
use std::time::{Duration, Instant};

use craft_sim::DoHJob;
use eframe::egui;
use image::RgbaImage;
use vision::{IconAvailabilityConfig, IconAvailabilityState, IconSampleRegion};

use crate::live::{
    LiveCaptureConfig, LiveCaptureWorker, LiveWorkerEvent, LoadedProfileContext,
    enumerate_slots_for_job, load_profile_context_readonly,
};
use crate::model::{
    AssessmentBasis, CompareTelemetry, DEBOUNCE_REQUIRED_FRAMES, DataSourceMode, EventTagKind,
    SignalRingBuffer, SignalSamplePoint, SingleSlotTracker, SlotDescriptor, SlotFilter, SlotKey,
};
use crate::recording::{
    JsonlRecorder, default_recording_path, encode_crop_png_base64, load_jsonl_recording,
};
use crate::sim::{SimGenerator, sim_slot_catalog};
use crate::theme::{Palette, RADIUS_CONTROL, RADIUS_PILL, apply_theme, card_frame, pill_badge};

const RING_CAPACITY_LIVE: usize = 1200; // 120s at 100ms
const LEFT_AXIS_WIDTH: f32 = 46.0;
const RIGHT_PLOT_PAD: f32 = 14.0;

#[derive(Debug, Clone)]
pub struct LabLaunchOptions {
    pub mode: DataSourceMode,
    pub replay_path: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub initial_job: DoHJob,
    pub job_explicit: bool,
    pub interval_ms: u64,
    pub dark_mode: bool,
}

impl Default for LabLaunchOptions {
    fn default() -> Self {
        Self {
            mode: DataSourceMode::Live,
            replay_path: None,
            output_path: None,
            initial_job: DoHJob::Wvr,
            job_explicit: false,
            interval_ms: 100,
            dark_mode: false,
        }
    }
}

pub struct LabState {
    pub mode: DataSourceMode,
    pub dark_mode: bool,
    pub paused: bool,
    pub interval_ms: u64,
    pub selected_job: DoHJob,

    pub slots: Vec<SlotDescriptor>,
    pub slot_filter: SlotFilter,
    pub bar_filter: Option<u8>,
    pub primary_key: Option<SlotKey>,
    pub compare_key: Option<SlotKey>,

    pub primary_tracker: SingleSlotTracker,
    pub compare_tracker: SingleSlotTracker,
    pub ring: SignalRingBuffer,

    pub sim: SimGenerator,
    pub last_sim_tick: Instant,

    pub live_profile: Option<LoadedProfileContext>,
    pub live_worker: Option<LiveCaptureWorker>,
    pub live_connected: bool,
    pub live_frame_size: Option<(u32, u32)>,
    pub live_capture_ms: f32,
    pub live_start_instant: Option<Instant>,
    pub live_seq: u64,
    pub live_reset_gen: u64,

    pub recorder: Option<JsonlRecorder>,
    pub record_include_crops: bool,
    pub output_path_override: Option<PathBuf>,
    pub last_recording_path: Option<PathBuf>,

    pub replay_path_input: String,
    pub replay_loaded_path: Option<PathBuf>,

    pub show_roi_overlay: bool,
    pub show_compare_trace: bool,
    pub window_secs: f64,
    pub follow_latest: bool,
    pub view_end_s: f64,
    pub hover_time_s: Option<f64>,
    pub pinned_cursor_s: Option<f64>,

    pub primary_crop: Option<RgbaImage>,
    pub compare_crop: Option<RgbaImage>,
    pub primary_tex: Option<egui::TextureHandle>,
    pub compare_tex: Option<egui::TextureHandle>,
    pub primary_crop_dirty: bool,
    pub compare_crop_dirty: bool,

    pub status_line: String,
    pub error_banner: Option<String>,
}

impl LabState {
    pub fn new(opts: LabLaunchOptions) -> Self {
        let mut state = Self {
            mode: opts.mode,
            dark_mode: opts.dark_mode,
            paused: false,
            interval_ms: opts.interval_ms.clamp(50, 500),
            selected_job: opts.initial_job,
            slots: Vec::new(),
            slot_filter: SlotFilter::All,
            bar_filter: None,
            primary_key: None,
            compare_key: None,
            primary_tracker: SingleSlotTracker::default(),
            compare_tracker: SingleSlotTracker::default(),
            ring: SignalRingBuffer::with_capacity(Some(RING_CAPACITY_LIVE)),
            sim: SimGenerator::new(),
            last_sim_tick: Instant::now(),
            live_profile: None,
            live_worker: None,
            live_connected: false,
            live_frame_size: None,
            live_capture_ms: 0.0,
            live_start_instant: None,
            live_seq: 0,
            live_reset_gen: 0,
            recorder: None,
            record_include_crops: false,
            output_path_override: opts.output_path,
            last_recording_path: None,
            replay_path_input: opts
                .replay_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            replay_loaded_path: None,
            show_roi_overlay: true,
            show_compare_trace: true,
            window_secs: 36.0,
            follow_latest: true,
            view_end_s: 36.0,
            hover_time_s: None,
            pinned_cursor_s: None,
            primary_crop: None,
            compare_crop: None,
            primary_tex: None,
            compare_tex: None,
            primary_crop_dirty: false,
            compare_crop_dirty: false,
            status_line: "初始化中…".to_string(),
            error_banner: None,
        };

        match opts.mode {
            DataSourceMode::Live => state.enter_live_mode(!opts.job_explicit),
            DataSourceMode::Sim => state.enter_sim_mode(true),
            DataSourceMode::Replay => {
                if let Some(path) = opts.replay_path {
                    state.load_replay_file(path);
                } else {
                    state.status_line = "离线回放模式：请输入 .jsonl 路径并点击加载".to_string();
                }
            }
        }
        state
    }

    /// Construct a deterministic pre-populated `--sim` state for headless light/dark PNG previews.
    pub fn new_sim_preview(dark: bool) -> Self {
        let mut state = Self::new(LabLaunchOptions {
            mode: DataSourceMode::Sim,
            dark_mode: dark,
            interval_ms: 100,
            ..Default::default()
        });
        state.slot_filter = SlotFilter::All;
        state.window_secs = 36.0;
        state.follow_latest = true;
        // Pin an inspection crosshair inside Phase 5 (置灰悬停) to verify crosshair & readout cleanly
        state.pinned_cursor_s = Some(31.2);
        if let Some(pri) = state.primary_slot() {
            state.primary_crop = Some(crate::sim::synthesize_slot_icon_crop(
                pri.action,
                pri.region_kind,
                true,
                0.34,
                pri.alpha,
                0.0,
            ));
            state.primary_crop_dirty = true;
        }
        state.paused = true;
        state.status_line = "模拟演示 · 359 帧 (35.9s 多阶段波形)".to_string();
        state
    }

    pub fn enter_sim_mode(&mut self, prefill_full_cycle: bool) {
        self.stop_live_worker();
        self.mode = DataSourceMode::Sim;
        self.error_banner = None;
        self.pinned_cursor_s = None;
        self.ring.set_max_len(Some(RING_CAPACITY_LIVE));
        self.ring.clear();
        self.primary_tracker.reset();
        self.compare_tracker.reset();
        self.sim.reset();

        self.slots = sim_slot_catalog(self.selected_job);
        self.primary_key = self.slots.first().map(|s| s.key);
        self.compare_key = self.slots.get(1).map(|s| s.key);

        if prefill_full_cycle {
            // Prefill 35.9s (359 frames at 100ms) so all 5 phases fill the window cleanly without
            // wrapping frame 360 back into Phase 1 at the right edge.
            for _ in 0..359 {
                self.step_sim_once(0.1);
            }
        } else {
            self.step_sim_once(0.1);
        }
        self.last_sim_tick = Instant::now();
        self.follow_latest = true;
        self.status_line = format!(
            "模拟演示 · {} · {} 帧",
            self.sim.current_phase().label_cn(),
            self.ring.len()
        );
    }

    pub fn enter_live_mode(&mut self, adopt_config_job: bool) {
        self.stop_live_worker();
        self.mode = DataSourceMode::Live;
        self.error_banner = None;
        self.pinned_cursor_s = None;
        self.ring.set_max_len(Some(RING_CAPACITY_LIVE));
        self.ring.clear();
        self.primary_tracker.reset();
        self.compare_tracker.reset();
        self.live_start_instant = None;
        self.live_seq = 0;

        match load_profile_context_readonly() {
            Ok(profile) => {
                if adopt_config_job {
                    self.selected_job = profile.default_job;
                }
                let initial_slots = enumerate_slots_for_job(
                    self.selected_job,
                    &profile.snapshot,
                    (1920, 1080),
                    profile.calibration,
                    1.0,
                );
                self.slots = initial_slots;
                self.select_default_slots_from_catalog();

                let worker_cfg = LiveCaptureConfig {
                    paused: self.paused,
                    interval_ms: self.interval_ms,
                    job: self.selected_job,
                    primary_key: self.primary_key,
                    compare_key: self.compare_key,
                    reset_gcd_generation: self.live_reset_gen,
                };
                self.status_line =
                    format!("实机采集 · 角色 {} · 等待连接 FF14…", profile.character_id);
                let worker = LiveCaptureWorker::spawn(profile.clone(), worker_cfg);
                self.live_profile = Some(profile);
                self.live_worker = Some(worker);
            }
            Err(msg) => {
                self.live_profile = None;
                self.slots.clear();
                self.primary_key = None;
                self.compare_key = None;
                self.error_banner = Some(msg);
                self.status_line = "实机采集未就绪（可切换「模拟演示」或「离线回放」）".to_string();
            }
        }
    }

    pub fn load_replay_file(&mut self, path: PathBuf) {
        self.stop_live_worker();
        self.stop_recording();
        self.mode = DataSourceMode::Replay;
        self.replay_path_input = path.display().to_string();
        self.pinned_cursor_s = None;

        match load_jsonl_recording(&path) {
            Ok(loaded) => {
                self.error_banner = None;
                self.ring.set_max_len(None);
                self.ring.clear();
                for pt in loaded.points {
                    self.ring.push(pt);
                }
                self.slots = loaded.slots;
                self.primary_key = loaded.primary_slot.as_ref().map(|s| s.key);
                self.compare_key = loaded.compare_slot.as_ref().map(|s| s.key);
                if let Some(slot) = loaded.primary_slot {
                    self.selected_job = slot.job;
                }
                if let Some(crop) = loaded.latest_crop {
                    self.primary_crop = Some(crop);
                    self.primary_crop_dirty = true;
                } else {
                    self.primary_crop = None;
                }
                self.compare_crop = None;
                self.follow_latest = true;
                if let Some(last) = self.ring.back() {
                    self.view_end_s = last.elapsed_s;
                }
                self.replay_loaded_path = Some(loaded.path.clone());
                self.status_line = format!(
                    "离线回放 · {} · {} 帧",
                    loaded
                        .path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("recording.jsonl"),
                    self.ring.len()
                );
            }
            Err(err) => {
                self.error_banner = Some(format!("加载回放失败: {err}"));
                self.status_line = "离线回放加载失败".to_string();
            }
        }
    }

    fn stop_live_worker(&mut self) {
        if let Some(mut worker) = self.live_worker.take() {
            worker.stop();
        }
        self.live_connected = false;
    }

    fn select_default_slots_from_catalog(&mut self) {
        let specialist: Vec<SlotKey> = self
            .slots
            .iter()
            .filter(|s| s.matches_filter(SlotFilter::Specialist, None))
            .map(|s| s.key)
            .collect();
        self.primary_key = specialist
            .first()
            .copied()
            .or_else(|| self.slots.first().map(|s| s.key));
        self.compare_key = specialist.get(1).copied();
    }

    pub fn primary_slot(&self) -> Option<&SlotDescriptor> {
        let key = self.primary_key?;
        self.slots.iter().find(|s| s.key == key)
    }

    pub fn compare_slot(&self) -> Option<&SlotDescriptor> {
        let key = self.compare_key?;
        self.slots.iter().find(|s| s.key == key)
    }

    pub fn reset_baselines(&mut self) {
        self.primary_tracker.reset();
        self.compare_tracker.reset();
        self.live_reset_gen = self.live_reset_gen.saturating_add(1);
        if let Some(ref worker) = self.live_worker {
            let reset_gen = self.live_reset_gen;
            worker.update_config(|c| c.reset_gcd_generation = reset_gen);
        }
    }

    pub fn select_primary_slot(&mut self, key: SlotKey) {
        if self.primary_key == Some(key) {
            return;
        }
        self.primary_key = Some(key);
        if self.compare_key == Some(key) {
            self.compare_key = None;
            self.compare_tracker.reset();
            self.compare_crop = None;
        }
        self.primary_tracker.reset();
        if self.mode != DataSourceMode::Replay {
            self.ring.clear();
        }
        if self.mode == DataSourceMode::Sim {
            self.sim.reset();
            for _ in 0..360 {
                self.step_sim_once(0.1);
            }
        }
        self.sync_live_worker_cfg();
    }

    pub fn toggle_compare_slot(&mut self, key: SlotKey) {
        if self.primary_key == Some(key) {
            return;
        }
        if self.compare_key == Some(key) {
            self.compare_key = None;
            self.compare_crop = None;
        } else {
            self.compare_key = Some(key);
        }
        self.compare_tracker.reset();
        self.sync_live_worker_cfg();
    }

    pub fn change_job(&mut self, job: DoHJob) {
        if self.selected_job == job {
            return;
        }
        self.selected_job = job;
        match self.mode {
            DataSourceMode::Sim => {
                self.enter_sim_mode(true);
            }
            DataSourceMode::Live => {
                if let Some(ref profile) = self.live_profile {
                    let frame_size = self.live_frame_size.unwrap_or((1920, 1080));
                    self.slots = enumerate_slots_for_job(
                        job,
                        &profile.snapshot,
                        frame_size,
                        profile.calibration,
                        1.0,
                    );
                    self.select_default_slots_from_catalog();
                    self.primary_tracker.reset();
                    self.compare_tracker.reset();
                    self.ring.clear();
                    self.sync_live_worker_cfg();
                }
            }
            DataSourceMode::Replay => {}
        }
    }

    fn sync_live_worker_cfg(&self) {
        if let Some(ref worker) = self.live_worker {
            let paused = self.paused;
            let interval_ms = self.interval_ms;
            let job = self.selected_job;
            let primary_key = self.primary_key;
            let compare_key = self.compare_key;
            worker.update_config(|c| {
                c.paused = paused;
                c.interval_ms = interval_ms;
                c.job = job;
                c.primary_key = primary_key;
                c.compare_key = compare_key;
            });
        }
    }

    pub fn toggle_recording(&mut self) {
        if self.recorder.is_some() {
            self.stop_recording();
        } else {
            let path = self
                .output_path_override
                .clone()
                .unwrap_or_else(default_recording_path);
            match JsonlRecorder::create(path.clone()) {
                Ok(rec) => {
                    self.last_recording_path = Some(path);
                    self.recorder = Some(rec);
                    self.error_banner = None;
                }
                Err(err) => {
                    self.error_banner = Some(format!("创建录制文件失败: {err}"));
                }
            }
        }
    }

    pub fn stop_recording(&mut self) {
        if let Some(mut rec) = self.recorder.take() {
            let _ = rec.flush();
            self.last_recording_path = Some(rec.path().to_path_buf());
        }
    }

    pub fn insert_event_tag(&mut self, tag: EventTagKind) {
        if let Some(last) = self.ring.back_mut() {
            if !last.event_tags.contains(&tag) {
                last.event_tags.push(tag);
            }
            let snapshot = last.clone();
            if let Some(ref mut rec) = self.recorder
                && let Err(err) = rec.write_point(&snapshot)
            {
                self.error_banner = Some(format!("写入事件标记失败: {err}"));
            }
        }
    }

    pub fn tick(&mut self) {
        match self.mode {
            DataSourceMode::Sim => {
                if !self.paused {
                    let interval = Duration::from_millis(self.interval_ms.clamp(50, 500));
                    if self.last_sim_tick.elapsed() >= interval {
                        let dt_s = self.interval_ms as f64 / 1000.0;
                        self.last_sim_tick = Instant::now();
                        self.step_sim_once(dt_s);
                        self.status_line = format!(
                            "模拟演示 · {} · {} 帧",
                            self.sim.current_phase().label_cn(),
                            self.ring.len()
                        );
                    }
                }
            }
            DataSourceMode::Live => {
                self.drain_live_events();
            }
            DataSourceMode::Replay => {}
        }
    }

    fn step_sim_once(&mut self, dt_s: f64) {
        let Some(primary_slot) = self.primary_slot().cloned() else {
            return;
        };
        let compare_slot = self.compare_slot().cloned();
        let (mut point, primary_crop, compare_crop) = self.sim.step(
            dt_s,
            &primary_slot,
            &mut self.primary_tracker,
            compare_slot.as_ref(),
            &mut self.compare_tracker,
        );

        if self.recorder.is_some() && self.record_include_crops {
            point.crop_png_base64 = encode_crop_png_base64(&primary_crop).ok();
        }
        if let Some(ref mut rec) = self.recorder
            && let Err(err) = rec.write_point(&point)
        {
            self.error_banner = Some(format!("录制写入失败: {err}"));
        }

        if self.follow_latest {
            self.view_end_s = point.elapsed_s;
        }
        self.ring.push(point);
        self.primary_crop = Some(primary_crop);
        self.primary_crop_dirty = true;
        if let Some(cc) = compare_crop {
            self.compare_crop = Some(cc);
            self.compare_crop_dirty = true;
        }
    }

    fn drain_live_events(&mut self) {
        let events = match self.live_worker {
            Some(ref worker) => worker.try_drain(),
            None => return,
        };
        for ev in events {
            match ev {
                LiveWorkerEvent::Status {
                    connected,
                    frame_size,
                    message,
                    ..
                } => {
                    self.live_connected = connected;
                    if frame_size.is_some() {
                        self.live_frame_size = frame_size;
                    }
                    self.status_line = message;
                }
                LiveWorkerEvent::SlotsUpdated { frame_size, slots } => {
                    self.live_frame_size = Some(frame_size);
                    self.slots = slots;
                    if self.primary_slot().is_none() {
                        self.select_default_slots_from_catalog();
                        self.sync_live_worker_cfg();
                    }
                }
                LiveWorkerEvent::FrameSampled(payload) => {
                    let crate::live::LiveFramePayload {
                        timestamp_ms,
                        capture_ms,
                        frame_size,
                        gcd_active,
                        bright_reference_gain,
                        primary_slot,
                        primary_signal,
                        primary_crop,
                        compare_slot,
                        compare_signal,
                        compare_crop,
                    } = *payload;
                    self.live_connected = true;
                    self.live_capture_ms = capture_ms;
                    self.live_frame_size = Some(frame_size);

                    if let Some(crop) = primary_crop.clone() {
                        self.primary_crop = Some(crop);
                        self.primary_crop_dirty = true;
                    }
                    if let Some(crop) = compare_crop {
                        self.compare_crop = Some(crop);
                        self.compare_crop_dirty = true;
                    }

                    let (Some(slot), Some(sig)) = (primary_slot, primary_signal) else {
                        continue;
                    };

                    let start = *self.live_start_instant.get_or_insert_with(Instant::now);
                    let elapsed_s = start.elapsed().as_secs_f64();
                    self.live_seq = self.live_seq.saturating_add(1);

                    let out =
                        self.primary_tracker
                            .observe(&slot, sig, bright_reference_gain, gcd_active);

                    let compare = match (compare_slot, compare_signal) {
                        (Some(cs), Some(csig)) => {
                            let cout = self.compare_tracker.observe(
                                &cs,
                                csig,
                                bright_reference_gain,
                                gcd_active,
                            );
                            Some(CompareTelemetry {
                                slot: cs,
                                sample: cout.sample,
                                ratios: cout.ratios,
                                self_baseline: cout.self_baseline,
                                raw_state: cout.raw_assessment.state,
                                raw_confidence: cout.raw_assessment.confidence,
                                debounced_state: cout.debounced_state,
                            })
                        }
                        _ => None,
                    };

                    let crop_png_base64 = if self.recorder.is_some() && self.record_include_crops {
                        primary_crop
                            .as_ref()
                            .and_then(|img| encode_crop_png_base64(img).ok())
                    } else {
                        None
                    };

                    let point = SignalSamplePoint {
                        schema_version: 1,
                        seq: self.live_seq,
                        timestamp_ms,
                        elapsed_s,
                        source: "live".to_string(),
                        slot,
                        sample: out.sample,
                        ratios: out.ratios,
                        self_baseline: out.self_baseline,
                        shipped_bright: out.shipped_bright,
                        raw_assessment: out.raw_assessment,
                        debounced_state: out.debounced_state,
                        debounce_streak: out.debounce_streak,
                        gcd_active,
                        basis: out.basis,
                        compare,
                        event_tags: Vec::new(),
                        crop_png_base64,
                    };

                    if let Some(ref mut rec) = self.recorder
                        && let Err(err) = rec.write_point(&point)
                    {
                        self.error_banner = Some(format!("录制写入失败: {err}"));
                    }

                    if self.follow_latest {
                        self.view_end_s = point.elapsed_s;
                    }
                    self.ring.push(point);
                    self.status_line = format!(
                        "实机采集 · {}×{} · {:.1} ms · {} 帧",
                        frame_size.0,
                        frame_size.1,
                        self.live_capture_ms,
                        self.ring.len()
                    );
                }
            }
        }
    }

    fn sync_textures(&mut self, ctx: &egui::Context) {
        if self.primary_crop_dirty {
            self.primary_crop_dirty = false;
            if let Some(ref img) = self.primary_crop {
                let color_img = rgba_to_color_image(img);
                self.primary_tex = Some(ctx.load_texture(
                    "primary_slot_crop",
                    color_img,
                    egui::TextureOptions::NEAREST,
                ));
            }
        }
        if self.compare_crop_dirty {
            self.compare_crop_dirty = false;
            if let Some(ref img) = self.compare_crop {
                let color_img = rgba_to_color_image(img);
                self.compare_tex = Some(ctx.load_texture(
                    "compare_slot_crop",
                    color_img,
                    egui::TextureOptions::NEAREST,
                ));
            }
        }
    }

    fn inspected_point(&self) -> Option<&SignalSamplePoint> {
        let target_t = self.hover_time_s.or(self.pinned_cursor_s);
        if let Some(t) = target_t {
            self.find_nearest_point(t).or_else(|| self.ring.back())
        } else {
            self.ring.back()
        }
    }

    fn find_nearest_point(&self, target_t: f64) -> Option<&SignalSamplePoint> {
        let mut best: Option<(&SignalSamplePoint, f64)> = None;
        for pt in self.ring.iter() {
            let d = (pt.elapsed_s - target_t).abs();
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((pt, d));
            }
        }
        best.map(|(pt, _)| pt)
    }
}

fn rgba_to_color_image(img: &RgbaImage) -> egui::ColorImage {
    let size = [img.width() as usize, img.height() as usize];
    egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw())
}

pub struct SlotSignalLabApp {
    state: LabState,
}

impl SlotSignalLabApp {
    pub fn new(state: LabState) -> Self {
        Self { state }
    }
}

impl eframe::App for SlotSignalLabApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.state.tick();
        draw_ui(ctx, &mut self.state);
        if !self.state.paused && self.state.mode != DataSourceMode::Replay {
            ctx.request_repaint_after(Duration::from_millis(
                (self.state.interval_ms / 2).clamp(25, 100),
            ));
        }
    }
}

/// Render the full `slot-signal-lab` dashboard into `ctx` (shared identically by live GUI and
/// headless software preview export).
pub fn draw_ui(ctx: &egui::Context, state: &mut LabState) {
    state.sync_textures(ctx);

    // Handle 1–5 event tag keyboard shortcuts when no text box has focus
    if !ctx.wants_keyboard_input() {
        let digit_keys = [
            (egui::Key::Num1, EventTagKind::BrightNormal),
            (egui::Key::Num2, EventTagKind::BrightHover),
            (egui::Key::Num3, EventTagKind::DisabledNormal),
            (egui::Key::Num4, EventTagKind::DisabledHover),
            (egui::Key::Num5, EventTagKind::TranslucentOrOccluded),
        ];
        for (key, tag) in digit_keys {
            if ctx.input(|i| i.key_pressed(key)) {
                state.insert_event_tag(tag);
            }
        }
    }

    let p = Palette::for_dark(state.dark_mode);

    draw_top_bar(ctx, state, p);
    draw_left_slot_sidebar(ctx, state, p);

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(p.bg)
                .inner_margin(egui::Margin::same(10)),
        )
        .show(ctx, |ui| {
            if let Some(err) = state.error_banner.clone() {
                egui::Frame::new()
                    .fill(p.state_disabled_soft)
                    .stroke(egui::Stroke::new(1.0_f32, p.state_disabled))
                    .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(err).color(p.state_disabled).size(12.0));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("关闭").clicked() {
                                        state.error_banner = None;
                                    }
                                },
                            );
                        });
                    });
                ui.add_space(6.0);
            }

            draw_top_telemetry_card(ui, state, p);
            ui.add_space(8.0);
            draw_event_and_window_bar(ui, state, p);
            ui.add_space(8.0);
            draw_oscilloscope_card(ui, state, p);
        });
}

fn draw_top_bar(ctx: &egui::Context, state: &mut LabState, p: Palette) {
    egui::TopBottomPanel::top("top_control_bar")
        .frame(
            egui::Frame::new()
                .fill(p.surface)
                .stroke(egui::Stroke::new(1.0_f32, p.border))
                .inner_margin(egui::Margin::symmetric(12, 7)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;

                // App identity pill
                pill_badge(ui, "slot-signal-lab", egui::Color32::WHITE, p.accent);

                ui.separator();

                // Mode switcher
                for mode in [
                    DataSourceMode::Live,
                    DataSourceMode::Sim,
                    DataSourceMode::Replay,
                ] {
                    let selected = state.mode == mode;
                    let btn =
                        egui::Button::new(egui::RichText::new(mode.label()).size(12.0).color(
                            if selected {
                                p.accent_text
                            } else {
                                p.text_secondary
                            },
                        ))
                        .fill(if selected {
                            p.accent_soft
                        } else {
                            p.surface_alt
                        })
                        .stroke(egui::Stroke::new(
                            1.0_f32,
                            if selected { p.accent } else { p.border },
                        ));
                    if ui.add(btn).clicked() && state.mode != mode {
                        match mode {
                            DataSourceMode::Live => state.enter_live_mode(false),
                            DataSourceMode::Sim => state.enter_sim_mode(true),
                            DataSourceMode::Replay => {
                                state.stop_live_worker();
                                state.mode = DataSourceMode::Replay;
                                state.status_line =
                                    "离线回放：请选择或输入 .jsonl 路径".to_string();
                            }
                        }
                    }
                }

                ui.separator();

                // Pause / Resume + sampling interval (Live / Sim)
                if state.mode != DataSourceMode::Replay {
                    let pause_label = if state.paused {
                        "继续采集"
                    } else {
                        "暂停采集"
                    };
                    if ui
                        .button(egui::RichText::new(pause_label).size(12.0))
                        .clicked()
                    {
                        state.paused = !state.paused;
                        state.sync_live_worker_cfg();
                    }

                    ui.label(egui::RichText::new("采样").color(p.text_muted).size(11.5));
                    egui::ComboBox::from_id_salt("interval_ms_combo")
                        .width(72.0)
                        .selected_text(format!("{} ms", state.interval_ms))
                        .show_ui(ui, |ui| {
                            for ms in [50u64, 100, 150, 200, 300, 500] {
                                if ui
                                    .selectable_value(
                                        &mut state.interval_ms,
                                        ms,
                                        format!("{ms} ms"),
                                    )
                                    .changed()
                                {
                                    state.sync_live_worker_cfg();
                                }
                            }
                        });
                }

                // Job selector
                egui::ComboBox::from_id_salt("job_selector_combo")
                    .width(76.0)
                    .selected_text(state.selected_job.full_name_cn())
                    .show_ui(ui, |ui| {
                        let mut job = state.selected_job;
                        for candidate in DoHJob::ALL {
                            if ui
                                .selectable_value(&mut job, candidate, candidate.full_name_cn())
                                .changed()
                            {
                                state.change_job(job);
                            }
                        }
                    });

                // Reset self_baseline button
                if ui
                    .button(egui::RichText::new("重置 self_baseline").size(12.0))
                    .clicked()
                {
                    state.reset_baselines();
                }

                ui.separator();

                // Recording toggle + crop snapshot switch
                let is_rec = state.recorder.is_some();
                let rec_label = if let Some(ref rec) = state.recorder {
                    format!("■ 停止录制 ({})", rec.frame_count())
                } else {
                    "● 开始录制".to_string()
                };
                let rec_btn =
                    egui::Button::new(egui::RichText::new(rec_label).size(12.0).color(if is_rec {
                        egui::Color32::WHITE
                    } else {
                        p.rec_red
                    }))
                    .fill(if is_rec {
                        p.rec_red
                    } else {
                        p.state_disabled_soft
                    })
                    .stroke(egui::Stroke::new(1.0_f32, p.rec_red));
                if ui.add(rec_btn).clicked() {
                    state.toggle_recording();
                }

                ui.checkbox(
                    &mut state.record_include_crops,
                    egui::RichText::new("附带裁片")
                        .size(11.5)
                        .color(p.text_secondary),
                );

                // Right-aligned theme switch & live status badge
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let theme_label = if state.dark_mode {
                        "切换浅色"
                    } else {
                        "切换深色"
                    };
                    if ui
                        .button(egui::RichText::new(theme_label).size(12.0))
                        .clicked()
                    {
                        state.dark_mode = !state.dark_mode;
                        apply_theme(ctx, state.dark_mode);
                    }

                    let (status_fg, status_bg) = match state.mode {
                        DataSourceMode::Sim => (p.accent_text, p.accent_soft),
                        DataSourceMode::Replay => (p.compare, p.compare_soft),
                        DataSourceMode::Live if state.live_connected => {
                            (p.state_bright, p.state_bright_soft)
                        }
                        DataSourceMode::Live => (p.state_unknown, p.state_unknown_soft),
                    };
                    pill_badge(ui, &state.status_line, status_fg, status_bg);
                });
            });

            // Direct visible replay loader strip when in Replay mode (or after saving a recording)
            if state.mode == DataSourceMode::Replay {
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("回放文件 (.jsonl):")
                            .size(11.5)
                            .color(p.text_secondary),
                    );
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut state.replay_path_input)
                            .desired_width(480.0)
                            .hint_text("/tmp/slot-signal-lab/slot-signal-xxxx.jsonl"),
                    );
                    if (ui.button("加载").clicked()
                        || (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))))
                        && !state.replay_path_input.trim().is_empty()
                    {
                        let pth = PathBuf::from(state.replay_path_input.trim());
                        state.load_replay_file(pth);
                    }
                    if let Some(ref recent) = state.last_recording_path
                        && ui.button("载入刚录制文件").clicked()
                    {
                        state.load_replay_file(recent.clone());
                    }
                });
            }
        });
}

fn draw_left_slot_sidebar(ctx: &egui::Context, state: &mut LabState, p: Palette) {
    egui::SidePanel::left("slot_selector_panel")
        .exact_width(256.0)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(p.sidebar_bg)
                .stroke(egui::Stroke::new(1.0_f32, p.border))
                .inner_margin(egui::Margin::symmetric(10, 10)),
        )
        .show(ctx, |ui| {
            // Header
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("热键栏槽位")
                        .strong()
                        .size(13.5)
                        .color(p.text),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let count_text = format!("{} 格", state.slots.len());
                    pill_badge(ui, &count_text, p.text_secondary, p.surface_alt);
                });
            });
            ui.add_space(6.0);

            // Category quick filters
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for filter in SlotFilter::ALL {
                    let active = state.slot_filter == filter;
                    let btn =
                        egui::Button::new(egui::RichText::new(filter.label()).size(11.5).color(
                            if active {
                                p.accent_text
                            } else {
                                p.text_secondary
                            },
                        ))
                        .fill(if active { p.accent_soft } else { p.surface_alt })
                        .stroke(egui::Stroke::new(
                            1.0_f32,
                            if active { p.accent } else { p.border },
                        ));
                    if ui.add(btn).clicked() {
                        state.slot_filter = filter;
                    }
                }
            });

            ui.add_space(4.0);

            // Bar filter combo
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("按栏筛选")
                        .size(11.5)
                        .color(p.text_muted),
                );
                let bar_label = match state.bar_filter {
                    None => "全部栏 (H1–H10 + 任务)".to_string(),
                    Some(255) => "任务指令栏 (_ActionContents)".to_string(),
                    Some(b) => format!("热键栏 H{}", b + 1),
                };
                egui::ComboBox::from_id_salt("bar_filter_combo")
                    .width(166.0)
                    .selected_text(bar_label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut state.bar_filter, None, "全部栏 (H1–H10 + 任务)");
                        for b in 0..10u8 {
                            ui.selectable_value(
                                &mut state.bar_filter,
                                Some(b),
                                format!("热键栏 H{}", b + 1),
                            );
                        }
                        ui.selectable_value(
                            &mut state.bar_filter,
                            Some(255),
                            "任务指令栏 (_ActionContents)",
                        );
                    });
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);

            // Scrollable slot cards
            let filtered: Vec<SlotDescriptor> = state
                .slots
                .iter()
                .filter(|s| s.matches_filter(state.slot_filter, state.bar_filter))
                .cloned()
                .collect();

            let mut next_primary: Option<SlotKey> = None;
            let mut toggle_compare: Option<SlotKey> = None;

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if filtered.is_empty() {
                        ui.add_space(16.0);
                        ui.label(
                            egui::RichText::new("当前筛选条件下无匹配槽位")
                                .size(12.0)
                                .color(p.text_muted),
                        );
                        return;
                    }

                    for slot in &filtered {
                        let is_primary = state.primary_key == Some(slot.key);
                        let is_compare = state.compare_key == Some(slot.key);
                        let (fill, border_col) = if is_primary {
                            (p.accent_soft, p.accent)
                        } else if is_compare {
                            (p.compare_soft, p.compare)
                        } else {
                            (p.surface, p.border)
                        };

                        egui::Frame::new()
                            .fill(fill)
                            .stroke(egui::Stroke::new(
                                if is_primary || is_compare {
                                    1.4_f32
                                } else {
                                    1.0_f32
                                },
                                border_col,
                            ))
                            .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                // Row 1: Slot code + Action name + Shortcut
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(slot.key.display_code())
                                            .family(egui::FontFamily::Monospace)
                                            .size(11.0)
                                            .strong()
                                            .color(if is_primary {
                                                p.accent_text
                                            } else {
                                                p.text_secondary
                                            }),
                                    );
                                    ui.label(
                                        egui::RichText::new(&slot.action_name)
                                            .size(12.0)
                                            .strong()
                                            .color(p.text),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if let Some(ref sc) = slot.shortcut {
                                                pill_badge(ui, sc, p.keycap_text, p.keycap_bg);
                                            }
                                        },
                                    );
                                });

                                ui.add_space(3.0);

                                // Row 2: Alpha + visibility + Primary/Compare buttons
                                ui.horizontal(|ui| {
                                    let alpha_text = format!("α={}", slot.alpha);
                                    let (afg, abg) = if slot.alpha < 220 {
                                        (p.state_unknown, p.state_unknown_soft)
                                    } else {
                                        (p.text_muted, p.surface_alt)
                                    };
                                    pill_badge(ui, &alpha_text, afg, abg);

                                    if !slot.hud_visible {
                                        pill_badge(
                                            ui,
                                            "隐藏栏",
                                            p.state_unknown,
                                            p.state_unknown_soft,
                                        );
                                    }

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let cmp_btn = egui::Button::new(
                                                egui::RichText::new(if is_compare {
                                                    "对比中"
                                                } else {
                                                    "对比"
                                                })
                                                .size(10.5)
                                                .color(if is_compare {
                                                    egui::Color32::WHITE
                                                } else {
                                                    p.text_secondary
                                                }),
                                            )
                                            .fill(if is_compare {
                                                p.compare
                                            } else {
                                                p.surface_alt
                                            })
                                            .min_size(egui::vec2(38.0, 18.0));
                                            if ui.add_enabled(!is_primary, cmp_btn).clicked() {
                                                toggle_compare = Some(slot.key);
                                            }

                                            let pri_btn = egui::Button::new(
                                                egui::RichText::new(if is_primary {
                                                    "主监控"
                                                } else {
                                                    "设为主"
                                                })
                                                .size(10.5)
                                                .color(if is_primary {
                                                    egui::Color32::WHITE
                                                } else {
                                                    p.accent_text
                                                }),
                                            )
                                            .fill(if is_primary { p.accent } else { p.surface_alt })
                                            .min_size(egui::vec2(44.0, 18.0));
                                            if ui.add(pri_btn).clicked() {
                                                next_primary = Some(slot.key);
                                            }
                                        },
                                    );
                                });
                            });
                        ui.add_space(4.0);
                    }
                });

            if let Some(key) = next_primary {
                state.select_primary_slot(key);
            }
            if let Some(key) = toggle_compare {
                state.toggle_compare_slot(key);
            }
        });
}

fn draw_top_telemetry_card(ui: &mut egui::Ui, state: &mut LabState, p: Palette) {
    let inspected = state.inspected_point().cloned();
    let active_slot = inspected
        .as_ref()
        .map(|pt| pt.slot.clone())
        .or_else(|| state.primary_slot().cloned());

    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 14.0;

            // 1. Live Zoomed Slot Crop(s) with ROI overlay
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    let region = active_slot
                        .as_ref()
                        .map(|s| s.region_kind.region())
                        .unwrap_or(IconSampleRegion::HOTBAR_INNER);
                    draw_slot_crop_widget(
                        ui,
                        state.primary_tex.as_ref(),
                        86.0,
                        state.show_roi_overlay,
                        region,
                        p,
                        "主槽裁片",
                    );

                    if let Some(cmp_slot) = state.compare_slot() {
                        ui.add_space(4.0);
                        draw_slot_crop_widget(
                            ui,
                            state.compare_tex.as_ref(),
                            58.0,
                            state.show_roi_overlay,
                            cmp_slot.region_kind.region(),
                            p,
                            "对比槽",
                        );
                    }
                });
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.checkbox(
                        &mut state.show_roi_overlay,
                        egui::RichText::new("采样框")
                            .size(11.0)
                            .color(p.text_secondary),
                    );
                    if state.compare_slot().is_some() {
                        ui.checkbox(
                            &mut state.show_compare_trace,
                            egui::RichText::new("叠画对比")
                                .size(11.0)
                                .color(p.text_secondary),
                        );
                    }
                });
            });

            draw_vsep(ui, 118.0, p.border);

            // 2. Structured 3-column tabular monospace telemetry
            let s = inspected.as_ref().map(|pt| pt.sample);
            let r = inspected.as_ref().map(|pt| pt.ratios);
            let base = inspected.as_ref().and_then(|pt| pt.self_baseline);
            let shipped = inspected.as_ref().and_then(|pt| pt.shipped_bright);
            let alpha = active_slot.as_ref().map(|sl| sl.alpha);

            // Column A: Pixel Luminance & Chroma
            ui.vertical(|ui| {
                ui.label(
                    egui::RichText::new("实时像素特征")
                        .size(11.0)
                        .strong()
                        .color(p.text_muted),
                );
                ui.add_space(2.0);
                egui::Grid::new("telemetry_col_a")
                    .num_columns(2)
                    .spacing([10.0, 2.0])
                    .show(ui, |ui| {
                        metric_row(
                            ui,
                            "mean_v",
                            fmt_opt_f32(s.map(|v| v.mean_v), 3),
                            p.trace_mean_v,
                            p,
                        );
                        metric_row(
                            ui,
                            "p90_v",
                            fmt_opt_f32(s.map(|v| v.p90_v), 3),
                            p.trace_p90_v,
                            p,
                        );
                        let p10_col = if s.is_some_and(|v| v.p10_v >= 0.25) {
                            p.trace_p10_v
                        } else {
                            p.text
                        };
                        metric_row(
                            ui,
                            "p10_v (黑位)",
                            fmt_opt_f32(s.map(|v| v.p10_v), 3),
                            p10_col,
                            p,
                        );
                        metric_row(
                            ui,
                            "mean_chroma",
                            fmt_opt_f32(s.map(|v| v.mean_chroma), 3),
                            p.text,
                            p,
                        );
                        metric_row(
                            ui,
                            "p90_chroma",
                            fmt_opt_f32(s.map(|v| v.p90_chroma), 3),
                            p.text,
                            p,
                        );
                        metric_row(
                            ui,
                            "chroma / v",
                            fmt_opt_f32(s.map(|v| v.chroma_over_v), 3),
                            p.text_secondary,
                            p,
                        );
                    });
            });

            draw_vsep(ui, 118.0, p.border);

            // Column B: De-veiled State Gain & Ratios
            ui.vertical(|ui| {
                ui.label(
                    egui::RichText::new("去白膜增益与比值")
                        .size(11.0)
                        .strong()
                        .color(p.text_muted),
                );
                ui.add_space(2.0);
                egui::Grid::new("telemetry_col_b")
                    .num_columns(2)
                    .spacing([10.0, 2.0])
                    .show(ui, |ui| {
                        let g_hat = r.and_then(|v| v.g_hat);
                        let g_col = match g_hat {
                            Some(g) if g <= 0.65 => p.state_disabled,
                            Some(g) if g >= 0.80 => p.trace_g_hat,
                            Some(_) => p.state_unknown,
                            None => p.text_muted,
                        };
                        metric_row(ui, "g_hat (状态)", fmt_opt_f32(g_hat, 3), g_col, p);
                        let alpha_hat = r.and_then(|v| v.alpha_hat);
                        let a_col = if alpha_hat.is_some_and(|a| a > 0.06) {
                            p.trace_alpha_hat
                        } else {
                            p.text
                        };
                        metric_row(ui, "alpha_hat (白膜)", fmt_opt_f32(alpha_hat, 3), a_col, p);
                        metric_row(
                            ui,
                            "v_ratio",
                            fmt_opt_f32(r.and_then(|v| v.v_ratio), 3),
                            p.trace_v_ratio,
                            p,
                        );
                        metric_row(
                            ui,
                            "chroma_ratio",
                            fmt_opt_f32(r.and_then(|v| v.chroma_ratio), 3),
                            p.trace_chroma_ratio,
                            p,
                        );
                        metric_row(
                            ui,
                            "ref_gain",
                            fmt_opt_f32(r.and_then(|v| v.bright_reference_gain), 3),
                            p.text,
                            p,
                        );
                        let alpha_str =
                            alpha.map_or_else(|| "—".to_string(), |a| format!("{a}/255"));
                        let alpha_col = if alpha.is_some_and(|a| a < 220) {
                            p.state_unknown
                        } else {
                            p.text
                        };
                        metric_row(ui, "HUD alpha", alpha_str, alpha_col, p);
                    });
            });

            draw_vsep(ui, 118.0, p.border);

            // Column C: Self-Baseline vs Shipped Reference
            ui.vertical(|ui| {
                ui.label(
                    egui::RichText::new("基线与原生参考")
                        .size(11.0)
                        .strong()
                        .color(p.text_muted),
                );
                ui.add_space(2.0);
                egui::Grid::new("telemetry_col_c")
                    .num_columns(2)
                    .spacing([10.0, 2.0])
                    .show(ui, |ui| {
                        metric_row(
                            ui,
                            "self_base.v",
                            fmt_opt_f32(base.map(|b| b.mean_v), 3),
                            p.trace_baseline_v,
                            p,
                        );
                        metric_row(
                            ui,
                            "self_base.c",
                            fmt_opt_f32(base.map(|b| b.mean_chroma), 3),
                            p.trace_baseline_chroma,
                            p,
                        );
                        metric_row(
                            ui,
                            "shipped.v",
                            fmt_opt_f32(shipped.map(|b| b.mean_v), 3),
                            p.text_secondary,
                            p,
                        );
                        metric_row(
                            ui,
                            "shipped.c",
                            fmt_opt_f32(shipped.map(|b| b.mean_chroma), 3),
                            p.text_secondary,
                            p,
                        );
                        let drift = match (base, shipped) {
                            (Some(b), Some(sh)) => Some(b.mean_v - sh.mean_v),
                            _ => None,
                        };
                        let drift_str =
                            drift.map_or_else(|| "—".to_string(), |d| format!("{d:+.3}"));
                        let drift_col = if drift.is_some_and(|d| d.abs() >= 0.05) {
                            p.state_unknown
                        } else {
                            p.text
                        };
                        metric_row(ui, "基线漂移 Δv", drift_str, drift_col, p);
                        let px_str =
                            s.map_or_else(|| "—".to_string(), |v| format!("{} px", v.sample_count));
                        metric_row(ui, "ROI 像素数", px_str, p.text_muted, p);
                    });
            });

            draw_vsep(ui, 118.0, p.border);

            // 3. Verdict & Compare Status Panel
            ui.vertical(|ui| {
                if let Some(ref sl) = active_slot {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} {}",
                                sl.key.display_code(),
                                sl.action_name
                            ))
                            .size(12.5)
                            .strong()
                            .color(p.text),
                        );
                    });
                }
                ui.add_space(4.0);

                let raw_state = inspected
                    .as_ref()
                    .map(|pt| pt.raw_assessment.state)
                    .unwrap_or(IconAvailabilityState::Unknown);
                let raw_conf = inspected
                    .as_ref()
                    .map(|pt| pt.raw_assessment.confidence)
                    .unwrap_or(0.0);
                let debounced = inspected
                    .as_ref()
                    .map(|pt| pt.debounced_state)
                    .unwrap_or(IconAvailabilityState::Unknown);
                let streak = inspected.as_ref().map(|pt| pt.debounce_streak).unwrap_or(0);
                let basis = inspected
                    .as_ref()
                    .map(|pt| pt.basis)
                    .unwrap_or(AssessmentBasis::Unavailable);

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("原始判定")
                            .size(11.5)
                            .color(p.text_muted),
                    );
                    let (fg, bg) = state_badge_colors(raw_state, p);
                    pill_badge(
                        ui,
                        &format!("{} ({:.0}%)", state_label(raw_state), raw_conf * 100.0),
                        fg,
                        bg,
                    );
                    pill_badge(ui, basis.label_cn(), p.text_secondary, p.surface_alt);
                });

                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("3帧防抖")
                            .size(11.5)
                            .color(p.text_muted),
                    );
                    let (fg, bg) = state_badge_colors(debounced, p);
                    pill_badge(ui, state_label(debounced), fg, bg);
                    ui.label(
                        egui::RichText::new(format!(
                            "连续 {}/{}",
                            streak.min(DEBOUNCE_REQUIRED_FRAMES),
                            DEBOUNCE_REQUIRED_FRAMES
                        ))
                        .family(egui::FontFamily::Monospace)
                        .size(11.0)
                        .color(p.text_muted),
                    );
                });

                if let Some(cmp) = inspected.as_ref().and_then(|pt| pt.compare.as_ref()) {
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(p.compare_soft)
                        .stroke(egui::Stroke::new(1.0_f32, p.compare.gamma_multiply(0.45)))
                        .corner_radius(egui::CornerRadius::same(RADIUS_PILL))
                        .inner_margin(egui::Margin::symmetric(7, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!("对比 {}", cmp.slot.action_name))
                                        .size(11.0)
                                        .strong()
                                        .color(p.compare),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "g={} a={} V={:.2}",
                                        fmt_opt_f32(cmp.ratios.g_hat, 2),
                                        fmt_opt_f32(cmp.ratios.alpha_hat, 2),
                                        cmp.sample.mean_v,
                                    ))
                                    .family(egui::FontFamily::Monospace)
                                    .size(10.5)
                                    .color(p.text_secondary),
                                );
                                let (fg, bg) = state_badge_colors(cmp.debounced_state, p);
                                pill_badge(ui, state_label(cmp.debounced_state), fg, bg);
                            });
                        });
                }
            });
        });
    });
}

fn draw_slot_crop_widget(
    ui: &mut egui::Ui,
    tex: Option<&egui::TextureHandle>,
    size_px: f32,
    show_roi: bool,
    region: IconSampleRegion,
    p: Palette,
    placeholder: &str,
) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size_px, size_px), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect(
        rect,
        egui::CornerRadius::same(4),
        p.plot_bg,
        egui::Stroke::new(1.0_f32, p.border_strong),
        egui::StrokeKind::Outside,
    );

    if let Some(handle) = tex {
        painter.image(
            handle.id(),
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
    } else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            placeholder,
            egui::FontId::proportional(11.0),
            p.text_muted,
        );
    }

    if show_roi {
        let roi_rect = egui::Rect::from_min_max(
            egui::pos2(
                rect.min.x + rect.width() * region.x0,
                rect.min.y + rect.height() * region.y0,
            ),
            egui::pos2(
                rect.min.x + rect.width() * region.x1,
                rect.min.y + rect.height() * region.y1,
            ),
        );
        // Dark halo behind cyan ROI box for visibility on both bright and dark icons
        painter.rect_stroke(
            roi_rect,
            0.0,
            egui::Stroke::new(2.4_f32, egui::Color32::from_black_alpha(170)),
            egui::StrokeKind::Middle,
        );
        painter.rect_stroke(
            roi_rect,
            0.0,
            egui::Stroke::new(1.3_f32, egui::Color32::from_rgb(0x22, 0xD3, 0xEE)),
            egui::StrokeKind::Middle,
        );

        if let Some((cx, cy)) = region.exclude_bottom_right {
            let ex_rect = egui::Rect::from_min_max(
                egui::pos2(
                    (rect.min.x + rect.width() * cx).max(roi_rect.min.x),
                    (rect.min.y + rect.height() * cy).max(roi_rect.min.y),
                ),
                roi_rect.max,
            );
            if ex_rect.is_positive() {
                painter.rect_filled(
                    ex_rect,
                    0.0,
                    egui::Color32::from_rgba_unmultiplied(0xEF, 0x44, 0x44, 70),
                );
                painter.rect_stroke(
                    ex_rect,
                    0.0,
                    egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0xF8, 0x71, 0x71)),
                    egui::StrokeKind::Inside,
                );
            }
        }
    }
}

fn draw_vsep(ui: &mut egui::Ui, height: f32, color: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(2.0, height), egui::Sense::hover());
    let x = rect.center().x;
    ui.painter().line_segment(
        [
            egui::pos2(x, rect.min.y + 2.0),
            egui::pos2(x, rect.max.y - 2.0),
        ],
        egui::Stroke::new(1.0_f32, color),
    );
}

fn metric_row(
    ui: &mut egui::Ui,
    label: &str,
    value: String,
    value_color: egui::Color32,
    p: Palette,
) {
    ui.label(egui::RichText::new(label).size(11.0).color(p.text_muted));
    ui.label(
        egui::RichText::new(value)
            .family(egui::FontFamily::Monospace)
            .size(11.5)
            .strong()
            .color(value_color),
    );
    ui.end_row();
}

fn fmt_opt_f32(v: Option<f32>, digits: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.digits$}"),
        _ => "—".to_string(),
    }
}

fn state_label(state: IconAvailabilityState) -> &'static str {
    match state {
        IconAvailabilityState::Bright => "Bright",
        IconAvailabilityState::Disabled => "Disabled",
        IconAvailabilityState::Unknown => "Unknown",
    }
}

fn state_badge_colors(state: IconAvailabilityState, p: Palette) -> (egui::Color32, egui::Color32) {
    match state {
        IconAvailabilityState::Bright => (p.state_bright, p.state_bright_soft),
        IconAvailabilityState::Disabled => (p.state_disabled, p.state_disabled_soft),
        IconAvailabilityState::Unknown => (p.state_unknown, p.state_unknown_soft),
    }
}

fn draw_event_and_window_bar(ui: &mut egui::Ui, state: &mut LabState, p: Palette) {
    egui::Frame::new()
        .fill(p.surface)
        .stroke(egui::Stroke::new(1.0_f32, p.border))
        .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    egui::RichText::new("事件打标 (键 1–5):")
                        .size(11.5)
                        .strong()
                        .color(p.text_secondary),
                );
                for tag in EventTagKind::ALL {
                    let (fg, bg) = event_tag_colors(tag, p);
                    let btn = egui::Button::new(
                        egui::RichText::new(format!("[{}] {}", tag.hotkey_digit(), tag.label_cn()))
                            .size(11.5)
                            .color(fg),
                    )
                    .fill(bg)
                    .stroke(egui::Stroke::new(1.0_f32, fg.gamma_multiply(0.55)));
                    if ui.add(btn).clicked() {
                        state.insert_event_tag(tag);
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Follow-latest button
                    let follow_btn =
                        egui::Button::new(egui::RichText::new("跟随最新").size(11.5).color(
                            if state.follow_latest {
                                p.accent_text
                            } else {
                                p.text_secondary
                            },
                        ))
                        .fill(if state.follow_latest {
                            p.accent_soft
                        } else {
                            p.surface_alt
                        })
                        .stroke(egui::Stroke::new(
                            1.0_f32,
                            if state.follow_latest {
                                p.accent
                            } else {
                                p.border
                            },
                        ));
                    if ui.add(follow_btn).clicked() {
                        state.follow_latest = true;
                        state.pinned_cursor_s = None;
                        if let Some(last) = state.ring.back() {
                            state.view_end_s = last.elapsed_s;
                        }
                    }

                    // Review scrubber slider when history exists
                    if let (Some(first), Some(last)) = (state.ring.front(), state.ring.back()) {
                        let min_end = (first.elapsed_s + state.window_secs).min(last.elapsed_s);
                        let max_end = last.elapsed_s.max(min_end + 0.01);
                        let mut end_val = state.view_end_s.clamp(min_end, max_end);
                        let slider = egui::Slider::new(&mut end_val, min_end..=max_end)
                            .show_value(false)
                            .fixed_decimals(1);
                        if ui.add_sized([92.0, 18.0], slider).changed() {
                            state.view_end_s = end_val;
                            state.follow_latest = (max_end - end_val).abs() < 0.15;
                        }
                    }

                    // Window duration presets
                    for secs in [60.0_f64, 45.0, 30.0] {
                        let active = (state.window_secs - secs).abs() < 1.0;
                        let btn = egui::Button::new(
                            egui::RichText::new(format!("{secs:.0}s"))
                                .size(11.0)
                                .color(if active { p.accent_text } else { p.text_muted }),
                        )
                        .fill(if active { p.accent_soft } else { p.surface_alt })
                        .min_size(egui::vec2(30.0, 20.0));
                        if ui.add(btn).clicked() {
                            state.window_secs = secs;
                        }
                    }
                    ui.label(egui::RichText::new("窗口").size(11.0).color(p.text_muted));
                });
            });
        });
}

fn event_tag_colors(tag: EventTagKind, p: Palette) -> (egui::Color32, egui::Color32) {
    match tag {
        EventTagKind::BrightNormal => (p.state_bright, p.state_bright_soft),
        EventTagKind::BrightHover => (p.accent_text, p.accent_soft),
        EventTagKind::DisabledNormal => (p.state_disabled, p.state_disabled_soft),
        EventTagKind::DisabledHover => (p.compare, p.compare_soft),
        EventTagKind::TranslucentOrOccluded => (p.state_unknown, p.state_unknown_soft),
    }
}

fn draw_oscilloscope_card(ui: &mut egui::Ui, state: &mut LabState, p: Palette) {
    let available_h = ui.available_height().max(320.0);

    card_frame(p).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.set_min_height((available_h - 4.0).max(300.0));

        // Compute synchronized time range [t_start, t_end]
        let (t_min_data, t_max_data) = match (state.ring.front(), state.ring.back()) {
            (Some(f), Some(l)) => (f.elapsed_s, l.elapsed_s),
            _ => (0.0, state.window_secs),
        };
        if state.follow_latest {
            state.view_end_s = t_max_data.max(state.window_secs);
        } else {
            let min_end = (t_min_data + state.window_secs).min(t_max_data);
            state.view_end_s = state.view_end_s.clamp(min_end, t_max_data.max(min_end));
        }
        let t_end = state
            .view_end_s
            .max(state.window_secs.min(t_max_data.max(1.0)));
        let t_start = (t_end - state.window_secs).max(0.0);
        let t_end_effective = (t_start + state.window_secs).max(t_end);

        // Synchronized crosshair readout header strip
        let inspected = state.inspected_point().cloned();
        draw_crosshair_readout_strip(ui, inspected.as_ref(), state.hover_time_s.is_some(), p);
        ui.add_space(6.0);

        let points: Vec<SignalSamplePoint> = state
            .ring
            .iter()
            .filter(|pt| pt.elapsed_s >= t_start - 0.5 && pt.elapsed_s <= t_end_effective + 0.5)
            .cloned()
            .collect();

        // Collect all event markers in visible range
        let events: Vec<(f64, EventTagKind)> = points
            .iter()
            .flat_map(|pt| pt.event_tags.iter().map(move |&tag| (pt.elapsed_s, tag)))
            .collect();

        let remaining_h = (ui.available_height() - 6.0).max(260.0);
        let ribbon_h = if state.compare_slot().is_some() {
            98.0
        } else {
            82.0
        };
        // Reserve exact budget for 3 plot header lines + vertical gaps + inner card padding
        let chart_budget = (remaining_h - ribbon_h - 104.0).max(160.0);
        let plot1_h = (chart_budget * 0.46).max(88.0);
        let plot2_h = (chart_budget - plot1_h).max(94.0);

        let mut next_hover_t: Option<f64> = None;
        let mut wheel_zoom_delta: f32 = 0.0;
        let mut pan_dx_px: f32 = 0.0;

        let active_cursor_t = state.hover_time_s.or(state.pinned_cursor_s);

        // --- Plot 1: Luminance & Dark Floor (0.00..=1.00) ---
        draw_plot_header(
            ui,
            "图 1 · 亮度与黑位 (0.00–1.00)",
            &[
                ("mean_v", p.trace_mean_v, false),
                ("p90_v", p.trace_p90_v, false),
                ("p10_v (黑位)", p.trace_p10_v, false),
                ("self_base.v", p.trace_baseline_v, true),
            ],
            if state.show_compare_trace && state.compare_slot().is_some() {
                Some(("对比.mean_v", p.trace_compare))
            } else {
                None
            },
            p,
        );
        let (h1, z1, d1, w1) = draw_luminance_plot(
            ui,
            plot1_h,
            &points,
            &events,
            t_start,
            t_end_effective,
            active_cursor_t,
            state.show_compare_trace,
            p,
        );
        next_hover_t = next_hover_t.or(h1);
        wheel_zoom_delta += z1;
        pan_dx_px += d1;
        let mut last_plot_width = w1;

        ui.add_space(6.0);

        // --- Plot 2: De-veiled State Gain, Veil Alpha & Ratios (0.00..=1.40) ---
        draw_plot_header(
            ui,
            "图 2 · 去白膜增益与比值 (0.00–1.40)",
            &[
                ("g_hat (增益)", p.trace_g_hat, false),
                ("alpha_hat (白膜)", p.trace_alpha_hat, false),
                ("v_ratio", p.trace_v_ratio, false),
                ("chroma_ratio", p.trace_chroma_ratio, false),
                ("base.chroma", p.trace_baseline_chroma, true),
            ],
            None,
            p,
        );
        let (h2, z2, d2, w2) = draw_ratio_plot(
            ui,
            plot2_h,
            &points,
            &events,
            t_start,
            t_end_effective,
            active_cursor_t,
            p,
        );
        next_hover_t = next_hover_t.or(h2);
        wheel_zoom_delta += z2;
        pan_dx_px += d2;
        if w2 > 10.0 {
            last_plot_width = w2;
        }

        ui.add_space(6.0);

        // --- Plot 3: State Timeline Ribbons & Event Markers ---
        draw_timeline_header(ui, p);
        let (h3, z3, d3) = draw_state_timeline(
            ui,
            ribbon_h,
            &points,
            &events,
            t_start,
            t_end_effective,
            active_cursor_t,
            state.compare_slot().is_some(),
            p,
        );
        next_hover_t = next_hover_t.or(h3);
        wheel_zoom_delta += z3;
        pan_dx_px += d3;

        state.hover_time_s = next_hover_t;
        if next_hover_t.is_some() {
            state.pinned_cursor_s = None;
        }

        // Apply scroll-wheel zoom
        if wheel_zoom_delta.abs() > 0.1 {
            let factor = if wheel_zoom_delta > 0.0 { 0.86 } else { 1.16 };
            state.window_secs = (state.window_secs * factor).clamp(10.0, 60.0);
        }

        // Apply horizontal drag pan
        if pan_dx_px.abs() > 0.5 && last_plot_width > 20.0 {
            let dt = -(pan_dx_px as f64 / last_plot_width as f64) * state.window_secs;
            state.view_end_s += dt;
            state.follow_latest = false;
        }
    });
}

fn draw_crosshair_readout_strip(
    ui: &mut egui::Ui,
    point: Option<&SignalSamplePoint>,
    is_live_hover: bool,
    p: Palette,
) {
    egui::Frame::new()
        .fill(p.surface_alt)
        .stroke(egui::Stroke::new(1.0_f32, p.border))
        .corner_radius(egui::CornerRadius::same(RADIUS_PILL))
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                let tag = if is_live_hover {
                    "十字准星"
                } else {
                    "当前读数"
                };
                pill_badge(ui, tag, p.accent_text, p.accent_soft);

                if let Some(pt) = point {
                    let mono = |txt: String, col: egui::Color32| {
                        egui::RichText::new(txt)
                            .family(egui::FontFamily::Monospace)
                            .size(11.0)
                            .color(col)
                    };
                    ui.label(mono(format!("t={:.1}s", pt.elapsed_s), p.text));
                    ui.label(mono(format!("V={:.3}", pt.sample.mean_v), p.trace_mean_v));
                    ui.label(mono(format!("p10V={:.3}", pt.sample.p10_v), p.trace_p10_v));
                    ui.label(mono(
                        format!("g_hat={}", fmt_opt_f32(pt.ratios.g_hat, 3)),
                        p.trace_g_hat,
                    ));
                    ui.label(mono(
                        format!("alpha_hat={}", fmt_opt_f32(pt.ratios.alpha_hat, 3)),
                        p.trace_alpha_hat,
                    ));
                    ui.label(mono(
                        format!("rV={}", fmt_opt_f32(pt.ratios.v_ratio, 3)),
                        p.trace_v_ratio,
                    ));
                    ui.label(mono(
                        format!("rC={}", fmt_opt_f32(pt.ratios.chroma_ratio, 3)),
                        p.trace_chroma_ratio,
                    ));
                    let (fg, bg) = state_badge_colors(pt.raw_assessment.state, p);
                    pill_badge(
                        ui,
                        &format!(
                            "原:{} / 防抖:{}",
                            state_label(pt.raw_assessment.state),
                            state_label(pt.debounced_state)
                        ),
                        fg,
                        bg,
                    );
                } else {
                    ui.label(
                        egui::RichText::new("等待采样帧…")
                            .size(11.5)
                            .color(p.text_muted),
                    );
                }
            });
        });
}

fn draw_plot_header(
    ui: &mut egui::Ui,
    title: &str,
    items: &[(&str, egui::Color32, bool)],
    extra_dotted: Option<(&str, egui::Color32)>,
    p: Palette,
) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(title).size(11.5).strong().color(p.text));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            if let Some((label, col)) = extra_dotted {
                draw_legend_item(ui, label, col, true, p);
            }
            for &(label, col, dashed) in items.iter().rev() {
                draw_legend_item(ui, label, col, dashed, p);
            }
        });
    });
}

fn draw_legend_item(
    ui: &mut egui::Ui,
    label: &str,
    color: egui::Color32,
    dashed: bool,
    p: Palette,
) {
    let font_id = egui::FontId::monospace(10.5);
    let galley = ui.fonts_mut(|f| f.layout_no_wrap(label.to_string(), font_id, p.text_secondary));
    let swatch_w = 14.0;
    let gap = 4.0;
    let desired = egui::vec2(swatch_w + gap + galley.size().x, galley.size().y.max(14.0));
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let y = rect.center().y;
        let sx0 = rect.min.x;
        let sx1 = sx0 + swatch_w;
        if dashed {
            ui.painter().line_segment(
                [egui::pos2(sx0, y), egui::pos2(sx0 + 5.0, y)],
                egui::Stroke::new(2.0_f32, color),
            );
            ui.painter().line_segment(
                [egui::pos2(sx0 + 8.0, y), egui::pos2(sx1, y)],
                egui::Stroke::new(2.0_f32, color),
            );
        } else {
            ui.painter().line_segment(
                [egui::pos2(sx0, y), egui::pos2(sx1, y)],
                egui::Stroke::new(2.2_f32, color),
            );
        }
        ui.painter().galley(
            egui::pos2(sx1 + gap, rect.center().y - galley.size().y * 0.5),
            galley,
            p.text_secondary,
        );
    }
}

fn draw_timeline_header(ui: &mut egui::Ui, p: Palette) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("图 3 · 状态时间轴色带与事件标记")
                .size(11.5)
                .strong()
                .color(p.text),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            for (label, col) in [
                ("GCD抑制", p.state_gcd),
                ("Unknown", p.state_unknown),
                ("Disabled", p.state_disabled),
                ("Bright", p.state_bright),
            ] {
                let galley = ui.fonts_mut(|f| {
                    f.layout_no_wrap(
                        label.to_string(),
                        egui::FontId::proportional(10.5),
                        p.text_secondary,
                    )
                });
                let box_s = 9.0;
                let gap = 4.0;
                let desired = egui::vec2(box_s + gap + galley.size().x, galley.size().y.max(14.0));
                let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
                if ui.is_rect_visible(rect) {
                    let sw = egui::Rect::from_min_size(
                        egui::pos2(rect.min.x, rect.center().y - box_s * 0.5),
                        egui::vec2(box_s, box_s),
                    );
                    ui.painter().rect_filled(sw, 2.0, col);
                    ui.painter().galley(
                        egui::pos2(sw.max.x + gap, rect.center().y - galley.size().y * 0.5),
                        galley,
                        p.text_secondary,
                    );
                }
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_luminance_plot(
    ui: &mut egui::Ui,
    height: f32,
    points: &[SignalSamplePoint],
    events: &[(f64, EventTagKind)],
    t_start: f64,
    t_end: f64,
    cursor_t: Option<f64>,
    show_compare: bool,
    p: Palette,
) -> (Option<f64>, f32, f32, f32) {
    let total_w = ui.available_width();
    let (outer, resp) =
        ui.allocate_exact_size(egui::vec2(total_w, height), egui::Sense::click_and_drag());
    let plot = egui::Rect::from_min_max(
        egui::pos2(outer.min.x + LEFT_AXIS_WIDTH, outer.min.y + 4.0),
        egui::pos2(outer.max.x - RIGHT_PLOT_PAD, outer.max.y - 4.0),
    );
    let painter = ui.painter_at(outer);

    // Plot background & border
    painter.rect(
        plot,
        egui::CornerRadius::same(4),
        p.plot_bg,
        egui::Stroke::new(1.0_f32, p.border),
        egui::StrokeKind::Inside,
    );

    let y_min = 0.0_f32;
    let y_max = 1.0_f32;
    let to_x = |t: f64| -> f32 {
        let span = (t_end - t_start).max(1e-3);
        plot.min.x + ((t - t_start) / span) as f32 * plot.width()
    };
    let to_y = |v: f32| -> f32 {
        let frac = ((v - y_min) / (y_max - y_min)).clamp(0.0, 1.0);
        plot.max.y - frac * plot.height()
    };

    // Horizontal Y gridlines & ticks
    for tick in [0.0_f32, 0.25, 0.50, 0.75, 1.00] {
        let y = to_y(tick);
        if tick > 0.0 && tick < 1.0 {
            painter.line_segment(
                [
                    egui::pos2(plot.min.x + 1.0, y),
                    egui::pos2(plot.max.x - 1.0, y),
                ],
                egui::Stroke::new(1.0_f32, p.plot_grid),
            );
        }
        painter.text(
            egui::pos2(plot.min.x - 6.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("{tick:.2}"),
            egui::FontId::monospace(10.0),
            p.text_muted,
        );
    }

    // Subtle vertical event guidelines
    for &(et, _) in events {
        if et >= t_start && et <= t_end {
            let x = to_x(et);
            draw_dashed_vline(
                &painter,
                x,
                plot.min.y + 2.0,
                plot.max.y - 2.0,
                p.event_line.gamma_multiply(0.45),
                4.0,
                4.0,
            );
        }
    }

    // Plot curves inside clipped plot rect
    let plot_painter = ui.painter_at(plot.shrink(1.0));
    if show_compare {
        draw_opt_series(
            &plot_painter,
            points,
            |pt| pt.compare.as_ref().map(|c| c.sample.mean_v),
            to_x,
            to_y,
            p.trace_compare.gamma_multiply(0.75),
            1.4,
            true,
        );
    }
    draw_opt_series(
        &plot_painter,
        points,
        |pt| pt.self_baseline.map(|b| b.mean_v),
        to_x,
        to_y,
        p.trace_baseline_v,
        1.7,
        true,
    );
    draw_series(
        &plot_painter,
        points,
        |pt| pt.sample.p90_v,
        to_x,
        to_y,
        p.trace_p90_v,
        1.7,
    );
    draw_series(
        &plot_painter,
        points,
        |pt| pt.sample.p10_v,
        to_x,
        to_y,
        p.trace_p10_v,
        1.9,
    );
    draw_series(
        &plot_painter,
        points,
        |pt| pt.sample.mean_v,
        to_x,
        to_y,
        p.trace_mean_v,
        2.1,
    );

    // Synchronized vertical crosshair
    if let Some(ct) = cursor_t
        && ct >= t_start
        && ct <= t_end
    {
        let cx = to_x(ct);
        painter.line_segment(
            [egui::pos2(cx, plot.min.y), egui::pos2(cx, plot.max.y)],
            egui::Stroke::new(1.0_f32, p.crosshair.gamma_multiply(0.75)),
        );
    }

    let (hover_t, zoom, pan) = inspect_plot_interaction(ui, &resp, plot, t_start, t_end);
    (hover_t, zoom, pan, plot.width())
}

#[allow(clippy::too_many_arguments)]
fn draw_ratio_plot(
    ui: &mut egui::Ui,
    height: f32,
    points: &[SignalSamplePoint],
    events: &[(f64, EventTagKind)],
    t_start: f64,
    t_end: f64,
    cursor_t: Option<f64>,
    p: Palette,
) -> (Option<f64>, f32, f32, f32) {
    let total_w = ui.available_width();
    let (outer, resp) =
        ui.allocate_exact_size(egui::vec2(total_w, height), egui::Sense::click_and_drag());
    let plot = egui::Rect::from_min_max(
        egui::pos2(outer.min.x + LEFT_AXIS_WIDTH, outer.min.y + 4.0),
        egui::pos2(outer.max.x - RIGHT_PLOT_PAD, outer.max.y - 4.0),
    );
    let painter = ui.painter_at(outer);

    painter.rect(
        plot,
        egui::CornerRadius::same(4),
        p.plot_bg,
        egui::Stroke::new(1.0_f32, p.border),
        egui::StrokeKind::Inside,
    );

    let y_min = 0.0_f32;
    let y_max = 1.40_f32;
    let to_x = |t: f64| -> f32 {
        let span = (t_end - t_start).max(1e-3);
        plot.min.x + ((t - t_start) / span) as f32 * plot.width()
    };
    let to_y = |v: f32| -> f32 {
        let frac = ((v - y_min) / (y_max - y_min)).clamp(0.0, 1.0);
        plot.max.y - frac * plot.height()
    };

    // Horizontal Y gridlines (well-spaced left axis ticks)
    for tick in [0.0_f32, 0.35, 0.70, 1.05, 1.40] {
        let y = to_y(tick);
        if tick > 0.0 && tick < 1.40 {
            painter.line_segment(
                [
                    egui::pos2(plot.min.x + 1.0, y),
                    egui::pos2(plot.max.x - 1.0, y),
                ],
                egui::Stroke::new(1.0_f32, p.plot_grid),
            );
        }
        painter.text(
            egui::pos2(plot.min.x - 6.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("{tick:.2}"),
            egui::FontId::monospace(10.0),
            p.text_muted,
        );
    }

    // Threshold dashed reference lines (0.65 disabled max, 0.80 bright min)
    let cfg = IconAvailabilityConfig::default();
    let y_dis = to_y(cfg.disabled_v_ratio_max);
    let y_bri = to_y(cfg.bright_v_ratio_min);

    // Subtle shaded hysteresis band between 0.65 and 0.80
    let hyst_rect = egui::Rect::from_min_max(
        egui::pos2(plot.min.x + 1.0, y_bri),
        egui::pos2(plot.max.x - 1.0, y_dis),
    );
    painter.rect_filled(
        hyst_rect,
        0.0,
        p.state_unknown
            .gamma_multiply(if p.dark { 0.08 } else { 0.07 }),
    );

    draw_dashed_hline(
        &painter,
        plot.min.x + 1.0,
        plot.max.x - 1.0,
        y_dis,
        p.state_disabled.gamma_multiply(0.85),
        6.0,
        4.0,
    );
    draw_dashed_hline(
        &painter,
        plot.min.x + 1.0,
        plot.max.x - 1.0,
        y_bri,
        p.state_bright.gamma_multiply(0.85),
        6.0,
        4.0,
    );

    // Left-aligned crisp threshold badges (placed cleanly in the open 0.65/0.80 corridor on the left)
    draw_threshold_label(
        &painter,
        egui::pos2(plot.min.x + 6.0, y_bri - 3.0),
        egui::Align2::LEFT_BOTTOM,
        &format!("亮态门槛 {:.2}", cfg.bright_v_ratio_min),
        p.state_bright,
        p.plot_bg,
    );
    draw_threshold_label(
        &painter,
        egui::pos2(plot.min.x + 6.0, y_dis + 3.0),
        egui::Align2::LEFT_TOP,
        &format!("判暗上限 {:.2}", cfg.disabled_v_ratio_max),
        p.state_disabled,
        p.plot_bg,
    );

    // Subtle vertical event guidelines
    for &(et, _) in events {
        if et >= t_start && et <= t_end {
            let x = to_x(et);
            draw_dashed_vline(
                &painter,
                x,
                plot.min.y + 2.0,
                plot.max.y - 2.0,
                p.event_line.gamma_multiply(0.45),
                4.0,
                4.0,
            );
        }
    }

    // Curves inside plot clip (g_hat and alpha_hat drawn last on top with bold strokes)
    let plot_painter = ui.painter_at(plot.shrink(1.0));
    draw_opt_series(
        &plot_painter,
        points,
        |pt| pt.self_baseline.map(|b| b.mean_chroma),
        to_x,
        to_y,
        p.trace_baseline_chroma,
        1.4,
        true,
    );
    draw_opt_series(
        &plot_painter,
        points,
        |pt| pt.ratios.chroma_ratio,
        to_x,
        to_y,
        p.trace_chroma_ratio.gamma_multiply(0.85),
        1.5,
        false,
    );
    draw_opt_series(
        &plot_painter,
        points,
        |pt| pt.ratios.v_ratio,
        to_x,
        to_y,
        p.trace_v_ratio.gamma_multiply(0.85),
        1.5,
        false,
    );
    draw_opt_series(
        &plot_painter,
        points,
        |pt| pt.ratios.alpha_hat,
        to_x,
        to_y,
        p.trace_alpha_hat,
        2.0,
        false,
    );
    draw_opt_series(
        &plot_painter,
        points,
        |pt| pt.ratios.g_hat,
        to_x,
        to_y,
        p.trace_g_hat,
        2.3,
        false,
    );

    // Synchronized vertical crosshair
    if let Some(ct) = cursor_t
        && ct >= t_start
        && ct <= t_end
    {
        let cx = to_x(ct);
        painter.line_segment(
            [egui::pos2(cx, plot.min.y), egui::pos2(cx, plot.max.y)],
            egui::Stroke::new(1.0_f32, p.crosshair.gamma_multiply(0.75)),
        );
    }

    let (hover_t, zoom, pan) = inspect_plot_interaction(ui, &resp, plot, t_start, t_end);
    (hover_t, zoom, pan, plot.width())
}

#[allow(clippy::too_many_arguments)]
fn draw_state_timeline(
    ui: &mut egui::Ui,
    height: f32,
    points: &[SignalSamplePoint],
    events: &[(f64, EventTagKind)],
    t_start: f64,
    t_end: f64,
    cursor_t: Option<f64>,
    has_compare: bool,
    p: Palette,
) -> (Option<f64>, f32, f32) {
    let total_w = ui.available_width();
    let (outer, resp) =
        ui.allocate_exact_size(egui::vec2(total_w, height), egui::Sense::click_and_drag());
    let plot = egui::Rect::from_min_max(
        egui::pos2(outer.min.x + LEFT_AXIS_WIDTH, outer.min.y + 22.0),
        egui::pos2(outer.max.x - RIGHT_PLOT_PAD, outer.max.y - 18.0),
    );
    let painter = ui.painter_at(outer);

    painter.rect(
        plot,
        egui::CornerRadius::same(4),
        p.plot_bg,
        egui::Stroke::new(1.0_f32, p.border),
        egui::StrokeKind::Inside,
    );

    let to_x = |t: f64| -> f32 {
        let span = (t_end - t_start).max(1e-3);
        plot.min.x + ((t - t_start) / span) as f32 * plot.width()
    };

    // Define horizontal ribbon bands inside `plot`
    let inner = plot.shrink2(egui::vec2(1.0, 4.0));
    let (raw_band, deb_band, cmp_band) = if has_compare {
        let gap = 4.0;
        let h_each = ((inner.height() - gap * 2.0) / 3.0).max(8.0);
        let b0 = egui::Rect::from_min_size(inner.min, egui::vec2(inner.width(), h_each));
        let b1 = egui::Rect::from_min_size(
            egui::pos2(inner.min.x, b0.max.y + gap),
            egui::vec2(inner.width(), h_each),
        );
        let b2 = egui::Rect::from_min_size(
            egui::pos2(inner.min.x, b1.max.y + gap),
            egui::vec2(inner.width(), h_each),
        );
        (b0, b1, Some(b2))
    } else {
        let gap = 5.0;
        let h_each = ((inner.height() - gap) / 2.0).max(10.0);
        let b0 = egui::Rect::from_min_size(inner.min, egui::vec2(inner.width(), h_each));
        let b1 = egui::Rect::from_min_size(
            egui::pos2(inner.min.x, b0.max.y + gap),
            egui::vec2(inner.width(), h_each),
        );
        (b0, b1, None)
    };

    // Row labels in left gutter
    painter.text(
        egui::pos2(plot.min.x - 6.0, raw_band.center().y),
        egui::Align2::RIGHT_CENTER,
        "原始",
        egui::FontId::proportional(10.5),
        p.text_secondary,
    );
    painter.text(
        egui::pos2(plot.min.x - 6.0, deb_band.center().y),
        egui::Align2::RIGHT_CENTER,
        "防抖",
        egui::FontId::proportional(10.5),
        p.text_secondary,
    );
    if let Some(cb) = cmp_band {
        painter.text(
            egui::pos2(plot.min.x - 6.0, cb.center().y),
            egui::Align2::RIGHT_CENTER,
            "对比",
            egui::FontId::proportional(10.5),
            p.compare,
        );
    }

    // Paint per-frame color segments
    let ribbon_painter = ui.painter_at(plot.shrink(1.0));
    for (idx, pt) in points.iter().enumerate() {
        let x0 = to_x(pt.elapsed_s);
        let x1 = if idx + 1 < points.len() {
            to_x(points[idx + 1].elapsed_s)
        } else {
            (x0 + 3.0).min(plot.max.x)
        };
        let seg_x0 = x0.clamp(plot.min.x, plot.max.x);
        let seg_x1 = x1.max(seg_x0 + 1.5).clamp(plot.min.x, plot.max.x);
        if seg_x1 <= seg_x0 {
            continue;
        }

        let raw_col = if pt.gcd_active {
            p.state_gcd
        } else {
            state_solid_color(pt.raw_assessment.state, p)
        };
        ribbon_painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(seg_x0, raw_band.min.y),
                egui::pos2(seg_x1, raw_band.max.y),
            ),
            0.0,
            raw_col,
        );

        let deb_col = state_solid_color(pt.debounced_state, p);
        ribbon_painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(seg_x0, deb_band.min.y),
                egui::pos2(seg_x1, deb_band.max.y),
            ),
            0.0,
            deb_col,
        );

        if let (Some(cb), Some(cmp)) = (cmp_band, pt.compare.as_ref()) {
            let cmp_col = state_solid_color(cmp.debounced_state, p);
            ribbon_painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(seg_x0, cb.min.y),
                    egui::pos2(seg_x1, cb.max.y),
                ),
                0.0,
                cmp_col,
            );
        }
    }

    // Event marker vertical stems + collision-avoiding pill labels in the 20px top tag lane
    let mut last_pill_right = plot.min.x - 100.0;
    for &(et, tag) in events {
        if et < t_start || et > t_end {
            continue;
        }
        let x = to_x(et);
        let (fg, bg) = event_tag_colors(tag, p);
        painter.line_segment(
            [egui::pos2(x, plot.min.y - 3.0), egui::pos2(x, plot.max.y)],
            egui::Stroke::new(1.5_f32, fg),
        );

        let label = format!("{} {:.0}s", tag.short_label_cn(), et);
        let galley =
            ui.fonts_mut(|f| f.layout_no_wrap(label, egui::FontId::proportional(10.0), fg));
        let pill_w = galley.size().x + 8.0;
        let pill_h = 16.0;
        let mut pill_x =
            (x - pill_w * 0.5).clamp(plot.min.x, (plot.max.x - pill_w).max(plot.min.x));
        if pill_x < last_pill_right + 4.0 {
            pill_x = (last_pill_right + 4.0).min((plot.max.x - pill_w).max(plot.min.x));
        }
        if pill_x >= last_pill_right + 2.0 || last_pill_right < plot.min.x {
            let pill_rect = egui::Rect::from_min_size(
                egui::pos2(pill_x, outer.min.y + 2.0),
                egui::vec2(pill_w, pill_h),
            );
            painter.rect(
                pill_rect,
                egui::CornerRadius::same(3),
                bg,
                egui::Stroke::new(1.0_f32, fg.gamma_multiply(0.75)),
                egui::StrokeKind::Inside,
            );
            painter.galley(
                egui::pos2(
                    pill_rect.min.x + 4.0,
                    pill_rect.center().y - galley.size().y * 0.5,
                ),
                galley,
                fg,
            );
            last_pill_right = pill_rect.max.x;
        }
    }

    // Bottom X-axis time ticks (6 clean evenly spaced intervals)
    let tick_count = 6;
    for i in 0..=tick_count {
        let frac = i as f64 / tick_count as f64;
        let t = t_start + frac * (t_end - t_start);
        let x = to_x(t);
        painter.line_segment(
            [egui::pos2(x, plot.max.y), egui::pos2(x, plot.max.y + 3.0)],
            egui::Stroke::new(1.0_f32, p.border_strong),
        );
        let align = if i == 0 {
            egui::Align2::LEFT_TOP
        } else if i == tick_count {
            egui::Align2::RIGHT_TOP
        } else {
            egui::Align2::CENTER_TOP
        };
        painter.text(
            egui::pos2(x, plot.max.y + 4.0),
            align,
            format!("{t:.1}s"),
            egui::FontId::monospace(10.0),
            p.text_muted,
        );
    }

    // Synchronized crosshair
    if let Some(ct) = cursor_t
        && ct >= t_start
        && ct <= t_end
    {
        let cx = to_x(ct);
        painter.line_segment(
            [egui::pos2(cx, plot.min.y), egui::pos2(cx, plot.max.y)],
            egui::Stroke::new(1.0_f32, p.crosshair.gamma_multiply(0.85)),
        );
    }

    inspect_plot_interaction(ui, &resp, plot, t_start, t_end)
}

fn state_solid_color(state: IconAvailabilityState, p: Palette) -> egui::Color32 {
    match state {
        IconAvailabilityState::Bright => p.state_bright,
        IconAvailabilityState::Disabled => p.state_disabled,
        IconAvailabilityState::Unknown => p.state_unknown,
    }
}

fn inspect_plot_interaction(
    ui: &egui::Ui,
    resp: &egui::Response,
    plot: egui::Rect,
    t_start: f64,
    t_end: f64,
) -> (Option<f64>, f32, f32) {
    let mut hover_t = None;
    let mut zoom = 0.0;
    let mut pan_dx = 0.0;

    if resp.hovered()
        && let Some(pos) = resp.hover_pos()
        && plot.x_range().contains(pos.x)
    {
        let frac = ((pos.x - plot.min.x) / plot.width().max(1.0)).clamp(0.0, 1.0) as f64;
        hover_t = Some(t_start + frac * (t_end - t_start));
        let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            zoom = scroll_y;
        }
    }
    if resp.dragged() {
        pan_dx = resp.drag_delta().x;
    }
    (hover_t, zoom, pan_dx)
}

fn draw_series(
    painter: &egui::Painter,
    points: &[SignalSamplePoint],
    extract: impl Fn(&SignalSamplePoint) -> f32,
    to_x: impl Fn(f64) -> f32,
    to_y: impl Fn(f32) -> f32,
    color: egui::Color32,
    width: f32,
) {
    if points.len() < 2 {
        return;
    }
    let pts: Vec<egui::Pos2> = points
        .iter()
        .map(|pt| egui::pos2(to_x(pt.elapsed_s), to_y(extract(pt))))
        .collect();
    painter.add(egui::Shape::line(pts, egui::Stroke::new(width, color)));
}

#[allow(clippy::too_many_arguments)]
fn draw_opt_series(
    painter: &egui::Painter,
    points: &[SignalSamplePoint],
    extract: impl Fn(&SignalSamplePoint) -> Option<f32>,
    to_x: impl Fn(f64) -> f32,
    to_y: impl Fn(f32) -> f32,
    color: egui::Color32,
    width: f32,
    dashed: bool,
) {
    let mut run: Vec<egui::Pos2> = Vec::new();
    for pt in points {
        if let Some(val) = extract(pt)
            && val.is_finite()
        {
            run.push(egui::pos2(to_x(pt.elapsed_s), to_y(val)));
        } else if run.len() >= 2 {
            paint_polyline(painter, &run, color, width, dashed);
            run.clear();
        } else {
            run.clear();
        }
    }
    if run.len() >= 2 {
        paint_polyline(painter, &run, color, width, dashed);
    }
}

fn paint_polyline(
    painter: &egui::Painter,
    pts: &[egui::Pos2],
    color: egui::Color32,
    width: f32,
    dashed: bool,
) {
    if !dashed {
        painter.add(egui::Shape::line(
            pts.to_vec(),
            egui::Stroke::new(width, color),
        ));
        return;
    }
    let dash_len = 6.0_f32;
    let gap_len = 4.0_f32;
    let stroke = egui::Stroke::new(width, color);
    let mut drawing = true;
    let mut budget = dash_len;

    for pair in pts.windows(2) {
        let mut a = pair[0];
        let b = pair[1];
        let mut rem = a.distance(b);
        if rem <= 1e-4 {
            continue;
        }
        let dir = (b - a) / rem;
        while rem > 1e-4 {
            let step = rem.min(budget);
            let next = a + dir * step;
            if drawing {
                painter.line_segment([a, next], stroke);
            }
            a = next;
            rem -= step;
            budget -= step;
            if budget <= 1e-4 {
                drawing = !drawing;
                budget = if drawing { dash_len } else { gap_len };
            }
        }
    }
}

fn draw_dashed_hline(
    painter: &egui::Painter,
    x0: f32,
    x1: f32,
    y: f32,
    color: egui::Color32,
    dash: f32,
    gap: f32,
) {
    let mut x = x0;
    let stroke = egui::Stroke::new(1.2_f32, color);
    while x < x1 {
        let end = (x + dash).min(x1);
        painter.line_segment([egui::pos2(x, y), egui::pos2(end, y)], stroke);
        x += dash + gap;
    }
}

fn draw_dashed_vline(
    painter: &egui::Painter,
    x: f32,
    y0: f32,
    y1: f32,
    color: egui::Color32,
    dash: f32,
    gap: f32,
) {
    let mut y = y0;
    let stroke = egui::Stroke::new(1.0_f32, color);
    while y < y1 {
        let end = (y + dash).min(y1);
        painter.line_segment([egui::pos2(x, y), egui::pos2(x, end)], stroke);
        y += dash + gap;
    }
}

fn draw_threshold_label(
    painter: &egui::Painter,
    anchor: egui::Pos2,
    align: egui::Align2,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
) {
    let galley = painter.layout_no_wrap(text.to_string(), egui::FontId::monospace(9.5), fg);
    let size = galley.size() + egui::vec2(6.0, 2.0);
    let rect = align.anchor_size(anchor, size);
    painter.rect_filled(rect, 2.0, bg.gamma_multiply(0.92));
    painter.galley(rect.min + egui::vec2(3.0, 1.0), galley, fg);
}
