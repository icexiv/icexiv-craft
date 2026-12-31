use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use craft_sim::{DoHJob, ExpertAction};
use ffprofile::{
    AddonGeometryProjector, DutyActionLayoutMode, FfxivProfileSnapshot, GeometryCalibration,
    HotbarCommandType, default_data_locator, discover_characters,
};
use image::RgbaImage;
use platform::{
    CaptureBackendPreference, PlatformHostConfig, WindowSelector,
    default_window_capturer_with_preference,
};
use serde::Deserialize;
use vision::{
    HotbarGcdDetector, IconSampleRegionKind, IconSignalSample, SkillDispatchTable,
    auxiliary_craft_action_name_cn, duty_action_1_shortcut, resolve_hotbar_action,
    sample_icon_signal,
};

use crate::model::{SlotDescriptor, SlotKey, crop_slot_rgba};

/// Strictly read-only subset of `~/.config/icexiv-craft-helper/config.json`.
/// Never creates directories, never writes, and never opens `history.db`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ReadonlyHelperConfig {
    pub ffxiv_config_dir_override: Option<PathBuf>,
    pub selected_character_id: Option<String>,
    pub selected_job: Option<DoHJob>,
    pub roi_calibration: GeometryCalibration,
    pub capture_backend_preference: CaptureBackendPreference,
}

pub fn read_helper_config_readonly() -> ReadonlyHelperConfig {
    let Some(cfg_dir) = dirs::config_dir() else {
        return ReadonlyHelperConfig::default();
    };
    let path = cfg_dir.join("icexiv-craft-helper").join("config.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return ReadonlyHelperConfig::default();
    };
    serde_json::from_str::<ReadonlyHelperConfig>(&text).unwrap_or_default()
}

/// Read-only FFXIV profile handle discovered from helper config + `ffprofile::default_data_locator`.
#[derive(Debug, Clone)]
pub struct LoadedProfileContext {
    pub character_id: String,
    pub snapshot: FfxivProfileSnapshot,
    pub calibration: GeometryCalibration,
    pub capture_preference: CaptureBackendPreference,
    pub default_job: DoHJob,
}

pub fn load_profile_context_readonly() -> Result<LoadedProfileContext, String> {
    let helper_cfg = read_helper_config_readonly();
    let locator = default_data_locator();

    let mut candidate_dirs: Vec<PathBuf> = Vec::new();
    for located in locator.locate_config_dirs(helper_cfg.ffxiv_config_dir_override.as_deref()) {
        if !candidate_dirs.contains(&located.path) {
            candidate_dirs.push(located.path);
        }
    }

    for cfg_dir in candidate_dirs {
        let Ok(chars) = discover_characters(&cfg_dir) else {
            continue;
        };
        if chars.is_empty() {
            continue;
        }
        let chosen = helper_cfg
            .selected_character_id
            .as_deref()
            .and_then(|id| chars.iter().find(|c| c.id == id))
            .or_else(|| chars.first());
        let Some(ch) = chosen else {
            continue;
        };
        if let Ok(snapshot) = FfxivProfileSnapshot::load(&cfg_dir, &ch.id) {
            return Ok(LoadedProfileContext {
                character_id: ch.id.clone(),
                snapshot,
                calibration: helper_cfg.roi_calibration,
                capture_preference: helper_cfg.capture_backend_preference,
                default_job: helper_cfg.selected_job.unwrap_or(DoHJob::Wvr),
            });
        }
    }

    Err("未找到可用的 FF14 角色配置目录（可使用 --sim 或 --replay 离线运行）".to_string())
}

/// Enumerate all Hotbar 1–10 slots and `_ActionContents` duty slots for `job` using the exact
/// `AddonGeometryProjector` and `KEYBIND.DAT` mapping used by `icexiv-craft-helper`.
pub fn enumerate_slots_for_job(
    job: DoHJob,
    snapshot: &FfxivProfileSnapshot,
    frame_size: (u32, u32),
    calibration: GeometryCalibration,
    buffer_to_game_scale: f32,
) -> Vec<SlotDescriptor> {
    let projector =
        AddonGeometryProjector::new(&snapshot.addon, &snapshot.cfg, frame_size, calibration)
            .with_buffer_to_game_scale(buffer_to_game_scale);
    let effective = snapshot
        .hotbar
        .effective_slots_for_job(job.class_job_id(), &snapshot.common);

    let mut out: Vec<SlotDescriptor> = Vec::new();
    for slot in effective {
        if slot.hotbar_id >= 10 || slot.slot_id >= 12 {
            continue;
        }
        let key = SlotKey::hotbar(slot.hotbar_id, slot.slot_id);
        if out.iter().any(|s| s.key == key) {
            continue;
        }
        let action = resolve_hotbar_action(job, slot.cmd_type, slot.cmd_id);
        let action_name = if let Some(a) = action {
            a.name_cn().to_string()
        } else if let Some(aux) = auxiliary_craft_action_name_cn(job, slot.cmd_type, slot.cmd_id) {
            aux.to_string()
        } else {
            format!("{}#{}", command_type_short(slot.cmd_type), slot.cmd_id)
        };
        let shortcut = snapshot
            .keybind
            .hotbar_shortcut(slot.hotbar_id, slot.slot_id)
            .map(|s| s.to_string());
        let alpha = snapshot
            .addon
            .action_bar(slot.hotbar_id)
            .map(|e| e.alpha)
            .unwrap_or(255);
        let rect = projector.project_hotbar_slot(slot.hotbar_id, slot.slot_id);
        let hud_visible = snapshot.is_hotbar_visible(slot.hotbar_id);

        out.push(SlotDescriptor {
            key,
            job,
            action,
            action_name,
            shortcut,
            alpha,
            rect,
            region_kind: IconSampleRegionKind::HotbarInner,
            hud_visible,
        });
    }

    // Add `_ActionContents` duty action slots (slot 0 = Duty Action 1 / 宇宙稳手或奇迹之材, slot 1 = Duty Action 2)
    let duty_alpha = snapshot
        .addon
        .get_by_name("_ActionContents")
        .map(|e| e.alpha)
        .unwrap_or(255);
    let duty_shortcut = duty_action_1_shortcut(&snapshot.keybind).map(|s| s.to_string());
    let duty_rect_0 = projector.project_duty_action_slot(DutyActionLayoutMode::Dual, 0);
    let duty_rect_1 = projector.project_duty_action_slot(DutyActionLayoutMode::Dual, 1);

    out.push(SlotDescriptor {
        key: SlotKey::duty(0),
        job,
        action: Some(ExpertAction::StellarSteadyHand),
        action_name: "任务指令 1 (_ActionContents)".to_string(),
        shortcut: duty_shortcut,
        alpha: duty_alpha,
        rect: duty_rect_0,
        region_kind: IconSampleRegionKind::DutyActionBody,
        hud_visible: duty_rect_0.is_some(),
    });
    out.push(SlotDescriptor {
        key: SlotKey::duty(1),
        job,
        action: None,
        action_name: "任务指令 2 (_ActionContents)".to_string(),
        shortcut: None,
        alpha: duty_alpha,
        rect: duty_rect_1,
        region_kind: IconSampleRegionKind::DutyActionBody,
        hud_visible: duty_rect_1.is_some(),
    });

    out.sort_by_key(|s| (s.key.is_duty_action, s.key.bar, s.key.slot));
    out
}

fn command_type_short(cmd: HotbarCommandType) -> &'static str {
    match cmd {
        HotbarCommandType::Action => "Action",
        HotbarCommandType::CraftAction => "Craft",
        HotbarCommandType::GeneralAction => "General",
        HotbarCommandType::Macro => "Macro",
        HotbarCommandType::Item => "Item",
        _ => "Cmd",
    }
}

/// Platform-native strict positive-identity FFXIV window matcher (identical to `icexiv-craft-helper`).
pub fn ffxiv_window_selector() -> WindowSelector {
    #[cfg(target_os = "windows")]
    {
        WindowSelector::Any {
            classes: vec![
                "FFXIVGAME".to_string(),
                "ffxiv_dx11.exe".to_string(),
                "ffxiv.exe".to_string(),
            ],
            title_guarded_classes: Vec::new(),
            titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
        }
    }
    #[cfg(target_os = "linux")]
    {
        WindowSelector::Any {
            classes: vec![
                "ffxiv_dx11.exe".to_string(),
                "ffxiv.exe".to_string(),
                "FFXIVGAME".to_string(),
                "steam_app_39210".to_string(),
                "steam_app_312060".to_string(),
            ],
            title_guarded_classes: vec!["wine*".to_string()],
            titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
        }
    }
    #[cfg(target_os = "macos")]
    {
        WindowSelector::Any {
            classes: vec![
                "FINAL FANTASY XIV ONLINE".to_string(),
                "ffxiv_dx11.exe".to_string(),
                "ffxiv.exe".to_string(),
            ],
            title_guarded_classes: vec!["XIV on Mac".to_string(), "wine*".to_string()],
            titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
        }
    }
}

/// Shared desired target parameters mutated by the UI thread and read by the capture worker.
#[derive(Debug, Clone)]
pub struct LiveCaptureConfig {
    pub paused: bool,
    pub interval_ms: u64,
    pub job: DoHJob,
    pub primary_key: Option<SlotKey>,
    pub compare_key: Option<SlotKey>,
    pub reset_gcd_generation: u64,
}

/// Sampled live frame payload boxed inside [`LiveWorkerEvent::FrameSampled`].
#[derive(Debug)]
pub struct LiveFramePayload {
    pub timestamp_ms: u64,
    pub capture_ms: f32,
    pub frame_size: (u32, u32),
    pub gcd_active: bool,
    pub bright_reference_gain: Option<f32>,
    pub primary_slot: Option<SlotDescriptor>,
    pub primary_signal: Option<IconSignalSample>,
    pub primary_crop: Option<RgbaImage>,
    pub compare_slot: Option<SlotDescriptor>,
    pub compare_signal: Option<IconSignalSample>,
    pub compare_crop: Option<RgbaImage>,
}

/// Live capture message delivered from the background thread to the UI.
#[derive(Debug)]
pub enum LiveWorkerEvent {
    Status {
        connected: bool,
        frame_size: Option<(u32, u32)>,
        message: String,
    },
    SlotsUpdated {
        frame_size: (u32, u32),
        slots: Vec<SlotDescriptor>,
    },
    FrameSampled(Box<LiveFramePayload>),
}

/// Background single-window read-only capture worker for live FFXIV inspection.
pub struct LiveCaptureWorker {
    stop: Arc<AtomicBool>,
    shared_cfg: Arc<Mutex<LiveCaptureConfig>>,
    rx: Receiver<LiveWorkerEvent>,
    handle: Option<JoinHandle<()>>,
}

impl LiveCaptureWorker {
    pub fn spawn(profile: LoadedProfileContext, initial_cfg: LiveCaptureConfig) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let shared_cfg = Arc::new(Mutex::new(initial_cfg));
        let (tx, rx) = mpsc::channel();

        let stop_clone = Arc::clone(&stop);
        let cfg_clone = Arc::clone(&shared_cfg);
        let handle = thread::Builder::new()
            .name("slot-signal-live".to_string())
            .spawn(move || {
                run_live_capture_loop(profile, stop_clone, cfg_clone, tx);
            })
            .ok();

        Self {
            stop,
            shared_cfg,
            rx,
            handle,
        }
    }

    pub fn update_config(&self, f: impl FnOnce(&mut LiveCaptureConfig)) {
        if let Ok(mut guard) = self.shared_cfg.lock() {
            f(&mut guard);
        }
    }

    pub fn try_drain(&self) -> Vec<LiveWorkerEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LiveCaptureWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_live_capture_loop(
    profile: LoadedProfileContext,
    stop: Arc<AtomicBool>,
    shared_cfg: Arc<Mutex<LiveCaptureConfig>>,
    tx: Sender<LiveWorkerEvent>,
) {
    let host_cfg = PlatformHostConfig {
        app_name: "slot-signal-lab".to_string(),
        overlay_namespace: "slot-signal-lab".to_string(),
        screen_capture_permission_hint: None,
        initial_target: Some(ffxiv_window_selector()),
    };
    let mut capturer =
        default_window_capturer_with_preference(host_cfg, profile.capture_preference);
    capturer.set_stop_flag(Some(Arc::clone(&stop)));
    let selector = ffxiv_window_selector();

    let mut connected = false;
    let mut cached_layout_key: Option<(DoHJob, (u32, u32), u32)> = None;
    let mut cached_slots: Vec<SlotDescriptor> = Vec::new();
    let mut gcd_detector: Option<HotbarGcdDetector> = None;
    let mut applied_reset_gen = 0u64;

    while !stop.load(Ordering::Relaxed) {
        let cfg = match shared_cfg.lock() {
            Ok(g) => g.clone(),
            Err(_) => break,
        };

        if cfg.reset_gcd_generation != applied_reset_gen {
            applied_reset_gen = cfg.reset_gcd_generation;
            if let Some(ref mut det) = gcd_detector {
                det.reset_baselines();
            }
        }

        if cfg.paused {
            thread::sleep(Duration::from_millis(50));
            continue;
        }

        let tick_start = Instant::now();
        if !connected {
            match capturer.connect(&selector) {
                Ok(win) => {
                    connected = true;
                    let _ = tx.send(LiveWorkerEvent::Status {
                        connected: true,
                        frame_size: Some((win.width, win.height)),
                        message: format!(
                            "已连接 FF14 ({}) · {}×{}",
                            capturer.backend_name(),
                            win.width,
                            win.height
                        ),
                    });
                }
                Err(err) => {
                    let _ = tx.send(LiveWorkerEvent::Status {
                        connected: false,
                        frame_size: None,
                        message: format!("等待 FF14 窗口… ({err})"),
                    });
                    sleep_interruptible(&stop, 600);
                    continue;
                }
            }
        }

        let captured = match capturer.capture_frame() {
            Ok(frame) => frame,
            Err(err) => {
                connected = false;
                capturer.disconnect();
                let _ = tx.send(LiveWorkerEvent::Status {
                    connected: false,
                    frame_size: None,
                    message: format!("抓帧中断，重连中… ({err})"),
                });
                sleep_interruptible(&stop, 500);
                continue;
            }
        };

        let frame_size = captured.image.dimensions();
        let scale_bits = captured.buffer_to_game_scale.to_bits();
        let layout_key = (cfg.job, frame_size, scale_bits);
        if cached_layout_key != Some(layout_key) {
            cached_slots = enumerate_slots_for_job(
                cfg.job,
                &profile.snapshot,
                frame_size,
                profile.calibration,
                captured.buffer_to_game_scale,
            );
            let dispatch = SkillDispatchTable::build_with_scale(
                cfg.job,
                &profile.snapshot,
                frame_size,
                profile.calibration,
                captured.buffer_to_game_scale,
            );
            gcd_detector = Some(HotbarGcdDetector::from_dispatch_table(&dispatch));
            cached_layout_key = Some(layout_key);
            let _ = tx.send(LiveWorkerEvent::SlotsUpdated {
                frame_size,
                slots: cached_slots.clone(),
            });
        }

        let (gcd_active, bright_reference_gain) = if let Some(ref mut det) = gcd_detector {
            let reading = det.observe_frame(&captured.image, None);
            (reading.gcd_active, det.bright_reference_gain())
        } else {
            (false, None)
        };

        let find_slot = |key: Option<SlotKey>| -> Option<SlotDescriptor> {
            let k = key?;
            cached_slots.iter().find(|s| s.key == k).cloned()
        };

        let primary_slot = find_slot(cfg.primary_key);
        let (primary_signal, primary_crop) = if let Some(ref s) = primary_slot {
            if let Some(rect) = s.rect {
                let sig = sample_icon_signal(&captured.image, rect, s.region_kind.region());
                let crop = crop_slot_rgba(&captured.image, rect);
                (sig, crop)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let compare_slot = find_slot(cfg.compare_key);
        let (compare_signal, compare_crop) = if let Some(ref s) = compare_slot {
            if let Some(rect) = s.rect {
                let sig = sample_icon_signal(&captured.image, rect, s.region_kind.region());
                let crop = crop_slot_rgba(&captured.image, rect);
                (sig, crop)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let _ = tx.send(LiveWorkerEvent::FrameSampled(Box::new(LiveFramePayload {
            timestamp_ms,
            capture_ms: captured.elapsed.as_secs_f32() * 1000.0,
            frame_size,
            gcd_active,
            bright_reference_gain,
            primary_slot,
            primary_signal,
            primary_crop,
            compare_slot,
            compare_signal,
            compare_crop,
        })));

        let elapsed_ms = tick_start.elapsed().as_millis() as u64;
        let target_ms = cfg.interval_ms.clamp(50, 500);
        if target_ms > elapsed_ms {
            sleep_interruptible(&stop, target_ms - elapsed_ms);
        }
    }

    capturer.disconnect();
}

fn sleep_interruptible(stop: &AtomicBool, total_ms: u64) {
    let mut rem = total_ms;
    while rem > 0 && !stop.load(Ordering::Relaxed) {
        let step = rem.min(25);
        thread::sleep(Duration::from_millis(step));
        rem -= step;
    }
}
