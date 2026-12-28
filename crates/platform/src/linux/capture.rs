//! Strictly read-only Linux Wayland / Hyprland window inspection and capture primitives.
//!
//! - Window discovery & geometry via Hyprland Unix socket IPC (`j/clients`, `j/monitors`).
//! - Single-window background capture via `ext_image_copy_capture_v1` (with exact
//!   64-bit address matching via `hyprland_toplevel_mapping_v1`), falling back to
//!   `hyprland_toplevel_export_v1` through the shared [`CapturePipeline`].
//! - Zero input injection protocols, zero key/mouse simulation.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::linux::overlay_hyprland::{HyprlandClient, ipc as hypr_ipc};
#[cfg(feature = "wayland")]
use crate::linux::wayland_capture::{CaptureBackend, PersistentWaylandCapturer};
use crate::pipeline::CapturePipeline;
use crate::primitives::{FrameSource, MonitorSnapshot, WindowInspector, WindowSnapshot};
#[cfg(feature = "wayland")]
use crate::primitives::{PixelFormat, RawFrame};
use crate::{
    CaptureBackendPreference, CapturedFrame, PlatformError, TargetWindowGeometry, WindowCapturer,
    WindowInfo, WindowSelector,
};

fn parse_address_u64(raw: &str) -> Result<u64, PlatformError> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u64::from_str_radix(hex, 16).map_err(|e| {
        PlatformError::WindowNotFound(format!("无效的 Hyprland 窗口地址 `{raw}`: {e}"))
    })
}

fn address_matches(client_addr: &str, target_addr: &str) -> bool {
    match (
        parse_address_u64(client_addr),
        parse_address_u64(target_addr),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => client_addr.eq_ignore_ascii_case(target_addr.trim()),
    }
}

pub(crate) fn client_process_name(client: &HyprlandClient) -> Option<String> {
    if !client.initial_class.trim().is_empty() {
        Some(client.initial_class.clone())
    } else if !client.class.trim().is_empty() {
        Some(client.class.clone())
    } else {
        None
    }
}

fn is_wine_or_proton_launcher(arg0: &str) -> bool {
    let cleaned = arg0.trim().trim_matches('"').trim_end_matches(['\\', '/']);
    let basename = cleaned
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(cleaned)
        .to_ascii_lowercase();
    basename.starts_with("wine")
        || basename.starts_with("proton")
        || matches!(
            basename.as_str(),
            "reaper"
                | "umu-run"
                | "pressure-vessel-wrap"
                | "steam-launch-wrapper"
                | "gamemoderun"
                | "gamescope"
                | "mangohud"
                | "env"
        )
}

/// Resolve an FFXIV executable path (`ffxiv_dx11.exe` / `ffxiv.exe`) from a Linux/Wine
/// process `cmdline` argument slice and optional `cwd`.
pub(crate) fn resolve_linux_wine_exe_path(
    cmdline_args: &[String],
    cwd: Option<&Path>,
) -> Option<PathBuf> {
    let allow_non_argv0 = cmdline_args
        .first()
        .is_some_and(|arg0| is_wine_or_proton_launcher(arg0));

    for (idx, raw) in cmdline_args.iter().enumerate() {
        if idx > 0 && !allow_non_argv0 {
            break;
        }
        let arg = raw.trim().trim_matches('"');
        if arg.is_empty() {
            continue;
        }
        let cleaned = arg.trim_end_matches(['\\', '/']);
        let file_name = cleaned
            .rsplit(['\\', '/'])
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(cleaned);
        let is_ffxiv_exe = file_name.eq_ignore_ascii_case("ffxiv_dx11.exe")
            || file_name.eq_ignore_ascii_case("ffxiv.exe");
        if !is_ffxiv_exe {
            continue;
        }
        if cleaned.starts_with('/') {
            return Some(PathBuf::from(cleaned));
        }
        // Wine maps the Linux root filesystem to `Z:\...`
        if cleaned.len() >= 3 {
            let bytes = cleaned.as_bytes();
            if bytes[0].eq_ignore_ascii_case(&b'z')
                && bytes[1] == b':'
                && (bytes[2] == b'\\' || bytes[2] == b'/')
            {
                let unix = cleaned[2..].replace('\\', "/");
                if unix.starts_with('/') {
                    return Some(PathBuf::from(unix));
                }
            }
        }
        if let Some(dir) = cwd {
            return Some(dir.join(file_name));
        }
    }
    None
}

/// Strictly read-only `/proc/<pid>` inspection to recover the Wine/Linux FFXIV executable path.
pub(crate) fn resolve_process_path_from_pid(pid: i32) -> Option<PathBuf> {
    if pid <= 0 {
        return None;
    }
    let proc_dir = PathBuf::from(format!("/proc/{pid}"));
    let raw_cmdline = std::fs::read(proc_dir.join("cmdline")).ok()?;
    let args: Vec<String> = raw_cmdline
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    let cwd = std::fs::read_link(proc_dir.join("cwd")).ok();
    resolve_linux_wine_exe_path(&args, cwd.as_deref())
}

fn to_window_info(client: &HyprlandClient) -> WindowInfo {
    WindowInfo {
        native_id: client.address.clone(),
        class: client.class.clone(),
        title: client.title.clone(),
        process_name: client_process_name(client),
        process_path: resolve_process_path_from_pid(client.pid),
        width: u32::try_from(client.size[0]).unwrap_or(0),
        height: u32::try_from(client.size[1]).unwrap_or(0),
        visible: client.mapped && !client.hidden,
    }
}

/// Hyprland IPC implementation of [`WindowInspector`].
#[derive(Debug, Default, Clone, Copy)]
pub struct HyprlandWindowInspector;

impl HyprlandWindowInspector {
    pub fn new() -> Self {
        Self
    }
}

impl WindowInspector for HyprlandWindowInspector {
    fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        let clients =
            hypr_ipc::query_clients().map_err(|e| PlatformError::CaptureFailed(e.to_string()))?;
        Ok(clients
            .iter()
            .filter(|c| c.mapped)
            .map(to_window_info)
            .collect())
    }

    fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError> {
        let clients =
            hypr_ipc::query_clients().map_err(|e| PlatformError::CaptureFailed(e.to_string()))?;
        let client = clients
            .into_iter()
            .find(|c| address_matches(&c.address, native_id))
            .ok_or_else(|| PlatformError::WindowNotFound(native_id.to_string()))?;

        let monitors = hypr_ipc::query_monitors().ok();
        let monitor = monitors.as_ref().and_then(|list| {
            list.iter()
                .find(|m| !m.disabled && m.id == client.monitor)
                .cloned()
        });

        let (dpi_scale, workspace_visible, monitor_snap) = if let Some(mon) = monitor {
            let mon_geo = mon.to_monitor_geometry();
            let (lw, lh) = mon_geo.logical_size();
            let ws_vis = mon_geo.is_workspace_visible(client.workspace.id);
            let scale = if mon.scale.is_finite() && mon.scale > 0.0 {
                mon.scale
            } else {
                1.0
            };
            (
                scale as f32,
                ws_vis,
                Some(MonitorSnapshot {
                    name: mon.name,
                    x: mon.x,
                    y: mon.y,
                    logical_width: lw,
                    logical_height: lh,
                    scale,
                }),
            )
        } else {
            (1.0f32, true, None)
        };

        let width = u32::try_from(client.size[0]).unwrap_or(0);
        let height = u32::try_from(client.size[1]).unwrap_or(0);
        let is_minimized = !client.mapped || client.hidden;
        let is_foreground = !is_minimized && workspace_visible;
        let visible = is_foreground && width > 0 && height > 0;

        Ok(WindowSnapshot {
            native_id: client.address.clone(),
            client_rect: TargetWindowGeometry {
                x: client.at[0],
                y: client.at[1],
                width,
                height,
                visible,
                dpi_scale,
                is_foreground,
            },
            dpi_scale,
            is_foreground,
            is_minimized,
            process_name: client_process_name(&client),
            process_path: resolve_process_path_from_pid(client.pid),
            class_name: client.class,
            title: client.title,
            monitor: monitor_snap,
        })
    }
}

#[cfg(feature = "wayland")]
struct WaylandToplevelFrameSource {
    backend: CaptureBackend,
    address_u64: Option<u64>,
    class_hint: String,
    title_hint: String,
    stop: Option<Arc<AtomicBool>>,
    persistent: PersistentWaylandCapturer,
    output_rgba: Vec<u8>,
}

#[cfg(feature = "wayland")]
impl WaylandToplevelFrameSource {
    fn new(backend: CaptureBackend) -> Self {
        Self {
            backend,
            address_u64: None,
            class_hint: String::new(),
            title_hint: String::new(),
            stop: None,
            persistent: PersistentWaylandCapturer::new(backend),
            output_rgba: Vec::new(),
        }
    }
}

#[cfg(feature = "wayland")]
impl FrameSource for WaylandToplevelFrameSource {
    fn backend_id(&self) -> &'static str {
        match self.backend {
            CaptureBackend::ExtImageCopyCapture => "ext-image-copy-capture-v1",
            CaptureBackend::HyprlandToplevelExport => "hyprland-toplevel-export-v1",
            CaptureBackend::Auto => "linux-wayland-hyprland",
        }
    }

    fn display_name(&self) -> &'static str {
        self.backend_id()
    }

    fn open(&mut self, native_id: &str) -> Result<(), PlatformError> {
        let addr = parse_address_u64(native_id)?;
        let (class_hint, title_hint) = hypr_ipc::query_clients()
            .ok()
            .and_then(|list| {
                list.into_iter()
                    .find(|c| address_matches(&c.address, native_id))
                    .map(|c| (c.class, c.title))
            })
            .unwrap_or_default();
        let target_changed = self.address_u64 != Some(addr);
        self.address_u64 = Some(addr);
        self.class_hint = class_hint;
        self.title_hint = title_hint;
        if target_changed {
            self.persistent.close();
        }
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        let addr = self.address_u64.ok_or_else(|| {
            PlatformError::WindowNotFound("尚未打开 Wayland 抓帧目标".to_string())
        })?;
        let meta = self
            .persistent
            .grab_into(
                addr,
                &self.class_hint,
                &self.title_hint,
                self.stop.as_deref(),
                &mut self.output_rgba,
            )
            .map_err(|e| PlatformError::CaptureFailed(e.to_string()))?;
        Ok(RawFrame::packed(
            meta.width,
            meta.height,
            PixelFormat::Rgba8,
            self.output_rgba.clone(),
        ))
    }

    fn close(&mut self) {
        self.address_u64 = None;
        self.class_hint.clear();
        self.title_hint.clear();
        self.persistent.close();
        self.output_rgba.clear();
        self.output_rgba.shrink_to_fit();
    }

    fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.stop = stop;
    }
}

/// Read-only Linux Hyprland/Wayland window capturer backed by [`CapturePipeline`].
pub struct LinuxWindowCapturer {
    pipeline: CapturePipeline<HyprlandWindowInspector>,
}

impl Default for LinuxWindowCapturer {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxWindowCapturer {
    pub fn new() -> Self {
        Self::with_preference(CaptureBackendPreference::Auto)
    }

    pub fn with_preference(preference: CaptureBackendPreference) -> Self {
        #[cfg(feature = "wayland")]
        let (name, sources): (&'static str, Vec<Box<dyn FrameSource>>) = (
            "linux-wayland-hyprland",
            vec![
                Box::new(WaylandToplevelFrameSource::new(
                    CaptureBackend::ExtImageCopyCapture,
                )),
                Box::new(WaylandToplevelFrameSource::new(
                    CaptureBackend::HyprlandToplevelExport,
                )),
            ],
        );

        #[cfg(not(feature = "wayland"))]
        let (name, sources): (&'static str, Vec<Box<dyn FrameSource>>) =
            ("linux-disabled", Vec::new());

        Self {
            pipeline: CapturePipeline::new(name, HyprlandWindowInspector::new(), sources)
                .with_preference(preference),
        }
    }
}

impl WindowCapturer for LinuxWindowCapturer {
    fn backend_name(&self) -> &'static str {
        self.pipeline.backend_name()
    }

    fn list_candidate_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        self.pipeline.list_candidate_windows()
    }

    fn connect(&mut self, selector: &WindowSelector) -> Result<WindowInfo, PlatformError> {
        self.pipeline.connect(selector)
    }

    fn capture_frame(&mut self) -> Result<CapturedFrame, PlatformError> {
        #[cfg(not(feature = "wayland"))]
        {
            Err(PlatformError::Unsupported(
                "未启用 wayland feature，无法执行 Wayland 抓帧".to_string(),
            ))
        }
        #[cfg(feature = "wayland")]
        {
            self.pipeline.capture_frame()
        }
    }

    fn target_geometry(&self) -> Result<Option<TargetWindowGeometry>, PlatformError> {
        self.pipeline.target_geometry()
    }

    fn disconnect(&mut self) {
        self.pipeline.disconnect();
    }

    fn set_capture_preference(&mut self, preference: CaptureBackendPreference) {
        self.pipeline.set_capture_preference(preference);
    }

    fn capture_preference(&self) -> CaptureBackendPreference {
        self.pipeline.capture_preference()
    }

    fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.pipeline.set_stop_flag(stop);
    }

    fn last_target_geometry(&self) -> Option<TargetWindowGeometry> {
        self.pipeline.last_target_geometry()
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_linux_wine_exe_path;
    use std::path::{Path, PathBuf};

    #[test]
    fn resolve_linux_wine_exe_path_handles_wine_z_drive_unix_and_cwd() {
        let wine_z = vec![
            r"Z:\srv\games\ffxiv\game\ffxiv_dx11.exe".to_string(),
            "DEV.DataPathType=1".to_string(),
        ];
        assert_eq!(
            resolve_linux_wine_exe_path(&wine_z, None),
            Some(PathBuf::from("/srv/games/ffxiv/game/ffxiv_dx11.exe"))
        );

        let unix = vec![
            "wine64".to_string(),
            "/opt/ffxiv/game/ffxiv_dx11.exe".to_string(),
        ];
        assert_eq!(
            resolve_linux_wine_exe_path(&unix, None),
            Some(PathBuf::from("/opt/ffxiv/game/ffxiv_dx11.exe"))
        );

        let relative = vec!["ffxiv_dx11.exe".to_string()];
        assert_eq!(
            resolve_linux_wine_exe_path(&relative, Some(Path::new("/opt/ffxiv/game"))),
            Some(PathBuf::from("/opt/ffxiv/game/ffxiv_dx11.exe"))
        );

        let unrelated = vec!["/usr/bin/firefox".to_string()];
        assert_eq!(resolve_linux_wine_exe_path(&unrelated, None), None);

        // Non-Wine terminals/editors referencing an ffxiv path as an argument must never spoof
        // an FFXIV Wine process path.
        let terminal_with_arg = vec![
            "kitty".to_string(),
            "-e".to_string(),
            "yazi".to_string(),
            "/home/user/LinuxGames/ffxiv/game/ffxiv_dx11.exe".to_string(),
        ];
        assert_eq!(resolve_linux_wine_exe_path(&terminal_with_arg, None), None);

        let flag_spoof = vec!["--title=ffxiv_dx11.exe".to_string()];
        assert_eq!(resolve_linux_wine_exe_path(&flag_spoof, None), None);
    }
}
