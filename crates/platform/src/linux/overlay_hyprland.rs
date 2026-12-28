use std::path::Path;

use serde::Deserialize;

use overlay::{MonitorGeometry, OverlayViewport, WindowGeometry};

use crate::linux::capture::{client_process_name, resolve_process_path_from_pid};
use crate::{WindowInfo, WindowSelector, score_window_candidate};

/// Hyprland 工作区引用（对应 `j/clients` 与 `j/monitors` 中的 workspace 字段）
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct HyprlandWorkspaceRef {
    #[serde(default)]
    pub id: i32,
    #[serde(default)]
    pub name: String,
}

/// Hyprland `j/clients` 单条窗口记录（与 `auto-play` Hyprland IPC 保持字段一致）
#[derive(Debug, Clone, Deserialize)]
pub struct HyprlandClient {
    pub address: String,
    #[serde(default)]
    pub mapped: bool,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub at: [i32; 2],
    #[serde(default)]
    pub size: [i32; 2],
    #[serde(default)]
    pub workspace: HyprlandWorkspaceRef,
    #[serde(default)]
    pub floating: bool,
    #[serde(default)]
    pub monitor: i32,
    #[serde(default)]
    pub pid: i32,
    #[serde(default)]
    pub class: String,
    #[serde(default)]
    pub title: String,
    #[serde(rename = "initialClass", default)]
    pub initial_class: String,
    #[serde(rename = "initialTitle", default)]
    pub initial_title: String,
}

impl HyprlandClient {
    pub fn matches_class(&self, target_class: &str) -> bool {
        let needle = target_class.trim();
        if needle.is_empty() {
            return false;
        }
        self.class.eq_ignore_ascii_case(needle)
            || (!self.initial_class.is_empty() && self.initial_class.eq_ignore_ascii_case(needle))
    }

    pub fn matches_selector(&self, selector: &WindowSelector) -> bool {
        let process_path = resolve_process_path_from_pid(self.pid);
        self.matches_selector_with_process_path(selector, process_path.as_deref())
    }

    pub fn matches_selector_with_process_path(
        &self,
        selector: &WindowSelector,
        process_path: Option<&Path>,
    ) -> bool {
        self.score_selector_with_process_path(selector, process_path)
            .is_some()
    }

    pub fn score_selector_with_process_path(
        &self,
        selector: &WindowSelector,
        process_path: Option<&Path>,
    ) -> Option<i32> {
        let info = WindowInfo {
            native_id: self.address.clone(),
            class: self.class.clone(),
            title: self.title.clone(),
            process_name: client_process_name(self),
            process_path: process_path.map(Path::to_path_buf),
            width: u32::try_from(self.size[0]).unwrap_or(1).max(1),
            height: u32::try_from(self.size[1]).unwrap_or(1).max(1),
            visible: true,
        };
        score_window_candidate(&info, selector)
    }

    pub fn to_window_geometry(&self) -> WindowGeometry {
        WindowGeometry {
            x: self.at[0],
            y: self.at[1],
            width: self.size[0],
            height: self.size[1],
            monitor_id: self.monitor,
            workspace_id: self.workspace.id,
            mapped: self.mapped,
            hidden: self.hidden,
        }
    }
}

/// Hyprland `j/monitors` 单条显示器记录
#[derive(Debug, Clone, Deserialize)]
pub struct HyprlandMonitor {
    pub id: i32,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
    pub scale: f64,
    #[serde(default)]
    pub transform: u32,
    #[serde(default)]
    pub disabled: bool,
    #[serde(default)]
    pub focused: bool,
    #[serde(rename = "activeWorkspace", default)]
    pub active_workspace: HyprlandWorkspaceRef,
    #[serde(rename = "specialWorkspace", default)]
    pub special_workspace: HyprlandWorkspaceRef,
}

impl HyprlandMonitor {
    pub fn to_monitor_geometry(&self) -> MonitorGeometry {
        MonitorGeometry {
            id: self.id,
            name: self.name.clone(),
            x: self.x,
            y: self.y,
            phys_width: self.width,
            phys_height: self.height,
            scale: self.scale,
            transform: self.transform,
            active_workspace_id: (self.active_workspace.id != 0)
                .then_some(self.active_workspace.id),
            special_workspace_id: (self.special_workspace.id != 0)
                .then_some(self.special_workspace.id),
        }
    }
}

/// 解析 Hyprland `j/clients` JSON（离线可测）
pub fn parse_clients_json(raw: &str) -> Result<Vec<HyprlandClient>, serde_json::Error> {
    serde_json::from_str(raw)
}

/// 解析 Hyprland `j/monitors` JSON（离线可测）
pub fn parse_monitors_json(raw: &str) -> Result<Vec<HyprlandMonitor>, serde_json::Error> {
    serde_json::from_str(raw)
}

/// 目标窗口追踪结果（包含绑定显示器名与视口变换）
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedTarget {
    pub window_address: String,
    pub monitor_name: String,
    pub viewport: OverlayViewport,
}

/// 根据 `j/clients` 与 `j/monitors` 快照按窗口类名解析目标窗口所在的显示器与 `OverlayViewport`
pub fn resolve_target_viewport(
    clients: &[HyprlandClient],
    monitors: &[HyprlandMonitor],
    target_class: &str,
    frame_size_hint: Option<(u32, u32)>,
) -> Option<ResolvedTarget> {
    resolve_target_viewport_by_selector(
        clients,
        monitors,
        &WindowSelector::Class(target_class.to_string()),
        frame_size_hint,
    )
}

/// 根据 `j/clients` 与 `j/monitors` 快照按 [`WindowSelector`] 解析目标窗口所在的显示器与 `OverlayViewport`
///
/// 若存在多个匹配窗口，优先选择已映射、未隐藏且位于当前激活工作区的窗口。
pub fn resolve_target_viewport_by_selector(
    clients: &[HyprlandClient],
    monitors: &[HyprlandMonitor],
    selector: &WindowSelector,
    frame_size_hint: Option<(u32, u32)>,
) -> Option<ResolvedTarget> {
    let mut best: Option<((u8, i32), ResolvedTarget)> = None;

    for client in clients {
        let process_path = resolve_process_path_from_pid(client.pid);
        let Some(match_score) =
            client.score_selector_with_process_path(selector, process_path.as_deref())
        else {
            continue;
        };
        let Some(mon) = monitors
            .iter()
            .find(|m| !m.disabled && m.id == client.monitor)
        else {
            continue;
        };
        let win_geo = client.to_window_geometry();
        let mon_geo = mon.to_monitor_geometry();
        let viewport = OverlayViewport::from_hyprland(&win_geo, &mon_geo, frame_size_hint);

        let rank = if viewport.visible {
            3
        } else if client.mapped && !client.hidden {
            2
        } else {
            1
        };

        let candidate = ResolvedTarget {
            window_address: client.address.clone(),
            monitor_name: mon.name.clone(),
            viewport,
        };

        let key = (rank, match_score);
        if best.as_ref().is_none_or(|(best_key, _)| key > *best_key) {
            best = Some((key, candidate));
        }
    }

    best.map(|(_, resolved)| resolved)
}

/// 判断 Hyprland `socket2` 事件行是否可能影响窗口几何、工作区或显示器拓扑
pub fn is_geometry_relevant_event(line: &str) -> bool {
    let Some((event_name, _)) = line.split_once(">>") else {
        return false;
    };
    matches!(
        event_name,
        "workspace"
            | "workspacev2"
            | "focusedmon"
            | "focusedmonv2"
            | "activewindow"
            | "activewindowv2"
            | "openwindow"
            | "closewindow"
            | "movewindow"
            | "movewindowv2"
            | "moveintogroup"
            | "moveoutofgroup"
            | "togglegroup"
            | "moveworkspace"
            | "moveworkspacev2"
            | "changefloatingmode"
            | "fullscreen"
            | "activespecial"
            | "activespecialv2"
            | "monitoradded"
            | "monitoraddedv2"
            | "monitorremoved"
            | "monitorremovedv2"
            | "pin"
            | "minimized"
    )
}

#[cfg(target_os = "linux")]
pub mod ipc {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::path::PathBuf;
    use std::time::Duration;

    use overlay::OverlayError;

    use super::{
        HyprlandClient, HyprlandMonitor, ResolvedTarget, is_geometry_relevant_event,
        parse_clients_json, parse_monitors_json, resolve_target_viewport,
        resolve_target_viewport_by_selector,
    };
    use crate::WindowSelector;

    const IPC_TIMEOUT: Duration = Duration::from_secs(2);

    fn socket_base_dir() -> Result<PathBuf, OverlayError> {
        let runtime_dir = std::env::var("XDG_RUNTIME_DIR")
            .map_err(|_| OverlayError::HyprlandIpc("未设置 XDG_RUNTIME_DIR".to_string()))?;
        let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").map_err(|_| {
            OverlayError::HyprlandIpc(
                "未设置 HYPRLAND_INSTANCE_SIGNATURE（不在 Hyprland 会话中）".to_string(),
            )
        })?;
        Ok(PathBuf::from(runtime_dir).join("hypr").join(sig))
    }

    pub fn command_socket_path() -> Result<PathBuf, OverlayError> {
        Ok(socket_base_dir()?.join(".socket.sock"))
    }

    pub fn event_socket_path() -> Result<PathBuf, OverlayError> {
        Ok(socket_base_dir()?.join(".socket2.sock"))
    }

    pub fn send_raw_command(cmd: &str) -> Result<String, OverlayError> {
        let path = command_socket_path()?;
        let mut stream = UnixStream::connect(&path).map_err(|e| {
            OverlayError::HyprlandIpc(format!("连接 Hyprland IPC 失败 ({}): {e}", path.display()))
        })?;
        let _ = stream.set_read_timeout(Some(IPC_TIMEOUT));
        let _ = stream.set_write_timeout(Some(IPC_TIMEOUT));

        stream
            .write_all(cmd.as_bytes())
            .map_err(|e| OverlayError::HyprlandIpc(format!("写入命令 '{cmd}' 失败: {e}")))?;

        let mut resp = String::new();
        stream
            .read_to_string(&mut resp)
            .map_err(|e| OverlayError::HyprlandIpc(format!("读取响应 '{cmd}' 失败: {e}")))?;
        Ok(resp)
    }

    pub fn query_clients() -> Result<Vec<HyprlandClient>, OverlayError> {
        let raw = send_raw_command("j/clients")?;
        parse_clients_json(&raw)
            .map_err(|e| OverlayError::HyprlandIpc(format!("解析 j/clients 失败: {e}")))
    }

    pub fn query_monitors() -> Result<Vec<HyprlandMonitor>, OverlayError> {
        let raw = send_raw_command("j/monitors")?;
        parse_monitors_json(&raw)
            .map_err(|e| OverlayError::HyprlandIpc(format!("解析 j/monitors 失败: {e}")))
    }

    pub fn query_target_viewport(
        target_class: &str,
        frame_size_hint: Option<(u32, u32)>,
    ) -> Result<Option<ResolvedTarget>, OverlayError> {
        let clients = query_clients()?;
        let monitors = query_monitors()?;
        Ok(resolve_target_viewport(
            &clients,
            &monitors,
            target_class,
            frame_size_hint,
        ))
    }

    pub fn query_target_viewport_by_selector(
        selector: &WindowSelector,
        frame_size_hint: Option<(u32, u32)>,
    ) -> Result<Option<ResolvedTarget>, OverlayError> {
        let clients = query_clients()?;
        let monitors = query_monitors()?;
        Ok(resolve_target_viewport_by_selector(
            &clients,
            &monitors,
            selector,
            frame_size_hint,
        ))
    }

    /// 非阻塞 Hyprland `socket2` 事件订阅器，用于第一时间感知切工作区/移窗口/切屏事件
    pub struct HyprlandEventWatcher {
        reader: BufReader<UnixStream>,
        buf: String,
    }

    impl HyprlandEventWatcher {
        pub fn connect() -> Result<Self, OverlayError> {
            let path = event_socket_path()?;
            let stream = UnixStream::connect(&path).map_err(|e| {
                OverlayError::HyprlandIpc(format!(
                    "连接 Hyprland socket2 失败 ({}): {e}",
                    path.display()
                ))
            })?;
            stream
                .set_nonblocking(true)
                .map_err(|e| OverlayError::HyprlandIpc(format!("设置 socket2 非阻塞失败: {e}")))?;
            Ok(Self {
                reader: BufReader::new(stream),
                buf: String::with_capacity(256),
            })
        }

        /// 消费所有已到达的事件行；若有几何/工作区相关变化返回 `Ok(true)`；断连返回 `Err`
        pub fn poll_relevant_change(&mut self) -> Result<bool, OverlayError> {
            let mut changed = false;
            loop {
                self.buf.clear();
                match self.reader.read_line(&mut self.buf) {
                    Ok(0) => {
                        return Err(OverlayError::HyprlandIpc(
                            "Hyprland socket2 连接已关闭".to_string(),
                        ));
                    }
                    Ok(_) => {
                        if is_geometry_relevant_event(self.buf.trim_end()) {
                            changed = true;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) => {
                        return Err(OverlayError::HyprlandIpc(format!("读取 socket2 失败: {e}")));
                    }
                }
            }
            Ok(changed)
        }
    }
}
