//! Win32 read-only implementation of [`WindowInspector`].

use std::path::PathBuf;

use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, POINT, RECT};
use windows::Win32::Graphics::Dwm::{DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClassNameW, GetClientRect, GetForegroundWindow, GetWindowRect, GetWindowTextW,
    GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible,
};
use windows::core::{BOOL, PWSTR};

use crate::primitives::{WindowInspector, WindowSnapshot};
use crate::windows::ensure_per_monitor_v2_dpi_awareness;
use crate::{PlatformError, TargetWindowGeometry, WindowInfo};

pub(crate) fn hwnd_to_string(hwnd: HWND) -> String {
    format!("0x{:x}", hwnd.0 as usize)
}

pub(crate) fn parse_hwnd(native_id: &str) -> Result<HWND, PlatformError> {
    let trimmed = native_id.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let raw = usize::from_str_radix(hex, 16)
        .map_err(|_| PlatformError::WindowNotFound(native_id.to_string()))?;
    if raw == 0 {
        return Err(PlatformError::WindowNotFound(native_id.to_string()));
    }
    Ok(HWND(raw as *mut core::ffi::c_void))
}

pub(crate) fn query_process_identity(hwnd: HWND) -> (Option<String>, Option<PathBuf>) {
    unsafe {
        let mut pid: u32 = 0;
        let _ = GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid == 0 {
            return (None, None);
        }
        let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return (None, None);
        };
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &mut len,
        )
        .is_ok();
        let _ = CloseHandle(handle);
        if !ok || len == 0 {
            return (None, None);
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        let trimmed = full.trim();
        if trimmed.is_empty() {
            return (None, None);
        }
        let basename = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed).trim();
        let name = (!basename.is_empty()).then(|| basename.to_string());
        (name, Some(PathBuf::from(trimmed)))
    }
}

pub(crate) fn query_dpi_scale(hwnd: HWND) -> f32 {
    unsafe {
        let dpi = GetDpiForWindow(hwnd);
        if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 }
    }
}

pub(crate) fn query_extended_frame_bounds(hwnd: HWND) -> Option<RECT> {
    unsafe {
        let mut rect = RECT::default();
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&mut rect as *mut RECT).cast(),
            std::mem::size_of::<RECT>() as u32,
        )
        .ok()?;
        Some(rect)
    }
}

pub(crate) fn query_window_rect(hwnd: HWND) -> Option<RECT> {
    unsafe {
        let mut rect = RECT::default();
        GetWindowRect(hwnd, &mut rect).ok()?;
        Some(rect)
    }
}

pub(crate) fn query_client_rect_screen(hwnd: HWND) -> Option<TargetWindowGeometry> {
    unsafe {
        if !IsWindow(Some(hwnd)).as_bool() {
            return None;
        }
        let minimized = IsIconic(hwnd).as_bool();
        let visible_flag = IsWindowVisible(hwnd).as_bool() && !minimized;
        let mut rect = RECT::default();
        GetClientRect(hwnd, &mut rect).ok()?;
        let mut origin = POINT {
            x: rect.left,
            y: rect.top,
        };
        let mut bottom_right = POINT {
            x: rect.right,
            y: rect.bottom,
        };
        if !ClientToScreen(hwnd, &mut origin).as_bool() {
            return None;
        }
        let (width, height) = if ClientToScreen(hwnd, &mut bottom_right).as_bool()
            && bottom_right.x >= origin.x
            && bottom_right.y >= origin.y
        {
            (
                (bottom_right.x - origin.x) as u32,
                (bottom_right.y - origin.y) as u32,
            )
        } else {
            (
                (rect.right - rect.left).max(0) as u32,
                (rect.bottom - rect.top).max(0) as u32,
            )
        };
        let dpi_scale = query_dpi_scale(hwnd);
        let is_foreground = GetForegroundWindow() == hwnd;

        Some(TargetWindowGeometry {
            x: origin.x,
            y: origin.y,
            width,
            height,
            visible: visible_flag && width > 0 && height > 0,
            dpi_scale,
            is_foreground,
        })
    }
}

fn query_window_title_and_class(hwnd: HWND) -> (String, String) {
    unsafe {
        let mut title_buf = [0u16; 512];
        let title_len = GetWindowTextW(hwnd, &mut title_buf);
        let title = if title_len > 0 {
            String::from_utf16_lossy(&title_buf[..title_len as usize])
        } else {
            String::new()
        };

        let mut class_buf = [0u16; 256];
        let class_len = GetClassNameW(hwnd, &mut class_buf);
        let class = if class_len > 0 {
            String::from_utf16_lossy(&class_buf[..class_len as usize])
        } else {
            String::new()
        };

        (title, class)
    }
}

fn query_window_info(hwnd: HWND) -> Option<WindowInfo> {
    unsafe {
        if !IsWindow(Some(hwnd)).as_bool() {
            return None;
        }
        let (title, class) = query_window_title_and_class(hwnd);
        if title.is_empty() && class.is_empty() {
            return None;
        }
        let mut rect = RECT::default();
        let _ = GetClientRect(hwnd, &mut rect);
        let width = (rect.right - rect.left).max(0) as u32;
        let height = (rect.bottom - rect.top).max(0) as u32;
        let visible = IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool();
        let (process_name, process_path) = query_process_identity(hwnd);

        Some(WindowInfo {
            native_id: hwnd_to_string(hwnd),
            class,
            title,
            process_name,
            process_path,
            width,
            height,
            visible,
        })
    }
}

/// Strictly read-only Win32 [`WindowInspector`].
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowsInspector;

impl WindowsInspector {
    pub fn new() -> Self {
        ensure_per_monitor_v2_dpi_awareness();
        Self
    }
}

impl WindowInspector for WindowsInspector {
    fn list_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        struct EnumCtx {
            windows: Vec<WindowInfo>,
        }

        unsafe extern "system" fn callback(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let ctx = unsafe { &mut *(lparam.0 as *mut EnumCtx) };
            if let Some(info) = query_window_info(hwnd) {
                ctx.windows.push(info);
            }
            BOOL(1)
        }

        let mut ctx = EnumCtx {
            windows: Vec::new(),
        };
        unsafe {
            let _ = EnumWindows(Some(callback), LPARAM((&mut ctx as *mut EnumCtx) as isize));
        }
        Ok(ctx.windows)
    }

    fn query_window(&self, native_id: &str) -> Result<WindowSnapshot, PlatformError> {
        let hwnd = parse_hwnd(native_id)?;
        unsafe {
            if !IsWindow(Some(hwnd)).as_bool() {
                return Err(PlatformError::WindowNotFound(native_id.to_string()));
            }
            let client_rect = query_client_rect_screen(hwnd)
                .ok_or_else(|| PlatformError::WindowNotFound(native_id.to_string()))?;
            let is_minimized = IsIconic(hwnd).as_bool();
            let is_foreground = client_rect.is_foreground;
            let dpi_scale = client_rect.dpi_scale;
            let (process_name, process_path) = query_process_identity(hwnd);
            let (title, class_name) = query_window_title_and_class(hwnd);

            // Also ensure DWM frame bounds are readable without failing if DWM composition is off.
            let _ = query_extended_frame_bounds(hwnd);

            Ok(WindowSnapshot {
                native_id: hwnd_to_string(hwnd),
                client_rect,
                dpi_scale,
                is_foreground,
                is_minimized,
                process_name,
                process_path,
                class_name,
                title,
                monitor: None,
            })
        }
    }
}
