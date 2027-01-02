//! Dumb Win32 click-through transparent layered window implementation of [`OverlaySurface`].
//!
//! - Populates `WNDCLASSW.hInstance` properly via `GetModuleHandleW(None)`.
//! - Reuses `HDC` and `CreateDIBSection` across frames, rebuilding only when dimensions change.
//! - Contains zero window enumeration or rendering logic; responds purely to `set_rect`,
//!   `set_visible`, `present`, `poll_events`, and `shutdown` from [`crate::OverlayCoordinator`].

use ::overlay::{DirtyRect, RenderedFrame};
use windows::Win32::Foundation::{
    COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
    CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, HBITMAP, HDC,
    SelectObject,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, HWND_TOPMOST, MSG, PM_REMOVE,
    PeekMessageW, RegisterClassW, SW_HIDE, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOOWNERZORDER,
    SWP_SHOWWINDOW, SetWindowDisplayAffinity, SetWindowPos, ShowWindow, TranslateMessage,
    ULW_ALPHA, UPDATELAYEREDWINDOWINFO, UpdateLayeredWindow, UpdateLayeredWindowIndirect,
    WDA_EXCLUDEFROMCAPTURE, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows::core::PCWSTR;

use crate::pipeline::{Win32OverlayPresentHealth, Win32OverlayZOrderState, Win32VisibilityAction};
use crate::primitives::{OverlaySurface, OverlaySurfaceStatus};
use crate::{PlatformError, TargetWindowGeometry};

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// Reusable DIBSection + compatible memory DC backing store (rebuilt only when canvas dimensions change).
///
/// Never caches a long-lived `GetDC(None)` screen DC: `CreateCompatibleDC(None)` creates a screen-compatible
/// memory DC directly and `UpdateLayeredWindow` receives `hdcDst = None` per MSDN so display mode and
/// fullscreen transitions cannot leave a stale desktop DC.
#[derive(Default)]
struct LayeredDibBacking {
    hdc_mem: isize,
    hbm: isize,
    bits_ptr: usize,
    width: u32,
    height: u32,
}

impl Drop for LayeredDibBacking {
    fn drop(&mut self) {
        self.release();
    }
}

impl LayeredDibBacking {
    fn release(&mut self) {
        unsafe {
            if self.hbm != 0 {
                let _ = DeleteObject(HBITMAP(self.hbm as *mut core::ffi::c_void).into());
                self.hbm = 0;
            }
            if self.hdc_mem != 0 {
                let _ = DeleteDC(HDC(self.hdc_mem as *mut core::ffi::c_void));
                self.hdc_mem = 0;
            }
        }
        self.bits_ptr = 0;
        self.width = 0;
        self.height = 0;
    }

    fn ensure_size(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<(HDC, HBITMAP, *mut u8, bool), PlatformError> {
        if self.hdc_mem != 0
            && self.hbm != 0
            && self.bits_ptr != 0
            && self.width == width
            && self.height == height
        {
            return Ok((
                HDC(self.hdc_mem as *mut core::ffi::c_void),
                HBITMAP(self.hbm as *mut core::ffi::c_void),
                self.bits_ptr as *mut u8,
                false,
            ));
        }

        self.release();
        unsafe {
            let hdc_mem = CreateCompatibleDC(None);
            if hdc_mem.is_invalid() {
                return Err(PlatformError::OverlayUnavailable(
                    "CreateCompatibleDC 失败".to_string(),
                ));
            }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width as i32,
                    biHeight: -(height as i32), // top-down DIB
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut raw_bits: *mut core::ffi::c_void = std::ptr::null_mut();
            let hbm =
                match CreateDIBSection(Some(hdc_mem), &bmi, DIB_RGB_COLORS, &mut raw_bits, None, 0)
                {
                    Ok(bm) if !raw_bits.is_null() => bm,
                    Ok(bm) => {
                        let _ = DeleteObject(bm.into());
                        let _ = DeleteDC(hdc_mem);
                        return Err(PlatformError::OverlayUnavailable(
                            "CreateDIBSection 返回空像素指针".to_string(),
                        ));
                    }
                    Err(e) => {
                        let _ = DeleteDC(hdc_mem);
                        return Err(PlatformError::OverlayUnavailable(format!(
                            "CreateDIBSection 失败: {e}"
                        )));
                    }
                };

            self.hdc_mem = hdc_mem.0 as isize;
            self.hbm = hbm.0 as isize;
            self.bits_ptr = raw_bits as usize;
            self.width = width;
            self.height = height;
            Ok((hdc_mem, hbm, raw_bits.cast::<u8>(), true))
        }
    }
}

/// Win32 click-through transparent layered window implementation of [`OverlaySurface`].
pub struct WindowsOverlaySurface {
    hwnd_raw: isize,
    backing: LayeredDibBacking,
    zorder: Win32OverlayZOrderState,
    present_health: Win32OverlayPresentHealth,
    has_presented: bool,
    last_error: Option<String>,
}

impl Drop for WindowsOverlaySurface {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl WindowsOverlaySurface {
    pub fn create(namespace: &str) -> Result<Self, PlatformError> {
        let ns = if namespace.trim().is_empty() {
            "desktop-overlay"
        } else {
            namespace.trim()
        };
        let class_wide: Vec<u16> = format!("{ns}-window\0").encode_utf16().collect();

        unsafe {
            let hmodule = GetModuleHandleW(PCWSTR::null()).map_err(|e| {
                PlatformError::OverlayUnavailable(format!("GetModuleHandleW 失败: {e}"))
            })?;
            let hinstance = HINSTANCE::from(hmodule);

            let wc = WNDCLASSW {
                lpfnWndProc: Some(overlay_wnd_proc),
                hInstance: hinstance,
                lpszClassName: PCWSTR(class_wide.as_ptr()),
                ..Default::default()
            };
            // Ignore ERROR_CLASS_ALREADY_EXISTS when re-creating the overlay window in the same process.
            let _ = RegisterClassW(&wc);

            let hwnd = CreateWindowExW(
                WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOPMOST
                    | WS_EX_NOACTIVATE
                    | WS_EX_TOOLWINDOW,
                PCWSTR(class_wide.as_ptr()),
                PCWSTR(class_wide.as_ptr()),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(hinstance),
                None,
            )
            .map_err(|e| {
                PlatformError::OverlayUnavailable(format!("CreateWindowExW 创建透明浮层失败: {e}"))
            })?;

            // Exclude the overlay HWND from BitBlt/DXGI/WGC desktop capture (Windows 10 2004+)
            // so BitBlt fallback capture never reads our own overlay primitives back into OCR.
            if let Err(e) = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) {
                tracing::warn!(
                    error = %e,
                    "win32 overlay SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed"
                );
            }

            Ok(Self {
                hwnd_raw: hwnd.0 as isize,
                backing: LayeredDibBacking::default(),
                zorder: Win32OverlayZOrderState::new(),
                present_health: Win32OverlayPresentHealth::default(),
                has_presented: false,
                last_error: None,
            })
        }
    }

    fn record_present_error(&mut self, msg: String) -> bool {
        self.last_error = Some(msg);
        self.present_health.record_failure()
    }

    fn hwnd(&self) -> Option<HWND> {
        (self.hwnd_raw != 0).then_some(HWND(self.hwnd_raw as *mut core::ffi::c_void))
    }

    fn apply_zorder_action(
        &mut self,
        hwnd: HWND,
        action: Win32VisibilityAction,
        from_post_present: bool,
    ) {
        match action {
            Win32VisibilityAction::None => {}
            Win32VisibilityAction::Hide => unsafe {
                let _ = ShowWindow(hwnd, SW_HIDE);
            },
            Win32VisibilityAction::ShowNoRect => unsafe {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            },
            Win32VisibilityAction::PromoteTopmost {
                x,
                y,
                width,
                height,
            } => {
                let res = unsafe {
                    SetWindowPos(
                        hwnd,
                        Some(HWND_TOPMOST),
                        x,
                        y,
                        width,
                        height,
                        SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW,
                    )
                };
                match res {
                    Ok(()) => {
                        self.zorder.record_promote_result(true, from_post_present);
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            x,
                            y,
                            width,
                            height,
                            from_post_present,
                            "win32 overlay SetWindowPos(HWND_TOPMOST) failed"
                        );
                        self.zorder.record_promote_result(false, from_post_present);
                    }
                }
            }
        }
    }
    fn present_internal(
        &mut self,
        frame: &RenderedFrame,
        damage: Option<DirtyRect>,
        force_full: bool,
    ) -> Result<(), PlatformError> {
        let Some(hwnd) = self.hwnd() else {
            return Err(PlatformError::OverlayUnavailable(
                "浮层窗口已销毁".to_string(),
            ));
        };
        let w = frame.width;
        let h = frame.height;
        let byte_len = (w as usize) * (h as usize) * 4;
        if w == 0 || h == 0 || frame.rgba_premul.len() != byte_len {
            return Ok(());
        }

        let (hdc_mem, hbm, bits_ptr, resized) = match self.backing.ensure_size(w, h) {
            Ok(v) => v,
            Err(err) => {
                let needs_recreate = self.record_present_error(err.to_string());
                tracing::warn!(
                    error = %err,
                    width = w,
                    height = h,
                    consecutive_failures = self.present_health.consecutive_failures(),
                    needs_recreate,
                    "win32 overlay backing DIB allocation failed"
                );
                return Err(err);
            }
        };
        let need_full = force_full
            || resized
            || !self.has_presented
            || self.present_health.should_force_full_commit();
        let clamped_damage = if need_full {
            None
        } else {
            match damage.and_then(|r| r.clamp(w, h)) {
                None => {
                    // Unchanged transparent frame after an existing full commit: skip DWM upload.
                    self.present_health.record_success();
                    let post_action = self.zorder.on_post_present(w, h);
                    self.apply_zorder_action(hwnd, post_action, true);
                    self.last_error = None;
                    return Ok(());
                }
                Some(r) if r.x == 0 && r.y == 0 && r.width == w && r.height == h => None,
                Some(r) => Some(r),
            }
        };

        let dst_origin = self
            .zorder
            .rect()
            .map(|r| POINT { x: r.x, y: r.y })
            .unwrap_or_default();

        unsafe {
            let dst = std::slice::from_raw_parts_mut(bits_ptr, byte_len);
            if let Some(rect) = clamped_damage {
                frame.write_bgra_premul_rect_into(dst, rect);
            } else {
                frame.write_bgra_premul_into(dst);
            }

            let old = SelectObject(hdc_mem, hbm.into());
            let size = SIZE {
                cx: w as i32,
                cy: h as i32,
            };
            let src_pos = POINT { x: 0, y: 0 };
            // Opacity is already premultiplied into `frame.rgba_premul` by OverlayCoordinator.
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            let res = if let Some(rect) = clamped_damage {
                let dirty_win = RECT {
                    left: rect.x as i32,
                    top: rect.y as i32,
                    right: rect.right() as i32,
                    bottom: rect.bottom() as i32,
                };
                let info = UPDATELAYEREDWINDOWINFO {
                    cbSize: std::mem::size_of::<UPDATELAYEREDWINDOWINFO>() as u32,
                    hdcDst: HDC::default(),
                    pptDst: &dst_origin,
                    psize: &size,
                    hdcSrc: hdc_mem,
                    pptSrc: &src_pos,
                    crKey: COLORREF(0),
                    pblend: &blend,
                    dwFlags: ULW_ALPHA,
                    prcDirty: &dirty_win,
                };
                UpdateLayeredWindowIndirect(hwnd, &info).ok()
            } else {
                UpdateLayeredWindow(
                    hwnd,
                    None,
                    Some(&dst_origin),
                    Some(&size),
                    Some(hdc_mem),
                    Some(&src_pos),
                    COLORREF(0),
                    Some(&blend),
                    ULW_ALPHA,
                )
            };
            SelectObject(hdc_mem, old);
            if let Err(e) = res {
                let msg = format!("UpdateLayeredWindow 失败: {e}");
                let needs_recreate = self.record_present_error(msg.clone());
                tracing::warn!(
                    error = %e,
                    width = w,
                    height = h,
                    x = dst_origin.x,
                    y = dst_origin.y,
                    incremental = clamped_damage.is_some(),
                    consecutive_failures = self.present_health.consecutive_failures(),
                    needs_recreate,
                    "win32 overlay UpdateLayeredWindow failed"
                );
                return Err(PlatformError::OverlayUnavailable(msg));
            }
        }
        self.has_presented = true;
        self.present_health.record_success();
        let post_action = self.zorder.on_post_present(w, h);
        self.apply_zorder_action(hwnd, post_action, true);
        self.last_error = None;
        Ok(())
    }
}

impl OverlaySurface for WindowsOverlaySurface {
    fn backend_name(&self) -> &'static str {
        "win32-layered-window"
    }

    fn uses_physical_pixels(&self) -> bool {
        true
    }

    fn set_rect(&mut self, rect: TargetWindowGeometry) -> Result<(), PlatformError> {
        let Some(hwnd) = self.hwnd() else {
            return Err(PlatformError::OverlayUnavailable(
                "浮层窗口已销毁".to_string(),
            ));
        };
        let action = self.zorder.on_set_rect(rect);
        self.apply_zorder_action(hwnd, action, false);
        Ok(())
    }

    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
        let Some(hwnd) = self.hwnd() else {
            let _ = self.zorder.on_set_visible(false);
            return Ok(());
        };
        let action = self.zorder.on_set_visible(visible);
        self.apply_zorder_action(hwnd, action, false);
        Ok(())
    }

    fn present(&mut self, frame: &RenderedFrame) -> Result<(), PlatformError> {
        self.present_internal(frame, None, true)
    }

    fn present_with_damage(
        &mut self,
        frame: &RenderedFrame,
        dirty_rect: Option<DirtyRect>,
    ) -> Result<(), PlatformError> {
        self.present_internal(frame, dirty_rect, false)
    }

    fn poll_events(&mut self) -> Result<(), PlatformError> {
        let Some(hwnd) = self.hwnd() else {
            return Ok(());
        };
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, Some(hwnd), 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        Ok(())
    }

    fn shutdown(&mut self) {
        self.backing.release();
        if let Some(hwnd) = self.hwnd() {
            unsafe {
                let _ = ShowWindow(hwnd, SW_HIDE);
                let _ = DestroyWindow(hwnd);
            }
            self.hwnd_raw = 0;
        }
        self.zorder.reset();
        self.present_health.reset();
        self.has_presented = false;
        self.last_error = None;
    }

    fn status(&self) -> OverlaySurfaceStatus {
        let connected = self.hwnd_raw != 0 && !self.present_health.needs_recreate();
        OverlaySurfaceStatus {
            connected,
            surface_active: connected && self.zorder.is_visible(),
            visible: connected && self.zorder.is_visible(),
            bound_output: None,
            canvas_size: self
                .zorder
                .rect()
                .map(|r| (r.width.max(1), r.height.max(1))),
            last_error: self.last_error.clone(),
        }
    }
}
