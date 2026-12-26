//! Dumb Win32 click-through transparent layered window implementation of [`OverlaySurface`].
//!
//! - Populates `WNDCLASSW.hInstance` properly via `GetModuleHandleW(None)`.
//! - Reuses `HDC` and `CreateDIBSection` across frames, rebuilding only when dimensions change.
//! - Contains zero window enumeration or rendering logic; responds purely to `set_rect`,
//!   `set_visible`, `present`, `poll_events`, and `shutdown` from [`crate::OverlayCoordinator`].

use ::overlay::RenderedFrame;
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
    CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, HBITMAP,
    HDC, ReleaseDC, SelectObject,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, HWND_TOPMOST, MSG, PM_REMOVE,
    PeekMessageW, RegisterClassW, SW_HIDE, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOOWNERZORDER,
    SetWindowPos, ShowWindow, TranslateMessage, ULW_ALPHA, UpdateLayeredWindow, WNDCLASSW,
    WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows::core::PCWSTR;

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

/// Reusable DIBSection + memory DC backing store (rebuilt only when canvas dimensions change).
#[derive(Default)]
struct LayeredDibBacking {
    hdc_screen: isize,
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
            if self.hdc_screen != 0 {
                let _ = ReleaseDC(None, HDC(self.hdc_screen as *mut core::ffi::c_void));
                self.hdc_screen = 0;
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
    ) -> Result<(HDC, HDC, HBITMAP, *mut u8), PlatformError> {
        if self.hdc_screen != 0
            && self.hdc_mem != 0
            && self.hbm != 0
            && self.bits_ptr != 0
            && self.width == width
            && self.height == height
        {
            return Ok((
                HDC(self.hdc_screen as *mut core::ffi::c_void),
                HDC(self.hdc_mem as *mut core::ffi::c_void),
                HBITMAP(self.hbm as *mut core::ffi::c_void),
                self.bits_ptr as *mut u8,
            ));
        }

        self.release();
        unsafe {
            let hdc_screen = GetDC(None);
            if hdc_screen.is_invalid() {
                return Err(PlatformError::OverlayUnavailable(
                    "GetDC(None) 失败".to_string(),
                ));
            }
            let hdc_mem = CreateCompatibleDC(Some(hdc_screen));
            if hdc_mem.is_invalid() {
                let _ = ReleaseDC(None, hdc_screen);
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
                        let _ = ReleaseDC(None, hdc_screen);
                        return Err(PlatformError::OverlayUnavailable(
                            "CreateDIBSection 返回空像素指针".to_string(),
                        ));
                    }
                    Err(e) => {
                        let _ = DeleteDC(hdc_mem);
                        let _ = ReleaseDC(None, hdc_screen);
                        return Err(PlatformError::OverlayUnavailable(format!(
                            "CreateDIBSection 失败: {e}"
                        )));
                    }
                };

            self.hdc_screen = hdc_screen.0 as isize;
            self.hdc_mem = hdc_mem.0 as isize;
            self.hbm = hbm.0 as isize;
            self.bits_ptr = raw_bits as usize;
            self.width = width;
            self.height = height;
            Ok((hdc_screen, hdc_mem, hbm, raw_bits.cast::<u8>()))
        }
    }
}

/// Win32 click-through transparent layered window implementation of [`OverlaySurface`].
pub struct WindowsOverlaySurface {
    hwnd_raw: isize,
    backing: LayeredDibBacking,
    rect: Option<TargetWindowGeometry>,
    visible: bool,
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

            Ok(Self {
                hwnd_raw: hwnd.0 as isize,
                backing: LayeredDibBacking::default(),
                rect: None,
                visible: false,
                last_error: None,
            })
        }
    }

    fn hwnd(&self) -> Option<HWND> {
        (self.hwnd_raw != 0).then_some(HWND(self.hwnd_raw as *mut core::ffi::c_void))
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
        if self.rect != Some(rect) && rect.width > 0 && rect.height > 0 {
            unsafe {
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_TOPMOST),
                    rect.x,
                    rect.y,
                    rect.width as i32,
                    rect.height as i32,
                    SWP_NOACTIVATE | SWP_NOOWNERZORDER,
                );
            }
            self.rect = Some(rect);
        }
        Ok(())
    }

    fn set_visible(&mut self, visible: bool) -> Result<(), PlatformError> {
        let Some(hwnd) = self.hwnd() else {
            self.visible = false;
            return Ok(());
        };
        if self.visible != visible {
            unsafe {
                let _ = ShowWindow(hwnd, if visible { SW_SHOWNOACTIVATE } else { SW_HIDE });
            }
            self.visible = visible;
        }
        Ok(())
    }

    fn present(&mut self, frame: &RenderedFrame) -> Result<(), PlatformError> {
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

        let (hdc_screen, hdc_mem, hbm, bits_ptr) = self.backing.ensure_size(w, h)?;
        let dst_origin = self
            .rect
            .map(|r| POINT { x: r.x, y: r.y })
            .unwrap_or_default();

        unsafe {
            let dst = std::slice::from_raw_parts_mut(bits_ptr, byte_len);
            frame.write_bgra_premul_into(dst);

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
            let res = UpdateLayeredWindow(
                hwnd,
                Some(hdc_screen),
                Some(&dst_origin),
                Some(&size),
                Some(hdc_mem),
                Some(&src_pos),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );
            SelectObject(hdc_mem, old);
            if let Err(e) = res {
                let msg = format!("UpdateLayeredWindow 失败: {e}");
                self.last_error = Some(msg.clone());
                return Err(PlatformError::OverlayUnavailable(msg));
            }
        }
        self.last_error = None;
        Ok(())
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
        self.visible = false;
        self.rect = None;
    }

    fn status(&self) -> OverlaySurfaceStatus {
        OverlaySurfaceStatus {
            connected: self.hwnd_raw != 0,
            surface_active: self.hwnd_raw != 0 && self.visible,
            visible: self.visible,
            bound_output: None,
            canvas_size: self.rect.map(|r| (r.width.max(1), r.height.max(1))),
            last_error: self.last_error.clone(),
        }
    }
}
