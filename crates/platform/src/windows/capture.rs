//! Strictly read-only Windows [`FrameSource`] implementations:
//! 1. [`WgcFrameSource`]: Windows.Graphics.Capture + D3D11 staging texture + DWM client crop
//! 2. [`PrintWindowFrameSource`]: `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)` with cached GDI resources
//! 3. [`BitBltFrameSource`]: `BitBlt(SRCCOPY)` with cached GDI resources

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use windows::Graphics::Capture::{
    Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::{HMODULE, HWND};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
    D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, HBITMAP, HDC, ReleaseDC, SRCCOPY,
    SelectObject,
};
use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PrintWindow};
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize};
use windows::core::Interface;

use crate::PlatformError;
use crate::pipeline::resolve_windows_client_crop;
use crate::primitives::{FrameSource, PixelFormat, RawFrame};
use crate::windows::inspector::{
    parse_hwnd, query_client_rect_screen, query_extended_frame_bounds, query_window_rect,
};

const PW_CLIENTONLY: u32 = 0x0000_0001;
const PW_RENDERFULLCONTENT: u32 = 0x0000_0002;

// ═══════════════════════════════════════════════════════════════════════════════
// 1. Primary: Windows.Graphics.Capture (WGC) + D3D11 staging texture
// ═══════════════════════════════════════════════════════════════════════════════

struct WgcSession {
    hwnd_raw: isize,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    winrt_device: IDirect3DDevice,
    _item: GraphicsCaptureItem,
    frame_pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    pool_size: SizeInt32,
    staging: Option<(u32, u32, ID3D11Texture2D)>,
}

// SAFETY: `WgcSession` is exclusively owned by a single capture thread at a time;
// the underlying D3D11 device is free-threaded and `frame_pool` is created with
// `CreateFreeThreaded` on an MTA-initialized WinRT apartment.
unsafe impl Send for WgcSession {}

impl Drop for WgcSession {
    fn drop(&mut self) {
        let _ = self.session.Close();
        let _ = self.frame_pool.Close();
    }
}

impl WgcSession {
    fn open(hwnd: HWND) -> Result<Self, PlatformError> {
        let supported = GraphicsCaptureSession::IsSupported().unwrap_or(false);
        if !supported {
            return Err(PlatformError::Unsupported(
                "当前 Windows 版本不支持 Windows.Graphics.Capture".to_string(),
            ));
        }

        unsafe {
            // Ignore RPC_E_CHANGED_MODE if COM/WinRT was already initialized on this thread.
            let _ = RoInitialize(RO_INIT_MULTITHREADED);
        }

        let (device, context) = create_d3d11_device()?;
        let dxgi_device: IDXGIDevice = device
            .cast()
            .map_err(|e| PlatformError::CaptureFailed(format!("获取 IDXGIDevice 失败: {e}")))?;
        let winrt_device: IDirect3DDevice = unsafe {
            CreateDirect3D11DeviceFromDXGIDevice(&dxgi_device)
                .map_err(|e| {
                    PlatformError::CaptureFailed(format!(
                        "CreateDirect3D11DeviceFromDXGIDevice 失败: {e}"
                    ))
                })?
                .cast()
                .map_err(|e| {
                    PlatformError::CaptureFailed(format!("转换 IDirect3DDevice 失败: {e}"))
                })?
        };

        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
            .map_err(|e| {
                PlatformError::CaptureFailed(format!(
                    "获取 IGraphicsCaptureItemInterop 工厂失败: {e}"
                ))
            })?;
        let item: GraphicsCaptureItem = unsafe {
            interop.CreateForWindow(hwnd).map_err(|e| {
                PlatformError::CaptureFailed(format!("WGC CreateForWindow 失败: {e}"))
            })?
        };
        let item_size = item
            .Size()
            .map_err(|e| PlatformError::CaptureFailed(format!("读取 WGC 窗口尺寸失败: {e}")))?;
        if item_size.Width <= 0 || item_size.Height <= 0 {
            return Err(PlatformError::CaptureFailed(
                "WGC 目标窗口尺寸为空".to_string(),
            ));
        }

        let frame_pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &winrt_device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            item_size,
        )
        .map_err(|e| PlatformError::CaptureFailed(format!("创建 WGC FramePool 失败: {e}")))?;

        let session = frame_pool.CreateCaptureSession(&item).map_err(|e| {
            PlatformError::CaptureFailed(format!("创建 WGC CaptureSession 失败: {e}"))
        })?;
        let _ = session.SetIsCursorCaptureEnabled(false);
        // Disable the yellow capture border when supported (Win10 2104+ / Win11).
        let _ = session.SetIsBorderRequired(false);
        session.StartCapture().map_err(|e| {
            PlatformError::CaptureFailed(format!("启动 WGC StartCapture 失败: {e}"))
        })?;

        Ok(Self {
            hwnd_raw: hwnd.0 as isize,
            device,
            context,
            winrt_device,
            _item: item,
            frame_pool,
            session,
            pool_size: item_size,
            staging: None,
        })
    }

    fn ensure_staging_texture(
        &mut self,
        src_desc: &D3D11_TEXTURE2D_DESC,
    ) -> Result<ID3D11Texture2D, PlatformError> {
        let reuse = self
            .staging
            .as_ref()
            .is_some_and(|(w, h, _)| *w == src_desc.Width && *h == src_desc.Height);
        if reuse && let Some((_, _, ref tex)) = self.staging {
            return Ok(tex.clone());
        }

        let staging_desc = D3D11_TEXTURE2D_DESC {
            Width: src_desc.Width,
            Height: src_desc.Height,
            MipLevels: 1,
            ArraySize: 1,
            Format: src_desc.Format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };

        let mut staging_out: Option<ID3D11Texture2D> = None;
        unsafe {
            self.device
                .CreateTexture2D(&staging_desc, None, Some(&mut staging_out))
                .map_err(|e| {
                    PlatformError::CaptureFailed(format!("创建 D3D11 staging texture 失败: {e}"))
                })?;
        }
        let tex = staging_out.ok_or_else(|| {
            PlatformError::CaptureFailed("D3D11 CreateTexture2D 返回空句柄".to_string())
        })?;
        self.staging = Some((src_desc.Width, src_desc.Height, tex.clone()));
        Ok(tex)
    }

    fn grab(&mut self, stop: Option<&AtomicBool>) -> Result<RawFrame, PlatformError> {
        if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
            return Err(PlatformError::CaptureFailed("WGC 抓帧已取消".to_string()));
        }
        let hwnd = HWND(self.hwnd_raw as *mut core::ffi::c_void);
        let client_geo = query_client_rect_screen(hwnd)
            .ok_or_else(|| PlatformError::CaptureFailed("目标窗口句柄已失效".to_string()))?;
        if !client_geo.visible || client_geo.width == 0 || client_geo.height == 0 {
            return Err(PlatformError::CaptureFailed(
                "目标窗口已最小化或不可见".to_string(),
            ));
        }

        // Drain queued frames to get the newest frame; wait briefly when the pool just started.
        let deadline = Instant::now() + Duration::from_millis(250);
        let mut latest_frame = None;
        loop {
            if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                return Err(PlatformError::CaptureFailed("WGC 抓帧已取消".to_string()));
            }
            match self.frame_pool.TryGetNextFrame() {
                Ok(frame) => {
                    if let Some(prev) = latest_frame.replace(frame) {
                        let _ = prev.Close();
                    }
                    // Keep draining any additional queued frames non-blockingly.
                    while let Ok(newer) = self.frame_pool.TryGetNextFrame() {
                        if let Some(prev) = latest_frame.replace(newer) {
                            let _ = prev.Close();
                        }
                    }
                    break;
                }
                Err(_) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(4));
                }
                Err(e) => {
                    return Err(PlatformError::CaptureFailed(format!(
                        "WGC 等待新帧超时: {e}"
                    )));
                }
            }
        }

        let frame = latest_frame
            .ok_or_else(|| PlatformError::CaptureFailed("WGC 未返回有效帧".to_string()))?;

        let content_size = frame.ContentSize().unwrap_or(self.pool_size);
        if content_size.Width > 0 && content_size.Height > 0 && content_size != self.pool_size {
            let _ = self.frame_pool.Recreate(
                &self.winrt_device,
                DirectXPixelFormat::B8G8R8A8UIntNormalized,
                2,
                content_size,
            );
            self.pool_size = content_size;
        }

        let surface = frame
            .Surface()
            .map_err(|e| PlatformError::CaptureFailed(format!("读取 WGC Surface 失败: {e}")))?;
        let access: IDirect3DDxgiInterfaceAccess = surface.cast().map_err(|e| {
            PlatformError::CaptureFailed(format!("转换 IDirect3DDxgiInterfaceAccess 失败: {e}"))
        })?;
        let src_tex: ID3D11Texture2D = unsafe {
            access.GetInterface().map_err(|e| {
                PlatformError::CaptureFailed(format!(
                    "从 WGC Surface 提取 ID3D11Texture2D 失败: {e}"
                ))
            })?
        };

        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe {
            src_tex.GetDesc(&mut src_desc);
        }
        let width = (content_size.Width.max(0) as u32)
            .min(src_desc.Width)
            .max(1);
        let height = (content_size.Height.max(0) as u32)
            .min(src_desc.Height)
            .max(1);

        let staging = self.ensure_staging_texture(&src_desc)?;
        let row_bytes = (width as usize) * 4;
        let mut bytes = vec![0u8; row_bytes * (height as usize)];

        unsafe {
            self.context.CopyResource(&staging, &src_tex);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .map_err(|e| {
                    PlatformError::CaptureFailed(format!("D3D11 staging texture Map 失败: {e}"))
                })?;

            if !mapped.pData.is_null() {
                let src_pitch = mapped.RowPitch as usize;
                let src_base = mapped.pData.cast::<u8>();
                for y in 0..(height as usize) {
                    let src_row =
                        std::slice::from_raw_parts(src_base.add(y * src_pitch), row_bytes);
                    let dst_off = y * row_bytes;
                    bytes[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
                }
            }
            self.context.Unmap(&staging, 0);
        }
        let _ = frame.Close();

        let dwm_bounds =
            query_extended_frame_bounds(hwnd).map(|r| (r.left, r.top, r.right, r.bottom));
        let win_rect = query_window_rect(hwnd).map(|r| (r.left, r.top, r.right, r.bottom));
        let client_crop = resolve_windows_client_crop(
            (width, height),
            dwm_bounds,
            win_rect,
            (client_geo.x, client_geo.y),
            (client_geo.width, client_geo.height),
        );

        Ok(RawFrame {
            width,
            height,
            stride: width * 4,
            format: PixelFormat::Bgra8,
            bytes,
            client_crop,
            buffer_to_game_scale: 1.0,
        })
    }
}

fn create_d3d11_device() -> Result<(ID3D11Device, ID3D11DeviceContext), PlatformError> {
    let flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    for driver in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
        let mut device: Option<ID3D11Device> = None;
        let mut context: Option<ID3D11DeviceContext> = None;
        let res = unsafe {
            D3D11CreateDevice(
                None::<&IDXGIAdapter>,
                driver,
                HMODULE::default(),
                flags,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
        };
        if res.is_ok()
            && let (Some(d), Some(c)) = (device, context)
        {
            return Ok((d, c));
        }
    }
    Err(PlatformError::CaptureFailed(
        "创建 D3D11 设备失败（Hardware 与 WARP 均不可用）".to_string(),
    ))
}

/// Primary Windows [`FrameSource`] based on `Windows.Graphics.Capture` + D3D11 staging texture.
#[derive(Default)]
pub struct WgcFrameSource {
    session: Option<WgcSession>,
    stop: Option<Arc<AtomicBool>>,
}

impl WgcFrameSource {
    pub fn new() -> Self {
        Self {
            session: None,
            stop: None,
        }
    }
}

impl FrameSource for WgcFrameSource {
    fn backend_id(&self) -> &'static str {
        "windows-wgc"
    }

    fn display_name(&self) -> &'static str {
        "Windows.Graphics.Capture (WGC)"
    }

    fn open(&mut self, native_id: &str) -> Result<(), PlatformError> {
        self.close();
        let hwnd = parse_hwnd(native_id)?;
        let session = WgcSession::open(hwnd)?;
        self.session = Some(session);
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| PlatformError::WindowNotFound("WGC 尚未打开目标窗口".to_string()))?;
        session.grab(self.stop.as_deref())
    }

    fn close(&mut self) {
        self.session = None;
    }

    fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.stop = stop;
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// 2. Reusable GDI cache shared by PrintWindowFrameSource & BitBltFrameSource
// ═══════════════════════════════════════════════════════════════════════════════

#[derive(Default)]
struct GdiSurfaceCache {
    hdc_mem: isize,
    hbm: isize,
    width: u32,
    height: u32,
    bgra_buf: Vec<u8>,
}

impl Drop for GdiSurfaceCache {
    fn drop(&mut self) {
        self.release();
    }
}

impl GdiSurfaceCache {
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
        self.width = 0;
        self.height = 0;
    }

    fn ensure_resources(
        &mut self,
        hdc_window: HDC,
        width: u32,
        height: u32,
    ) -> Result<(HDC, HBITMAP), PlatformError> {
        if self.hdc_mem != 0 && self.hbm != 0 && self.width == width && self.height == height {
            return Ok((
                HDC(self.hdc_mem as *mut core::ffi::c_void),
                HBITMAP(self.hbm as *mut core::ffi::c_void),
            ));
        }
        self.release();
        unsafe {
            let hdc_mem = CreateCompatibleDC(Some(hdc_window));
            if hdc_mem.is_invalid() {
                return Err(PlatformError::CaptureFailed(
                    "CreateCompatibleDC 失败".to_string(),
                ));
            }
            let hbm = CreateCompatibleBitmap(hdc_window, width as i32, height as i32);
            if hbm.is_invalid() {
                let _ = DeleteDC(hdc_mem);
                return Err(PlatformError::CaptureFailed(
                    "CreateCompatibleBitmap 失败".to_string(),
                ));
            }
            self.hdc_mem = hdc_mem.0 as isize;
            self.hbm = hbm.0 as isize;
            self.width = width;
            self.height = height;
            let needed = (width as usize) * (height as usize) * 4;
            if self.bgra_buf.len() != needed {
                self.bgra_buf.resize(needed, 0);
            }
            Ok((hdc_mem, hbm))
        }
    }

    fn read_back_raw(
        &mut self,
        hdc_mem: HDC,
        hbm: HBITMAP,
        width: u32,
        height: u32,
    ) -> Result<RawFrame, PlatformError> {
        let needed = (width as usize) * (height as usize) * 4;
        if self.bgra_buf.len() != needed {
            self.bgra_buf.resize(needed, 0);
        }
        let mut bmi = BITMAPINFO {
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
        let lines = unsafe {
            GetDIBits(
                hdc_mem,
                hbm,
                0,
                height,
                Some(self.bgra_buf.as_mut_ptr().cast()),
                &mut bmi,
                DIB_RGB_COLORS,
            )
        };
        if lines == 0 {
            return Err(PlatformError::CaptureFailed("GetDIBits 失败".to_string()));
        }
        Ok(RawFrame {
            width,
            height,
            stride: width * 4,
            format: PixelFormat::Bgra8,
            bytes: self.bgra_buf.clone(),
            client_crop: None,
            buffer_to_game_scale: 1.0,
        })
    }
}

/// Automatic fallback [`FrameSource`] using `PrintWindow(..., PW_CLIENTONLY | PW_RENDERFULLCONTENT)`.
///
/// Reuses compatible DC, HBITMAP, and BGRA staging buffer across frames (rebuilding only on resize).
#[derive(Default)]
pub struct PrintWindowFrameSource {
    hwnd_raw: Option<isize>,
    cache: GdiSurfaceCache,
}

impl PrintWindowFrameSource {
    pub fn new() -> Self {
        Self::default()
    }
}

impl FrameSource for PrintWindowFrameSource {
    fn backend_id(&self) -> &'static str {
        "windows-printwindow"
    }

    fn display_name(&self) -> &'static str {
        "PrintWindow (GDI)"
    }

    fn open(&mut self, native_id: &str) -> Result<(), PlatformError> {
        let hwnd = parse_hwnd(native_id)?;
        self.hwnd_raw = Some(hwnd.0 as isize);
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        let raw_hwnd = self.hwnd_raw.ok_or_else(|| {
            PlatformError::WindowNotFound("PrintWindow 尚未打开目标窗口".to_string())
        })?;
        let hwnd = HWND(raw_hwnd as *mut core::ffi::c_void);
        let geo = query_client_rect_screen(hwnd)
            .ok_or_else(|| PlatformError::CaptureFailed("目标窗口句柄失效".to_string()))?;
        if !geo.visible || geo.width == 0 || geo.height == 0 {
            return Err(PlatformError::CaptureFailed(
                "目标窗口已最小化或不可见".to_string(),
            ));
        }

        unsafe {
            let hdc_window = GetDC(Some(hwnd));
            if hdc_window.is_invalid() {
                return Err(PlatformError::CaptureFailed("GetDC 失败".to_string()));
            }
            let res = (|| {
                let (hdc_mem, hbm) = self
                    .cache
                    .ensure_resources(hdc_window, geo.width, geo.height)?;
                let old_obj = SelectObject(hdc_mem, hbm.into());
                let printed = PrintWindow(
                    hwnd,
                    hdc_mem,
                    PRINT_WINDOW_FLAGS(PW_CLIENTONLY | PW_RENDERFULLCONTENT),
                )
                .as_bool();
                SelectObject(hdc_mem, old_obj);
                if !printed {
                    return Err(PlatformError::CaptureFailed(
                        "PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT) 失败".to_string(),
                    ));
                }
                self.cache
                    .read_back_raw(hdc_mem, hbm, geo.width, geo.height)
            })();
            let _ = ReleaseDC(Some(hwnd), hdc_window);
            res
        }
    }

    fn close(&mut self) {
        self.hwnd_raw = None;
        self.cache.release();
    }
}

/// Last-resort fallback [`FrameSource`] using `BitBlt(SRCCOPY)` with reusable GDI DC/Bitmap.
#[derive(Default)]
pub struct BitBltFrameSource {
    hwnd_raw: Option<isize>,
    cache: GdiSurfaceCache,
}

impl BitBltFrameSource {
    pub fn new() -> Self {
        Self::default()
    }
}

impl FrameSource for BitBltFrameSource {
    fn backend_id(&self) -> &'static str {
        "windows-bitblt"
    }

    fn display_name(&self) -> &'static str {
        "BitBlt (GDI)"
    }

    fn open(&mut self, native_id: &str) -> Result<(), PlatformError> {
        let hwnd = parse_hwnd(native_id)?;
        self.hwnd_raw = Some(hwnd.0 as isize);
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        let raw_hwnd = self
            .hwnd_raw
            .ok_or_else(|| PlatformError::WindowNotFound("BitBlt 尚未打开目标窗口".to_string()))?;
        let hwnd = HWND(raw_hwnd as *mut core::ffi::c_void);
        let geo = query_client_rect_screen(hwnd)
            .ok_or_else(|| PlatformError::CaptureFailed("目标窗口句柄失效".to_string()))?;
        if !geo.visible || geo.width == 0 || geo.height == 0 {
            return Err(PlatformError::CaptureFailed(
                "目标窗口已最小化或不可见".to_string(),
            ));
        }

        unsafe {
            let hdc_window = GetDC(Some(hwnd));
            if hdc_window.is_invalid() {
                return Err(PlatformError::CaptureFailed("GetDC 失败".to_string()));
            }
            let res = (|| {
                let (hdc_mem, hbm) = self
                    .cache
                    .ensure_resources(hdc_window, geo.width, geo.height)?;
                let old_obj = SelectObject(hdc_mem, hbm.into());
                let blt_res = BitBlt(
                    hdc_mem,
                    0,
                    0,
                    geo.width as i32,
                    geo.height as i32,
                    Some(hdc_window),
                    0,
                    0,
                    SRCCOPY,
                );
                SelectObject(hdc_mem, old_obj);
                if let Err(e) = blt_res {
                    return Err(PlatformError::CaptureFailed(format!("BitBlt 失败: {e}")));
                }
                self.cache
                    .read_back_raw(hdc_mem, hbm, geo.width, geo.height)
            })();
            let _ = ReleaseDC(Some(hwnd), hdc_window);
            res
        }
    }

    fn close(&mut self) {
        self.hwnd_raw = None;
        self.cache.release();
    }
}
