//! Strictly read-only Windows [`FrameSource`] implementations:
//! 1. [`WgcFrameSource`]: Windows.Graphics.Capture + D3D11 staging texture + DWM client crop
//! 2. [`PrintWindowFrameSource`]: `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)` with cached GDI resources
//! 3. [`BitBltFrameSource`]: `BitBlt(SRCCOPY)` with cached GDI resources

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use windows::Foundation::TypedEventHandler;
use windows::Graphics::Capture::{
    Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::{E_ACCESSDENIED, HMODULE, HWND};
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
use windows::core::{IInspectable, Interface};

use crate::PlatformError;
use crate::pipeline::{
    WgcStaleFrameDecision, evaluate_wgc_stale_frame, resolve_windows_client_crop,
};
use crate::primitives::{FrameSource, PixelFormat, RawFrame};
use crate::windows::inspector::{
    parse_hwnd, query_client_rect_screen, query_extended_frame_bounds, query_window_rect,
};

const PW_CLIENTONLY: u32 = 0x0000_0001;
const PW_RENDERFULLCONTENT: u32 = 0x0000_0002;
const WGC_FIRST_FRAME_TIMEOUT: Duration = Duration::from_millis(500);
const WGC_STEADY_FRAME_WAIT: Duration = Duration::from_millis(16);
const WGC_WAIT_SLICE: Duration = Duration::from_millis(25);
const WGC_RESIZE_STALE_TIMEOUT: Duration = Duration::from_secs(2);
const WGC_FOREGROUND_STALE_TIMEOUT: Duration = Duration::from_secs(8);

// ═══════════════════════════════════════════════════════════════════════════════
// 1. Primary: Windows.Graphics.Capture (WGC) + D3D11 staging texture
// ═══════════════════════════════════════════════════════════════════════════════

struct WgcSharedState {
    latest_frame: Mutex<Option<Direct3D11CaptureFrame>>,
    closed: AtomicBool,
    cvar: Condvar,
}

impl WgcSharedState {
    fn new() -> Self {
        Self {
            latest_frame: Mutex::new(None),
            closed: AtomicBool::new(false),
            cvar: Condvar::new(),
        }
    }

    fn take_latest_frame(&self) -> Option<Direct3D11CaptureFrame> {
        self.latest_frame
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

#[derive(Debug, Clone, Copy)]
struct WgcLastFrameMeta {
    width: u32,
    height: u32,
    stride: u32,
    client_size: (u32, u32),
}

enum WgcGrabError {
    /// Unrecoverable on this tick (cancelled, minimized, invalid handle, first-frame timeout, permission denied).
    Fatal(PlatformError),
    /// Session appears wedged or GPU device was lost; `WgcFrameSource` should attempt one clean in-place reopen.
    NeedsRebuild(PlatformError),
}

struct WgcSession {
    hwnd_raw: isize,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    winrt_device: IDirect3DDevice,
    item: GraphicsCaptureItem,
    frame_pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    frame_arrived_token: i64,
    closed_token: i64,
    shared: Arc<WgcSharedState>,
    pool_size: SizeInt32,
    staging: Option<(u32, u32, ID3D11Texture2D)>,
    cpu_buf: Vec<u8>,
    last_frame_meta: Option<WgcLastFrameMeta>,
    last_new_frame_at: Instant,
}

// SAFETY: `WgcSession` is exclusively owned by a single capture thread at a time;
// the underlying D3D11 device is free-threaded and `frame_pool` is created with
// `CreateFreeThreaded` on an MTA-initialized WinRT apartment.
unsafe impl Send for WgcSession {}

impl Drop for WgcSession {
    fn drop(&mut self) {
        let _ = self.frame_pool.RemoveFrameArrived(self.frame_arrived_token);
        let _ = self.item.RemoveClosed(self.closed_token);
        if let Some(frame) = self.shared.take_latest_frame() {
            let _ = frame.Close();
        }
        let _ = self.session.Close();
        let _ = self.frame_pool.Close();
    }
}

impl WgcSession {
    fn open(hwnd: HWND) -> Result<Self, PlatformError> {
        unsafe {
            // Initialize WinRT MTA before touching any WinRT factory (including `IsSupported()`).
            // Ignore RPC_E_CHANGED_MODE / S_FALSE if COM/WinRT was already initialized on this thread.
            let _ = RoInitialize(RO_INIT_MULTITHREADED);
        }

        match GraphicsCaptureSession::IsSupported() {
            Ok(true) => {}
            Ok(false) => {
                return Err(PlatformError::Unsupported(
                    "当前 Windows 版本不支持 Windows.Graphics.Capture".to_string(),
                ));
            }
            Err(e) => {
                return Err(PlatformError::CaptureFailed(format!(
                    "检测 Windows.Graphics.Capture 支持状态失败: {e}"
                )));
            }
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
                if e.code() == E_ACCESSDENIED {
                    PlatformError::PermissionDenied(
                        "检测到游戏窗口以管理员权限运行，WGC 无法跨权限抓取；请以管理员身份运行本助手，或改用普通权限启动游戏/卫月".to_string(),
                    )
                } else {
                    PlatformError::CaptureFailed(format!("WGC CreateForWindow 失败: {e}"))
                }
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

        let shared = Arc::new(WgcSharedState::new());

        // Drain the free-threaded pool immediately on every FrameArrived into a single latest-frame
        // slot so the 2-buffer pool never stalls on stale frames while the worker sleeps.
        let shared_arrived = Arc::clone(&shared);
        let frame_arrived_handler =
            TypedEventHandler::<Direct3D11CaptureFramePool, IInspectable>::new(
                move |sender, _args| {
                    if let Some(pool) = sender.as_ref() {
                        let mut newest: Option<Direct3D11CaptureFrame> = None;
                        while let Ok(frame) = pool.TryGetNextFrame() {
                            if let Some(prev) = newest.replace(frame) {
                                let _ = prev.Close();
                            }
                        }
                        if let Some(frame) = newest {
                            let displaced = {
                                let mut slot = shared_arrived
                                    .latest_frame
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                let prev = slot.replace(frame);
                                shared_arrived.cvar.notify_all();
                                prev
                            };
                            if let Some(prev) = displaced {
                                let _ = prev.Close();
                            }
                        }
                    }
                    Ok(())
                },
            );
        let frame_arrived_token = frame_pool
            .FrameArrived(&frame_arrived_handler)
            .map_err(|e| {
                let _ = frame_pool.Close();
                PlatformError::CaptureFailed(format!("注册 WGC FrameArrived 失败: {e}"))
            })?;

        let shared_closed = Arc::clone(&shared);
        let closed_handler =
            TypedEventHandler::<GraphicsCaptureItem, IInspectable>::new(move |_sender, _args| {
                let _guard = shared_closed
                    .latest_frame
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                shared_closed.closed.store(true, Ordering::Release);
                shared_closed.cvar.notify_all();
                Ok(())
            });
        let closed_token = item.Closed(&closed_handler).map_err(|e| {
            let _ = frame_pool.RemoveFrameArrived(frame_arrived_token);
            let _ = frame_pool.Close();
            PlatformError::CaptureFailed(format!("注册 WGC Closed 事件失败: {e}"))
        })?;

        let session = frame_pool.CreateCaptureSession(&item).map_err(|e| {
            let _ = frame_pool.RemoveFrameArrived(frame_arrived_token);
            let _ = item.RemoveClosed(closed_token);
            let _ = frame_pool.Close();
            PlatformError::CaptureFailed(format!("创建 WGC CaptureSession 失败: {e}"))
        })?;
        let _ = session.SetIsCursorCaptureEnabled(false);
        // Disable the yellow capture border when supported (Win10 2104+ / Win11).
        let _ = session.SetIsBorderRequired(false);
        session.StartCapture().map_err(|e| {
            let _ = frame_pool.RemoveFrameArrived(frame_arrived_token);
            let _ = item.RemoveClosed(closed_token);
            let _ = session.Close();
            let _ = frame_pool.Close();
            PlatformError::CaptureFailed(format!("启动 WGC StartCapture 失败: {e}"))
        })?;

        Ok(Self {
            hwnd_raw: hwnd.0 as isize,
            device,
            context,
            winrt_device,
            item,
            frame_pool,
            session,
            frame_arrived_token,
            closed_token,
            shared,
            pool_size: item_size,
            staging: None,
            cpu_buf: Vec::new(),
            last_frame_meta: None,
            last_new_frame_at: Instant::now(),
        })
    }

    fn wait_for_latest_frame(
        &self,
        timeout: Duration,
        stop: Option<&AtomicBool>,
    ) -> Result<Option<Direct3D11CaptureFrame>, WgcGrabError> {
        let deadline = Instant::now() + timeout;
        let mut slot = self
            .shared
            .latest_frame
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(frame) = slot.take() {
                return Ok(Some(frame));
            }
            if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                return Err(WgcGrabError::Fatal(PlatformError::CaptureFailed(
                    "WGC 抓帧已取消".to_string(),
                )));
            }
            if self.shared.closed.load(Ordering::Acquire) {
                return Err(WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(
                    "WGC 捕获会话已关闭".to_string(),
                )));
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Ok(None);
            };
            if remaining.is_zero() {
                return Ok(None);
            }
            let slice = remaining.min(WGC_WAIT_SLICE);
            let (next_slot, _) = self
                .shared
                .cvar
                .wait_timeout(slot, slice)
                .unwrap_or_else(|e| e.into_inner());
            slot = next_slot;
        }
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

    fn resolve_client_crop(
        hwnd: HWND,
        frame_size: (u32, u32),
        client_geo: crate::TargetWindowGeometry,
    ) -> Option<crate::primitives::CropRect> {
        let dwm_bounds =
            query_extended_frame_bounds(hwnd).map(|r| (r.left, r.top, r.right, r.bottom));
        let win_rect = query_window_rect(hwnd).map(|r| (r.left, r.top, r.right, r.bottom));
        resolve_windows_client_crop(
            frame_size,
            dwm_bounds,
            win_rect,
            (client_geo.x, client_geo.y),
            (client_geo.width, client_geo.height),
        )
    }

    fn grab(&mut self, stop: Option<&AtomicBool>) -> Result<RawFrame, WgcGrabError> {
        if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
            return Err(WgcGrabError::Fatal(PlatformError::CaptureFailed(
                "WGC 抓帧已取消".to_string(),
            )));
        }
        let hwnd = HWND(self.hwnd_raw as *mut core::ffi::c_void);
        let client_geo = query_client_rect_screen(hwnd).ok_or_else(|| {
            WgcGrabError::Fatal(PlatformError::CaptureFailed(
                "目标窗口句柄已失效".to_string(),
            ))
        })?;
        if !client_geo.visible || client_geo.width == 0 || client_geo.height == 0 {
            return Err(WgcGrabError::Fatal(PlatformError::CaptureFailed(
                "目标窗口已最小化或不可见".to_string(),
            )));
        }
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(
                "WGC 捕获会话已关闭".to_string(),
            )));
        }

        let wait_timeout = if self.last_frame_meta.is_some() {
            WGC_STEADY_FRAME_WAIT
        } else {
            WGC_FIRST_FRAME_TIMEOUT
        };

        let maybe_frame = self.wait_for_latest_frame(wait_timeout, stop)?;
        let Some(frame) = maybe_frame else {
            // Static/unchanged window while WGC session is still alive: verify D3D11 device health
            // and guard against silent `FrameArrived` stalls before reusing the cached frame.
            if let Some(meta) = self.last_frame_meta
                && self.cpu_buf.len() == (meta.stride as usize).saturating_mul(meta.height as usize)
            {
                if let Err(removed) = unsafe { self.device.GetDeviceRemovedReason() } {
                    return Err(WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(
                        format!("WGC D3D11 设备已丢失，需重建会话: {removed}"),
                    )));
                }
                let client_size_changed = (client_geo.width, client_geo.height) != meta.client_size;
                let item_size_changed = self
                    .item
                    .Size()
                    .ok()
                    .is_some_and(|sz| sz.Width > 0 && sz.Height > 0 && sz != self.pool_size);
                if let WgcStaleFrameDecision::RebuildSession(reason) = evaluate_wgc_stale_frame(
                    self.last_new_frame_at.elapsed(),
                    client_size_changed,
                    item_size_changed,
                    client_geo.is_foreground,
                    WGC_RESIZE_STALE_TIMEOUT,
                    WGC_FOREGROUND_STALE_TIMEOUT,
                ) {
                    return Err(WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(
                        reason.to_string(),
                    )));
                }
                let client_crop =
                    Self::resolve_client_crop(hwnd, (meta.width, meta.height), client_geo);
                return Ok(RawFrame {
                    width: meta.width,
                    height: meta.height,
                    stride: meta.stride,
                    format: PixelFormat::Bgra8,
                    bytes: self.cpu_buf.clone(),
                    client_crop,
                    buffer_to_game_scale: 1.0,
                });
            }
            return Err(WgcGrabError::Fatal(PlatformError::CaptureFailed(
                "WGC 首帧等待超时（未收到窗口画面帧）".to_string(),
            )));
        };

        let content_size = frame.ContentSize().unwrap_or(self.pool_size);
        if content_size.Width > 0 && content_size.Height > 0 && content_size != self.pool_size {
            if let Err(e) = self.frame_pool.Recreate(
                &self.winrt_device,
                DirectXPixelFormat::B8G8R8A8UIntNormalized,
                2,
                content_size,
            ) {
                let _ = frame.Close();
                return Err(WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(
                    format!("WGC FramePool Recreate 失败: {e}"),
                )));
            }
            self.pool_size = content_size;
        }

        let surface = frame.Surface().map_err(|e| {
            WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(format!(
                "读取 WGC Surface 失败: {e}"
            )))
        })?;
        let access: IDirect3DDxgiInterfaceAccess = surface.cast().map_err(|e| {
            WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(format!(
                "转换 IDirect3DDxgiInterfaceAccess 失败: {e}"
            )))
        })?;
        let src_tex: ID3D11Texture2D = unsafe {
            access.GetInterface().map_err(|e| {
                WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(format!(
                    "从 WGC Surface 提取 ID3D11Texture2D 失败: {e}"
                )))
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

        let staging = self
            .ensure_staging_texture(&src_desc)
            .map_err(WgcGrabError::NeedsRebuild)?;
        let row_bytes = (width as usize) * 4;
        let needed = row_bytes.saturating_mul(height as usize);
        if self.cpu_buf.len() != needed {
            self.cpu_buf.resize(needed, 0);
        }

        unsafe {
            self.context.CopyResource(&staging, &src_tex);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            if let Err(e) = self
                .context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            {
                let _ = frame.Close();
                let removed = self.device.GetDeviceRemovedReason();
                return Err(WgcGrabError::NeedsRebuild(PlatformError::CaptureFailed(
                    format!("D3D11 staging texture Map 失败: {e} (device_reason={removed:?})"),
                )));
            }

            if !mapped.pData.is_null() {
                let src_pitch = mapped.RowPitch as usize;
                let src_base = mapped.pData.cast::<u8>();
                for y in 0..(height as usize) {
                    let src_row =
                        std::slice::from_raw_parts(src_base.add(y * src_pitch), row_bytes);
                    let dst_off = y * row_bytes;
                    self.cpu_buf[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
                }
            }
            self.context.Unmap(&staging, 0);
        }
        let _ = frame.Close();

        let stride = width * 4;
        self.last_new_frame_at = Instant::now();
        self.last_frame_meta = Some(WgcLastFrameMeta {
            width,
            height,
            stride,
            client_size: (client_geo.width, client_geo.height),
        });
        let client_crop = Self::resolve_client_crop(hwnd, (width, height), client_geo);

        Ok(RawFrame {
            width,
            height,
            stride,
            format: PixelFormat::Bgra8,
            bytes: self.cpu_buf.clone(),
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
    hwnd_raw: Option<isize>,
    session: Option<WgcSession>,
    stop: Option<Arc<AtomicBool>>,
}

impl WgcFrameSource {
    pub fn new() -> Self {
        Self {
            hwnd_raw: None,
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
        self.hwnd_raw = Some(hwnd.0 as isize);
        self.session = Some(session);
        Ok(())
    }

    fn grab(&mut self) -> Result<RawFrame, PlatformError> {
        let Some(hwnd_raw) = self.hwnd_raw else {
            return Err(PlatformError::WindowNotFound(
                "WGC 尚未打开目标窗口".to_string(),
            ));
        };
        let first_err = match self.session.as_mut() {
            Some(session) => match session.grab(self.stop.as_deref()) {
                Ok(frame) => return Ok(frame),
                Err(WgcGrabError::Fatal(err)) => return Err(err),
                Err(WgcGrabError::NeedsRebuild(err)) => err,
            },
            None => {
                return Err(PlatformError::WindowNotFound(
                    "WGC 尚未打开目标窗口".to_string(),
                ));
            }
        };

        if self
            .stop
            .as_deref()
            .is_some_and(|s| s.load(Ordering::Relaxed))
        {
            self.session = None;
            return Err(first_err);
        }

        tracing::warn!(
            reason = %first_err,
            "wgc session became unhealthy or stalled; rebuilding session in place"
        );
        self.session = None;
        let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
        let mut rebuilt = WgcSession::open(hwnd)?;
        match rebuilt.grab(self.stop.as_deref()) {
            Ok(frame) => {
                self.session = Some(rebuilt);
                Ok(frame)
            }
            Err(WgcGrabError::Fatal(err) | WgcGrabError::NeedsRebuild(err)) => Err(err),
        }
    }

    fn close(&mut self) {
        self.session = None;
        self.hwnd_raw = None;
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
