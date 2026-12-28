use std::fs::File;
use std::io;
use std::os::fd::{AsFd, AsRawFd, RawFd};
use std::os::raw::{c_int, c_short, c_ulong};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use image::RgbaImage;
use memmap2::Mmap;
use wayland_client::backend::WaylandError;
use wayland_client::protocol::{
    wl_buffer, wl_callback, wl_output, wl_registry, wl_shm, wl_shm_pool,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::{
    ext_foreign_toplevel_handle_v1, ext_foreign_toplevel_list_v1,
};
use wayland_protocols::ext::image_capture_source::v1::client::{
    ext_foreign_toplevel_image_capture_source_manager_v1, ext_image_capture_source_v1,
};
use wayland_protocols::ext::image_copy_capture::v1::client::{
    ext_image_copy_capture_frame_v1, ext_image_copy_capture_manager_v1,
    ext_image_copy_capture_session_v1,
};
use wayland_protocols_hyprland::toplevel_export::v1::client::{
    hyprland_toplevel_export_frame_v1, hyprland_toplevel_export_manager_v1,
};
use wayland_protocols_hyprland::toplevel_mapping::v1::client::{
    hyprland_toplevel_mapping_manager_v1, hyprland_toplevel_window_mapping_handle_v1,
};
use wayland_protocols_wlr::foreign_toplevel::v1::client::{
    zwlr_foreign_toplevel_handle_v1, zwlr_foreign_toplevel_manager_v1,
};

const POLL_SLICE: Duration = Duration::from_millis(50);
const SETUP_TIMEOUT: Duration = Duration::from_secs(3);
const FRAME_TIMEOUT: Duration = Duration::from_secs(5);

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

const POLLIN: c_short = 0x0001;
const POLLERR: c_short = 0x0008;
const POLLHUP: c_short = 0x0010;
const POLLNVAL: c_short = 0x0020;

unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
}

fn is_stopped(stop: Option<&AtomicBool>) -> bool {
    stop.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn poll_readable(fd: RawFd, timeout_ms: c_int) -> io::Result<bool> {
    let mut pfd = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: `pfd` is a valid single-element `PollFd` for the duration of the syscall.
    let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
    if rc < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(err);
    }
    if rc == 0 {
        return Ok(false);
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0 {
        return Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            format!("wayland fd poll error (revents=0x{:x})", pfd.revents),
        ));
    }
    Ok(true)
}

/// Non-blockingly drain any already-buffered or immediately readable Wayland events.
fn drain_pending_nonblocking<S>(
    conn: &Connection,
    queue: &mut EventQueue<S>,
    state: &mut S,
) -> Result<()> {
    queue
        .dispatch_pending(state)
        .context("failed to dispatch pending Wayland events")?;
    let _ = conn.flush();
    if let Some(guard) = queue.prepare_read() {
        let fd = guard.connection_fd().as_raw_fd();
        match poll_readable(fd, 0) {
            Ok(true) => match guard.read() {
                Ok(_) => {}
                Err(WaylandError::Io(ref e)) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(err) => return Err(err).context("failed to read Wayland events"),
            },
            Ok(false) => drop(guard),
            Err(err) => {
                drop(guard);
                return Err(err).context("failed to poll Wayland socket");
            }
        }
        queue
            .dispatch_pending(state)
            .context("failed to dispatch read Wayland events")?;
    }
    Ok(())
}

/// Interruptible Wayland event wait using `poll(fd, <=50ms)` + `prepare_read()` + deadline + `stop`.
///
/// Guarantees that a silent compositor or hidden window can NEVER wedge the caller past
/// `deadline` or past a 50ms cancellation slice when `stop` becomes `true`.
fn dispatch_until<S>(
    conn: &Connection,
    queue: &mut EventQueue<S>,
    state: &mut S,
    deadline: Instant,
    stop: Option<&AtomicBool>,
    timeout_msg: &str,
    mut done: impl FnMut(&S) -> bool,
) -> Result<()> {
    queue
        .dispatch_pending(state)
        .context("failed to dispatch pending Wayland events")?;
    if done(state) {
        return Ok(());
    }

    loop {
        if is_stopped(stop) {
            bail!("Wayland capture cancelled");
        }
        let now = Instant::now();
        if now >= deadline {
            bail!("{timeout_msg}");
        }

        conn.flush().context("failed to flush Wayland connection")?;

        if let Some(guard) = queue.prepare_read() {
            let remaining = deadline.saturating_duration_since(now).min(POLL_SLICE);
            let timeout_ms = remaining.as_millis().clamp(1, c_int::MAX as u128) as c_int;
            let fd = guard.connection_fd().as_raw_fd();
            match poll_readable(fd, timeout_ms) {
                Ok(true) => match guard.read() {
                    Ok(_) => {}
                    Err(WaylandError::Io(ref e)) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(err) => return Err(err).context("failed to read Wayland events"),
                },
                Ok(false) => {
                    drop(guard);
                    continue;
                }
                Err(err) => {
                    drop(guard);
                    return Err(err).context("Wayland socket poll failed");
                }
            }
        }

        queue
            .dispatch_pending(state)
            .context("failed to dispatch Wayland events")?;
        if done(state) {
            return Ok(());
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureBackend {
    /// Prefer standard `ext_image_copy_capture_v1` (exact 64-bit address via
    /// `hyprland_toplevel_mapping_v1`), falling back to `hyprland_toplevel_export_v1`.
    Auto,
    /// Standard `ext_foreign_toplevel_list_v1` + `ext_image_copy_capture_v1`.
    ExtImageCopyCapture,
    /// Hyprland-specific `hyprland_toplevel_export_v1`.
    HyprlandToplevelExport,
}

#[derive(Debug, Clone)]
pub struct CaptureMetadata {
    pub backend: CaptureBackend,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format_name: String,
    pub y_invert: bool,
    pub elapsed: Duration,
}

/// Supported 32-bit `wl_shm::Format` variants in order of preference.
const PREFERRED_SHM_FORMATS: &[wl_shm::Format] = &[
    wl_shm::Format::Argb8888,
    wl_shm::Format::Xrgb8888,
    wl_shm::Format::Abgr8888,
    wl_shm::Format::Xbgr8888,
    wl_shm::Format::Bgra8888,
    wl_shm::Format::Bgrx8888,
    wl_shm::Format::Rgba8888,
    wl_shm::Format::Rgbx8888,
    wl_shm::Format::Abgr2101010,
    wl_shm::Format::Xbgr2101010,
    wl_shm::Format::Argb2101010,
    wl_shm::Format::Xrgb2101010,
];

fn is_supported_shm_format(fmt: wl_shm::Format) -> bool {
    PREFERRED_SHM_FORMATS.contains(&fmt)
}

fn pick_preferred_format(available: &[wl_shm::Format]) -> Option<wl_shm::Format> {
    PREFERRED_SHM_FORMATS
        .iter()
        .find(|&&preferred| available.contains(&preferred))
        .copied()
}

fn create_shm_file(size: usize) -> Result<File> {
    let file = tempfile::tempfile_in("/dev/shm")
        .or_else(|_| tempfile::tempfile())
        .context("failed to create Wayland shm backing file")?;
    file.set_len(size as u64)
        .context("failed to resize Wayland shm backing file")?;
    Ok(file)
}

struct ReusableShmBuffer {
    _file: File,
    mmap: Mmap,
    pool: wl_shm_pool::WlShmPool,
    buffer: wl_buffer::WlBuffer,
    width: u32,
    height: u32,
    stride: u32,
    format: wl_shm::Format,
}

impl ReusableShmBuffer {
    fn create<S>(
        shm: &wl_shm::WlShm,
        qh: &QueueHandle<S>,
        width: u32,
        height: u32,
        stride: u32,
        format: wl_shm::Format,
    ) -> Result<Self>
    where
        S: Dispatch<wl_shm_pool::WlShmPool, ()> + Dispatch<wl_buffer::WlBuffer, ()> + 'static,
    {
        let size = (stride as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| anyhow!("buffer size overflow"))?;
        let size_i32 = i32::try_from(size).map_err(|_| anyhow!("buffer size exceeds i32"))?;

        let file = create_shm_file(size)?;
        // SAFETY: `file` is a private unlinked shm backing file owned exclusively by this
        // capturer; we only read from `mmap` after the compositor emits `ready` over the socket.
        let mmap = unsafe { Mmap::map(&file).context("failed to mmap Wayland shm frame")? };
        let pool = shm.create_pool(file.as_fd(), size_i32, qh, ());
        let buffer = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            stride as i32,
            format,
            qh,
            (),
        );
        Ok(Self {
            _file: file,
            mmap,
            pool,
            buffer,
            width,
            height,
            stride,
            format,
        })
    }

    fn matches(&self, width: u32, height: u32, stride: u32, format: wl_shm::Format) -> bool {
        self.width == width
            && self.height == height
            && self.stride == stride
            && self.format == format
    }
}

impl Drop for ReusableShmBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
        self.pool.destroy();
    }
}

/// Decode raw `wl_shm` pixel bytes into a reusable `out` RGBA8 buffer (resizing only when needed).
pub fn decode_shm_frame_into(
    data: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    format: wl_shm::Format,
    y_invert: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(width > 0 && height > 0, "empty frame dimensions");
    let min_stride = width
        .checked_mul(4)
        .ok_or_else(|| anyhow!("frame width overflow"))?;
    ensure!(
        stride >= min_stride,
        "invalid stride {stride} < width*4 ({min_stride})"
    );
    let required_bytes = (stride as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| anyhow!("frame size overflow"))?;
    ensure!(
        data.len() >= required_bytes,
        "shm buffer too small: {} < {}",
        data.len(),
        required_bytes
    );

    let out_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| anyhow!("output RGBA buffer size overflow"))?;
    if out.len() != out_len {
        out.resize(out_len, 0);
    }

    let stride_usize = stride as usize;
    let width_usize = width as usize;

    for dst_y in 0..(height as usize) {
        let src_y = if y_invert {
            (height as usize - 1) - dst_y
        } else {
            dst_y
        };
        let src_row = &data[src_y * stride_usize..src_y * stride_usize + width_usize * 4];
        let dst_row = &mut out[dst_y * width_usize * 4..(dst_y + 1) * width_usize * 4];

        match format {
            // Little-endian 0xAARRGGBB -> memory [B, G, R, A]
            wl_shm::Format::Argb8888 => {
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = src[3];
                }
            }
            // Little-endian 0xXXRRGGBB -> memory [B, G, R, X]
            wl_shm::Format::Xrgb8888 => {
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = 255;
                }
            }
            // Little-endian 0xAABBGGRR -> memory [R, G, B, A]
            wl_shm::Format::Abgr8888 => {
                dst_row.copy_from_slice(src_row);
            }
            // Little-endian 0xXXBBGGRR -> memory [R, G, B, X]
            wl_shm::Format::Xbgr8888 => {
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            // Little-endian 0xBBGGRRAA -> memory [A, R, G, B]
            wl_shm::Format::Bgra8888 => {
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    dst[0] = src[1];
                    dst[1] = src[2];
                    dst[2] = src[3];
                    dst[3] = src[0];
                }
            }
            // Little-endian 0xBBGGRRXX -> memory [X, R, G, B]
            wl_shm::Format::Bgrx8888 => {
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    dst[0] = src[1];
                    dst[1] = src[2];
                    dst[2] = src[3];
                    dst[3] = 255;
                }
            }
            // Little-endian 0xRRGGBBAA -> memory [A, B, G, R]
            wl_shm::Format::Rgba8888 => {
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    dst[0] = src[3];
                    dst[1] = src[2];
                    dst[2] = src[1];
                    dst[3] = src[0];
                }
            }
            // Little-endian 0xRRGGBBXX -> memory [X, B, G, R]
            wl_shm::Format::Rgbx8888 => {
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    dst[0] = src[3];
                    dst[1] = src[2];
                    dst[2] = src[1];
                    dst[3] = 255;
                }
            }
            // 10-bit packed formats (2:10:10:10 little-endian)
            wl_shm::Format::Abgr2101010 | wl_shm::Format::Xbgr2101010 => {
                let opaque = format == wl_shm::Format::Xbgr2101010;
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    let px = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                    let r = ((px & 0x3ff) * 255 / 1023) as u8;
                    let g = (((px >> 10) & 0x3ff) * 255 / 1023) as u8;
                    let b = (((px >> 20) & 0x3ff) * 255 / 1023) as u8;
                    let a = if opaque {
                        255
                    } else {
                        (((px >> 30) & 0x3) * 85) as u8
                    };
                    dst[0] = r;
                    dst[1] = g;
                    dst[2] = b;
                    dst[3] = a;
                }
            }
            wl_shm::Format::Argb2101010 | wl_shm::Format::Xrgb2101010 => {
                let opaque = format == wl_shm::Format::Xrgb2101010;
                for (src, dst) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                {
                    let px = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                    let b = ((px & 0x3ff) * 255 / 1023) as u8;
                    let g = (((px >> 10) & 0x3ff) * 255 / 1023) as u8;
                    let r = (((px >> 20) & 0x3ff) * 255 / 1023) as u8;
                    let a = if opaque {
                        255
                    } else {
                        (((px >> 30) & 0x3) * 85) as u8
                    };
                    dst[0] = r;
                    dst[1] = g;
                    dst[2] = b;
                    dst[3] = a;
                }
            }
            other => bail!("unsupported wl_shm pixel format: {:?}", other),
        }
    }

    Ok(())
}

/// Decode raw `wl_shm` pixel bytes into an `RgbaImage`, handling pixel format byte order,
/// row stride padding, and optional vertical inversion (`y_invert`).
pub fn decode_shm_frame(
    data: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    format: wl_shm::Format,
    y_invert: bool,
) -> Result<RgbaImage> {
    let mut rgba = Vec::new();
    decode_shm_frame_into(data, width, height, stride, format, y_invert, &mut rgba)?;
    RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| anyhow!("failed to build RgbaImage from decoded frame"))
}

/// Capture a single background window frame without focusing or raising the window.
pub fn capture_window_frame(
    address_u64: u64,
    class_hint: &str,
    title_hint: &str,
    backend: CaptureBackend,
) -> Result<(RgbaImage, CaptureMetadata)> {
    let mut capturer = PersistentWaylandCapturer::new(backend);
    let mut rgba = Vec::new();
    let meta = capturer.grab_into(address_u64, class_hint, title_hint, None, &mut rgba)?;
    let img = RgbaImage::from_raw(meta.width, meta.height, rgba)
        .ok_or_else(|| anyhow!("failed to build RgbaImage from captured frame"))?;
    Ok((img, meta))
}

// ═══════════════════════════════════════════════════════════════════════════════
// Persistent Wayland capturer facade
// ═══════════════════════════════════════════════════════════════════════════════

enum ActivePersistentSession {
    Ext(Box<PersistentExtSession>),
    Hypr(Box<PersistentHyprExportSession>),
}

impl ActivePersistentSession {
    fn address_u64(&self) -> u64 {
        match self {
            Self::Ext(s) => s.address_u64,
            Self::Hypr(s) => s.address_u64,
        }
    }

    fn grab_into(
        &mut self,
        stop: Option<&AtomicBool>,
        out: &mut Vec<u8>,
    ) -> Result<CaptureMetadata> {
        match self {
            Self::Ext(s) => s.grab_into(stop, out),
            Self::Hypr(s) => s.grab_into(stop, out),
        }
    }
}

/// Persistent Wayland window capturer that reuses the Wayland `Connection`, capture
/// source/session, and `/dev/shm` `Mmap` across `grab_into()` calls.
///
/// Rebuilds only when the target window handle changes, `session_stopped` fires,
/// or a compositor/capture error occurs.
pub struct PersistentWaylandCapturer {
    backend: CaptureBackend,
    active: Option<ActivePersistentSession>,
}

impl PersistentWaylandCapturer {
    pub fn new(backend: CaptureBackend) -> Self {
        Self {
            backend,
            active: None,
        }
    }

    pub fn close(&mut self) {
        self.active = None;
    }

    fn connect_session(
        &self,
        address_u64: u64,
        class_hint: &str,
        title_hint: &str,
        stop: Option<&AtomicBool>,
    ) -> Result<ActivePersistentSession> {
        match self.backend {
            CaptureBackend::Auto => {
                match PersistentExtSession::connect(address_u64, class_hint, title_hint, stop) {
                    Ok(ext) => Ok(ActivePersistentSession::Ext(Box::new(ext))),
                    Err(ext_err) => {
                        if is_stopped(stop) {
                            return Err(ext_err);
                        }
                        tracing::debug!(
                            "ext_image_copy_capture_v1 connect failed ({ext_err:#}), falling back to hyprland_toplevel_export_v1"
                        );
                        let hypr = PersistentHyprExportSession::connect(
                            address_u64,
                            class_hint,
                            title_hint,
                            stop,
                        )
                        .with_context(|| {
                            format!(
                                "both ext_image_copy_capture_v1 ({ext_err}) and hyprland_toplevel_export_v1 failed"
                            )
                        })?;
                        Ok(ActivePersistentSession::Hypr(Box::new(hypr)))
                    }
                }
            }
            CaptureBackend::ExtImageCopyCapture => {
                let ext = PersistentExtSession::connect(address_u64, class_hint, title_hint, stop)?;
                Ok(ActivePersistentSession::Ext(Box::new(ext)))
            }
            CaptureBackend::HyprlandToplevelExport => {
                let hypr = PersistentHyprExportSession::connect(
                    address_u64,
                    class_hint,
                    title_hint,
                    stop,
                )?;
                Ok(ActivePersistentSession::Hypr(Box::new(hypr)))
            }
        }
    }

    /// Grab one frame into the caller-owned reusable RGBA8 buffer `out`.
    pub fn grab_into(
        &mut self,
        address_u64: u64,
        class_hint: &str,
        title_hint: &str,
        stop: Option<&AtomicBool>,
        out: &mut Vec<u8>,
    ) -> Result<CaptureMetadata> {
        if is_stopped(stop) {
            bail!("Wayland capture cancelled");
        }

        if self
            .active
            .as_ref()
            .is_some_and(|s| s.address_u64() != address_u64)
        {
            self.active = None;
        }

        if let Some(session) = self.active.as_mut() {
            match session.grab_into(stop, out) {
                Ok(meta) => return Ok(meta),
                Err(err) => {
                    self.active = None;
                    if is_stopped(stop) {
                        return Err(err);
                    }
                    tracing::debug!(
                        "persistent Wayland capture session error ({err:#}), rebuilding once"
                    );
                }
            }
        }

        let mut session = self.connect_session(address_u64, class_hint, title_hint, stop)?;
        match session.grab_into(stop, out) {
            Ok(meta) => {
                self.active = Some(session);
                Ok(meta)
            }
            Err(err) => Err(err),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Backend 1: Standard `ext_foreign_toplevel_list_v1` + `ext_image_copy_capture_v1`
//            with exact 64-bit address matching via `hyprland_toplevel_mapping_v1`
// ═══════════════════════════════════════════════════════════════════════════════

struct ExtToplevelEntry {
    handle: ext_foreign_toplevel_handle_v1::ExtForeignToplevelHandleV1,
    app_id: String,
    title: String,
    window_address: Option<u64>,
}

#[derive(Default)]
struct ExtCaptureState {
    shm: Option<wl_shm::WlShm>,
    toplevel_list: Option<ext_foreign_toplevel_list_v1::ExtForeignToplevelListV1>,
    source_mgr: Option<ext_foreign_toplevel_image_capture_source_manager_v1::ExtForeignToplevelImageCaptureSourceManagerV1>,
    capture_mgr: Option<ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1>,
    mapping_mgr: Option<hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1>,
    toplevels: Vec<ExtToplevelEntry>,
    sync_done: bool,

    // Session constraints
    buffer_size: Option<(u32, u32)>,
    shm_formats: Vec<wl_shm::Format>,
    pending_shm_formats: Vec<wl_shm::Format>,
    constraints_done: bool,
    constraints_generation: u64,
    session_stopped: bool,

    // Frame completion
    transform: Option<wl_output::Transform>,
    frame_ready: bool,
    frame_failed: Option<String>,
    frame_failed_constraints: bool,
}

impl Dispatch<wl_callback::WlCallback, ()> for ExtCaptureState {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            state.sync_done = true;
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for ExtCaptureState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_shm" => {
                    state.shm =
                        Some(registry.bind::<wl_shm::WlShm, _, _>(name, version.min(1), qh, ()));
                }
                "ext_foreign_toplevel_list_v1" => {
                    state.toplevel_list = Some(
                        registry
                            .bind::<ext_foreign_toplevel_list_v1::ExtForeignToplevelListV1, _, _>(
                                name,
                                version.min(1),
                                qh,
                                (),
                            ),
                    );
                }
                "ext_foreign_toplevel_image_capture_source_manager_v1" => {
                    state.source_mgr = Some(
                        registry.bind::<ext_foreign_toplevel_image_capture_source_manager_v1::ExtForeignToplevelImageCaptureSourceManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ),
                    );
                }
                "ext_image_copy_capture_manager_v1" => {
                    state.capture_mgr = Some(
                        registry.bind::<ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ),
                    );
                }
                "hyprland_toplevel_mapping_manager_v1" => {
                    state.mapping_mgr = Some(
                        registry.bind::<hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ),
                    );
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_shm::WlShm, ()> for ExtCaptureState {
    fn event(
        _: &mut Self,
        _: &wl_shm::WlShm,
        _: wl_shm::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_shm_pool::WlShmPool, ()> for ExtCaptureState {
    fn event(
        _: &mut Self,
        _: &wl_shm_pool::WlShmPool,
        _: wl_shm_pool::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_buffer::WlBuffer, ()> for ExtCaptureState {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        _: wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<ext_foreign_toplevel_image_capture_source_manager_v1::ExtForeignToplevelImageCaptureSourceManagerV1, ()>
    for ExtCaptureState
{
    fn event(
        _: &mut Self,
        _: &ext_foreign_toplevel_image_capture_source_manager_v1::ExtForeignToplevelImageCaptureSourceManagerV1,
        _: ext_foreign_toplevel_image_capture_source_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<ext_image_capture_source_v1::ExtImageCaptureSourceV1, ()> for ExtCaptureState {
    fn event(
        _: &mut Self,
        _: &ext_image_capture_source_v1::ExtImageCaptureSourceV1,
        _: ext_image_capture_source_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1, ()>
    for ExtCaptureState
{
    fn event(
        _: &mut Self,
        _: &ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1,
        _: ext_image_copy_capture_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1, ()>
    for ExtCaptureState
{
    fn event(
        _: &mut Self,
        _: &hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1,
        _: hyprland_toplevel_mapping_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ext_foreign_toplevel_list_v1::ExtForeignToplevelListV1, ()> for ExtCaptureState {
    fn event(
        state: &mut Self,
        _: &ext_foreign_toplevel_list_v1::ExtForeignToplevelListV1,
        event: ext_foreign_toplevel_list_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let ext_foreign_toplevel_list_v1::Event::Toplevel { toplevel } = event {
            state.toplevels.push(ExtToplevelEntry {
                handle: toplevel,
                app_id: String::new(),
                title: String::new(),
                window_address: None,
            });
        }
    }

    wayland_client::event_created_child!(ExtCaptureState, ext_foreign_toplevel_list_v1::ExtForeignToplevelListV1, [
        ext_foreign_toplevel_list_v1::EVT_TOPLEVEL_OPCODE => (ext_foreign_toplevel_handle_v1::ExtForeignToplevelHandleV1, ()),
    ]);
}

impl Dispatch<ext_foreign_toplevel_handle_v1::ExtForeignToplevelHandleV1, ()> for ExtCaptureState {
    fn event(
        state: &mut Self,
        proxy: &ext_foreign_toplevel_handle_v1::ExtForeignToplevelHandleV1,
        event: ext_foreign_toplevel_handle_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(entry) = state
            .toplevels
            .iter_mut()
            .find(|e| e.handle.id() == proxy.id())
        {
            match event {
                ext_foreign_toplevel_handle_v1::Event::AppId { app_id } => entry.app_id = app_id,
                ext_foreign_toplevel_handle_v1::Event::Title { title } => entry.title = title,
                _ => {}
            }
        }
    }
}

impl
    Dispatch<
        hyprland_toplevel_window_mapping_handle_v1::HyprlandToplevelWindowMappingHandleV1,
        usize,
    > for ExtCaptureState
{
    fn event(
        state: &mut Self,
        _: &hyprland_toplevel_window_mapping_handle_v1::HyprlandToplevelWindowMappingHandleV1,
        event: hyprland_toplevel_window_mapping_handle_v1::Event,
        idx: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let hyprland_toplevel_window_mapping_handle_v1::Event::WindowAddress {
            address_hi,
            address,
        } = event
            && let Some(entry) = state.toplevels.get_mut(*idx)
        {
            entry.window_address = Some(((address_hi as u64) << 32) | (address as u64));
        }
    }
}

impl Dispatch<ext_image_copy_capture_session_v1::ExtImageCopyCaptureSessionV1, ()>
    for ExtCaptureState
{
    fn event(
        state: &mut Self,
        _: &ext_image_copy_capture_session_v1::ExtImageCopyCaptureSessionV1,
        event: ext_image_copy_capture_session_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            ext_image_copy_capture_session_v1::Event::BufferSize { width, height } => {
                state.buffer_size = Some((width, height));
            }
            ext_image_copy_capture_session_v1::Event::ShmFormat {
                format: WEnum::Value(fmt),
            } => {
                state.pending_shm_formats.push(fmt);
            }
            ext_image_copy_capture_session_v1::Event::Done => {
                if !state.pending_shm_formats.is_empty() {
                    state.shm_formats = std::mem::take(&mut state.pending_shm_formats);
                }
                state.constraints_done = true;
                state.constraints_generation = state.constraints_generation.wrapping_add(1);
            }
            ext_image_copy_capture_session_v1::Event::Stopped => {
                state.session_stopped = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<ext_image_copy_capture_frame_v1::ExtImageCopyCaptureFrameV1, ()> for ExtCaptureState {
    fn event(
        state: &mut Self,
        _: &ext_image_copy_capture_frame_v1::ExtImageCopyCaptureFrameV1,
        event: ext_image_copy_capture_frame_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            ext_image_copy_capture_frame_v1::Event::Transform {
                transform: WEnum::Value(t),
            } => {
                state.transform = Some(t);
            }
            ext_image_copy_capture_frame_v1::Event::Ready => {
                state.frame_ready = true;
            }
            ext_image_copy_capture_frame_v1::Event::Failed { reason } => {
                state.frame_failed_constraints = matches!(
                    reason,
                    WEnum::Value(ext_image_copy_capture_frame_v1::FailureReason::BufferConstraints)
                );
                state.frame_failed = Some(format!("{reason:?}"));
            }
            _ => {}
        }
    }
}

fn ext_roundtrip(
    conn: &Connection,
    queue: &mut EventQueue<ExtCaptureState>,
    state: &mut ExtCaptureState,
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> Result<()> {
    let qh = queue.handle();
    state.sync_done = false;
    let _cb = conn.display().sync(&qh, ());
    dispatch_until(
        conn,
        queue,
        state,
        deadline,
        stop,
        "timed out during ext_image_copy_capture_v1 roundtrip",
        |s| s.sync_done,
    )
}

struct PersistentExtSession {
    address_u64: u64,
    conn: Connection,
    queue: EventQueue<ExtCaptureState>,
    state: ExtCaptureState,
    shm: wl_shm::WlShm,
    source: ext_image_capture_source_v1::ExtImageCaptureSourceV1,
    session: ext_image_copy_capture_session_v1::ExtImageCopyCaptureSessionV1,
    mapping_handles:
        Vec<hyprland_toplevel_window_mapping_handle_v1::HyprlandToplevelWindowMappingHandleV1>,
    shm_buf: Option<ReusableShmBuffer>,
}

impl Drop for PersistentExtSession {
    fn drop(&mut self) {
        self.shm_buf = None;
        self.session.destroy();
        self.source.destroy();
        for mh in self.mapping_handles.drain(..) {
            mh.destroy();
        }
        for entry in &self.state.toplevels {
            entry.handle.destroy();
        }
        if let Some(ref list) = self.state.toplevel_list {
            list.stop();
            list.destroy();
        }
        let _ = self.conn.flush();
    }
}

impl PersistentExtSession {
    fn connect(
        address_u64: u64,
        class_hint: &str,
        title_hint: &str,
        stop: Option<&AtomicBool>,
    ) -> Result<Self> {
        let deadline = Instant::now() + SETUP_TIMEOUT;
        let conn = Connection::connect_to_env().context("failed to connect to Wayland display")?;
        let mut queue = conn.new_event_queue::<ExtCaptureState>();
        let qh = queue.handle();

        let display = conn.display();
        let _registry = display.get_registry(&qh, ());
        let mut state = ExtCaptureState::default();

        // Roundtrip 1: bind globals
        ext_roundtrip(&conn, &mut queue, &mut state, deadline, stop)?;
        // Roundtrip 2: receive initial foreign toplevel list and properties
        ext_roundtrip(&conn, &mut queue, &mut state, deadline, stop)?;

        let shm = state
            .shm
            .clone()
            .ok_or_else(|| anyhow!("Wayland compositor missing wl_shm"))?;
        let source_mgr = state.source_mgr.clone().ok_or_else(|| {
            anyhow!(
                "Wayland compositor missing ext_foreign_toplevel_image_capture_source_manager_v1"
            )
        })?;
        let capture_mgr = state.capture_mgr.clone().ok_or_else(|| {
            anyhow!("Wayland compositor missing ext_image_copy_capture_manager_v1")
        })?;

        // Resolve exact 64-bit Hyprland window addresses via hyprland_toplevel_mapping_v1 if available
        let mut mapping_handles = Vec::new();
        if let Some(ref mapping_mgr) = state.mapping_mgr {
            for (idx, entry) in state.toplevels.iter().enumerate() {
                mapping_handles.push(mapping_mgr.get_window_for_toplevel(&entry.handle, &qh, idx));
            }
            ext_roundtrip(&conn, &mut queue, &mut state, deadline, stop)?;
        }

        let matched_idx = state
            .toplevels
            .iter()
            .position(|t| t.window_address == Some(address_u64))
            .or_else(|| {
                if !class_hint.is_empty() {
                    state.toplevels.iter().position(|t| t.app_id == class_hint)
                } else {
                    None
                }
            })
            .or_else(|| {
                if !title_hint.is_empty() {
                    state.toplevels.iter().position(|t| t.title == title_hint)
                } else {
                    None
                }
            })
            .ok_or_else(|| {
                anyhow!(
                    "ext_foreign_toplevel_list_v1 did not report window 0x{address_u64:x} (class='{class_hint}', title='{title_hint}')"
                )
            })?;

        let toplevel = state.toplevels[matched_idx].handle.clone();
        let source = source_mgr.create_source(&toplevel, &qh, ());
        let session = capture_mgr.create_session(
            &source,
            ext_image_copy_capture_manager_v1::Options::empty(),
            &qh,
            (),
        );

        dispatch_until(
            &conn,
            &mut queue,
            &mut state,
            deadline,
            stop,
            "timed out waiting for ext_image_copy_capture buffer constraints",
            |s| s.constraints_done || s.session_stopped,
        )?;

        ensure!(
            !state.session_stopped,
            "ext_image_copy_capture session stopped before buffer constraints"
        );
        ensure!(
            state.constraints_done,
            "timed out waiting for ext_image_copy_capture buffer constraints"
        );

        Ok(Self {
            address_u64,
            conn,
            queue,
            state,
            shm,
            source,
            session,
            mapping_handles,
            shm_buf: None,
        })
    }

    fn ensure_shm_buffer(&mut self) -> Result<(u32, u32, u32, wl_shm::Format)> {
        let (width, height) = self
            .state
            .buffer_size
            .ok_or_else(|| anyhow!("compositor did not advertise buffer_size"))?;
        let format = pick_preferred_format(&self.state.shm_formats).ok_or_else(|| {
            anyhow!(
                "no supported wl_shm format advertised by ext_image_copy_capture_v1: {:?}",
                self.state.shm_formats
            )
        })?;
        let stride = width
            .checked_mul(4)
            .ok_or_else(|| anyhow!("buffer stride overflow"))?;

        let reuse = self
            .shm_buf
            .as_ref()
            .is_some_and(|b| b.matches(width, height, stride, format));
        if !reuse {
            self.shm_buf = None;
            let qh = self.queue.handle();
            self.shm_buf = Some(ReusableShmBuffer::create(
                &self.shm, &qh, width, height, stride, format,
            )?);
        }
        Ok((width, height, stride, format))
    }

    fn grab_into(
        &mut self,
        stop: Option<&AtomicBool>,
        out: &mut Vec<u8>,
    ) -> Result<CaptureMetadata> {
        let start = Instant::now();
        drain_pending_nonblocking(&self.conn, &mut self.queue, &mut self.state)?;
        ensure!(
            !self.state.session_stopped,
            "ext_image_copy_capture_v1 session stopped"
        );

        for attempt in 0..2 {
            let (width, height, stride, format) = self.ensure_shm_buffer()?;
            let prev_gen = self.state.constraints_generation;

            self.state.transform = None;
            self.state.frame_ready = false;
            self.state.frame_failed = None;
            self.state.frame_failed_constraints = false;

            let qh = self.queue.handle();
            let frame = self.session.create_frame(&qh, ());
            if let Some(ref shm_buf) = self.shm_buf {
                frame.attach_buffer(&shm_buf.buffer);
            }
            frame.damage_buffer(0, 0, width as i32, height as i32);
            frame.capture();

            let deadline = Instant::now() + FRAME_TIMEOUT;
            let wait_res = dispatch_until(
                &self.conn,
                &mut self.queue,
                &mut self.state,
                deadline,
                stop,
                "timed out waiting for ext_image_copy_capture_v1 frame ready",
                |s| s.frame_ready || s.frame_failed.is_some() || s.session_stopped,
            );
            frame.destroy();
            let _ = self.conn.flush();
            wait_res?;

            if self.state.frame_failed_constraints && attempt == 0 && !self.state.session_stopped {
                // Window resized mid-frame: wait briefly for updated constraints and retry once.
                let resize_deadline = Instant::now() + Duration::from_millis(500);
                let _ = dispatch_until(
                    &self.conn,
                    &mut self.queue,
                    &mut self.state,
                    resize_deadline,
                    stop,
                    "timed out waiting for updated ext_image_copy_capture constraints",
                    |s| s.constraints_generation != prev_gen || s.session_stopped,
                );
                if !self.state.session_stopped {
                    continue;
                }
            }

            if let Some(ref reason) = self.state.frame_failed {
                bail!("ext_image_copy_capture_v1 frame failed: {reason}");
            }
            ensure!(
                self.state.frame_ready,
                "ext_image_copy_capture_v1 session stopped before frame ready"
            );

            let y_invert = matches!(
                self.state.transform,
                Some(wl_output::Transform::Flipped | wl_output::Transform::Flipped180)
            );
            let shm_buf = self
                .shm_buf
                .as_ref()
                .ok_or_else(|| anyhow!("missing reusable shm buffer"))?;
            decode_shm_frame_into(&shm_buf.mmap, width, height, stride, format, y_invert, out)?;

            return Ok(CaptureMetadata {
                backend: CaptureBackend::ExtImageCopyCapture,
                width,
                height,
                stride,
                format_name: format!("{format:?}"),
                y_invert,
                elapsed: start.elapsed(),
            });
        }

        bail!("ext_image_copy_capture_v1 failed after buffer-constraints retry")
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Backend 2: `hyprland_toplevel_export_manager_v1` (+ optional wlr handle mapping)
// ═══════════════════════════════════════════════════════════════════════════════

struct WlrToplevelEntry {
    handle: zwlr_foreign_toplevel_handle_v1::ZwlrForeignToplevelHandleV1,
    app_id: String,
    title: String,
    window_address: Option<u64>,
}

#[derive(Default)]
struct HyprExportState {
    shm: Option<wl_shm::WlShm>,
    export_mgr: Option<hyprland_toplevel_export_manager_v1::HyprlandToplevelExportManagerV1>,
    export_mgr_version: u32,
    wlr_mgr: Option<zwlr_foreign_toplevel_manager_v1::ZwlrForeignToplevelManagerV1>,
    mapping_mgr: Option<hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1>,
    wlr_toplevels: Vec<WlrToplevelEntry>,
    sync_done: bool,

    shm_buffers: Vec<(wl_shm::Format, u32, u32, u32)>,
    buffer_done: bool,
    y_invert: bool,
    ready: bool,
    failed: bool,
}

impl Dispatch<wl_callback::WlCallback, ()> for HyprExportState {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            state.sync_done = true;
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for HyprExportState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_shm" => {
                    state.shm =
                        Some(registry.bind::<wl_shm::WlShm, _, _>(name, version.min(1), qh, ()));
                }
                "hyprland_toplevel_export_manager_v1" => {
                    let v = version.min(2);
                    state.export_mgr_version = v;
                    state.export_mgr = Some(
                        registry.bind::<hyprland_toplevel_export_manager_v1::HyprlandToplevelExportManagerV1, _, _>(
                            name,
                            v,
                            qh,
                            (),
                        ),
                    );
                }
                "zwlr_foreign_toplevel_manager_v1" => {
                    state.wlr_mgr = Some(
                        registry.bind::<zwlr_foreign_toplevel_manager_v1::ZwlrForeignToplevelManagerV1, _, _>(
                            name,
                            version.min(3),
                            qh,
                            (),
                        ),
                    );
                }
                "hyprland_toplevel_mapping_manager_v1" => {
                    state.mapping_mgr = Some(
                        registry.bind::<hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ),
                    );
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_shm::WlShm, ()> for HyprExportState {
    fn event(
        _: &mut Self,
        _: &wl_shm::WlShm,
        _: wl_shm::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_shm_pool::WlShmPool, ()> for HyprExportState {
    fn event(
        _: &mut Self,
        _: &wl_shm_pool::WlShmPool,
        _: wl_shm_pool::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<wl_buffer::WlBuffer, ()> for HyprExportState {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        _: wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<hyprland_toplevel_export_manager_v1::HyprlandToplevelExportManagerV1, ()>
    for HyprExportState
{
    fn event(
        _: &mut Self,
        _: &hyprland_toplevel_export_manager_v1::HyprlandToplevelExportManagerV1,
        _: hyprland_toplevel_export_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1, ()>
    for HyprExportState
{
    fn event(
        _: &mut Self,
        _: &hyprland_toplevel_mapping_manager_v1::HyprlandToplevelMappingManagerV1,
        _: hyprland_toplevel_mapping_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_foreign_toplevel_manager_v1::ZwlrForeignToplevelManagerV1, ()>
    for HyprExportState
{
    fn event(
        state: &mut Self,
        _: &zwlr_foreign_toplevel_manager_v1::ZwlrForeignToplevelManagerV1,
        event: zwlr_foreign_toplevel_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwlr_foreign_toplevel_manager_v1::Event::Toplevel { toplevel } = event {
            state.wlr_toplevels.push(WlrToplevelEntry {
                handle: toplevel,
                app_id: String::new(),
                title: String::new(),
                window_address: None,
            });
        }
    }

    wayland_client::event_created_child!(HyprExportState, zwlr_foreign_toplevel_manager_v1::ZwlrForeignToplevelManagerV1, [
        zwlr_foreign_toplevel_manager_v1::EVT_TOPLEVEL_OPCODE => (zwlr_foreign_toplevel_handle_v1::ZwlrForeignToplevelHandleV1, ()),
    ]);
}

impl Dispatch<zwlr_foreign_toplevel_handle_v1::ZwlrForeignToplevelHandleV1, ()>
    for HyprExportState
{
    fn event(
        state: &mut Self,
        proxy: &zwlr_foreign_toplevel_handle_v1::ZwlrForeignToplevelHandleV1,
        event: zwlr_foreign_toplevel_handle_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(entry) = state
            .wlr_toplevels
            .iter_mut()
            .find(|e| e.handle.id() == proxy.id())
        {
            match event {
                zwlr_foreign_toplevel_handle_v1::Event::AppId { app_id } => entry.app_id = app_id,
                zwlr_foreign_toplevel_handle_v1::Event::Title { title } => entry.title = title,
                _ => {}
            }
        }
    }
}

impl
    Dispatch<
        hyprland_toplevel_window_mapping_handle_v1::HyprlandToplevelWindowMappingHandleV1,
        usize,
    > for HyprExportState
{
    fn event(
        state: &mut Self,
        _: &hyprland_toplevel_window_mapping_handle_v1::HyprlandToplevelWindowMappingHandleV1,
        event: hyprland_toplevel_window_mapping_handle_v1::Event,
        idx: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let hyprland_toplevel_window_mapping_handle_v1::Event::WindowAddress {
            address_hi,
            address,
        } = event
            && let Some(entry) = state.wlr_toplevels.get_mut(*idx)
        {
            entry.window_address = Some(((address_hi as u64) << 32) | (address as u64));
        }
    }
}

impl Dispatch<hyprland_toplevel_export_frame_v1::HyprlandToplevelExportFrameV1, ()>
    for HyprExportState
{
    fn event(
        state: &mut Self,
        _: &hyprland_toplevel_export_frame_v1::HyprlandToplevelExportFrameV1,
        event: hyprland_toplevel_export_frame_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            hyprland_toplevel_export_frame_v1::Event::Buffer {
                format: WEnum::Value(fmt),
                width,
                height,
                stride,
            } => {
                state.shm_buffers.push((fmt, width, height, stride));
            }
            hyprland_toplevel_export_frame_v1::Event::BufferDone => {
                state.buffer_done = true;
            }
            hyprland_toplevel_export_frame_v1::Event::Flags {
                flags: WEnum::Value(f),
            } => {
                state.y_invert = f.contains(hyprland_toplevel_export_frame_v1::Flags::YInvert);
            }
            hyprland_toplevel_export_frame_v1::Event::Ready { .. } => {
                state.ready = true;
            }
            hyprland_toplevel_export_frame_v1::Event::Failed => {
                state.failed = true;
            }
            _ => {}
        }
    }
}

fn hypr_roundtrip(
    conn: &Connection,
    queue: &mut EventQueue<HyprExportState>,
    state: &mut HyprExportState,
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> Result<()> {
    let qh = queue.handle();
    state.sync_done = false;
    let _cb = conn.display().sync(&qh, ());
    dispatch_until(
        conn,
        queue,
        state,
        deadline,
        stop,
        "timed out during hyprland_toplevel_export_v1 roundtrip",
        |s| s.sync_done,
    )
}

struct PersistentHyprExportSession {
    address_u64: u64,
    conn: Connection,
    queue: EventQueue<HyprExportState>,
    state: HyprExportState,
    shm: wl_shm::WlShm,
    export_mgr: hyprland_toplevel_export_manager_v1::HyprlandToplevelExportManagerV1,
    wlr_handle: Option<zwlr_foreign_toplevel_handle_v1::ZwlrForeignToplevelHandleV1>,
    mapping_handles:
        Vec<hyprland_toplevel_window_mapping_handle_v1::HyprlandToplevelWindowMappingHandleV1>,
    shm_buf: Option<ReusableShmBuffer>,
}

impl Drop for PersistentHyprExportSession {
    fn drop(&mut self) {
        self.shm_buf = None;
        for mh in self.mapping_handles.drain(..) {
            mh.destroy();
        }
        for entry in &self.state.wlr_toplevels {
            entry.handle.destroy();
        }
        let _ = self.conn.flush();
    }
}

impl PersistentHyprExportSession {
    fn connect(
        address_u64: u64,
        class_hint: &str,
        title_hint: &str,
        stop: Option<&AtomicBool>,
    ) -> Result<Self> {
        let deadline = Instant::now() + SETUP_TIMEOUT;
        let conn = Connection::connect_to_env().context("failed to connect to Wayland display")?;
        let mut queue = conn.new_event_queue::<HyprExportState>();
        let qh = queue.handle();

        let display = conn.display();
        let _registry = display.get_registry(&qh, ());
        let mut state = HyprExportState::default();

        hypr_roundtrip(&conn, &mut queue, &mut state, deadline, stop)?;
        hypr_roundtrip(&conn, &mut queue, &mut state, deadline, stop)?;

        let shm = state
            .shm
            .clone()
            .ok_or_else(|| anyhow!("Wayland compositor missing wl_shm"))?;
        let export_mgr = state.export_mgr.clone().ok_or_else(|| {
            anyhow!("Wayland compositor missing hyprland_toplevel_export_manager_v1")
        })?;

        let mut mapping_handles = Vec::new();
        if state.export_mgr_version >= 2
            && !state.wlr_toplevels.is_empty()
            && let Some(ref mapping_mgr) = state.mapping_mgr
        {
            for (idx, entry) in state.wlr_toplevels.iter().enumerate() {
                mapping_handles.push(mapping_mgr.get_window_for_toplevel_wlr(
                    &entry.handle,
                    &qh,
                    idx,
                ));
            }
            hypr_roundtrip(&conn, &mut queue, &mut state, deadline, stop)?;
        }

        let wlr_handle = if state.export_mgr_version >= 2 {
            state
                .wlr_toplevels
                .iter()
                .position(|t| t.window_address == Some(address_u64))
                .or_else(|| {
                    if !class_hint.is_empty() {
                        state
                            .wlr_toplevels
                            .iter()
                            .position(|t| t.app_id == class_hint)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    if !title_hint.is_empty() {
                        state
                            .wlr_toplevels
                            .iter()
                            .position(|t| t.title == title_hint)
                    } else {
                        None
                    }
                })
                .map(|idx| state.wlr_toplevels[idx].handle.clone())
        } else {
            None
        };

        Ok(Self {
            address_u64,
            conn,
            queue,
            state,
            shm,
            export_mgr,
            wlr_handle,
            mapping_handles,
            shm_buf: None,
        })
    }

    fn grab_into(
        &mut self,
        stop: Option<&AtomicBool>,
        out: &mut Vec<u8>,
    ) -> Result<CaptureMetadata> {
        let start = Instant::now();
        drain_pending_nonblocking(&self.conn, &mut self.queue, &mut self.state)?;

        self.state.shm_buffers.clear();
        self.state.buffer_done = false;
        self.state.y_invert = false;
        self.state.ready = false;
        self.state.failed = false;

        let qh = self.queue.handle();
        let frame = if let Some(ref handle) = self.wlr_handle {
            self.export_mgr
                .capture_toplevel_with_wlr_toplevel_handle(0, handle, &qh, ())
        } else {
            self.export_mgr
                .capture_toplevel(0, (self.address_u64 & 0xFFFF_FFFF) as u32, &qh, ())
        };

        let buf_deadline = Instant::now() + SETUP_TIMEOUT;
        if let Err(err) = dispatch_until(
            &self.conn,
            &mut self.queue,
            &mut self.state,
            buf_deadline,
            stop,
            "timed out waiting for hyprland_toplevel_export_v1 buffer_done",
            |s| s.buffer_done || s.failed,
        ) {
            frame.destroy();
            let _ = self.conn.flush();
            return Err(err);
        }
        if self.state.failed {
            frame.destroy();
            let _ = self.conn.flush();
            bail!("hyprland_toplevel_export_v1 failed before buffer_done");
        }

        let Some(&(format, width, height, stride)) = self
            .state
            .shm_buffers
            .iter()
            .find(|(fmt, _, _, _)| is_supported_shm_format(*fmt))
        else {
            frame.destroy();
            let _ = self.conn.flush();
            bail!(
                "no supported wl_shm format advertised by hyprland_toplevel_export_v1: {:?}",
                self.state.shm_buffers
            );
        };

        let reuse = self
            .shm_buf
            .as_ref()
            .is_some_and(|b| b.matches(width, height, stride, format));
        if !reuse {
            self.shm_buf = None;
            let qh = self.queue.handle();
            match ReusableShmBuffer::create(&self.shm, &qh, width, height, stride, format) {
                Ok(buf) => self.shm_buf = Some(buf),
                Err(err) => {
                    frame.destroy();
                    let _ = self.conn.flush();
                    return Err(err);
                }
            }
        }

        // ignore_damage = 1 ensures immediate copy even for background / static windows
        if let Some(ref shm_buf) = self.shm_buf {
            frame.copy(&shm_buf.buffer, 1);
        }

        let frame_deadline = Instant::now() + FRAME_TIMEOUT;
        let wait_res = dispatch_until(
            &self.conn,
            &mut self.queue,
            &mut self.state,
            frame_deadline,
            stop,
            "timed out waiting for hyprland_toplevel_export_v1 frame ready",
            |s| s.ready || s.failed,
        );
        frame.destroy();
        let _ = self.conn.flush();
        wait_res?;

        ensure!(
            !self.state.failed,
            "hyprland_toplevel_export_v1 frame copy failed"
        );

        let shm_buf = self
            .shm_buf
            .as_ref()
            .ok_or_else(|| anyhow!("missing reusable shm buffer"))?;
        decode_shm_frame_into(
            &shm_buf.mmap,
            width,
            height,
            stride,
            format,
            self.state.y_invert,
            out,
        )?;

        Ok(CaptureMetadata {
            backend: CaptureBackend::HyprlandToplevelExport,
            width,
            height,
            stride,
            format_name: format!("{format:?}"),
            y_invert: self.state.y_invert,
            elapsed: start.elapsed(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_xrgb8888_with_stride_padding_and_y_invert() {
        // 2x2 image, stride = 12 bytes (4 bytes padding per row)
        // Row 0 (bottom when y_invert=true): Red=[B=0, G=0, R=255, X=0], Green=[B=0, G=255, R=0, X=12]
        // Row 1 (top when y_invert=true):    Blue=[B=255, G=0, R=0, X=0], White=[B=255, G=255, R=255, X=0]
        let raw: Vec<u8> = vec![
            0, 0, 255, 0, 0, 255, 0, 12, 99, 99, 99, 99, 255, 0, 0, 0, 255, 255, 255, 0, 88, 88,
            88, 88,
        ];

        let img = decode_shm_frame(&raw, 2, 2, 12, wl_shm::Format::Xrgb8888, true).unwrap();
        assert_eq!(img.get_pixel(0, 0).0, [0, 0, 255, 255]); // Blue
        assert_eq!(img.get_pixel(1, 0).0, [255, 255, 255, 255]); // White
        assert_eq!(img.get_pixel(0, 1).0, [255, 0, 0, 255]); // Red
        assert_eq!(img.get_pixel(1, 1).0, [0, 255, 0, 255]); // Green (alpha forced to 255)
    }

    #[test]
    fn decode_abgr8888_and_argb8888() {
        // ABGR8888 LE = [R, G, B, A]
        let abgr = vec![10, 20, 30, 200];
        let img = decode_shm_frame(&abgr, 1, 1, 4, wl_shm::Format::Abgr8888, false).unwrap();
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30, 200]);

        // ARGB8888 LE = [B, G, R, A]
        let argb = vec![30, 20, 10, 180];
        let img = decode_shm_frame(&argb, 1, 1, 4, wl_shm::Format::Argb8888, false).unwrap();
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30, 180]);
    }

    #[test]
    fn decode_shm_frame_into_reuses_output_buffer_across_frames() {
        let raw1 = vec![0, 0, 255, 0, 0, 255, 0, 0];
        let raw2 = vec![255, 0, 0, 0, 10, 20, 30, 0];
        let mut out = Vec::new();
        decode_shm_frame_into(&raw1, 2, 1, 8, wl_shm::Format::Xrgb8888, false, &mut out).unwrap();
        let ptr1 = out.as_ptr();
        let cap1 = out.capacity();
        assert_eq!(out, vec![255, 0, 0, 255, 0, 255, 0, 255]);

        decode_shm_frame_into(&raw2, 2, 1, 8, wl_shm::Format::Xrgb8888, false, &mut out).unwrap();
        assert_eq!(out.as_ptr(), ptr1);
        assert_eq!(out.capacity(), cap1);
        assert_eq!(out, vec![0, 0, 255, 255, 30, 20, 10, 255]);
    }

    #[test]
    fn persistent_wayland_capturer_honors_stop_flag_immediately() {
        let stop = AtomicBool::new(true);
        let mut capturer = PersistentWaylandCapturer::new(CaptureBackend::Auto);
        let mut out = Vec::new();
        let err = capturer
            .grab_into(0x1234, "ffxiv", "FFXIV", Some(&stop), &mut out)
            .expect_err("pre-stopped capturer must cancel immediately");
        assert!(err.to_string().contains("cancelled"));
    }
}
