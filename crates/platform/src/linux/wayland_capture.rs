use std::fs::File;
use std::os::fd::AsFd;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use image::RgbaImage;
use memmap2::Mmap;
use wayland_client::protocol::{wl_buffer, wl_output, wl_registry, wl_shm, wl_shm_pool};
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, WEnum};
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

    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    let stride_usize = stride as usize;
    let width_usize = width as usize;

    for dst_y in 0..(height as usize) {
        let src_y = if y_invert {
            (height as usize - 1) - dst_y
        } else {
            dst_y
        };
        let src_row = &data[src_y * stride_usize..src_y * stride_usize + width_usize * 4];
        let dst_row = &mut rgba[dst_y * width_usize * 4..(dst_y + 1) * width_usize * 4];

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
    match backend {
        CaptureBackend::Auto => {
            match capture_via_ext_image_copy(address_u64, class_hint, title_hint) {
                Ok(res) => Ok(res),
                Err(ext_err) => {
                    tracing::debug!(
                        "ext_image_copy_capture_v1 failed ({ext_err:#}), falling back to hyprland_toplevel_export_v1"
                    );
                    capture_via_hyprland_export(address_u64, class_hint, title_hint).with_context(
                        || format!("both ext_image_copy_capture_v1 ({ext_err}) and hyprland_toplevel_export_v1 failed"),
                    )
                }
            }
        }
        CaptureBackend::ExtImageCopyCapture => {
            capture_via_ext_image_copy(address_u64, class_hint, title_hint)
        }
        CaptureBackend::HyprlandToplevelExport => {
            capture_via_hyprland_export(address_u64, class_hint, title_hint)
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

    // Session constraints
    buffer_size: Option<(u32, u32)>,
    shm_formats: Vec<wl_shm::Format>,
    constraints_done: bool,
    session_stopped: bool,

    // Frame completion
    transform: Option<wl_output::Transform>,
    frame_ready: bool,
    frame_failed: Option<String>,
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
                state.shm_formats.push(fmt);
            }
            ext_image_copy_capture_session_v1::Event::Done => {
                state.constraints_done = true;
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
                state.frame_failed = Some(format!("{reason:?}"));
            }
            _ => {}
        }
    }
}

fn capture_via_ext_image_copy(
    address_u64: u64,
    class_hint: &str,
    title_hint: &str,
) -> Result<(RgbaImage, CaptureMetadata)> {
    let start = Instant::now();
    let conn = Connection::connect_to_env().context("failed to connect to Wayland display")?;
    let mut queue = conn.new_event_queue::<ExtCaptureState>();
    let qh = queue.handle();

    let display = conn.display();
    let _registry = display.get_registry(&qh, ());
    let mut state = ExtCaptureState::default();

    // Roundtrip 1: bind globals
    queue.roundtrip(&mut state)?;
    // Roundtrip 2: receive initial foreign toplevel list and properties
    queue.roundtrip(&mut state)?;

    let shm = state
        .shm
        .clone()
        .ok_or_else(|| anyhow!("Wayland compositor missing wl_shm"))?;
    let source_mgr = state.source_mgr.clone().ok_or_else(|| {
        anyhow!("Wayland compositor missing ext_foreign_toplevel_image_capture_source_manager_v1")
    })?;
    let capture_mgr = state
        .capture_mgr
        .clone()
        .ok_or_else(|| anyhow!("Wayland compositor missing ext_image_copy_capture_manager_v1"))?;

    // Resolve exact 64-bit Hyprland window addresses via hyprland_toplevel_mapping_v1 if available
    let mut mapping_handles = Vec::new();
    if let Some(ref mapping_mgr) = state.mapping_mgr {
        for (idx, entry) in state.toplevels.iter().enumerate() {
            mapping_handles.push(mapping_mgr.get_window_for_toplevel(&entry.handle, &qh, idx));
        }
        queue.roundtrip(&mut state)?;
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

    // Wait for buffer constraints
    for _ in 0..16 {
        queue.roundtrip(&mut state)?;
        if state.constraints_done || state.session_stopped {
            break;
        }
    }

    ensure!(
        !state.session_stopped,
        "ext_image_copy_capture session stopped before buffer constraints"
    );
    ensure!(
        state.constraints_done,
        "timed out waiting for ext_image_copy_capture buffer constraints"
    );

    let (width, height) = state
        .buffer_size
        .ok_or_else(|| anyhow!("compositor did not advertise buffer_size"))?;
    let format = pick_preferred_format(&state.shm_formats).ok_or_else(|| {
        anyhow!(
            "no supported wl_shm format advertised by ext_image_copy_capture_v1: {:?}",
            state.shm_formats
        )
    })?;

    let stride = width
        .checked_mul(4)
        .ok_or_else(|| anyhow!("buffer stride overflow"))?;
    let size = (stride as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| anyhow!("buffer size overflow"))?;

    let shm_file = create_shm_file(size)?;
    let pool = shm.create_pool(shm_file.as_fd(), size as i32, &qh, ());
    let buffer = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        format,
        &qh,
        (),
    );

    let frame = session.create_frame(&qh, ());
    frame.attach_buffer(&buffer);
    frame.damage_buffer(0, 0, width as i32, height as i32);
    frame.capture();
    conn.flush()?;

    let deadline = Instant::now() + Duration::from_secs(5);
    while !state.frame_ready && state.frame_failed.is_none() && !state.session_stopped {
        if Instant::now() > deadline {
            bail!("timed out waiting for ext_image_copy_capture_v1 frame ready");
        }
        queue.blocking_dispatch(&mut state)?;
    }

    if let Some(reason) = state.frame_failed {
        bail!("ext_image_copy_capture_v1 frame failed: {reason}");
    }
    ensure!(
        state.frame_ready,
        "ext_image_copy_capture_v1 session stopped before frame ready"
    );

    let y_invert = matches!(
        state.transform,
        Some(wl_output::Transform::Flipped | wl_output::Transform::Flipped180)
    );

    // SAFETY: The compositor finished writing before `ready` was emitted, and `shm_file`
    // is a private unlinked file owned exclusively by this capture call.
    let mmap = unsafe { Mmap::map(&shm_file).context("failed to mmap Wayland shm frame")? };
    let img = decode_shm_frame(&mmap, width, height, stride, format, y_invert)?;

    // Clean up Wayland objects
    frame.destroy();
    buffer.destroy();
    pool.destroy();
    session.destroy();
    source.destroy();
    for mh in mapping_handles {
        mh.destroy();
    }
    for entry in &state.toplevels {
        entry.handle.destroy();
    }
    if let Some(ref list) = state.toplevel_list {
        list.stop();
        list.destroy();
    }
    let _ = conn.flush();

    Ok((
        img,
        CaptureMetadata {
            backend: CaptureBackend::ExtImageCopyCapture,
            width,
            height,
            stride,
            format_name: format!("{format:?}"),
            y_invert,
            elapsed: start.elapsed(),
        },
    ))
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

    shm_buffers: Vec<(wl_shm::Format, u32, u32, u32)>,
    buffer_done: bool,
    y_invert: bool,
    ready: bool,
    failed: bool,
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

fn capture_via_hyprland_export(
    address_u64: u64,
    class_hint: &str,
    title_hint: &str,
) -> Result<(RgbaImage, CaptureMetadata)> {
    let start = Instant::now();
    let conn = Connection::connect_to_env().context("failed to connect to Wayland display")?;
    let mut queue = conn.new_event_queue::<HyprExportState>();
    let qh = queue.handle();

    let display = conn.display();
    let _registry = display.get_registry(&qh, ());
    let mut state = HyprExportState::default();

    queue.roundtrip(&mut state)?;
    queue.roundtrip(&mut state)?;

    let shm = state
        .shm
        .clone()
        .ok_or_else(|| anyhow!("Wayland compositor missing wl_shm"))?;
    let export_mgr = state
        .export_mgr
        .clone()
        .ok_or_else(|| anyhow!("Wayland compositor missing hyprland_toplevel_export_manager_v1"))?;

    let mut mapping_handles = Vec::new();
    if state.export_mgr_version >= 2
        && !state.wlr_toplevels.is_empty()
        && let Some(ref mapping_mgr) = state.mapping_mgr
    {
        for (idx, entry) in state.wlr_toplevels.iter().enumerate() {
            mapping_handles.push(mapping_mgr.get_window_for_toplevel_wlr(&entry.handle, &qh, idx));
        }
        queue.roundtrip(&mut state)?;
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

    let frame = if let Some(ref handle) = wlr_handle {
        export_mgr.capture_toplevel_with_wlr_toplevel_handle(0, handle, &qh, ())
    } else {
        export_mgr.capture_toplevel(0, (address_u64 & 0xFFFF_FFFF) as u32, &qh, ())
    };

    // Wait for BufferDone
    for _ in 0..16 {
        queue.roundtrip(&mut state)?;
        if state.buffer_done || state.failed {
            break;
        }
    }
    ensure!(
        !state.failed,
        "hyprland_toplevel_export_v1 failed before buffer_done"
    );
    ensure!(
        state.buffer_done,
        "timed out waiting for hyprland_toplevel_export_v1 buffer_done"
    );

    let &(format, width, height, stride) = state
        .shm_buffers
        .iter()
        .find(|(fmt, _, _, _)| is_supported_shm_format(*fmt))
        .ok_or_else(|| {
            anyhow!(
                "no supported wl_shm format advertised by hyprland_toplevel_export_v1: {:?}",
                state.shm_buffers
            )
        })?;

    let size = (stride as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| anyhow!("buffer size overflow"))?;

    let shm_file = create_shm_file(size)?;
    let pool = shm.create_pool(shm_file.as_fd(), size as i32, &qh, ());
    let buffer = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        format,
        &qh,
        (),
    );

    // ignore_damage = 1 ensures immediate copy even for background / static windows
    frame.copy(&buffer, 1);
    conn.flush()?;

    let deadline = Instant::now() + Duration::from_secs(5);
    while !state.ready && !state.failed {
        if Instant::now() > deadline {
            bail!("timed out waiting for hyprland_toplevel_export_v1 frame ready");
        }
        queue.blocking_dispatch(&mut state)?;
    }
    ensure!(
        !state.failed,
        "hyprland_toplevel_export_v1 frame copy failed"
    );

    // SAFETY: The compositor finished writing before `ready` was emitted.
    let mmap = unsafe { Mmap::map(&shm_file).context("failed to mmap Wayland shm frame")? };
    let img = decode_shm_frame(&mmap, width, height, stride, format, state.y_invert)?;

    frame.destroy();
    buffer.destroy();
    pool.destroy();
    for mh in mapping_handles {
        mh.destroy();
    }
    for entry in &state.wlr_toplevels {
        entry.handle.destroy();
    }
    let _ = conn.flush();

    Ok((
        img,
        CaptureMetadata {
            backend: CaptureBackend::HyprlandToplevelExport,
            width,
            height,
            stride,
            format_name: format!("{format:?}"),
            y_invert: state.y_invert,
            elapsed: start.elapsed(),
        },
    ))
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
}
