#![cfg(all(target_os = "linux", feature = "wayland"))]

use std::fs::File;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;

use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_output, wl_region, wl_registry, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols_wlr::layer_shell::v1::client::{zwlr_layer_shell_v1, zwlr_layer_surface_v1};

use overlay::{OverlayError, RenderedFrame};

struct OutputEntry {
    global_name: u32,
    proxy: wl_output::WlOutput,
    name: Option<String>,
}

struct ShmSlot {
    id: u64,
    file: File,
    pool: wl_shm_pool::WlShmPool,
    buffer: wl_buffer::WlBuffer,
    width: u32,
    height: u32,
    busy: bool,
}

impl ShmSlot {
    fn create(
        id: u64,
        shm: &wl_shm::WlShm,
        qh: &QueueHandle<WaylandState>,
        width: u32,
        height: u32,
    ) -> Result<Self, OverlayError> {
        let stride = width
            .checked_mul(4)
            .ok_or_else(|| OverlayError::Wayland("shm stride 溢出".to_string()))?;
        let byte_len = (stride as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| OverlayError::Wayland("shm 缓冲区尺寸溢出".to_string()))?;
        let byte_len_i32 = i32::try_from(byte_len)
            .map_err(|_| OverlayError::Wayland("shm 缓冲区超出 i32 范围".to_string()))?;

        let file = tempfile::tempfile_in("/dev/shm")
            .or_else(|_| tempfile::tempfile())
            .map_err(|e| OverlayError::Wayland(format!("创建 shm 临时文件失败: {e}")))?;
        file.set_len(byte_len as u64)
            .map_err(|e| OverlayError::Wayland(format!("调整 shm 文件大小失败: {e}")))?;

        let pool = shm.create_pool(file.as_fd(), byte_len_i32, qh, ());
        let buffer = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            stride as i32,
            wl_shm::Format::Argb8888,
            qh,
            id,
        );

        Ok(Self {
            id,
            file,
            pool,
            buffer,
            width,
            height,
            busy: false,
        })
    }

    fn destroy(self) {
        self.buffer.destroy();
        self.pool.destroy();
    }
}

struct LayerSurfaceBundle {
    output_name: String,
    surface: wl_surface::WlSurface,
    layer_surface: zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
    empty_input_region: wl_region::WlRegion,
    configured: bool,
    closed: bool,
    configured_width: u32,
    configured_height: u32,
    slots: Vec<ShmSlot>,
    next_slot_id: u64,
    scratch_bgra: Vec<u8>,
}

impl LayerSurfaceBundle {
    fn destroy(mut self) {
        for slot in self.slots.drain(..) {
            slot.destroy();
        }
        self.empty_input_region.destroy();
        self.layer_surface.destroy();
        self.surface.destroy();
    }

    fn ensure_double_buffer(
        &mut self,
        shm: &wl_shm::WlShm,
        qh: &QueueHandle<WaylandState>,
        width: u32,
        height: u32,
    ) -> Result<(), OverlayError> {
        let size_matches = self.slots.len() == 2
            && self
                .slots
                .iter()
                .all(|s| s.width == width && s.height == height);
        if size_matches {
            return Ok(());
        }
        for slot in self.slots.drain(..) {
            slot.destroy();
        }
        for _ in 0..2 {
            let id = self.next_slot_id;
            self.next_slot_id = self.next_slot_id.wrapping_add(1);
            self.slots
                .push(ShmSlot::create(id, shm, qh, width, height)?);
        }
        Ok(())
    }
}

struct WaylandState {
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    layer_shell: Option<zwlr_layer_shell_v1::ZwlrLayerShellV1>,
    outputs: Vec<OutputEntry>,
    active: Option<LayerSurfaceBundle>,
}

impl WaylandState {
    fn new() -> Self {
        Self {
            compositor: None,
            shm: None,
            layer_shell: None,
            outputs: Vec::new(),
            active: None,
        }
    }

    fn find_output(&self, name: &str) -> Option<&wl_output::WlOutput> {
        self.outputs
            .iter()
            .find(|o| o.name.as_deref() == Some(name))
            .map(|o| &o.proxy)
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for WaylandState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match interface.as_str() {
                "wl_compositor" => {
                    let comp = registry.bind::<wl_compositor::WlCompositor, _, _>(
                        name,
                        version.min(4),
                        qh,
                        (),
                    );
                    state.compositor = Some(comp);
                }
                "wl_shm" => {
                    let shm = registry.bind::<wl_shm::WlShm, _, _>(name, version.min(1), qh, ());
                    state.shm = Some(shm);
                }
                "zwlr_layer_shell_v1" => {
                    let shell = registry.bind::<zwlr_layer_shell_v1::ZwlrLayerShellV1, _, _>(
                        name,
                        version.min(4),
                        qh,
                        (),
                    );
                    state.layer_shell = Some(shell);
                }
                "wl_output" => {
                    // 绑定 v4 以接收 `wl_output::Event::Name`（与 Hyprland 显示器名如 DP-4 精确对应）
                    let output =
                        registry.bind::<wl_output::WlOutput, _, _>(name, version.min(4), qh, name);
                    state.outputs.push(OutputEntry {
                        global_name: name,
                        proxy: output,
                        name: None,
                    });
                }
                _ => {}
            },
            wl_registry::Event::GlobalRemove { name } => {
                state.outputs.retain(|o| o.global_name != name);
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &wl_compositor::WlCompositor,
        _: wl_compositor::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_shm::WlShm, ()> for WaylandState {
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

impl Dispatch<wl_shm_pool::WlShmPool, ()> for WaylandState {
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

impl Dispatch<wl_surface::WlSurface, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &wl_surface::WlSurface,
        _: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_region::WlRegion, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &wl_region::WlRegion,
        _: wl_region::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, u32> for WaylandState {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        global_name: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event
            && let Some(entry) = state
                .outputs
                .iter_mut()
                .find(|o| o.global_name == *global_name)
        {
            entry.name = Some(name);
        }
    }
}

impl Dispatch<wl_buffer::WlBuffer, u64> for WaylandState {
    fn event(
        state: &mut Self,
        _: &wl_buffer::WlBuffer,
        event: wl_buffer::Event,
        slot_id: &u64,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_buffer::Event::Release = event
            && let Some(active) = &mut state.active
            && let Some(slot) = active.slots.iter_mut().find(|s| s.id == *slot_id)
        {
            slot.busy = false;
        }
    }
}

impl Dispatch<zwlr_layer_shell_v1::ZwlrLayerShellV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &zwlr_layer_shell_v1::ZwlrLayerShellV1,
        _: zwlr_layer_shell_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        layer_surface: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(active) = &mut state.active else {
            return;
        };
        match event {
            zwlr_layer_surface_v1::Event::Configure {
                serial,
                width,
                height,
            } => {
                layer_surface.ack_configure(serial);
                active.configured = true;
                if width > 0 {
                    active.configured_width = width;
                }
                if height > 0 {
                    active.configured_height = height;
                }
            }
            zwlr_layer_surface_v1::Event::Closed => {
                active.closed = true;
            }
            _ => {}
        }
    }
}

/// 原生 Wayland `zwlr_layer_shell_v1` 穿透浮层会话（仅在用户手动开启时连接创建）
pub struct WaylandLayerSession {
    conn: Connection,
    event_queue: EventQueue<WaylandState>,
    state: WaylandState,
    namespace: String,
}

impl WaylandLayerSession {
    /// 连接当前 Wayland compositor 并枚举 `wl_compositor` / `wl_shm` / `zwlr_layer_shell_v1` / `wl_output`
    pub fn connect(namespace: impl Into<String>) -> Result<Self, OverlayError> {
        let conn = Connection::connect_to_env()
            .map_err(|e| OverlayError::Wayland(format!("连接 Wayland 显示器失败: {e}")))?;
        let display = conn.display();
        let mut event_queue = conn.new_event_queue::<WaylandState>();
        let qh = event_queue.handle();
        let mut state = WaylandState::new();

        let _registry = display.get_registry(&qh, ());
        // 第一次 roundtrip 收集全局对象，第二次 roundtrip 收集 wl_output 名称等属性事件
        event_queue
            .roundtrip(&mut state)
            .map_err(|e| OverlayError::Wayland(format!("Wayland 初始 roundtrip 失败: {e}")))?;
        event_queue
            .roundtrip(&mut state)
            .map_err(|e| OverlayError::Wayland(format!("Wayland wl_output roundtrip 失败: {e}")))?;

        if state.compositor.is_none() {
            return Err(OverlayError::Wayland(
                "合成器未提供 wl_compositor".to_string(),
            ));
        }
        if state.shm.is_none() {
            return Err(OverlayError::Wayland("合成器未提供 wl_shm".to_string()));
        }
        if state.layer_shell.is_none() {
            return Err(OverlayError::Wayland(
                "合成器未提供 zwlr_layer_shell_v1（需要 Hyprland / wlroots）".to_string(),
            ));
        }

        let ns = namespace.into();
        let namespace = if ns.trim().is_empty() {
            "desktop-overlay".to_string()
        } else {
            ns
        };
        Ok(Self {
            conn,
            event_queue,
            state,
            namespace,
        })
    }

    /// 非阻塞派发待处理的 Wayland 事件（如 `wl_buffer::Release`、`configure`、`closed`）
    pub fn poll_events(&mut self) -> Result<(), OverlayError> {
        self.event_queue
            .dispatch_pending(&mut self.state)
            .map_err(|e| OverlayError::Wayland(format!("派发 Wayland 事件失败: {e}")))?;
        if let Some(guard) = self.conn.prepare_read() {
            let _ = guard.read();
        }
        self.event_queue
            .dispatch_pending(&mut self.state)
            .map_err(|e| OverlayError::Wayland(format!("派发 Wayland 读取事件失败: {e}")))?;

        if self.state.active.as_ref().is_some_and(|a| a.closed) {
            self.destroy_surface();
        }
        Ok(())
    }

    /// 确保已绑定到指定 `wl_output` 名称（如 `"DP-4"`）的透明穿透层表面，返回已配置的逻辑 `(width, height)`
    pub fn ensure_surface_for_output(
        &mut self,
        output_name: &str,
        fallback_size: (u32, u32),
    ) -> Result<(u32, u32), OverlayError> {
        let already_bound = self
            .state
            .active
            .as_ref()
            .is_some_and(|a| a.output_name == output_name && !a.closed);

        if !already_bound {
            self.destroy_surface();

            let compositor = self
                .state
                .compositor
                .clone()
                .ok_or_else(|| OverlayError::Wayland("缺少 wl_compositor".to_string()))?;
            let layer_shell = self
                .state
                .layer_shell
                .clone()
                .ok_or_else(|| OverlayError::Wayland("缺少 zwlr_layer_shell_v1".to_string()))?;
            let target_output = self.state.find_output(output_name).cloned();

            let qh = self.event_queue.handle();
            let surface = compositor.create_surface(&qh, ());
            // 创建空 wl_region 作为 input_region（绝不添加矩形），确保 100% 点击/滚轮/悬停穿透
            let empty_input_region = compositor.create_region(&qh, ());
            surface.set_input_region(Some(&empty_input_region));
            surface.set_opaque_region(None);

            let layer_surface = layer_shell.get_layer_surface(
                &surface,
                target_output.as_ref(),
                zwlr_layer_shell_v1::Layer::Overlay,
                self.namespace.clone(),
                &qh,
                (),
            );
            layer_surface.set_anchor(
                zwlr_layer_surface_v1::Anchor::Top
                    | zwlr_layer_surface_v1::Anchor::Bottom
                    | zwlr_layer_surface_v1::Anchor::Left
                    | zwlr_layer_surface_v1::Anchor::Right,
            );
            layer_surface.set_size(0, 0);
            // exclusive_zone = -1：忽略状态栏/停靠栏占用，坐标系精确对齐屏幕左上角 (0, 0)
            layer_surface.set_exclusive_zone(-1);
            // keyboard_interactivity = None：绝不抢占键盘焦点
            layer_surface
                .set_keyboard_interactivity(zwlr_layer_surface_v1::KeyboardInteractivity::None);
            surface.commit();

            self.state.active = Some(LayerSurfaceBundle {
                output_name: output_name.to_string(),
                surface,
                layer_surface,
                empty_input_region,
                configured: false,
                closed: false,
                configured_width: fallback_size.0.max(1),
                configured_height: fallback_size.1.max(1),
                slots: Vec::new(),
                next_slot_id: 1,
                scratch_bgra: Vec::new(),
            });

            self.event_queue.roundtrip(&mut self.state).map_err(|e| {
                OverlayError::Wayland(format!("等待 layer_surface configure 失败: {e}"))
            })?;
        }

        let active = self
            .state
            .active
            .as_ref()
            .ok_or_else(|| OverlayError::Wayland("layer_surface 已被合成器关闭".to_string()))?;

        Ok((
            active.configured_width.max(1),
            active.configured_height.max(1),
        ))
    }

    pub fn has_active_surface(&self) -> bool {
        self.state.active.is_some()
    }

    pub fn bound_output_name(&self) -> Option<&str> {
        self.state.active.as_ref().map(|a| a.output_name.as_str())
    }

    pub fn configured_size(&self) -> Option<(u32, u32)> {
        self.state
            .active
            .as_ref()
            .map(|a| (a.configured_width.max(1), a.configured_height.max(1)))
    }

    /// 将渲染好的 Premultiplied RGBA 帧转为 Premultiplied BGRA（`wl_shm::Format::Argb8888`）
    /// 并通过双缓冲 `wl_shm` 提交，同时每次 commit 重新声明空 `input_region` 保证穿透。
    pub fn commit_frame(&mut self, frame: &RenderedFrame) -> Result<(), OverlayError> {
        let shm = self
            .state
            .shm
            .clone()
            .ok_or_else(|| OverlayError::Wayland("缺少 wl_shm".to_string()))?;
        let qh = self.event_queue.handle();

        // 若两个槽位都忙，先尝试同步一次以回收已释放的缓冲
        let all_busy = self
            .state
            .active
            .as_ref()
            .is_some_and(|a| !a.slots.is_empty() && a.slots.iter().all(|s| s.busy));
        if all_busy {
            let _ = self.event_queue.roundtrip(&mut self.state);
        }

        let active = self
            .state
            .active
            .as_mut()
            .ok_or_else(|| OverlayError::Wayland("无活跃 layer_surface".to_string()))?;

        if !active.configured {
            return Ok(());
        }

        let w = frame.width.max(1);
        let h = frame.height.max(1);
        active.ensure_double_buffer(&shm, &qh, w, h)?;

        let byte_len = (w as usize) * (h as usize) * 4;
        if active.scratch_bgra.len() != byte_len {
            active.scratch_bgra.resize(byte_len, 0);
        }
        frame.write_bgra_premul_into(&mut active.scratch_bgra);

        let slot_idx = active.slots.iter().position(|s| !s.busy).unwrap_or(0);
        let slot = &mut active.slots[slot_idx];
        slot.file
            .write_all_at(&active.scratch_bgra, 0)
            .map_err(|e| OverlayError::Wayland(format!("写入 wl_shm 帧缓冲失败: {e}")))?;
        slot.busy = true;

        // 每次 commit 均重新绑定空 input_region，确保持久 100% 鼠标穿透
        active
            .surface
            .set_input_region(Some(&active.empty_input_region));
        active.surface.set_opaque_region(None);
        active.surface.attach(Some(&slot.buffer), 0, 0);
        active.surface.damage_buffer(0, 0, w as i32, h as i32);
        active.surface.commit();

        self.conn
            .flush()
            .map_err(|e| OverlayError::Wayland(format!("flush Wayland 连接失败: {e}")))?;
        Ok(())
    }

    /// 若表面已存在，立即提交全透明空帧以清除画面残留（如窗口切走工作区/最小化/关闭）
    pub fn clear_surface(&mut self) -> Result<(), OverlayError> {
        let Some((w, h)) = self.configured_size() else {
            return Ok(());
        };
        let empty = RenderedFrame::transparent(w, h);
        self.commit_frame(&empty)
    }

    /// 销毁当前层表面与 shm 缓冲
    pub fn destroy_surface(&mut self) {
        if let Some(bundle) = self.state.active.take() {
            bundle.destroy();
            let _ = self.conn.flush();
        }
    }
}

impl Drop for WaylandLayerSession {
    fn drop(&mut self) {
        self.destroy_surface();
    }
}
