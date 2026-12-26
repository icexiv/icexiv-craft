#import "notist/ssg": Page

@!Page {
    title: "Overlay",
    description: "overlay 共享 tiny-skia CPU 渲染与各平台原生 Overlay 窗口的实现方式及对比。",
}

# Overlay

Overlay 负责在 FF14 游戏窗口上面叠加制作状态、推荐技能热键高亮和可选的调试框。要求很明确：鼠标和键盘操作全部穿透到游戏里、不抢游戏焦点、不往游戏进程里注入任何东西。

## 1. 绘图与窗口宿主分离

Overlay 没有挂在主窗口的 `egui`/`eframe` 渲染循环里，而是拆成了两块：

1. **渲染层 `overlay`（`#![forbid(unsafe_code)]`）**：
   - 用 `tiny-skia` 在 CPU 侧把画面渲染成预乘 Alpha 的 `RGBA8888` 缓冲（`RenderedFrame`）；
   - 输入是声明式场景数据（`OverlayScene`）、通用 64 位图层位掩码（`OverlayLayer(u8)` / `LayerMask(u64)`，业务图层映射与场景拼装位于 `apps/icexiv-craft-helper/src/overlay_builders.rs`）和视口信息（`OverlayViewport`）；
   - **不抢 GPU**：不建额外的 OpenGL / Vulkan / DX11 上下文，不和游戏争显存和渲染队列；
   - **好测试**：不依赖显示服务器，单元测试可以直接对每个图层和 HUD 卡片做像素级检查；
   - **不绑 UI 框架**：以后主程序就算换掉 `egui`，Overlay 这边一行也不用改。
2. **原生窗口宿主（`crates/platform`）**：
   - 每个系统大约 200–400 行原生代码，负责建透明穿透窗口、跟着游戏窗口移动缩放，以及把 `RenderedFrame` 交出去显示；
   - **默认关闭、按需启动**：初始化 `OverlayBackend` 时不连 Wayland 也不建系统窗口，只有用户手动打开（`set_enabled(true)`）后才起线程；关闭或 `Drop` 时立刻销毁。

## 2. 各平台实现对比

| 平台 | 方案 | 点击穿透与不抢焦点 | 窗口跟踪与防自抓 | 当前状态与注意点 |
| :--- | :--- | :--- | :--- | :--- |
| **Linux（Hyprland / wlroots / KDE Plasma 6）** | **`zwlr_layer_shell_v1`**（`Layer::Overlay` + 双缓冲 `wl_shm` `Argb8888`） | 创建空 `wl_region` 传给 `wl_surface.set_input_region(empty)`，键盘交互设为 `None` | Hyprland Unix Socket 事件监听 + `200ms` 定时兜底同步位置；单窗截屏本来就不会抓到独立的 Layer-Shell 表面；目标窗口切走或隐藏时提交透明空帧避免残影 | **已实测**（`overlay_host.rs` & `overlay_wayland.rs`）。KDE Plasma 6（KWin）也支持 `zwlr_layer_shell_v1`，后续把 Hyprland 专有的窗口位置查询抽出来就能复用。 |
| **Linux（GNOME Wayland）** | 无原生 Layer-Shell（GNOME Mutter 不支持 `wlr-layer-shell`） | 只能试 XWayland override-redirect ARGB + `XShape`，或直接不用 Overlay | GNOME 下 XWayland 窗口压不住原生 Wayland 全屏游戏 | 这是 GNOME Wayland 的固有限制（Discord / MangoHud 同样无解），在该环境下直接退回主窗口查看。 |
| **Linux（X11）** | X11 Override-Redirect 32-bit ARGB 窗口（`x11rb`） | `XShapeCombineRectangles` 把 `ShapeInput` 设空 | `_NET_WM_STATE_ABOVE` + 轮询目标窗 `GetGeometry` | **未实现**。 |
| **Windows** | **Win32 `UpdateLayeredWindow`（`ULW_ALPHA`）**（主方案）<br>备选：DirectComposition / `eframe` 多视口 | `CreateWindowExW` 组合 `WS_EX_LAYERED \| WS_EX_TRANSPARENT \| WS_EX_TOPMOST \| WS_EX_NOACTIVATE \| WS_EX_TOOLWINDOW` + `WS_POPUP` + `SW_SHOWNOACTIVATE` | `GetClientRect` + `ClientToScreen` 跟踪客户区；预乘 `RGBA→BGRA` 写入可复用 `CreateDIBSection` 后调 `UpdateLayeredWindow`。<br>**防自抓**：单窗 WGC 不拍 Overlay；若后续引入整屏 DDA 需补 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` | **已写完待实测**（`crates/platform/src/windows/overlay.rs`）。<br>FF14 必须开**无边框窗口**（DX11 独占全屏下外部窗口盖不住游戏）。 |
| **macOS** | **AppKit 无边框 `NSWindow` + `CALayer`（`CGImage`）** | `window.setIgnoresMouseEvents(true)`、`isOpaque = false`、`backgroundColor = .clear`、`hasShadow = false` | `level = .floating`（或 `.statusBar`）、`collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]`、**`sharingType = .none`** 避免截屏拍到 Overlay | **占位**（`crates/platform/src/macos/mod.rs`）。目前只保存状态并提示需要主线程 AppKit 窗口集成；建 `NSWindow` 时必须关阴影（`hasShadow = false`），不然四周会有透明窗口阴影框。 |

## 3. 为什么不用现成跨平台 Overlay 库或 Hook 方案

三端窗口模型差异太大（尤其是 Wayland 不允许普通窗口自己定屏幕坐标），目前没有哪个 Rust Overlay 库能三端都好用：

| 方案 / Crate | 底层做法 | 三端表现 | 结论 |
| :--- | :--- | :--- | :--- |
| **`overlay`（`tiny-skia`）+ 平台原生宿主（当前做法）** | CPU 离屏渲染 + 系统原生透明穿透窗 | 不抢 GPU、不绑主窗口框架、Hyprland 已实测稳定、Win32/AppKit 宿主代码少 | **继续沿用** |
| **`eframe` / `winit` 多视口**（`show_viewport_deferred` + `with_transparent` + `with_mouse_passthrough` + `with_always_on_top`） | Win: `WS_EX_LAYERED \| WS_EX_TRANSPARENT`<br>macOS: `NSWindow.ignoresMouseEvents`<br>Linux: 普通 XDG-shell 窗口 | Windows 和 macOS 较快能跑；**Wayland 下基本不可用**（普通 XDG 窗口定不了全局坐标，也盖不住全屏游戏） | 仅作 Win/macOS 参考，还是共享 `tiny-skia` 更干净 |
| **`egui_overlay`** | 改过的 `GLFW`（`egui_window_glfw_passthrough`）+ `wgpu`/`three_d` | Win 可用；macOS 需 `wgpu` 且标题栏区域穿透有瑕疵；Linux **不支持 Wayland Layer-Shell** | **不用**：多引入一套 GLFW C 依赖和独立事件循环，和 `eframe` 主窗打架，Wayland 反而变差 |
| **`hudhook` / DirectX Present Hook** | DLL 注入并 Hook 游戏 DX11 `Present` | 仅 Windows，侵入游戏进程 | **不用**：违背外部只读原则，有封号风险 |

## 4. 内置显示预设

`config.json` 提供两种常用预设（见 `apps/icexiv-craft-helper/src/config.rs`）：

- **简洁模式（`clean`，默认）**：只开 `craft_hud` 和 `hotbar_highlight`，在画面上显示推荐动作、热键框和核心数值；
- **调试模式（`debug`）**：额外打开 `addon_layout`、`vision_roi` 和 `custom_rect`，用来核对 `.DAT` 坐标投影和 OCR 识别框是否对齐。
