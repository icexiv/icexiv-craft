#import "notist/ssg": Page

@!Page {
    title: "截屏",
    description: "Windows / Linux / macOS 窗口截屏方案对比、现成 Rust 库评估与各平台注意事项。",
}

# 截屏

制作识别只需要 `2–10 Hz` 的低频采样（目前后台轮询间隔是 `220ms`，见 `apps/icexiv-craft-helper/src/runtime.rs`），不需要 60fps 录屏。选型时主要看五点：尽量不反复弹权限窗、DX11 无边框全屏不黑屏、窗口被遮挡时也能抓、不要把自己的 Overlay 抓进去、尽量少占 CPU 和 GPU。

## 1. 各平台方案对比

| 平台 | 方案 | 抓取范围 | FF14（DX11 无边框全屏） | 优点 | 已知问题与限制 | 定位 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Windows** | **WGC**（`Windows.Graphics.Capture`） | 单窗口 `HWND` | **很好**（DWM 合成直抓，不黑屏） | 硬件加速、支持被遮挡窗口、多屏干净、不需管理员权限、自动关闭鼠标与黄框 | 需 Win10 1903+；Win10 旧版会有黄色录制边框（Win10 2104+/Win11 已通过 `SetIsBorderRequired(false)` 关闭）；独占全屏不行，需无边框窗口 | **主方案** | **已写完待实测**（`windows/capture.rs`） |
| **Windows** | **DXGI Desktop Duplication（DDA）** | 整块显示器 | 良好（抓整屏后按客户区裁剪） | 开销低、纯 GPU 缓冲 | 只能抓整屏，**会把 Overlay 和顶层弹窗一起拍进去**，必须配合 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`；双显卡笔记本跨 GPU 容易初始化失败 | **备选** | 未实现 |
| **Windows** | **GDI `PrintWindow` / `BitBlt`** | 单窗口 `HWND` | **差（容易黑屏或定格）** | 几行 Win32 代码、老系统也能跑 | **DX11 Flip-Model 下大概率黑屏或画面不动**，仅作自动兜底 | **兜底** | **已写完待实测**（`windows/capture.rs`） |
| **Linux (Wayland)** | **`ext-image-copy-capture-v1`** | 单窗口 toplevel / 显示器 | **很好**（实机 `3365×1318` 约 `~30ms`，不弹窗） | `wayland-protocols` 新标准，无权限弹窗，支持后台单窗直抓；配合 `hyprland-toplevel-mapping-v1` 按 64-bit 地址精确匹配窗口 | 目前主要 Hyprland 和新版 wlroots 可用；GNOME Mutter 不开放无权限直抓 | **主方案（Hyprland / wlroots）** | **已实测**（`wayland_capture.rs`） |
| **Linux (Wayland)** | **`hyprland-toplevel-export-v1` / `wlr-screencopy`** | 单窗口 / 显示器 | 良好 | 兼容旧版 Hyprland / Sway | 私有或旧协议，正在被 `ext-image-copy-capture-v1` 替代 | **回退（旧 wlroots）** | **已实测**（Hyprland 回退） |
| **Linux (Wayland)** | **XDG Desktop Portal（`ashpd`）+ PipeWire** | 单窗口 / 显示器（用户选择） | **稳定通用**（GNOME / KDE / Hyprland 都能用） | 桌面无关，支持保存 `restore_token`（首次选过窗口后重启免再弹窗） | 第一次必须弹系统选择窗；依赖系统 PipeWire 和 `libpipewire` | **规划（GNOME / KDE）** | 未实现 |
| **Linux (X11)** | **XCB / `x11rb`**（`GetImage` / `XShm` / `XComposite`） | 单窗口 `Window` | 良好 | 无权限弹窗，传统 X11 都能用 | 窗口被遮挡时 `GetImage` 会拍到上层窗，需要 `XComposite` 离屏重定向 | **规划（X11）** | 未实现 |
| **macOS** | **ScreenCaptureKit（`SCK`）** | 单窗口 / 显示器 | **很好**（XIVonMac / Wine 窗口正常） | 苹果官方现代接口，硬件加速，Retina 缩放准确，macOS 15+ 完整支持 | 需 macOS 12.3+ 和“屏幕录制”权限（可用 `CGPreflightScreenCaptureAccess` 预检）；需处理最小化和 Space 切换 | **主方案** | 未实现 |
| **macOS** | **CoreGraphics `CGWindowListCreateImage`** | 单窗口 `CGWindowID` | 一般（CPU 拷贝开销高） | 同步调用简单 | **macOS 15+ 已弃用受限**，高分屏易掉帧 | **旧版回退** | **已写完待实测**（`macos/mod.rs`） |

## 2. 平台注意点

### Windows

- **WGC 主方案 + GDI 兜底**：当前 `crates/platform/src/windows/capture.rs` 已直接基于 `windows 0.61` 实现 `WgcFrameSource`（`Windows.Graphics.Capture` + D3D11 staging texture + DWM 客户区裁剪）作为主方案，失败时依次回退 `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)` 与 `BitBlt`。
- **关闭鼠标捕获与录制黄框**：`WgcFrameSource` 已在启动捕获前调用 `SetIsCursorCaptureEnabled(false)`（防止鼠标悬停遮挡 OCR 数字）与 `SetIsBorderRequired(false)`（Win10 2104+ / Win11 隐藏黄色边框，旧版本调用失败时静默忽略）。
- **避免拍到自己的 Overlay**：单窗口 WGC 只抓游戏 `HWND` 自身，不会拍到独立顶层 Overlay；如果后续增加整屏抓取（DDA），需要为 Overlay 窗口补调 `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`（`0x00000011`，Win10 2004+）。

### Linux

- **Hyprland / wlroots**：当前 `crates/platform/src/linux/wayland_capture.rs` 默认走 `CaptureBackend::Auto`，优先 `ext_image_copy_capture_v1`（配合 `ext_foreign_toplevel_list_v1` + `hyprland_toplevel_mapping_v1` 绑定 64-bit 窗口地址，避免同名窗口错绑），旧合成器自动回退到 `hyprland_toplevel_export_v1`。已支持 12 种 32-bit `wl_shm::Format`（含 `Argb8888` / `Xrgb8888` / `Abgr2101010` 等 HDR 10-bit 缓冲），并处理了行对齐 `stride` 和 `y_invert`。
- **GNOME / KDE Wayland**：GNOME Mutter 不允许普通应用直接用 `ext-image-copy-capture-v1`，要支持普通 Linux 桌面需要补一个 `ashpd`（ScreenCast Portal）+ `pipewire-rs` 后端，把 `restore_token` 存到本地，避免每次启动都重新弹窗授权。

### macOS

- **录屏权限检查**：当前 `crates/platform/src/macos/mod.rs` 在截屏前会先调 `CGPreflightScreenCaptureAccess()`，没授权就返回 `PlatformError::PermissionDenied` 和提示，避免静默拿到空图。
- **Retina 缩放**：切到 `SCScreenshotManager` / `SCStream` 后，需要把抓到的像素尺寸和 `backingScaleFactor` 与 `ffprofile` 的 `AddonGeometryProjector` 界面坐标投影对上。

## 3. 现成 Rust 库评估

| Crate | 底层接口 | 意见 | 优缺点 |
| :--- | :--- | :---: | :--- |
| **`windows-capture`** | Windows **WGC** | **推荐做 Windows WGC 后端** | 专注 WGC，封装好了单窗口 `HWND` 捕获和 Win11 `IsBorderRequired` 隐藏黄框，省掉大量 WinRT COM / D3D11 样板代码。 |
| **`cidre` / `screencapturekit-rs`** | macOS **ScreenCaptureKit** | **推荐做 macOS SCK 后端** | `cidre` 无需 Swift 运行时，封装了 `SCStream` 和 `SCScreenshotManager`（按需抓单帧很适合 `2–10 Hz` 节奏）。 |
| **`xcap`** | Win: DXGI + 可选 `wgc` feature<br>macOS: ScreenCaptureKit（`objc2`）<br>Linux: XCB + Wayland (Mutter/KWin/Portal) | **可作 Win/macOS/X11 参考或快速方案，不建议拿来管 Linux Hyprland** | API 简单、维护活跃、直接给 RGBA；但 Windows 默认走 DXGI（需要显式开 `wgc` feature 并实测 DX11 单窗），Linux 下对 Hyprland 无弹窗 `ext-image-copy-capture-v1` 的控制也不如现有实现直接。 |
| **`ashpd` + `pipewire-rs`** | Linux Wayland Portal + PipeWire | **推荐做 GNOME/KDE 后端** | 标准协议，支持 `restore_token` 持久化；只在 Linux 下引入，不影响 Win/macOS 编译。 |
| **`scap`** | Win WGC / macOS SCK / Linux PipeWire | **偏重，暂不用** | 面向 60fps 持续录屏，强绑定 Linux PipeWire 编译依赖，对低频 OCR 来说太重，也会增加 CI 和 Nix 打包成本。 |
| **`scrap` / `screenshots` / `pinray`** | 跨平台 | **不用** | `scrap` 和 `screenshots` 基本不更新或停留在老 API；`pinray` 还太早期。 |

## 4. 选型小结

上层保持 `WindowCapturer` 统一接口，各平台各自选最合适的后端，不把三端交给单个封装库：

1. **Linux**：保留已经实测可用的 `ext-image-copy-capture-v1` + `hyprland-toplevel-export-v1`，后面按需补 `ashpd + pipewire-rs`（GNOME/KDE）和 `x11rb`（X11）。
2. **Windows**：已直接基于 `windows 0.61` 封装 WGC 做主方案，`PrintWindow` 与 `BitBlt` 留作自动兜底。
3. **macOS**：用 `cidre` / `screencapturekit-rs`（或 `xcap` 的 SCK 路径）替换 `CGWindowListCreateImage`。
