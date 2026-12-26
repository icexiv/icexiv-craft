#import "notist/ssg": Page

@!Page {
    title: "总览",
    description: "platform 的分层设计、各平台截屏与 Overlay 当前状态、FFXIV 目录查找与自动更新策略。",
}

# 多平台支持总览

不同系统的截屏和 Overlay 机制差别很大，同一个系统下也会因为游戏显示模式（无边框窗口 vs 独占全屏）、合成器（Hyprland / KWin / GNOME Mutter / X11）和系统版本不同而表现不一，很难靠单个 API 或单个跨平台 crate 解决所有情况。

`platform` 按两层来组织：**操作系统层（Platform） × 后端实现层（Backend）**；Overlay 的绘图则独立放在纯 CPU 渲染的 `overlay` 里，各平台只负责把画好的帧贴到屏幕上。

## 分层设计

1. **平台层（`Platform`）**：区分 `Linux`、`Windows`、`macOS`，负责窗口查找（Hyprland 窗口地址 / Wayland toplevel / X11 `Window` / Win32 `HWND` / macOS `CGWindowID`）、点击穿透宿主配置（由上层通过 `PlatformHostConfig` 注入）和后端选择。FFXIV 安装与角色目录探测独立位于 `crates/ffprofile`。
2. **后端层（`CaptureBackend` / `OverlayBackend`）**：每个平台按优先级维护一组后端，默认自动回退，后续也允许用户在设置里查看和手动切换：
   - **Windows 截屏**：`WGC (主) → DXGI DDA (备) → GDI PrintWindow (旧系统兜底)`
   - **Linux 截屏**：`ext-image-copy-capture-v1 (Hyprland/新版 wlroots) → hyprland-toplevel-export-v1 → XDG Portal + PipeWire (GNOME/KDE) → X11 XCB/XShm`
   - **macOS 截屏**：`ScreenCaptureKit (主) → CoreGraphics CGWindowListCreateImage (旧版回退)`
   - **Overlay**：三端共用 `overlay`（`tiny-skia` CPU 离屏渲染预乘 `RGBA8888`），各平台各自写一层轻量原生窗口宿主。

## 当前实现状态

下表对照 `crates/platform/src/` 和 `crates/overlay/src/` 的现有代码，如实标出哪些已经真机测过、哪些只写完还没实测、哪些还在占位或规划中：

| 平台 | 功能 | 后端（`backend_name()`） | 当前状态 | 源码与说明 |
| :--- | :--- | :--- | :---: | :--- |
| **Linux (Hyprland / Wayland)** | 截屏 | `ext-image-copy-capture-v1` + `hyprland-toplevel-mapping-v1`（自动回退 `hyprland-toplevel-export-v1`） | **已实测** | `crates/platform/src/linux/capture.rs` & `wayland_capture.rs`；实机 `3365×1318` 约 `~30ms`，不弹权限框，断连后可重绑 |
| **Linux (Hyprland / wlroots)** | Overlay | `zwlr_layer_shell_v1`（`wayland-layer-shell`）+ 双缓冲 `wl_shm` + 空 `wl_region` 穿透 | **已实测** | `crates/platform/src/linux/overlay_host.rs` & `overlay_wayland.rs`；通过 Hyprland IPC 跟踪窗口位置，切工作区时提交透明空帧 |
| **Linux (GNOME / KDE Wayland)** | 截屏 | XDG Desktop Portal（`ashpd` + `restore_token`）+ PipeWire | **未实现** | 计划用来补齐非 Hyprland 的 Wayland 桌面 |
| **Linux (X11)** | 截屏 / Overlay | XCB `GetImage`/`XShm` + Override-Redirect ARGB `XShape` | **未实现** | 当前 Linux 只接了 Hyprland/Wayland |
| **Windows** | 截屏 | `windows-wgc`（`Windows.Graphics.Capture` + D3D11 staging + DWM 客户区裁剪；自动回退 `windows-printwindow` / `windows-bitblt`） | **已写完待实测** | `crates/platform/src/windows/capture.rs`；已关闭鼠标捕获（`SetIsCursorCaptureEnabled(false)`）与黄色边框（`SetIsBorderRequired(false)`，旧版静默忽略） |
| **Windows** | Overlay | `win32-layered-window`（`WS_EX_LAYERED \| WS_EX_TRANSPARENT \| WS_EX_TOPMOST \| WS_EX_NOACTIVATE \| WS_EX_TOOLWINDOW` + `UpdateLayeredWindow`） | **已写完待实测** | `crates/platform/src/windows/overlay.rs`；已实现预乘 `RGBA→BGRA` 可复用 DIB 提交和按需建窗（注：单窗 WGC 不拍 Overlay；如后续新增整屏 DDA，需补 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`） |
| **macOS** | 截屏 | `macos-coregraphics`（`CGPreflightScreenCaptureAccess` + `CGWindowListCreateImage`） | **已写完待实测（过渡）** | `crates/platform/src/macos/mod.rs`；带权限检查和 BGRA→RGBA 转换，但 `CGWindowListCreateImage` 在 macOS 15+ 已弃用受限 |
| **macOS** | 截屏 | `ScreenCaptureKit`（`SCK`） | **未实现** | macOS 12.3+/15+ 的目标主方案 |
| **macOS** | Overlay | `macos-nswindow-floating` | **占位** | `crates/platform/src/macos/mod.rs`；目前只保存状态并提示需要主线程 AppKit 窗口集成，尚未创建真实 `NSWindow` |

> 平台无关的 `overlay`（`tiny-skia` 场景结构、`LayerMask` 图层开关、HUD 和热键高亮渲染）与 `NoopOverlayBackend` 已经完成并有离线单元测试覆盖。

## 模块结构与规划

当前 `crates/platform/src/` 已按三原语（`WindowInspector` / `FrameSource` / `OverlaySurface`）组织，各平台后端目录如下：

```text
crates/platform/src/
├── primitives.rs             # WindowInspector / FrameSource / OverlaySurface 原语
├── pipeline.rs               # CapturePipeline / OverlayCoordinator 编排
├── windows/
│   ├── inspector.rs          # Win32 HWND 枚举与 Per-Monitor V2 DPI 几何查询
│   ├── capture.rs            # WGC 主方案 + PrintWindow / BitBlt 回退
│   └── overlay.rs            # Win32 UpdateLayeredWindow 透明点击穿透宿主
├── linux/
│   ├── capture.rs            # ext-image-copy-capture-v1 + hyprland-toplevel-export-v1（已实测）
│   └── overlay_host.rs       # zwlr_layer_shell_v1（Hyprland / wlroots，已实测）
└── macos/
    └── mod.rs                # CoreGraphics 截屏（后续切换 ScreenCaptureKit + AppKit NSWindow）
```

## FFXIV 目录查找（`ffprofile::FfxivDataLocator`）

`FfxivDataLocator`（`crates/ffprofile/src/locator.rs`，不依赖 GUI 或窗口后端）按固定顺序扫描 `FFXIV_CHR*` 角色配置目录和 `sqpack` 游戏安装目录：

| 平台 | 配置目录（`FFXIV_CHR*`）查找顺序 | 游戏目录（`sqpack`）查找顺序 | 状态 |
| :--- | :--- | :--- | :---: |
| **Linux** | 1. 用户指定路径<br>2. `~/.eorzea/config.toml`（Wine `prefix` 和 `game_path`）<br>3. XIVLauncher Core（`~/.xlcore/ffxivConfig`）<br>4. 常见 Wine/Lutris 路径（`~/Games/ffxiv/...`、`~/Documents/My Games/...`） | 用户指定 → `~/.eorzea/config.toml` → `~/.xlcore/ffxiv` / `~/Games/ffxiv` / Steam Linux | **已实测** |
| **Windows** | 1. 用户指定路径<br>2. `SHGetKnownFolderPath(FOLDERID_Documents)` 下的 `My Games\FINAL FANTASY XIV - A Realm Reborn`<br>3. `%USERPROFILE%\Documents\My Games\FINAL FANTASY XIV - A Realm Reborn` | 用户指定 → 盛趣国服（`C:\` / `D:\Program Files (x86)\上海数龙科技有限公司\最终幻想XIV`）→ 国际服 → Steam → WeGame | **已写完待实测** |
| **macOS** | 1. 用户指定路径<br>2. XIV on Mac Wine 前缀（`~/Library/Application Support/XIV on Mac/wineprefix`）<br>3. 官方 CrossOver 瓶（`FINAL FANTASY XIV ONLINE/Bottles/...`）<br>4. `~/.eorzea/config.toml` | 用户指定 → `~/.eorzea/config.toml` → `~/Library/Application Support/XIV on Mac/ffxiv` | **已写完待实测** |

## 自动更新（`updater`）

`crates/updater` 是无应用硬编码的通用更新库，清单地址、构建标识、暂存目录、User-Agent 与只读卷提示文案由 `apps/icexiv-craft-helper/src/app_meta.rs` 通过 `UpdaterConfig` 注入，当前桌面端读取 `icexiv-craft-helper.json`（`schema: 1`）：

| 平台标识（`platform_key`） | 压缩包格式 | 替换与重启方式 | 只读环境处理 |
| :--- | :--- | :--- | :--- |
| `linux-x86_64` | `.tar.gz`（也支持识别 `.AppImage`） | 解压校验到暂存目录，原子 `rename` 替换原二进制，失败则回滚 | 检测到 `/nix/store` 或 `nix-package` 特性时切为 `Distribution::Nix`，只提示有新版，不改写文件 |
| `windows-x86_64` | `.zip` | 把旧 `.exe` 改名为 `.old`，写入新 `.exe`，拉起新进程并带 `--cleanup-old` 清理旧文件 | 安装目录不可写时返回 `ManualUpdateReason::ReadOnlyInstallDir` |
| `macos-aarch64` / `macos-x86_64` | `.app.tar.gz` | 解压校验 `icexiv-craft-helper.app`，原子替换目录并在失败时回滚 | 在只读卷（如 DMG / App Translocation）运行时返回 `ReadOnlyMacOsVolume`，提示拖到 `/Applications` |

更新清单字段和镜像地址见[模型与更新](../distribution/rl-and-release.md)。

## 相关章节

- [截屏](capture.md)
- [Overlay](overlay.md)
