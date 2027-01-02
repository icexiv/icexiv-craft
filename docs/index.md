#import "notist/ssg": Page

@!Page {
    title: "简介",
    description: "icexiv-craft 统一单仓结构、只读约束、基于 icexiv-data 的配方库、离线 --sim 调试模式与常用命令。",
}

# 简介

`icexiv-craft` 是《最终幻想 XIV》生产模拟、CPU 强化学习推理/训练与跨平台外部只读桌面生产助手的统一 Cargo workspace。核心能力按职责拆分为 11 个库 crate 与 2 个可执行程序（桌面端 `icexiv-craft-helper` 与训练/评测工具 `icexiv-craft-rl`），底层 `.DAT`、`FFXIV.cfg` 及游戏 Excel 配方表统一通过 `icexiv-data` 读取。

## 只读原则

桌面端在代码和依赖上都只做外部读取，不碰游戏进程，也不发任何输入：

- **只读输入源**：只通过系统图形接口截取游戏窗口画面，并只读解析本地 `.DAT` / `FFXIV.cfg` / `sqpack` 文件；
- **不做键鼠模拟**：不引入任何键盘或鼠标注入 API（例如 Windows 侧不启用 `Win32_UI_Input_KeyboardAndMouse`）；
- **不注入游戏进程**：不做 DLL 注入、DirectX Hook 或进程内存读写；
- **附加功能默认关闭**：Overlay 和 Local API 默认关闭，需要时由用户在设置里打开；
- **无 `unsafe` 核心库**：`craft-sim`、`craft-rl`、`ffprofile`、`vision`、`craft-session`、`overlay`、`local-api`、`rl-models`、`updater`、`telemetry` 与 `icexiv-craft-rl` 均启用 `#![forbid(unsafe_code)]`。

## 仓库目录结构

```text
icexiv-craft/
├── crates/
│   ├── craft-sim/              # 纯 FF14 制作物理模拟、11球转移模型、预设与工匠档案（零 RL/GUI 依赖）
│   ├── craft-rl/               # ICXV abi=1/2（model-v1 & model-v2）推理、HybridMcts / SH-Det / PUCT 搜索、robust_macro 宏求解引擎与 ModelManifest
│   ├── ffprofile/              # 跨平台 FF14 目录探测、.DAT/FFXIV.cfg 快照与 ADDON.DAT 几何投影（依赖 icexiv-data::dat）
│   ├── overlay/                # 平台无关的 tiny-skia 预乘 RGBA8888 离屏渲染核（零 workspace 依赖）
│   ├── platform/               # 跨平台只读窗口抓取与点击穿透 Overlay 宿主（仅依赖 overlay）
│   ├── vision/                 # 制作窗口 OCR、11 种状态球识别、Buff/GCD 检测与技能热键映射（依赖 craft-sim, ffprofile）
│   ├── craft-session/          # 实时状态追踪、防抖与基于 icexiv-data 的本地/离线配方库与反查
│   ├── rl-models/              # 模型清单拉取、双镜像下载、ABI 检查、本地探测与热切换（依赖 craft-rl）
│   ├── telemetry/              # 本地 WAL SQLite 制作记录、去隐私上报与离线回放（依赖 craft-sim, vision）
│   ├── local-api/              # Local API v1 协议、RFC 6455 WebSocket 与可选 127.0.0.1 只读服务
│   └── updater/                # 参数化的跨平台双镜像自动更新引擎
├── apps/
│   ├── icexiv-craft-helper/    # egui (eframe 0.33) 桌面程序、--sim 调试模式与无头自检
│   └── icexiv-craft-rl/        # CPU RL 训练、840 局评测、export-recipes 与 model_manifest 工具
├── models/                     # 公开模型注册表（registry.toml）与清单（manifest.json）
├── scripts/                    # 客户端打包（release.py）与模型校验暂存（publish_models.py）
└── docs/                       # Notist 文档站
```

## 编译与运行

```sh
cargo build --release -p icexiv-craft-helper
./target/release/icexiv-craft-helper
```

### 离线调试模式（`--sim`）

修改界面、主题、曲线或热键提示时不需要启动游戏，可以直接运行 `--sim`（复用真实的在线求解器与状态球模拟器，使用内存 SQLite，且不写回 `config.json`）：

```sh
# 默认打开高难制作中盘场景（live）
cargo run -p icexiv-craft-helper -- --sim

# 指定初始场景：live | idle | complete | broken | missing-hotbar
cargo run -p icexiv-craft-helper -- --sim --sim-scene missing-hotbar
```

### 常用 CLI 参数

```sh
# 打印版本、commit、平台标识与更新清单地址
cargo run -p icexiv-craft-helper -- --version

# 无头自检（平台后端、Overlay 渲染、本地模型、更新配置）
cargo run -p icexiv-craft-helper -- --self-check

# 从本地游戏 sqpack 重新导出离线配方快照（通过 icexiv-data）
cargo run -p icexiv-craft-rl --bin icexiv-craft-rl -- export-recipes \
  --sqpack /path/to/ffxiv/game/sqpack \
  --out crates/craft-session/data/recipes.icexiv.gz

# 校验模型清单（支持 --metadata-only 无权重校验，或带本地 artifacts/ 的完整 ICXV 校验）
cargo run -p icexiv-craft-rl --bin model_manifest -- --verify models/manifest.json --metadata-only
```

### 本地文件路径

| 用途 | Linux / macOS 默认路径 | Windows 默认路径 | 覆盖方式 |
| :--- | :--- | :--- | :--- |
| 配置文件 | `~/.config/icexiv-craft-helper/config.json` | `%APPDATA%\icexiv-craft-helper\config.json` | — |
| 制作记录库（SQLite WAL） | `~/.local/share/icexiv-craft-helper/history.db` | `%LOCALAPPDATA%\icexiv-craft-helper\history.db` | `ICEXIV_CRAFT_HELPER_HISTORY_DB` |
| 模型目录 | `~/.config/icexiv-craft-helper/models/` | `%APPDATA%\icexiv-craft-helper\models\` | `ICEXIV_CRAFT_HELPER_MODELS_DIR` |
| 缓存与更新暂存 | `~/.cache/icexiv-craft-helper/` | `%LOCALAPPDATA%\icexiv-craft-helper\cache\` | — |
| 本地游戏 SqPack（可选） | — | — | `ICEXIV_FFXIV_SQPACK_DIR` |
| Local API（默认关闭） | `http://127.0.0.1:17410` | `http://127.0.0.1:17410` | `config.json` 的 `local_api_enabled` / `local_api_port` |

## 本地预览文档

文档用 Notist（`Notist.toml`）构建：

```sh
notist check docs/
notist ssg build
notist ssg serve
```
