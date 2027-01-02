# icexiv-craft

《最终幻想 XIV》生产模拟、CPU 强化学习推理/训练与跨平台外部只读桌面生产助手的统一 Cargo workspace。

## 仓库结构

```text
icexiv-craft/
├── crates/
│   ├── craft-sim/              # 纯 FF14 制作物理模拟器、11球状态与转移模型、预设与工匠档案（零 RL/GUI 依赖）
│   ├── craft-rl/               # ICXV abi=1/2（model-v1 & model-v2）推理、HybridMcts / SH-Det / PUCT 搜索、robust_macro 宏求解引擎与 ModelManifest
│   ├── ffprofile/              # 跨平台 FF14 目录探测、.DAT/FFXIV.cfg 快照与 ADDON.DAT 几何投影（依赖 icexiv-data::dat）
│   ├── overlay/                # 平台无关的 tiny-skia 离屏 2D 渲染核
│   ├── platform/               # 跨平台只读窗口抓取与点击穿透浮层宿主（仅依赖 overlay）
│   ├── vision/                 # 制作窗 OCR、11球/Buff/GCD 识别与热键映射（依赖 craft-sim, ffprofile）
│   ├── craft-session/          # 实时状态追踪、防抖与基于 icexiv-data 的本地/离线配方库与反查
│   ├── rl-models/              # 在线模型清单拉取、双镜像校验、ABI 门控与热切换（依赖 craft-rl）
│   ├── telemetry/              # 本地 WAL SQLite 历史库、去隐私上报与离线回放（依赖 craft-sim, vision）
│   ├── local-api/              # 127.0.0.1 本地只读 HTTP/WebSocket 服务
│   └── updater/                # 参数化跨平台双镜像自动更新器
├── apps/
│   ├── icexiv-craft-helper/    # egui 桌面端只读生产助手（二进制名 icexiv-craft-helper）
│   └── icexiv-craft-rl/        # CPU RL 训练、840 局评测、配方表导出与模型清单工具（二进制名 icexiv-craft-rl）
├── models/
│   ├── registry.toml           # 公开 ICXV 模型注册表
│   └── manifest.json           # 生成的模型清单（schema v1）
├── scripts/
│   ├── release.py              # 客户端三端打包与更新清单生成
│   └── publish_models.py       # RL 模型 ICXV/SHA-256 校验与发布暂存
└── docs/                       # Notist 文档站
```

## 只读约束

桌面端严格保持外部只读：仅通过系统图形接口截屏并只读解析本地 `.DAT` / `FFXIV.cfg` / `sqpack` 数据文件，不做进程注入、内存读写或键鼠模拟；Overlay 与 Local API 默认关闭，由用户在设置中按需启用。

## 配方数据来源（`icexiv-data`）

配方反查与训练采样均通过 [`icexiv-data`](https://github.com/icexiv/icexiv-data) 解码真实游戏 Excel 表（`Recipe`、`RecipeLevelTable`、`GathererCrafterLvAdjustTable`、`Item`、`WKSMissionUnit`、`WKSMissionRecipe`、`WKSMissionToDo`）：

- **本机实时读取**：设置 `ICEXIV_FFXIV_SQPACK_DIR=/path/to/ffxiv/game/sqpack` 后，`craft-session` 与 `icexiv-craft-rl` 可直接通过 `icexiv-data` 读取本地游戏文件；
- **离线快照**：无本机游戏文件时（CI、单元测试、`--sim`、离线评测），自动加载仓库内嵌入的压缩快照 [`crates/craft-session/data/recipes.icexiv.gz`](crates/craft-session/data/recipes.icexiv.gz)（由真实游戏 SqPack 导出，含 13,892 条有效配方、800 条配方等级、1,584 条宇宙探索配方与 184 条宇宙稳手配方）。

重新从本机游戏导出离线快照：

```sh
cargo run -p icexiv-craft-rl --bin icexiv-craft-rl -- export-recipes \
  --sqpack /path/to/ffxiv/game/sqpack \
  --out crates/craft-session/data/recipes.icexiv.gz
```

## 双发布流与下载入口

客户端与 RL 模型在同一仓库内通过互不冲突的 Tag 命名空间独立发布，并共用 `icexiv/.github` 的 `mirror-release.yml` 同步至国内 CDN：

| 发布流 | 触发条件 | GitHub Release Tag | 公开清单 | 1:1 下载路径 |
| :--- | :--- | :--- | :--- | :--- |
| **桌面客户端**（`icexiv-craft-helper`） | 推送 `main` / 推送 `v*` Tag | `dev-build` / `v0.2.0` 等 | `https://icexiv.top/downloads/icexiv-craft-helper.json` | `https://cdn.icexiv.top/releases/icexiv-craft/<tag>/<filename>` |
| **RL 模型**（`icexiv-craft-rl`） | 推送 `model-*` Tag | `model-v2`、`model-v1-1231`、`model-v1` 等 | `https://icexiv.top/downloads/icexiv-craft-rl.json` | `https://cdn.icexiv.top/releases/icexiv-craft/<model-tag>/<filename>` |

模型权重文件不提交进 Git（`artifacts/` 已写入 `.gitignore`），本地校验可将对应权重（如 `craft-rl-v2.icxv`、`craft-rl-v1-1231.icxv`）放到 `artifacts/` 目录下。

## 常用命令

```sh
# 工作区检查与测试
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 桌面端无头自检与离线调试
cargo run -p icexiv-craft-helper -- --version
cargo run -p icexiv-craft-helper -- --self-check
cargo run -p icexiv-craft-helper -- --sim

# RL 模型清单校验与脚本测试
cargo run -p icexiv-craft-rl --bin model_manifest -- --verify models/manifest.json --metadata-only
python3 -m unittest discover -s scripts/tests -v
python3 scripts/release.py --dry-run
python3 scripts/publish_models.py --metadata-only --manifest models/manifest.json

# 文档检查与构建
notist check docs/ && notist ssg build
```

## 致谢

- **[Raphael XIV](https://www.raphael-xiv.com/)**（[KonaeAkira/raphael-rs](https://github.com/KonaeAkira/raphael-rs)）：生产模拟规则参考与确定性求解基线参考。
- **[FFXIV-Best-Craft](https://tnze.yyyy.games/)**（[Tnze/ffxiv-best-craft](https://github.com/Tnze/ffxiv-best-craft)）：《最终幻想 XIV》中文生产模拟器与求解器参考。
- **[Craftimizer](https://github.com/WorkingRobot/Craftimizer)**：多流派对比基准中的 MCTS 求解参考。
- **[icexiv-data](https://github.com/icexiv/icexiv-data)**：提供本地 `.DAT`、`FFXIV.cfg`、SqPack 与 Excel（EXH/EXD）纯 Rust 解码能力。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。本项目与 SQUARE ENIX、盛趣游戏无隶属关系。
