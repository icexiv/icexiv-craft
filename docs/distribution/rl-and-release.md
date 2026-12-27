#import "notist/ssg": Page

@!Page {
    title: "模型与更新",
    description: "ICXV v1 权重文件格式、model-* 分层版本号发布流与 v*/dev-build 客户端发布流的双轨对齐规范。",
}

# 模型与更新

在统一的 `icexiv-craft` 仓库中，桌面客户端（`icexiv-craft-helper`）与 RL 模型权重通过互不冲突的两套 GitHub Release Tag 命名空间独立发布：客户端使用 `v*` / `dev-build`，模型使用 `model-*`。两者均通过 `icexiv/.github/.github/workflows/mirror-release.yml@main` 同步至国内 CDN，保持 1:1 对称路径。

## 1. `ICXV` 权重格式（`abi_version = 1`）

权重解析与推理位于 `crates/craft-rl/src/model_v1.rs` 与 `crates/craft-rl/src/neural.rs`（`#![forbid(unsafe_code)]`），当前客户端支持上限为 `APP_MAX_ABI = ICXV_MAX_ABI = 1`。

### 二进制格式（Little-Endian）

```text
+------------------------------------------------------------------------+
| 0..4      | Magic: b"ICXV"                                             |
| 4..64     | 64B 定长头部：abi_version / flags / weight_dtype (FP16/32)  |
|           | backbone_id (PreLnSilu / PreLnSwiGlu) / feature_dim (128)  |
|           | hidden_dim / ff_dim / num_blocks / num_actions (38)        |
|           | num_value_logits (>= 8) / feature_mask_lo/hi               |
|           | tensor_offset / tensor_bytes                               |
| 64..T     | TLV 元数据段：ACTION_TABLE / FEATURE_SCHEMA / HEAD_SPEC    |
|           | （可选 FILM_SPEC / METADATA_JSON）                          |
| T..T+B    | 打包权重张量区（stem / blocks / head_ln / policy / value）   |
| EOF-40..  | 40B 双校验尾：fnv1a_64 (8B) + sha256(prefix) (32B)          |
+------------------------------------------------------------------------+
```

### ABI v1 特征、动作与价值头

| 项目 | 规格 | 说明 |
| :---: | :---: | :--- |
| **输入特征** | `128d` | 完整制作状态、4 维效用权重、进度/品质解析特征、球色 10 维状态与次步条件转移分布、`FinalAppraisal` / `MaterialMiracle` / `TrainedEye` 编码与 `speed_pref_u` |
| **动作空间** | `38` | `ExpertAction::ALL` 全部 38 个制作动作（在原 35 动作基础上补齐 `FinalAppraisal`、`TrainedEye`、`MaterialMiracle`） |
| **价值头** | `8 logits` | `URaw`、`ESteps`、`PComp`、`PFull`、`EQualityRatio`、`PTier1`、`PTier2`、`PTier3` |
| **存储精度** | `FP16` / `FP32` | 默认分发 FP16（`Model A 192/3B` 仅 `522,032 B`），加载后转为堆/栈 SIMD `f32` 执行推理 |

## 2. 模型清单与分层版本规范（`manifest.json` v1）

模型清单结构与解析位于 `crates/craft-rl/src/manifest.rs`，下载、校验与热切换位于 `crates/rl-models/src/lib.rs`。

### 分层版本号与 Tag 映射

模型版本号遵循统一分层规则，严格与 `abi_version` 绑定（`X == abi_version`，`Y == 0` 必须省略 `.0`，不带前导零，日期 `MMDD` 必须为有效月日）：

| 场景 | 版本号格式 | GitHub Release Tag | 权重文件名 |
| :--- | :--- | :--- | :--- |
| 主线正式版（首个或大架构升级） | `vX`（如 `v1`、`v2`） | `model-v1`、`model-v2` | `craft-rl-v1.icxv`、`craft-rl-v2.icxv` |
| 同主次版本热修 / 重训刷新 | `vX-MMDD`（如 `v1-1230`） | `model-v1-1230` | `craft-rl-v1-1230.icxv` |
| 同 ABI 架构迭代（换骨架/加宽加深） | `vX.Y`（`Y >= 1`，如 `v1.1`） | `model-v1.1` | `craft-rl-v1.1.icxv` |
| `vX.Y` 热修 / 重训刷新 | `vX.Y-MMDD`（如 `v1.1-0115`） | `model-v1.1-0115` | `craft-rl-v1.1-0115.icxv` |

- **全序排序规则**：按 `(major, minor, date_mmdd)` 降序排列，同 `(major, minor)` 下无日期早于带日期（例如 `v1 < v1-1228 < v1-1230 < v1.1 < v1.1-0115 < v2`）；
- **按条目向前兼容**：解析远端 `models/manifest.json` 时，如未来清单同时包含当前 `abi_version = 1` 模型以及更新的 `abi_version > APP_MAX_ABI` 或未知 `format` 的新条目，客户端**绝不整份拒收清单**，而是按条目判定兼容性（兼容条目正常可选/可下载/可自动更新，未来不兼容条目单条标为「需升级客户端」）；
- **首版 `model-v1` 双源路径**：
  - 国内 CDN：`https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv`
  - GitHub Release：`https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv`

### 校验与本地查找顺序

- `schema_version` 必须为 `1`，已支持条目 `format` 为 `"icxv"`，清单上限 `256 KiB`，单模型上限 `64 MiB`，本地清单缓存 `6 小时`；
- 下载地址仅允许 `https://`，下载后先校验体积与整文件 SHA-256，再完整解析 `ICXV` 头、TLV 与 40B 双校验尾（FNV-1a-64 + SHA-256），通过后写入 `ActiveModelStore` 完成热切换；
- 权重文件不提交进 Git（`artifacts/` 在 `.gitignore` 中忽略）。本地开发依次探测用户模型目录、`ICEXIV_CRAFT_RL_DIR`、当前工作区 `artifacts/` 及同级目录（匹配 `.icxv` 文件）。

## 3. 双发布流与镜像地址

两个发布工作流互不冲突（`release-models.yml` 固定 `make_latest: false`，不会覆盖客户端的 `releases/latest`）：

| 类型 | 触发器 | 国内清单（`no-cache`） | 国内 CDN 镜像（`immutable`） | GitHub 回退 |
| :--- | :--- | :--- | :--- | :--- |
| **桌面端安装包**（`icexiv-craft-helper`） | `push: [main]`（`dev-build`）<br>`tags: [v*]`（正式版） | `https://icexiv.top/downloads/icexiv-craft-helper.json` | `https://cdn.icexiv.top/releases/icexiv-craft/<tag>/<filename>` | 清单：`.../icexiv/icexiv-craft/releases/latest/download/icexiv-craft-helper.json`<br>包体：`.../icexiv/icexiv-craft/releases/download/<tag>/<filename>` |
| **RL 模型**（`icexiv-craft-rl`） | `tags: [model-*]` | `https://icexiv.top/downloads/icexiv-craft-rl.json` | `https://cdn.icexiv.top/releases/icexiv-craft/<model-tag>/<filename>` | 清单：`raw.githubusercontent.com/icexiv/icexiv-craft/main/models/manifest.json`<br>权重：`.../icexiv/icexiv-craft/releases/download/<model-tag>/<filename>` |

### 客户端更新清单规则（`icexiv-craft-helper.json`）

清单由 `scripts/release.py` 生成，由 `crates/updater/src/lib.rs` 校验（端点与构建元数据由 `apps/icexiv-craft-helper/src/app_meta.rs` 注入 `UpdaterConfig`）：

- 顶层字段：`schema: 1`、`source: "cdn" | "github"`、`channels: { stable, dev }`；
- 每个平台（`linux-x86_64` / `windows-x86_64` / `macos-aarch64` / `macos-x86_64`）携带 64 位小写 hex `sha256`、`size`（`<= 256 MiB`）、主 `url` 与 `fallback_url`，解压时拒绝路径穿越与符号链接逃逸；
- **`dev-build` 单版本滚动覆盖规范**：
  - 推送 `main` 时，`version` 与 `tag` 固定为 `dev-build`，4 平台资产文件名固定不含 commit hash 或 build 号（`icexiv-craft-helper-dev-build-<platform>.<zip|tar.gz|app.tar.gz>`）；
  - 每次发布 `dev-build` 前自动清空 GitHub Release `dev-build` 下的全部旧资产，并更新 Release 标题（`icexiv-craft-helper dev-build (<sha7>)`）和描述（包含完整 commit、GitHub Actions 构建记录链接、构建时间、近期变更摘要与 SHA-256 校验表），保证该 Release 仅保留最新一套资产与 `icexiv-craft-helper.json`；
  - 应用内 `crates/updater` 对 `dev` 通道优先通过单调递增的 `(build, attempt)` 与 `commit` 判定新版本（缺失 `build` 时回退至 `commit` + `published_at`），下载阶段以 `size` + `sha256` 校验防御 CDN 陈旧缓存并自动回退至 GitHub Release；
- NixOS（`/nix/store` 或 `--features nix-package`）与只读安装目录/只读 macOS 卷自动降级为只检查更新，不执行原地替换。

## 4. `craft-rl-v1` 模型卡、评测口径与校准说明

### 4.1 权重规格与推理搜索引擎

- **`craft-rl-v1.icxv`（`model-v1`，`ICXV abi=1`）**：
  - 架构：`128d / 192h / 3×PreLnSilu Block / 38 actions / 8 value logits`（FP16 权重存储）；
  - 参数量与体积：`257,518` 参数，`522,032 B`（`~510 KiB`）；
  - 校验摘要：`sha256 = 89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a`，`fnv1a_64 = 0521ad1744f066ce`。
- **推理搜索引擎**：直接配合 `crates/craft-rl` 推理搜索引擎运行（默认引擎 `RL-PUCT`，含显式 Chance-Node DAG、32k 有界 TT、跨步树复用、独立 MIT `ProgressFinishOracle` 确定性收尾及 `CollectibleGoalMode::{MultiTier, TopTier}` 目标预设）。

### 4.2 评测状态与复现命令

- **56 题外部基准（`craft-solver-bench`）与站内 840 局评测**：当前 `craft-rl-v1.icxv`（`ICXV abi=1`）的正式 56 题全量盲测与 840 局评测正在 M5 验证收口中，待实测定稿后回填至 `models/registry.toml`、`models/manifest.json` 与本文档，**不以旧版数据替代或估算**。
- 本地校验清单与权重文件（将 `model-v1` 权重放置于 `artifacts/v1/craft-rl-v1.icxv`）：

```sh
# 校验模型清单与本地 ICXV 权重（整文件 SHA-256 + ICXV 头/TLV/双校验尾）
cargo run -p icexiv-craft-rl --bin model_manifest -- \
  --verify models/manifest.json --weights-dir artifacts/v1

python3 scripts/publish_models.py --verify-only \
  --manifest models/manifest.json --weights-dir artifacts/v1
```

### 4.3 `CalibratedOrbModel::cn_live_755()` 校准溯源与复核

- `crates/craft-sim/src/sim.rs` 中的 `CalibratedOrbModel::cn_live_755()` 是基于作者私有国服 7.55 制作日志（49 份 JSONL、1,140 条干净转移）做 Bayesian Dirichlet 收缩得到的经验参数，原始私有日志未随开源仓分发；其中 `Flag=1523` 的两回合 `Robust` HMM 属于经验建模假设。
- 仓库提供纯 Python 标准库脚本 `scripts/verify_orb_calibration.py`，可用于校验已公布常数的收缩代数关系或基于社区导出的去隐私 JSONL 日志重新拟合对比：

```sh
python3 scripts/verify_orb_calibration.py --self-check
python3 scripts/verify_orb_calibration.py --jsonl /path/to/exported_history.jsonl
```

### 4.4 已知范围边界

- **动作空间**：`ICXV abi=1` 已覆盖全部 38 个制作动作（包含 `FinalAppraisal`、`TrainedEye`、`MaterialMiracle`）；
- **系统边界**：离线模拟器基准输入的是无噪声精确状态，未覆盖真实桌面端截屏 OCR 与状态追踪可能引入的读数误差。
