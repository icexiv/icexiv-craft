#import "notist/ssg": Page

@!Page {
    title: "模型与更新",
    description: "EXPV v1..v5 权重文件格式、model-* 模型发布流与 v*/dev-build 客户端发布流的双轨对齐规范。",
}

# 模型与更新

在统一的 `icexiv-craft` 仓库中，桌面客户端（`icexiv-craft-helper`）与 RL 模型权重通过互不冲突的两套 GitHub Release Tag 命名空间独立发布：客户端使用 `v*` / `dev-build`，模型使用 `model-*`。两者均通过 `icexiv/.github/.github/workflows/mirror-release.yml@main` 同步至国内 CDN，保持 1:1 对称路径。

## 1. `EXPV` 权重格式（`v1..v5`）

权重解析位于 `crates/craft-rl/src/neural.rs`（`#![forbid(unsafe_code)]`），当前最高支持 `APP_MAX_ABI = 5`（`WEIGHTS_FORMAT_VERSION_V5`）。

### 二进制格式（Little-Endian）

```text
+-------------------------------------------------------------------+
| 0..4     | Magic: b"EXPV"                                         |
| 4..8     | version: u32         (1..=5)                           |
| 8..12    | feature_dim: u32     (56 / 60 / 62 / 63 / 64)          |
| 12..16   | hidden_dim: u32      (栈快速路径支持 <= 256，如 128/192) |
| 16..20   | num_res_blocks: u32  (<= 32，如 3)                      |
| 20..24   | num_actions: u32     (34 或 35)                         |
| 24..28   | num_value_heads: u32 (3 或 4)                           |
| 28..32   | action_csv_len: u32                                    |
| 32..32+L | action_csv: UTF-8 逗号分隔的英文动作名                    |
| ...      | ResMLP 线性层 / LayerNorm / 策略头 / 价值头 f32 权重      |
| EOF-8..  | fnv1a_64(payload): u64 （前序全部字节的 64-bit 校验和）   |
+-------------------------------------------------------------------+
```

### 版本变化

客户端向下兼容 `EXPV v1..v5`（加载旧模型时自动截断特征 `&features[..feature_dim]`）：

| 版本 | `feature_dim` | `num_actions` | `num_value_heads` | 变化内容 |
| :---: | :---: | :---: | :---: | :--- |
| `v1` | `56` | `34` | `3` | 基础制作状态特征 + `[V(s), P(完工), P(满品)]` |
| `v2` | `60` | `34` | `3` | 增加 4 维效用权重 `w = [w_hq, w_1, w_2, w_3]`（支持收藏品分档与硬门槛） |
| `v3` | `62` | `34` | `3` | 增加 `f[60] = splendorous_good_bonus`、`f[61] = steady_hand_charges / 3.0` |
| `v4` | `63` | `35` | `3` | 增加 `f[62] = clamp(steady_hand_left / 3.0, 0, 1)`，动作表新增第 35 项 `StellarSteadyHand` |
| **`v5`（当前）** | **`64`** | **`35`** | **`4`** | 增加 `f[63] = speed_pref_u ∈ [0, 1]`（步数惩罚 `λ(u) = 0.0005 × 30^u`）；第 4 价值头输出 `E_steps = sigmoid(head[3]) × 80.0`，启用步数滑块、剩余步数预测和自动提速 |

## 2. 模型清单与 `model-*` Tag 规范（`manifest.json` v1）

模型清单结构与解析位于 `crates/craft-rl/src/manifest.rs`，下载、校验与热切换位于 `crates/rl-models/src/lib.rs`。

### 版本与 Tag 映射

- **模型版本号（`manifest.models[].version`）**：`v<major>[.<minor>][-MMDD]`（例如 `v1`、`v1-1226`、`v2`、`v2.1`）；
- **GitHub Release Tag**：在模型版本号前加 `model-` 前缀，即 `model-v<major>[.<minor>][-MMDD]`（例如 `model-v1`、`model-v1-1226`、`model-v2`、`model-v2.1`）；
- **文件名**：平铺的 `craft-rl-<version>.bin`（例如 `craft-rl-v1.bin`）；
- **首版 `model-v1` 双源路径**：
  - 国内 CDN：`https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.bin`
  - GitHub Release：`https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.bin`
- **排序与兼容门禁**：模型列表与自动回退严格按 `released_at` UTC 时间戳降序排序；兼容性仅检查数字字段 `abi_version <= APP_MAX_ABI`。

### 校验与本地查找顺序

- `schema_version` 必须为 `1`，`format` 必须为 `"expv"`，清单上限 `256 KiB`，单模型上限 `64 MiB`，本地清单缓存 `6 小时`；
- 下载地址仅允许 `https://`，下载后先校验体积与 SHA-256，再校验 `EXPV` 头与 FNV-1a 64 校验和，通过后写入 `ActiveModelStore` 完成热切换；
- 权重文件不提交进 Git（`artifacts/` 在 `.gitignore` 中忽略）。本地开发依次探测用户模型目录、`ICEXIV_CRAFT_RL_DIR`、当前工作区 `artifacts/` 及同级目录。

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

### 4.1 权重来源与当前推理搜索引擎

- **`craft-rl-v1.bin`（`model-v1`，EXPV v5）**：`64d / 192h / 3 ResBlocks / 35 actions / 4 value heads`，`245,415` 参数，体积 `982,184 B`。该权重并非从随机初始化训练，而是在已有预训练基座上经过 `48 iter`（`9,216` 局自博弈，约 `208s`）的 warm-start 微调得到；上游基座的完整历史训练链未随公开仓分发。
- **推理搜索引擎复用**：`craft-rl-v1` 权重保持不变，直接配合当前 `crates/craft-rl` 推理搜索引擎运行（默认引擎为 `RL-PUCT`，含显式 Chance-Node DAG、32k 有界 TT、跨步树复用、独立 MIT `ProgressFinishOracle` 确定性收尾及 `CollectibleGoalMode::{MultiTier, TopTier}` 目标预设）。

### 4.2 评测轨道区分与硬件前提

以下两组数据均在 **`AMD Ryzen 9 9950X3D2`（16C/32T）** 上实测。墙钟时间预算（`20ms` / `50ms`）对应的实际强度取决于构建选项与 CPU 模拟吞吐（`sims/step`），在较慢 CPU 或不同负载下会按实际模拟次数平滑变化。

#### 轨道 A：站内同分布 840 局评测（`icexiv-craft-rl eval`，12 线程 50ms）

该套件使用仓内嵌入的离线配方快照 `crates/craft-session/data/recipes.icexiv.gz`（未设置 `ICEXIV_FFXIV_SQPACK_DIR`），且包含与训练阶段同源的 7.55 水道硬门槛 preset，属于**同分布（in-distribution）评测**。以下数据由默认 `cargo build --release -p icexiv-craft-rl --bin icexiv-craft-rl`（未开启 `-C target-cpu=native`，单核纯推理 `17.25 μs`）在 12 线程下实跑得到。`manifest.json` 中 `puct_50ms_*` 字段直接对应下表的 `PUCT 50ms [Auto]`（`U = 0.9050`，`20,656 sims/step`）：

| 配置（`CN-7.55-Calibrated-840`，50ms / 12 线程） | `P_comp` | `P_full` | `U_raw` | 平均推进步 | 均模拟数/步 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Pure RL [u=0.00]`（确定性） | 92.9% | 83.1% | 0.8608 | 46.65 | 0 |
| `Pure RL [Auto]`（确定性） | 92.7% | 81.3% | 0.8493 | 45.06 | 0 |
| `PUCT 50ms [u=0.00]` | 93.6% | 87.4% | 0.8982 | 47.43 | 19,588 |
| `PUCT 50ms [u=0.50]` | 94.5% | 87.7% | 0.9067 | 45.00 | 17,882 |
| `PUCT 50ms [Auto]`（`manifest.json` `puct_50ms_*`） | 94.5% | 87.9% | 0.9050 | 45.13 | 20,656 |
| `SH-Det 50ms [u=0.00]` | 93.2% | 85.7% | 0.8909 | 47.31 | 19,211 |
| `SH-Det 50ms [u=0.50]` | 93.5% | 85.1% | 0.8878 | 45.59 | 11,512 |
| `SH-Det 50ms [Auto]` | 94.3% | 85.6% | 0.8966 | 45.57 | 12,015 |

一键复现命令（先将 `model-v1` 权重放置于 `artifacts/v1/craft-rl-v1.bin`，保持 `ICEXIV_FFXIV_SQPACK_DIR` 未设置）：

```sh
# Pure RL 确定性复现（CN-7.55-Calibrated-840 [u=0.00] 逐位复现 T1=0.8366 / T3=0.9513 / U=0.8608）
cargo run --release -p icexiv-craft-rl --bin icexiv-craft-rl -- eval \
  --weights artifacts/v1/craft-rl-v1.bin --budget-ms 0 --threads 12

# 完整双环境 840 局 50ms 评测（输出 JSON 与 Markdown 报告；墙钟结果随 CPU 吞吐/sims 正常波动）
cargo run --release -p icexiv-craft-rl --bin icexiv-craft-rl -- eval \
  --weights artifacts/v1/craft-rl-v1.bin --budget-ms 50 --threads 12 \
  --out-json artifacts/v1/eval_v1_50ms.json \
  --out-md artifacts/v1/dual_env_840_report.md
```

#### 轨道 B：跨版本 OOD 外部基准（`craft-solver-bench @ cfac7dd`，56 题 250 步，单线程）

56 题覆盖 2.x–7.x（37 常规 × 30 局 + 19 高难 × 50 局，`max_steps = 250` 零触顶，`sha256_domain_separated_v2`，对齐 `icexiv-craft @ 9d210fd`），除 7.55 水道外均为训练未见的跨版本配方，由 `craft-rl-v1` 配合推理搜索引擎在单线程下评测：

| 求解器（单线程） | 全集达标 (56) | 完工率 (56) | 高难达标 (19) | 宇宙探索 (8) | 均步 / 高难均步 | 局均 CPU | 社区球色全集（无 HMM） | 峰值 RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Pure RL`（`craft-rl-v1` + Oracle） | 89.19% | 99.94% | 84.11% | 95.50% | 30.32 / 45.43 | 2.0 ms | 92.52% | 4.77 MiB |
| `RL+SH-Det 20ms` | 95.08% | 100.00% | 89.89% | 98.25% | 30.12 / 47.65 | 413.1 ms | 96.07% | 8.68 MiB |
| `RL+PUCT 20ms` | 95.23% | 99.93% | 90.84% | 98.75% | 28.70 / 44.04 | 379.0 ms | 96.39% | 9.14 MiB |
| `RL+SH-Det 50ms` | 95.50% | 100.00% | 90.95% | 98.25% | 29.74 / 47.40 | 1052.6 ms | 96.73% | 11.25 MiB |

- 与 `CraftZero 192`（高难 `92.74%` @ `3354.5 MiB`）配对比较：`RL+SH-Det 50ms` 高难差值 95% CI `[-1.16, +4.63]`，Holm `p = 0.92`（统计不可分辨），峰值内存低近 300 倍。

### 4.3 `CalibratedOrbModel::cn_live_755()` 校准溯源与复核

- `crates/craft-sim/src/sim.rs` 中的 `CalibratedOrbModel::cn_live_755()` 是基于作者私有国服 7.55 制作日志（49 份 JSONL、1,140 条干净转移）做 Bayesian Dirichlet 收缩得到的经验参数，原始私有日志未随开源仓分发；其中 `Flag=1523` 的两回合 `Robust` HMM 属于经验建模假设。
- 在 `craft-solver-bench @ cfac7dd` 的 7.55 水道 200 局独立对照（精确配对 McNemar）中，`dataset` 球色口径下 `RL+PUCT 20ms` 达标率 `98.5%`（vs CraftZero `94.5%`，`p = 0.0215`），`RL+SH-Det 50ms` 达标率 `98.0%`；`community` 无 HMM 静态球表口径下 `RL+SH-Det 50ms` 达标率 `99.0%`、`RL+PUCT 20ms` 达标率 `98.0%`（vs CraftZero `93.5%`，`p = 0.0010`；全组完工率 `100.0%`），核心胜率与排序不依赖该假设。
- 仓库提供纯 Python 标准库脚本 `scripts/verify_orb_calibration.py`，可用于校验已公布常数的收缩代数关系或基于社区导出的去隐私 JSONL 日志重新拟合对比：

```sh
python3 scripts/verify_orb_calibration.py --self-check
python3 scripts/verify_orb_calibration.py --jsonl /path/to/exported_history.jsonl
```

### 4.4 已知范围边界

- **动作空间**：`EXPV v1..v5` 的 35 动作集不包含 `MaterialMiracle`、`FinalAppraisal` 与 `TrainedEye`；
- **系统边界**：离线模拟器基准输入的是无噪声精确状态，未覆盖真实桌面端截屏 OCR 与状态追踪可能引入的读数误差。
