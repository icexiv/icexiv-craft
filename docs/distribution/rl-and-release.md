#import "notist/ssg": Page

@!Page {
    title: "模型与更新",
    description: "ICXV abi=1/2 权重文件格式、model-* 分层版本号发布流与 v*/dev-build 客户端发布流的双轨对齐规范。",
}

# 模型与更新

在统一的 `icexiv-craft` 仓库中，桌面客户端（`icexiv-craft-helper`）与 RL 模型权重通过互不冲突的两套 GitHub Release Tag 命名空间独立发布：客户端使用 `v*` / `dev-build`，模型使用 `model-*`。两者均通过 `icexiv/.github/.github/workflows/mirror-release.yml@main` 同步至国内 CDN，保持 1:1 对称路径。

## 1. `ICXV` 权重格式（`abi_version = 1 / 2`）

权重容器编解码位于 `crates/craft-rl/src/icxv.rs`：`abi=1` 推理位于 `model_v1.rs` / `neural.rs`，`abi=2` 双小网推理与混合搜索位于 `nnue_v2.rs` / `policy_v2_tiny.rs` / `hybrid_v2.rs` / `afterstate_search.rs`（全链路 `#![forbid(unsafe_code)]`）。自 `v0.2.0` 起客户端支持上限已升级至 `APP_MAX_ABI = ICXV_MAX_ABI = 2`，可同时加载并热切换 `abi=1` 与 `abi=2` 权重；未升级的 `v0.1.x` 客户端保持 `APP_MAX_ABI = 1`，按条目兼容并继续正常使用 `abi=1` 模型。

### 二进制容器布局（Little-Endian，`abi=1/2` 共用）

```text
+------------------------------------------------------------------------+
| 0..4      | Magic: b"ICXV"                                             |
| 4..64     | 64B 定长头部（abi_version = 1 或 2 / flags / weight_dtype） |
|           | - abi=1: backbone_id (PreLnSilu / PreLnSwiGlu)             |
|           |   feature_dim (128) / hidden_dim / ff_dim / num_blocks     |
|           |   num_actions (38) / num_value_logits (>= 8)               |
|           |   feature_mask_lo/hi / tensor_offset / tensor_bytes        |
|           | - abi=2: backbone_id (HybridAfterstateNnue)                |
|           |   v_activation / pi_activation / v_in/h1/h2/h3_dim         |
|           |   pi_in/h1/h2_dim / num_actions (38)                       |
|           |   v/pi_feature_version / tensor_offset / tensor_bytes      |
| 64..T     | TLV 元数据段：                                              |
|           | - abi=1: ACTION_TABLE / FEATURE_SCHEMA / HEAD_SPEC         |
|           |   （可选 FILM_SPEC / METADATA_JSON）                        |
|           | - abi=2: ACTION_TABLE / TLV_TAG_HYBRID_SPEC                |
|           |   （默认搜索超参与具名 feature_blocks 偏移表，可选 METADATA_JSON）|
| T..T+B    | 打包权重张量区（abi=1 为残差网；abi=2 为 V_as + PiTiny）     |
| EOF-40..  | 40B 双校验尾：fnv1a_64 (8B) + sha256(prefix) (32B)          |
+------------------------------------------------------------------------+
```

### `ICXV abi=1`（`model-v1` / `model-v1-1231`）规格

| 项目 | 规格 | 说明 |
| :---: | :---: | :--- |
| **输入特征** | `128d` | 完整制作状态、4 维效用权重、进度/品质解析特征、球色 11 态编码与次步条件转移分布、`FinalAppraisal` / `MaterialMiracle` / `TrainedEye` 编码与 `speed_pref_u` |
| **动作空间** | `38` | `ExpertAction::ALL` 全部 38 个制作动作（含 `FinalAppraisal`、`TrainedEye`、`MaterialMiracle`） |
| **价值头** | `8 logits` | `URaw`、`ESteps`、`PComp`、`PFull`、`EQualityRatio`、`PTier1`、`PTier2`、`PTier3` |
| **存储精度** | `FP16` / `FP32` | 默认分发 FP16（`192h/3B` 共 `257,518` 参数，`522,032 B` / `509.8 KiB`），加载后转为 SIMD `f32` 执行推理 |

### `ICXV abi=2`（`model-v2`，分拆双小网 `V_as + PiTiny`）规格

| 项目 | 规格 | 说明 |
| :---: | :---: | :--- |
| **Afterstate 价值网 `V_as`** | `296d → 256 → [Pairwise GLU 128] → 64 → 32 → 2` | 稀疏 Tent 特征与原生 11 态球色分布，输出期望效用 `V_craft` 与剩余耗时 `Seconds`（含训练期可选 `32 → 11` 条件优势头，在线默认关闭） |
| **Pre-state 策略网 `PiTiny`** | `272d → 112 → 56 → 38` | `256d` 基础 Pre-state 特征叠加 `16d` 多档品质目标 Tent 编码，输出全部 38 动作先验 logits |
| **元数据段 `TLV_TAG_HYBRID_SPEC`** | 必选 TLV (`0x0005`) | 写入默认 `HybridMcts` 搜索超参与 `V_as` / `PiTiny` 具名 `feature_blocks` 偏移描述表，支持后续版本按块名热迁移输入层权重 |
| **存储与驻留体积** | `256,516 B` FP16 | `125,867` 参数，落盘 `250.5 KiB`（FP16）；加载展开为 `491.7 KiB` 连续 FP32 权重常驻单核 `512 KiB` L2 缓存 |

## 2. 模型清单与分层版本规范（`manifest.json` v1）

模型清单结构与解析位于 `crates/craft-rl/src/manifest.rs`，下载、校验与热切换位于 `crates/rl-models/src/lib.rs`。

### 分层版本号与 Tag 映射

模型版本号遵循统一分层规则，严格与 `abi_version` 绑定（`X == abi_version`，`Y == 0` 必须省略 `.0`，不带前导零，日期 `MMDD` 必须为有效月日）：

| 场景 | 版本号格式 | GitHub Release Tag | 权重文件名 |
| :--- | :--- | :--- | :--- |
| 主线正式版（首个或大架构升级） | `vX`（如 `v1`、`v2`） | `model-v1`、`model-v2` | `craft-rl-v1.icxv`、`craft-rl-v2.icxv` |
| 同主次版本热修 / 重训刷新 | `vX-MMDD`（如 `v1-1231`） | `model-v1-1231` | `craft-rl-v1-1231.icxv` |
| 同 ABI 架构迭代（换骨架/加宽加深） | `vX.Y`（`Y >= 1`，如 `v1.1`） | `model-v1.1` | `craft-rl-v1.1.icxv` |
| `vX.Y` 热修 / 重训刷新 | `vX.Y-MMDD`（如 `v1.1-0115`） | `model-v1.1-0115` | `craft-rl-v1.1-0115.icxv` |

- **全序排序规则**：按 `(major, minor, date_mmdd)` 降序排列，同 `(major, minor)` 下无日期早于带日期（例如 `v1 < v1-1228 < v1-1231 < v1.1 < v1.1-0115 < v2`）；
- **按条目向前兼容**：解析远端 `models/manifest.json` 时，如清单包含多个 ABI 版本或高于当前客户端 `APP_MAX_ABI`（例如 `v0.1.x` 遇到 `abi_version = 2`，或未来遇到更高 ABI / 未知 `format`）的新条目，客户端**绝不整份拒收清单**，而是按条目判定兼容性（兼容条目正常可选/可下载/可自动更新，不兼容条目单条标为「需升级客户端」）；
- **当前默认 `model-v2` 双源路径**（`model-v1-1231` 与 `model-v1` 按 `<model-tag>/<filename>` 同理映射）：
  - 国内 CDN：`https://cdn.icexiv.top/releases/icexiv-craft/model-v2/craft-rl-v2.icxv`
  - GitHub Release：`https://github.com/icexiv/icexiv-craft/releases/download/model-v2/craft-rl-v2.icxv`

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

## 4. 已发布权重清单、评测口径与校准说明

### 4.1 已发布共存权重与推理搜索引擎

当前线上清单 `models/manifest.json` 同时维护 3 个共存模型（`default_model_id = "craft-rl-v2"`），`v0.2.0+` 客户端支持在设置页随时热切换：

| 权重文件 | Release Tag | ABI / 客户端 | 架构与体积（FP16） | `fnv1a_64` | 状态 |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`craft-rl-v2.icxv`** | `model-v2` | `ICXV abi=2` · `v0.2.0+` | 分拆双小网 `V_as + PiTiny` · `125,867` 参数 · `256,516 B`（`250.5 KiB`） | `ca7ce3eecf018b86` | **`v0.2.0+` 默认** |
| **`craft-rl-v1-1231.icxv`** | `model-v1-1231` | `ICXV abi=1` · `v0.1.0+` | `128d / 192h / 3×PreLnSilu` · `257,518` 参数 · `522,032 B`（`509.8 KiB`） | `b635775f6d99e7bc` | **`v0.1.x` 默认 / 共存可选** |
| **`craft-rl-v1.icxv`** | `model-v1` | `ICXV abi=1` · `v0.1.0+` | `128d / 192h / 3×PreLnSilu` · `257,518` 参数 · `522,032 B`（`509.8 KiB`） | `0521ad1744f066ce` | 共存可选 |

整文件 `SHA-256` 校验摘要：

```text
4979b6f0d08df2882bb7c0db40932c544b4082dc3a65c9d0273d778f18fd95bf  craft-rl-v2.icxv
609ab4ae67c7cbeb361bc010d4bcb33fe4b1e76573232878f16b5dc8a2526882  craft-rl-v1-1231.icxv
89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a  craft-rl-v1.icxv
```

- **推理搜索引擎**：
  - `ICXV abi=2`（`model-v2`）：搭配 `HybridMcts` 混合搜索（惰性机会边 `V_as` 期望回传 + `PiTiny` 先验 + 2-hop 原地树复用 + Zero-Debt ATM）及宇宙探索 `HybridDualBoxPool`；详测见 [v2 系列技术报告](../models/v2.md)；
  - `ICXV abi=1`（`model-v1-1231` / `model-v1`）：搭配 `RL-PUCT` / `RL-SH` 搜索（显式 Chance-Node DAG、32k 有界 TT、跨步树复用）；详测见 [v1 系列技术报告](../models/v1.md) 与 [模型总览](../models/index.md)；
  - 两代模型共享纯安全 `ProgressFinishOracle` 确定性进展收尾与 `CollectibleGoalMode::{MultiTier, TopTier}` 规则护栏。

### 4.2 官方跨版本基准实测与复现命令

最新 `model-v2` 与 `model-v1-1231` 的 45 题单炉零泄漏盲测、16 档宇宙探索全量评测与 1P 延迟/内存实测请直接参见 [模型总览](../models/index.md)、[v2 系列技术报告](../models/v2.md) 与 [v1-1231 更新说明](../models/v1.md#v1-1231)。下表保留首版 `model-v1` 的历史 56 题基线记录作为参考：

以下历史数据在 `AMD Ryzen 9 9950X3D2`（16 物理核 / 32 线程）上基于默认通用发布构建（未设置 `RUSTFLAGS`，通过内置 `pulp v0.22.3` 在运行时自动派发 AVX-512 / AVX2+FMA / 标量路径）测得。单叶纯推理约 `6.11 μs`，适配器端到端 `Pure RL` 单步均值 `30–34 μs`。

#### 56 题跨版本外部基准（`craft-solver-bench @ cfac7dd`，`era_bis`，`max_steps = 250`）

56 题覆盖 2.x–7.x（37 常规 × 30 局 + 19 高难 × 50 局，`sha256_domain_separated_v2` 确定性分域种子，零触顶、零非法动作、零超时）：

| 求解器 | 全集 56 题 | 常规 37 题 | 高难 19 题 | 宇宙探索高难 8 题 | 完工率 | 全集均步 / 高难均步 | 社区球色全集 (`community`) | 单进程 Peak RSS (`VmHWM`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Pure RL` (0ms, 1T) | 95.2% | 97.0% | 91.6% | 99.2% | 99.9% | 27.89 / 42.66 | 96.7% | 5.30 MiB |
| `RL+PUCT 20ms` (1T) | 97.6% | 99.0% | 94.9% | 99.5% | 99.9% | 27.59 / 42.94 | 98.2% | 7.78 MiB |
| `RL+SH-Det 20ms` (1T) | 97.8% | 98.9% | 95.5% | 99.2% | 99.9% | 28.11 / 43.84 | 98.4% | 7.71 MiB |
| `RL+PUCT 20ms` (4T) | 97.9% | 99.2% | 95.3% | 99.2% | 99.9% | 27.47 / 42.80 | 98.2% | 10.17 MiB |
| `RL+PUCT 50ms` (4T) | 97.6% | 99.2% | 94.6% | 98.8% | 99.9% | 27.34 / 42.49 | 98.4% | 10.84 MiB |
| `RL+SH-Det 50ms` (1T) | **98.1%** | 99.1% | **96.1%** | 99.0% | 100.0% | 27.88 / 43.41 | **98.6%** | 10.20 MiB |

- **显著性对照（Paired Bootstrap `B = 4000`，Holm-Bonferroni 校正）**：
  - 对比 `CraftZero 192 (4T)`（全集 `95.8%` / 高难 `92.7%` / Peak RSS `3354.5 MiB`）：5 档神经搜索在全集 56 题全部显著领先（`+1.82` 至 `+2.27 pp`，Holm `p = 0.0035`）；高难 19 题上 `SH-Det 50ms`（`+3.37 pp`，Holm `p = 0.0400`）、`SH-Det 20ms`（`+2.74 pp`，Holm `p = 0.0250`）与 `PUCT 20ms 4T`（`+2.53 pp`，Holm `p = 0.0150`）均显著领先，同时峰值内存低 300 倍以上。
  - 对比旧版 `EXPV v5` 同档位：全集提升 `+2.14` 至 `+5.99 pp`（Holm `p = 0.0035`），高难提升 `+3.68` 至 `+7.47 pp`（Holm `p <= 0.0045`）。
- **7.55 水道 200 局专项**：`dataset` 球色下 `PUCT 20ms (1T)` 达标率 `100.0%`（`200/200`，vs CraftZero `94.5%`，精确 McNemar `p = 0.0010`），`SH-Det 20ms` / `PUCT 20ms 4T` / `PUCT 50ms 4T` 均为 `99.5%`（`199/200`）；`community` 无 HMM 球色下 `SH-Det 50ms` 达标率 `99.5%`（`199/200`，vs CraftZero `93.5%`，`p = 0.0005`），`SH-Det 20ms` 与 `PUCT 20ms 4T` 均为 `99.0%`。
- **`current_lv100` 档位（含 26 道 `TrainedEye` 适用题）**：`PUCT 20ms (1T/4T)` 全集 56 题达标 `99.6%`（`SH-Det 50ms` `99.5%`，`Pure RL` `99.0%`）；26 道匠神适用题全部档位均实现 `100.0%` 满品（`Pure RL` 在 26/26 题 100% 首步触发 `TrainedEye`，均步 `2.69`）。

本地校验清单与权重文件（将对应权重放置于本地目录，例如 `artifacts/craft-rl-v2.icxv`、`artifacts/craft-rl-v1-1231.icxv`、`artifacts/craft-rl-v1.icxv`）：

```sh
# 校验模型清单与本地 ICXV 权重（整文件 SHA-256 + ICXV 头/TLV/双校验尾）
cargo run -p icexiv-craft-rl --bin model_manifest -- \
  --verify models/manifest.json --weights-dir artifacts

python3 scripts/publish_models.py --verify-only \
  --manifest models/manifest.json --weights-dir artifacts
```

### 4.3 `CalibratedOrbModel::cn_live_755()` 校准溯源与复核

- `crates/craft-sim/src/sim.rs` 中的 `CalibratedOrbModel::cn_live_755()` 给出国服 7.55 的 11 态可观测状态球新鲜抽样权重（包含 `Flag=1523` 独立的 `Sturdy` 结实 `p_S ≈ 0.1074` 与 `Robust` 强韧 `p_R ≈ 0.0924`），并严格遵循游戏内确定性后继规则 `Robust -> Sturdy (100%)` 与 `GoodOmen -> Good (100%)`。
- 仓库提供纯 Python 标准库脚本 `scripts/verify_orb_calibration.py`，可用于校验已公布常数的收缩代数关系或基于社区导出的去隐私 JSONL 日志重新拟合对比：

```sh
python3 scripts/verify_orb_calibration.py --self-check
python3 scripts/verify_orb_calibration.py --jsonl /path/to/exported_history.jsonl
```

### 4.4 已知范围边界

- **动作空间**：`ICXV abi=1/2` 均已覆盖全部 38 个制作动作（包含 `FinalAppraisal`、`TrainedEye`、`MaterialMiracle`）；
- **系统边界**：离线模拟器基准输入的是无噪声精确状态，未覆盖真实桌面端截屏 OCR 与状态追踪可能引入的读数误差。
