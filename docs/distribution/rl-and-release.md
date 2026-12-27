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

- **模型版本号（`manifest.models[].version`）**：`v<major>[.<minor>][-MMDD]`（例如 `v1`、`v1.1`、`v1-1226`、`v2`）；
- **GitHub Release Tag**：在模型版本号前加 `model-` 前缀，即 `model-v<major>[.<minor>][-MMDD]`（例如 `model-v1`、`model-v1-1226`、`model-v1.1`、`model-v2`）；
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
  - 每次发布 `dev-build` 前自动清空 GitHub Release `dev-build` 下的全部旧资产，并更新 Release 标题（包含短 commit 与 build 号）和描述（包含完整 commit、构建时间、近期变更摘要与 SHA-256 校验表），保证该 Release 仅保留最新一套资产与 `icexiv-craft-helper.json`；
  - 应用内 `crates/updater` 对 `dev` 通道优先通过单调递增的 `(build, attempt)` 与 `commit` 判定新版本（缺失 `build` 时回退至 `commit` + `published_at`），下载阶段以 `size` + `sha256` 校验防御 CDN 陈旧缓存并自动回退至 GitHub Release；
- NixOS（`/nix/store` 或 `--features nix-package`）与只读安装目录/只读 macOS 卷自动降级为只检查更新，不执行原地替换。
