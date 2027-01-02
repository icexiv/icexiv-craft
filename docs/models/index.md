#import "notist/ssg": Page

@!Page {
    title: "模型总览",
    description: "icexiv-craft 各版本强化学习模型对比、ABI 兼容性、体积与内存开销、适用场景及 craft-solver-bench 评测报告入口。",
}

# 模型总览

`icexiv-craft` 的强化学习模型全部采用纯安全 Rust CPU 推理，无需显卡、无需额外运行库、打开即用。客户端通过远程清单按条目自动识别 ABI 兼容性并支持多版本并存：同 ABI 的权重更新可直接热下载、随时切换；跨 ABI（例如 `ICXV abi=2`）的新系列模型升级客户端后即可启用。

## 模型版本对比

| 版本标签 | 模型 ID | 状态 | 兼容 ABI / 客户端 | 规格与文件体积 | 峰值内存（单进程 RSS） | 适用场景 | 详细说明 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **`model-v2-0102`** | `craft-rl-v2-0102` | **当前默认（需 `helper >= 0.2.0`）** | `ICXV abi=2` · `helper >= 0.2.0` | 分拆双小网（`V_as` + `PiTiny`）· FP16 `250.6 KiB`（`256,596 B` / 125,867 参数，FP32 `491.7 KiB`） | 1P 单炉 `11.43 MiB` · 1P 宇宙 `10.54 MiB` · 宇宙 DualBox `20.64 MiB` / `cap1-litas1` `14.59 MiB` | **主力首选（`helper >= 0.2.0` 热更新）**：根治「专心致志」过早空拍与浪费，高难 11 题 `95.32%`（`5.51/6.51` `97.10%`），宇宙 16 档 DualBox `Timed3` 再涨 `+279` 分（`12,871`），单炉 45 题 `98.34%` | [v2-0102 更新说明](v2.md#v2-0102) |
| **`model-v2`** | `craft-rl-v2` | 共存可选 | `ICXV abi=2` · `helper >= 0.2.0` | 分拆双小网（`V_as` + `PiTiny`）· FP16 `250.5 KiB`（`256,516 B` / 125,867 参数，FP32 `491.7 KiB`） | 1P 单炉 `11.66 MiB` · 1P 宇宙 `10.03 MiB` · 宇宙 DualBox `20.69 MiB` / `cap1-litas1` `14.59 MiB` | **v2 首版（共存可选）**：单炉 45 题 `98.43%`（高难 `95.09%` `+2.23 pp`），宇宙 16 档 DualBox `77.89% / 12,592`、`cap1-litas1` `75.33% / 12,670`，可按需切回 | [v2 技术报告](v2.md) |
| **`model-v1-1231`** | `craft-rl-v1-1231` | **`v0.1.x` 默认 / 共存可选** | `ICXV abi=1` · `helper >= 0.1.0` | `128d / 192h / 3B` · FP16 `509.8 KiB`（257,518 参数） | `Pure RL` `5.7 MiB` · `1T 20–50 ms` `7.9–10.5 MiB`（全量评测 `< 20 MiB`） | **`v0.1.x` 默认兼容 / 共存可选**：覆盖 2.x–7.x 常规配方、高难配方与 7.x 宇宙探索，重点补齐 11 态强韧与 `Lv90` 历史高难表现 | [v1-1231 更新说明](v1.md#v1-1231) |
| **`model-v1`** | `craft-rl-v1` | 共存可选 | `ICXV abi=1` · `helper >= 0.1.0` | `128d / 192h / 3B` · FP16 `509.8 KiB`（257,518 参数） | `Pure RL` `5.3 MiB` · `1T 20–50 ms` `7.8–10.2 MiB` | **按需回退**：v1 系列首版权重，保留共存；在少数顶配 `1.75×` 限时 3 阶段宇宙探索任务上步数更紧凑，需要压步数时可随时切回 | [v1 技术报告](v1.md) |

> **如何选型**：`icexiv-craft-helper >= 0.2.0` 推荐直接使用默认的 **`model-v2-0102`**（`ICXV abi=2` 纯权重热更新，根治「专心致志」过早空拍并进一步提升高难与宇宙限时任务表现，可在「设置 → 模型与更新」与首版 `model-v2` 及 `v1` 系列随时热切换）；未升级的 `v0.1.x` 客户端会自动继续使用兼容的 **`model-v1-1231`**（完整支持 38 个制作动作，含最终确认、工匠的神速技巧、奇迹之材与宇宙稳手），互不影响。

## 权重校验与获取方式

- **客户端自动拉取**：在 `icexiv-craft-helper` 的「设置 → 模型与更新」页面可直接下载并切换，默认优先走国内加速镜像（`cdn.icexiv.top`），失败自动回退 GitHub Release，下载后自动核对整文件 `SHA-256` 与 `ICXV` 尾部双重校验和。
- **离线导入**：也可以从 GitHub Release 手动下载 `.icxv` 文件，在客户端本地导入。
- **完整校验摘要与分发规则**：参见 [模型与更新](../distribution/rl-and-release.md)、[v2 技术报告](v2.md) 与 [v1 技术报告](v1.md#5-%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E4%B8%8E%E7%89%88%E6%9C%AC%E4%BD%93%E7%B3%BB)。

## 外部独立评测报告（`craft-solver-bench`）

全部模型的跨求解器同尺评测由独立仓库 [`icexiv/craft-solver-bench`](https://github.com/icexiv/craft-solver-bench) 执行，覆盖 2.0–7.55 共 45 道常规与高难配方以及 7.x 10 项宇宙探索任务（16 档全正交配装）：

- **常规单炉 45 题完整报告（最新 22 求解器总榜与 1P 延迟/内存实测，commit `edf9d10`）**：[docs/reports/single-craft.md](https://github.com/icexiv/craft-solver-bench/blob/edf9d10/docs/reports/single-craft.md)
- **宇宙探索任务两回评测报告（10 任务 × 16 档配装，commit `edf9d10`）**：[docs/reports/cosmic-mission.md](https://github.com/icexiv/craft-solver-bench/blob/edf9d10/docs/reports/cosmic-mission.md)
- **`v1` → `v1-1231` 同二进制纯权重盲测对照**：基于 `craft-solver-bench @ 76fb7fa` 固定同二进制与同随机流完成，完整对比数据见 [v1-1231 更新说明](v1.md#v1-1231)。
