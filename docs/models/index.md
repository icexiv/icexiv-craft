#import "notist/ssg": Page

@!Page {
    title: "模型总览",
    description: "icexiv-craft 各版本强化学习模型对比、ABI 兼容性、体积与内存开销、适用场景及 craft-solver-bench 评测报告入口。",
}

# 模型总览

`icexiv-craft` 的强化学习模型全部采用纯安全 Rust CPU 推理，无需显卡、无需额外运行库、打开即用。客户端通过远程清单自动识别兼容性并支持多版本并存：同 `ICXV abi=1` 的权重更新可直接热下载、随时切换，不需要等待客户端发版。

## 当前可用模型对比

| 版本标签 | 模型 ID | 状态 | 兼容 ABI / 客户端 | 规格与文件体积 | 峰值内存（单进程 RSS） | 适用场景 | 详细说明 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **`model-v1-1231`** | `craft-rl-v1-1231` | **默认推荐** | `ICXV abi=1` · `helper >= 0.1.0` | `128d / 192h / 3B` · FP16 `509.8 KiB`（257,518 参数） | `Pure RL` `5.7 MiB` · `1T 20–50 ms` `7.9–10.5 MiB`（全量评测 `< 20 MiB`） | **日常首选**：覆盖 2.x–7.x 常规配方、高难配方与 7.x 宇宙探索；修复了 11 态强韧机制与 `Lv90` 历史高难覆盖，常规、高难与宇宙标准任务全面提升 | [v1-1231 更新说明](v1.md#v1-1231) |
| **`model-v1`** | `craft-rl-v1` | 共存可选 | `ICXV abi=1` · `helper >= 0.1.0` | `128d / 192h / 3B` · FP16 `509.8 KiB`（257,518 参数） | `Pure RL` `5.3 MiB` · `1T 20–50 ms` `7.8–10.2 MiB` | **按需回退**：v1 系列首版权重，保留共存；在少数顶配 `1.75×` 限时 3 阶段宇宙探索任务上步数更紧凑，想压步数时可随时切回 | [v1 系列技术报告](v1.md) |

> **如何选型**：绝大多数玩家直接使用默认的 `model-v1-1231` 即可。两者同为 `ICXV abi=1`、体积与单步推理耗时完全一致，均支持完整 38 个制作动作（含最终确认、工匠的神速技巧、奇迹之材与宇宙稳手）。如果你在顶配 `1.75×` 主手下反复刷限时 3 阶段宇宙超难任务、希望单炉步数更短，可以在客户端「设置 → 模型与更新」里随时一键切回 `model-v1`。

## 权重校验与获取方式

- **客户端自动拉取**：在 `icexiv-craft-helper` 的「设置 → 模型与更新」页面可直接下载并切换，默认优先走国内加速镜像（`cdn.icexiv.top`），失败自动回退 GitHub Release，下载后自动核对整文件 `SHA-256` 与 `ICXV` 尾部双重校验和。
- **离线导入**：也可以从 GitHub Release 手动下载 `.icxv` 文件，在客户端本地导入。
- **完整校验摘要与分发规则**：参见 [模型与更新](../distribution/rl-and-release.md) 与 [v1 系列技术报告](v1.md#5-%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E4%B8%8E%E7%89%88%E6%9C%AC%E4%BD%93%E7%B3%BB)。

## 外部独立评测报告（`craft-solver-bench`）

全部模型的跨求解器同尺评测由独立仓库 [`icexiv/craft-solver-bench`](https://github.com/icexiv/craft-solver-bench) 执行，覆盖 2.0–7.55 共 45 道常规与高难配方以及 7.x 10 项宇宙探索任务（16 档全正交配装）：

- **常规单炉 45 题完整报告（最新 22 求解器总榜与 1P 延迟/内存实测，commit `edf9d10`）**：[docs/reports/single-craft.md](https://github.com/icexiv/craft-solver-bench/blob/edf9d10/docs/reports/single-craft.md)
- **宇宙探索任务两回评测报告（10 任务 × 16 档配装，commit `edf9d10`）**：[docs/reports/cosmic-mission.md](https://github.com/icexiv/craft-solver-bench/blob/edf9d10/docs/reports/cosmic-mission.md)
- **`v1` → `v1-1231` 同二进制纯权重盲测对照**：基于 `craft-solver-bench @ 76fb7fa` 固定同二进制与同随机流完成，完整对比数据见 [v1-1231 更新说明](v1.md#v1-1231)。
