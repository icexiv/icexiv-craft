# 更新日志

本文件记录 `icexiv-craft-helper` 客户端的用户可见变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased]

### 新增
- 支持读取角色目录下的 `GEARSET.DAT` 并接入事件监听热重载，结合官方 `GathererCrafterTool` 与 `Item` 主手数据，在切换或更新生产套装后自动识别当前职业主手名称、图标及高品质倍率（`1.75×` 卓越/宇宙肝武主手 vs `1.50×` 常规主手）；套装存在未保存改动或职业不匹配时明确显示「套装未同步」而不强制覆写倍率，局内高品质工次数值反推兜底保持不变
- 新增第 11 种制作状态「强韧」完整支持：实机直接识别「强韧」状态球与文字，按游戏内确定性规则（耐久消耗减半且下个工次 100% 出现「结实」）进行求解与推演，并在主界面、浮层、历史复盘、沙盒与本地 API 中原生展示 ([6b0e8f1](https://github.com/icexiv/icexiv-craft/commit/6b0e8f1))

### 优化
- 重构更新日志弹窗为左侧版本列表加右侧内容详情的双栏布局，自动忽略非版本导语并默认选中当前运行版本；主界面右下角状态栏新增「更新日志」按钮，升级到新版本后显示红点提示，打开查看后自动消红
- 将「专家技能」开关从左下角角色属性区与「修正」弹窗移至主界面「决策推荐」卡片标题栏右侧，使左下角仅保留职业、三围与主手倍率等角色属性，并保持按职业持久化与切换后即时重算
- 主界面侧边栏角色信息区新增主手武器图标、名称与高品质倍率展示，区分「自动识别」「手动覆盖」「套装未同步」与「局内检测」状态；将手动倍率覆盖（自动 / `1.75×` / `1.50×`）整合进「修正」弹窗并始终优先于自动识别
- 探测到运行中的 FF14 游戏进程时后台异步激活本地 `sqpack` 配方与工具数据，避免阻塞界面线程
- 将界面提示与文档中的「辉煌/宇宙肝武」统一修正为准确的国服译名「卓越/宇宙肝武」（5.5 辉煌工具无 `1.75×` 加成，6.x 莫雯卓越工具 3~7 阶与 7.x 宇宙工具 9~20 阶具备 `1.75×` 加成）
- 按当前配方 `ConditionsFlag` 候选掩码过滤不可能出现的状态球（完整保留仅含强韧位的配方在下一工次出现「结实」及「奇迹之材」生效期的合法状态），提升实机状态识别稳健性 ([6b0e8f1](https://github.com/icexiv/icexiv-craft/commit/6b0e8f1))
- 将全部 11 种制作状态名称与悬停说明对齐国服游戏内官方文案（如「通常」「好兆头」「强韧」及对应效果说明） ([6b0e8f1](https://github.com/icexiv/icexiv-craft/commit/6b0e8f1))

### 修复
- 修复制作过程中「设计变动」「专心致志」「快速改革」次数用完或缺少能工巧匠图纸后仍持续推荐并卡死的问题（#5）：在稳定结算态接入热键栏图标变暗实时检测（3 帧防抖与遮挡恢复可逆自愈，GCD 动画期与常规改革生效期自动防误判），同时清理仅靠同工次球色变化猜扣「设计变动」次数的旧逻辑、修正长持续「快速改革」判耗与专家技能悬停提示中的译名笔误
- 修复未打开制作窗口（如夜间主城场景）时因局部暗底亮字噪声误判制作窗开启并弹出「等待求解…」浮层与上一炉残留走势图的问题：联动水平分割线校验、收紧进展/品质/工次数值范围与 OCR 置信度及覆盖率门槛、升级上半区暗灰面板底色签名（完整兼容普通 HQ、收藏品、制作模拟器与折叠制作窗），并在未识别配方或会话挂起/关闭防抖期间拦截残缺帧与旧走势图泄漏
- 统一热键栏与任务技能栏的不可用变暗检测算法（改用明度与色度同步折半的 `0.50× V + Chroma` 判据，替换原失效的低饱和度判灰逻辑），修复宇宙探索任务技能（宇宙稳手、奇迹之材）在 0 次变暗时无法可靠识别的问题，并补充面向半透明热键栏与多槽位专家技能的统一可用性检测能力

## [0.1.1] - 2026-12-29

### 新增
- 支持读取角色目录下的 `CONTROL0.DAT`、`CONTROL1.DAT` 与 `COMMON.DAT`（`PadMode`）；当角色处于手柄模式时，主界面与「设置 → 游戏与目录」会提示热键栏高亮与键位提示目前仅支持键鼠模式 ([14ebc89](https://github.com/icexiv/icexiv-craft/commit/14ebc89))

### 优化
- 将 `.DAT` 与 `FFXIV.cfg` 热重载升级为基于系统文件事件监听（`notify` + 200ms 尾沿防抖、空文件拦截与 30ms 重试），待机零轮询且约 200ms 响应 ([0ee54f4](https://github.com/icexiv/icexiv-craft/commit/0ee54f4))
- 调整调试浮层 `HB{n}` 栏号标签位置、非推荐态「特殊 1」虚线样式及抓帧分辨率摘要，并将 `--render-audit` 与演示样本耗时对齐至默认 4 线程 / 20ms 档位（`19.8ms · 4320 次模拟`） ([14ebc89](https://github.com/icexiv/icexiv-craft/commit/14ebc89), [6457a44](https://github.com/icexiv/icexiv-craft/commit/6457a44))

### 修复
- 修复热键栏可见性判定：改读 `CONTROL0.DAT` / `CONTROL1.DAT` 与 `COMMON.DAT` `PadMode` 作为 HUD 控件显示真值，解决 4K 等从未切换过 HUD 布局槽位的角色热键栏不高亮、布局预览缺失与「特殊 1」框偏移问题 ([14ebc89](https://github.com/icexiv/icexiv-craft/commit/14ebc89))

## [0.1.0] - 2026-12-28

首个正式版发布，提供 FF14 生产职业只读截图识别、实时制作决策推荐、制作窗口浮层提示与桌面端工作流。

### 新增
- 纯只读截图识别与实时制作辅助：支持自动识别制作窗口进度、品质、耐久、CP、状态、工次与常见增益，结合强化学习与确定性求解器给出每步技能推荐
- 紧凑横条 HUD 浮层提示：紧贴制作窗口自动避让停靠，支持简洁/调试视图切换与设置页虚拟画布直观拖拽预览 ([1d37f6c](https://github.com/icexiv/icexiv-craft/commit/1d37f6c))
- 完整 38 技能与配方数据支持：包含「工匠的神技」与宇宙探索任务技能，支持普通配方、需品质配方与收藏品分档目标 ([62af0d1](https://github.com/icexiv/icexiv-craft/commit/62af0d1), [940336b](https://github.com/icexiv/icexiv-craft/commit/940336b))
- 应用内模型管理与自动更新：支持稳定版/开发版更新检查、右下角更新提示卡片、版本更新日志查看与跨平台自更新替换 ([2e51b89](https://github.com/icexiv/icexiv-craft/commit/2e51b89), [d1581fe](https://github.com/icexiv/icexiv-craft/commit/d1581fe))
- 跨平台桌面封装：提供 Windows / Linux / macOS 构建，同步原生应用图标、底部状态栏与版本号展示 ([f21ccf2](https://github.com/icexiv/icexiv-craft/commit/f21ccf2), [d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de))

### 优化
- 重构主界面为左侧可调边栏加全宽决策与走势图视图，支持 800×640 最小窗口自适应、策略偏好滑块与角色属性弹窗修正 ([0de61ef](https://github.com/icexiv/icexiv-craft/commit/0de61ef), [3bacc10](https://github.com/icexiv/icexiv-craft/commit/3bacc10), [761894f](https://github.com/icexiv/icexiv-craft/commit/761894f))
- 浮层简洁与调试模式共享关键识别读数层，减少画面干扰同时保留核心读数 ([6fde142](https://github.com/icexiv/icexiv-craft/commit/6fde142))
- 重构制作会话记录与状态同步逻辑，加固本地配置持久化、历史数据库恢复与日志轮转 ([f605daf](https://github.com/icexiv/icexiv-craft/commit/f605daf), [04f7041](https://github.com/icexiv/icexiv-craft/commit/04f7041), [4b6368a](https://github.com/icexiv/icexiv-craft/commit/4b6368a))
- 暂停监控时自动休眠浮层、取消后台求解并清空本地 API 状态，结合脏检查与重绘节流降低待机与后台开销 ([80f8afb](https://github.com/icexiv/icexiv-craft/commit/80f8afb), [66f6e1f](https://github.com/icexiv/icexiv-craft/commit/66f6e1f))
- 精简模型管理与设置页说明文案，移除冗余的内部技术术语 ([5793358](https://github.com/icexiv/icexiv-craft/commit/5793358))

### 修复
- 修复 Windows 浮层窗口 Z 序、GDI 设备上下文清理、前台窗口提示锁存与 `RetryOverlay` 自动重建，提升切换窗口后的浮层可见性与稳定性 ([f301c2d](https://github.com/icexiv/icexiv-craft/commit/f301c2d))
- 修复工次 OCR 区域截断与备选工次连续性消歧、高光背景下内静层数识别与单槽自愈、同工次状态分歧同步，以及窗口化或隐藏热键栏场景下热键栏 GCD 检测看门狗自动降级 ([61cd449](https://github.com/icexiv/icexiv-craft/commit/61cd449), [d9b68c8](https://github.com/icexiv/icexiv-craft/commit/d9b68c8), [a6979fd](https://github.com/icexiv/icexiv-craft/commit/a6979fd))
- 强化 FF14 窗口白名单校验并在绑定后持续复核，避免误绑终端或其它应用窗口 ([36339c9](https://github.com/icexiv/icexiv-craft/commit/36339c9))
