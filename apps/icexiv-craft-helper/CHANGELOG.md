# 更新日志

本文件记录 `icexiv-craft-helper` 客户端的用户可见变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased]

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
