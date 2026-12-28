# 更新日志

本文件记录 `icexiv-craft-helper` 客户端的用户可见变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased]

### 新增
- 重构浮层实时提示为紧贴制作窗口的紧凑横条 HUD，支持自动避让停靠与设置页虚拟画布直观预览拖拽
- 支持 38 技能（含「工匠的神技」与宇宙探索任务技能）及新版配方数据 ([62af0d1](https://github.com/icexiv/icexiv-craft/commit/62af0d1))
- 底部新增全局状态栏与版本号展示，支持固定顶部操作栏及主界面上排卡片等高对齐 ([d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de))
- 同步 icexiv.top 生产图标为 Windows、Linux、macOS 原生应用图标 ([f21ccf2](https://github.com/icexiv/icexiv-craft/commit/f21ccf2))

### 优化
- 重构主界面布局为左侧三区边栏加全宽决策与走势图视图，支持 800×640 最小窗口自适应与角色属性弹窗修正
- 浮层简洁与调试模式共享关键识别读数层，减少画面干扰同时保留核心读数 ([6fde142](https://github.com/icexiv/icexiv-craft/commit/6fde142))
- 重构制作会话记录与状态同步逻辑，提升每步推荐与历史复盘的稳定性 ([f605daf](https://github.com/icexiv/icexiv-craft/commit/f605daf))
- 精简模型管理与设置页说明文案，移除冗余的内部技术术语 ([5793358](https://github.com/icexiv/icexiv-craft/commit/5793358))
- 暂停监控时自动休眠浮层、取消后台求解并清空本地 API 状态，降低待机与暂停时的 CPU 占用 ([80f8afb](https://github.com/icexiv/icexiv-craft/commit/80f8afb))

### 修复
- 修复 Windows 浮层窗口 Z 序、GDI 设备上下文清理、前台窗口提示锁存与 `RetryOverlay` 自动重建，提升切换窗口后的浮层可见性与稳定性 ([f301c2d](https://github.com/icexiv/icexiv-craft/commit/f301c2d))
- 修复工次 OCR 区域截断与备选工次连续性消歧、高光背景下内静层数识别与单槽自愈、同工次状态分歧同步，以及窗口化或隐藏热键栏场景下热键栏 GCD 检测看门狗自动降级
- 区分需品质普通配方与收藏品配方的目标品质判定及界面显示 ([940336b](https://github.com/icexiv/icexiv-craft/commit/940336b))
- 强化 FF14 窗口白名单校验并在绑定后持续复核，避免误绑终端或其它应用窗口 ([36339c9](https://github.com/icexiv/icexiv-craft/commit/36339c9))
- 优化浮层脏检查、锁定配方查询、非阻塞停止监控与界面重绘节流，降低空载与后台开销 ([66f6e1f](https://github.com/icexiv/icexiv-craft/commit/66f6e1f))
