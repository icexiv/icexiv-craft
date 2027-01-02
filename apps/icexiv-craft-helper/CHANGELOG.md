# 更新日志

本文件记录 `icexiv-craft-helper` 客户端的用户可见变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased]

## [0.2.2] - 2027-01-02

### 修复
- 修复宇宙探索中「宇宙技能限制 = 1」时偶发同一炉被推荐施放 2 次「宇宙稳手 / 奇迹之材」的问题：任务指令栏充能数字偶发漏读时会自动结合已用技能记录同步剩余次数，避免已用 1 次后仍显示 `2/2` 并重复推荐，同时提升常见缩放、半透明界面与亮底图标下的充能数字识别稳定性 ([7fba471](https://github.com/icexiv/icexiv-craft/commit/7fba471))
- 修复「专心致志」增益在被「秘诀」等条件技能消耗后偶发残留、导致普通状态下仍错误推荐不可用的「秘诀」的问题：改进增益面板识别与制作力变化校对，并结合热键栏图标亮暗状态实时修正，避免增益状态卡住或误推荐 ([7fba471](https://github.com/icexiv/icexiv-craft/commit/7fba471))
- 修复 Windows 下受外部软件浮层（如启动器悬浮窗）或显卡重置干扰后，抓屏或悬浮窗卡住且需要手动重启监控才能恢复的问题：现在会自动检测画面停滞与悬浮窗异常并自动恢复，同时修复偶发无法自动切回高效抓屏模式的问题 ([7fba471](https://github.com/icexiv/icexiv-craft/commit/7fba471))

### 优化
- 优化专家技能决策：除「材料奇迹」开启前预挂外，不再提前空挂「专心致志」，仅在当步紧接「集中加工 / 集中制作 / 秘诀」时才推荐开启，减少空挂与整炉浪费（若玩家已手动提前开启则正常推荐后续技能）；同步支持首步施放不消耗工次的技能后复用已有思考结果，响应更流畅 ([7fba471](https://github.com/icexiv/icexiv-craft/commit/7fba471))

## [0.2.1] - 2027-01-02

### 修复
- 修复 Windows 悬浮窗停留在 FF14 期间卡顿、切窗后才突然刷新以及宇宙探索必报「单炉回退 · 中途开启」的问题：将 `Windows.Graphics.Capture (WGC)` 抓屏会话重构为 `FrameArrived` / `Closed` 事件驱动的单槽最新帧架构，消除 2 槽帧池被旧帧塞满导致的整周期滞后；窗口存活但画面静止时直接复用最近成功帧，不再将无新帧误判为抓帧失败并销毁 WGC；同步复用 CPU 读回缓冲并就地完成 BGRA→RGBA 转码与裁切 ([db347f1](https://github.com/icexiv/icexiv-craft/commit/db347f1))
- 修复自动抓帧管线在一次瞬时异常后永久锁死在 `PrintWindow (GDI)`（导致 DX11 独立翻转前台画面冻结）的问题：区分永久不支持与临时错误，临时降级后每 5 秒自动探活并无缝恢复至 WGC；精确识别 Windows UIPI 权限差（`CreateForWindow` 返回 `E_ACCESSDENIED`），当游戏或卫月以管理员权限运行时立即给出明确权限提示而非静默降级；状态栏与「设置 → 抓帧方案」同步准确区分展示 `WGC` / `PrintWindow (GDI)` / `BitBlt (GDI)` 及降级状态 ([db347f1](https://github.com/icexiv/icexiv-craft/commit/db347f1))
- 解耦悬浮窗渲染推送与主窗口 UI 循环：后台监控线程直接构建场景并推送至 `OverlayBackend`，彻底脱离主窗口 `eframe::App::update()` 与 OpenGL `SwapBuffers`；主线程退回控制面板与仪表盘观测者，合并积压的实时采样并将本地 SQLite 历史写盘移至后台线程（退出时自动安全落盘） ([db347f1](https://github.com/icexiv/icexiv-craft/commit/db347f1))
- 加固 Windows 窗口匹配与卫月（Dalamud）多视口兼容性：Windows 下对 `FFXIVGAME` 窗口类加权并排除同进程 ImGui Multi-Viewport 副窗口（`ImGui Platform`），避免配合改标题插件时误绑副窗口；点击同属游戏进程的卫月独立副窗口时不再误判游戏失焦而隐藏悬浮窗 ([db347f1](https://github.com/icexiv/icexiv-craft/commit/db347f1))

### 优化
- Windows 启动时通过 `SetProcessInformation(ProcessPowerThrottling)` 豁免 Windows 11 效率模式（EcoQoS），避免主窗口被游戏遮挡或最小化时后台抓屏、识别与求解线程被降频限速 ([db347f1](https://github.com/icexiv/icexiv-craft/commit/db347f1))
- Win32 透明悬浮窗接入完整屏幕损伤脏矩形（`union(prev_dirty, cur_dirty)`）增量提交（`UpdateLayeredWindowIndirect` + `prcDirty`），常规更新仅转码并提交变化区域而非整屏重传 ([db347f1](https://github.com/icexiv/icexiv-craft/commit/db347f1))

## [0.2.0] - 2027-01-01

### 新增
- 支持新一代 `model-v2`（`ICXV abi=2`）双 ABI 模型加载与 `HybridMcts` / `HybridDualBoxPool` 混合搜索引擎，统一覆盖单炉实时求解、宇宙探索双路反事实调度（DualBox）与单炉次数限制（`cap1-litas1`）及 `--sim` 交互沙盒，支持与现有 `v1` / `v1-1231` 模型随时热切换；升级后可在「设置 → 模型与更新」一键下载启用 `model-v2` ([0547137](https://github.com/icexiv/icexiv-craft/commit/0547137), [e7fe587](https://github.com/icexiv/icexiv-craft/commit/e7fe587))
- 内置裁剪版 `Sarasa UI SC`（Regular + SemiBold，SIL OFL 1.1）作为默认跨平台界面与悬浮浮层字体；「设置 → 常规 → 界面字体」支持在内置默认、跟随系统默认与任意本机已安装字体间随时切换 ([af5f870](https://github.com/icexiv/icexiv-craft/commit/af5f870))
- 支持通过 `GEARSET.DAT` 灵魂水晶槽位自动检测当前生产职业是否装备专家之证（8 大能工巧匠专家水晶，不误判战斗职业灵魂水晶）：空闲态切换或更新已保存的生产套装时自动同步对应职业的「专家技能」开关，制作进行中不中途篡改当前炉状态，未保存套装或手动临时切换时不被反复覆写 ([0804549](https://github.com/icexiv/icexiv-craft/commit/0804549))

### 优化
- 全平台浅色主题恢复 `Linear` 字形渲染，并完善系统 CJK 字体回退链与 SemiBold / Medium 粗体字重挑选，提升各平台与缩放倍率下的文字清晰度并避免生僻字缺字 ([af5f870](https://github.com/icexiv/icexiv-craft/commit/af5f870))

## [0.1.7] - 2027-01-01

### 优化
- 简化制作状态识别逻辑：改为直接使用本机游戏原生 `ChnAXIS` 字库匹配 11 种中文制作状态名称，移除状态球 HSV 颜色猜测、暖金文字启发式、无字库降级猜测与视觉层候选掩码覆写，未激活原生字库或未检出有效文字时返回空值而非猜测，彻底消除「最高品质」多色相动画与「低品质」被误判为其它状态的问题 ([fb45af9](https://github.com/icexiv/icexiv-craft/commit/fb45af9))

### 修复
- 修复 Windows 浮层在 GDI `BitBlt` 回退截屏模式下被回读进画面识别的问题：创建透明浮层窗口后启用 `WDA_EXCLUDEFROMCAPTURE` 排除自身抓帧，同时将关键读数框顶部标签胶囊适度上移，避免压住状态文字上沿 ([fb45af9](https://github.com/icexiv/icexiv-craft/commit/fb45af9))
- 修复同一步内热键栏主推荐金框与备选蓝框先亮 A 又突然跳成 B 的问题：GCD 恢复后面板尚未刷新时在 `500ms` 等待上限内保持灭框不再误重亮旧框，画面变化后等待连续 2 帧核心状态一致再求解亮框（`StepOnly` 首帧变动同步灭框，单帧噪点回落时无损恢复），热键栏亮起当帧即刻采样专家/绝技可用性，并在非冷却等待期自动切换至 `90ms` 短时采样（稳态与冷却期恢复 `220ms`） ([fb45af9](https://github.com/icexiv/icexiv-craft/commit/fb45af9))

## [0.1.6] - 2027-01-01

### 新增
- 「设置 → 模型与更新」的模型列表与顶栏模型切换下拉悬浮提示支持展示模型简介（`summary`），模型卡片新增「说明 ↗」外链按钮（`notes_url`，点击用系统浏览器打开模型技术报告），兼容未携带这两个字段的旧版模型清单 ([76b5d34](https://github.com/icexiv/icexiv-craft/commit/76b5d34))
- 「设置 → 常规」新增「界面缩放」选项（`90% / 100% / 110% / 125% / 150%`，默认 `100%`），通过 `ctx.set_zoom_factor` 实时生效并持久化，方便低分屏与高分屏玩家微调主界面尺寸 ([dba1c2c](https://github.com/icexiv/icexiv-craft/commit/dba1c2c), [#12](https://github.com/icexiv/icexiv-craft/issues/12))
- 「设置 → 常规」新增「界面字体」自定义选择（默认「跟随系统默认」），支持从本机已安装的中文字体家族中选择并实时热生效至主界面与悬浮浮层（缺失字体时静默安全回退） ([dba1c2c](https://github.com/icexiv/icexiv-craft/commit/dba1c2c), [#12](https://github.com/icexiv/icexiv-craft/issues/12))

### 优化
- 浮层与主界面全面接入系统粗体/中等字重字体并保留 `.ttc` `face_index` 透传（不内嵌额外字体，继续使用系统默认字体）：主界面在 `egui` 中注册真正的粗体比例与等宽字体族替换原无效的 `.strong()`，同步适度上调高频偏小字号并在浅色主题启用 `Gamma(0.75)` 覆盖率微调，改善 Windows 100%/125% 缩放下文字发细发灰的问题 ([dba1c2c](https://github.com/icexiv/icexiv-craft/commit/dba1c2c), [#12](https://github.com/icexiv/icexiv-craft/issues/12))
- 增强浮层热键推荐标签可读性：采用粗体字重、1px 深色描边与高亮度暖白/浅绿/浅红字色（保留琥珀金/稳斩绿/炸炉红外框与键帽高亮），并提高暗底板扎实度 ([dba1c2c](https://github.com/icexiv/icexiv-craft/commit/dba1c2c), [#12](https://github.com/icexiv/icexiv-craft/issues/12))

### 修复
- 修复浮层全局不透明度被重复相乘（`overlay_opacity²`）导致半透底板与文字同时发暗的问题，并解耦文字与底板透明度（`opacity > 0` 时文字保持 `>= 95%` 不透明度） ([dba1c2c](https://github.com/icexiv/icexiv-craft/commit/dba1c2c), [#12](https://github.com/icexiv/icexiv-craft/issues/12))
- 修复浮层 `ab_glyph::PxScale` 未按 `units_per_em` 换算导致微软雅黑等字体实际字号缩水约 24%，以及暗底浅色文字 sRGB 线性混合边缘发暗吃细的问题（启用 `2c - c²` 暗底覆盖率提亮） ([dba1c2c](https://github.com/icexiv/icexiv-craft/commit/dba1c2c), [#12](https://github.com/icexiv/icexiv-craft/issues/12))

## [0.1.5] - 2026-12-31

### 新增
- 悬浮浮层设置新增「备选技能蓝框」显示开关（默认开启）：关闭后热键栏高亮仅保留主推荐框，不再用蓝色虚线框标出第 2 推荐技能，兼容既有配置文件 ([5af24de](https://github.com/icexiv/icexiv-craft/commit/5af24de))
- 支持 FF14 全部 8 套官方 UI 主题（暗色、浅色、经典、透明蓝/白/绿/黑/粉）的统一视觉识别：引入主题无关预处理与无极性检测管线（结合 `FFXIV.cfg` `ColorThemeType` 提示及无配置盲识别回退），覆盖制作窗口、数值、11 态状态球与状态字、增益面板、角色面板职业/等级/三围、普通与宇宙制作笔记及探索任务面板 ([fa31716](https://github.com/icexiv/icexiv-craft/commit/fa31716), [bcbb157](https://github.com/icexiv/icexiv-craft/commit/bcbb157), [#11](https://github.com/icexiv/icexiv-craft/pull/11))
- 新增实验性宇宙探索任务级进度追踪与界面模式（默认关闭，可在「设置 → 实验性」独立标签页开启）：自动识别「探索任务」与「宇宙制作笔记」面板并追踪整场任务进度（涵盖双箱、多配方链与分阶段回充），在主界面展示紧凑任务条与按任务折叠的左侧子炉明细，并在「悬浮浮层 → 调试」模式实时绘制对应识别外框与状态标签；状态不完整时自动回退单炉模式 ([aa640eb](https://github.com/icexiv/icexiv-craft/commit/aa640eb), [458e696](https://github.com/icexiv/icexiv-craft/commit/458e696), [230bb49](https://github.com/icexiv/icexiv-craft/commit/230bb49), [94e1329](https://github.com/icexiv/icexiv-craft/commit/94e1329))
- 实验性宇宙探索模式支持「已就绪」轻量提示条与无倒计时双路反事实调度（DualBox）：打开「探索任务」面板即刻显示「已就绪 · 检测到探索任务面板」，关闭后保持无超时的「已就绪 · 等待开炉」状态并支持手动取消；单炉求解在原单步预算内按 `35%/65%` 切分双搜索树对比留/用宇宙技能收益（达标或单值档自动退回单树满预算），结合分层补分目标兼顾零备箱多炉保底、双配方链联动与多阶段充能，并完善同参撞重配方消歧与完工后防误触发 ([8dce0b7](https://github.com/icexiv/icexiv-craft/commit/8dce0b7), [05dcd17](https://github.com/icexiv/icexiv-craft/commit/05dcd17))

### 优化
- 统一本机游戏文件资源访问层：后台单线程一次打开本地 `SqPack`，协同提供游戏原生数字/中文字库、技能与任务技能图标亮暗参考统计量、实时配方表及物品图标直读（仅在无游戏目录如 `--sim` 模式时回退本地缓存或 CDN，热激活后立即补齐）；同步调整「设置 → 游戏目录」主次层级，将「FF14 游戏安装目录」置顶并展示 `SqPack` 就绪状态，「角色配置目录（可选覆盖）」置底并支持留空自动推导（保持配置向后兼容） ([f02ed6c](https://github.com/icexiv/icexiv-craft/commit/f02ed6c), [#10](https://github.com/icexiv/icexiv-craft/pull/10))
- 生产职业自动切换改为监听 `GEARSET.DAT` 套装变更事件（非制作状态且切到已保存的 8 大能工巧匠套装时自动切换职业、加载对应档案并同步 `1.75×` / `1.50×` 主手倍率，忽略战斗与采集套装且不覆盖手动下拉选择）；存在未保存改动或未保存套装时在侧边栏与「修正」弹窗提示保存当前套装 ([68db895](https://github.com/icexiv/icexiv-craft/commit/68db895))
- 扩展游戏内按 `C` 打开角色「状态参数」页的自动同步能力：在作业精度、加工精度与制作力三围之外，一并识别当前生产职业与职业等级（`Lv.1–100`）并写入对应职业档案，浮层关键读数与调试模式同步标注职业与等级区域；同步移除经验条（`_Exp`）画面识别及对应调试与预览框，彻底解决隐藏经验条导致切职业失效的问题并消除待机态每帧中文 OCR 开销 ([68db895](https://github.com/icexiv/icexiv-craft/commit/68db895))

### 修复
- 引入多窗口同帧竞争仲裁器（`WindowArbiter`）与制作窗中文字段正身份门控（核验「耐久」「状态」「进展」「品质」「工次」等独有标签并排除笔记/任务负词表），将制作窗口、普通/宇宙制作笔记与「探索任务」面板统一纳入同帧裁决并将角色面板同步后移至仲裁之后，彻底根治制作笔记被误判为制作窗口的问题与单向互斥短路 ([fa31716](https://github.com/icexiv/icexiv-craft/commit/fa31716), [bcbb157](https://github.com/icexiv/icexiv-craft/commit/bcbb157), [#11](https://github.com/icexiv/icexiv-craft/pull/11))
- 修复浅色主题下暖米白底误触发收藏品版式判别，以及浅色、经典蓝与透明粉主题下增益面板空面板误报与高缩放下增益识别退化的问题 ([fa31716](https://github.com/icexiv/icexiv-craft/commit/fa31716), [#11](https://github.com/icexiv/icexiv-craft/pull/11))
- 修复 macOS 窗口模式（`ScreenMode=0`）抓帧包含顶部标题栏导致制作窗与热键栏几何投影纵向偏移的问题：结合 `FFXIV.cfg` 分辨率与缩放倍率自动裁切客户区（兼容 1×、Retina 2×、非整数 HiDPI 及全屏/无边框场景），放宽制作窗局部对准范围，并在状态栏与抓帧方案悬浮提示中展示裁切尺寸 ([f02ed6c](https://github.com/icexiv/icexiv-craft/commit/f02ed6c), [#9](https://github.com/icexiv/icexiv-craft/issues/9), [#10](https://github.com/icexiv/icexiv-craft/pull/10))
- 修复 macOS 27 缺少 `/System/Library/Fonts/PingFang.ttc` 时增益名称识别静默失效、进而导致「改革」被误判为「崇敬」的问题：移除系统 CJK 字体依赖，改用本机游戏 `SqPack` 原生中文字库（`ChnAXIS_180.fdt` 回退 `ChnAXIS_360.fdt`）按需懒解码；未激活原生字体时严格 fail-closed 并提示配置，同时增强增益面板逐槽容错与数值等价候选（「改革」/「崇敬」）的语境消歧及自动回溯自愈 ([f02ed6c](https://github.com/icexiv/icexiv-craft/commit/f02ed6c), [#9](https://github.com/icexiv/icexiv-craft/issues/9), [#10](https://github.com/icexiv/icexiv-craft/pull/10))

## [0.1.4] - 2026-12-31

### 新增
- 决策推荐区新增常驻单炉「宇宙技能限制」控制：包含启用勾选框、次数步进器（`0~99`，默认 `1`）、只读「已用 N」计数，以及直接内嵌游戏内实际充能数的技能标签（如「宇宙稳手 2/2」、耗尽时切为琥珀色「0/2」、指令栏被遮挡时显示「—/2」），每开新炉自动归零；仅在含「宇宙稳手」或「奇迹之材」的配方中启用（非宇宙技能配方原位留灰，界面不跳动），关闭限制时按局内剩余充能放行，制作途中修改即时重算并保存配置，左侧栏同步展示实际充能数 ([cebb4d2](https://github.com/icexiv/icexiv-craft/commit/cebb4d2), [9708dd4](https://github.com/icexiv/icexiv-craft/commit/9708dd4), [6dbe9b1](https://github.com/icexiv/icexiv-craft/commit/6dbe9b1))
- 接入普通与宇宙制作笔记窗口检测作为制作结束信号：主动中止作业、结束制作练习或宇宙探索切回制作笔记后，自动解除「挂起」并结算记录回到待机状态，不影响遮挡挂起与热键栏完工识别 ([1317c3d](https://github.com/icexiv/icexiv-craft/commit/1317c3d))

### 优化
- `icexiv` 默认实时求解改为单线程 `1T 20ms` 求解，求解期间不再拉起后台多线程池，降低客户端 CPU 占用与内存开销，并同步对齐模拟沙盒与遥测设置 ([e06f4db](https://github.com/icexiv/icexiv-craft/commit/e06f4db))
- 宇宙探索任务技能（「宇宙稳手」「奇迹之材」）改为优先依据任务指令栏 `x/y` 充能差值实时统计本炉已用并在技能标签中直接展示实际充能数（指令栏被遮挡时显示 `—/y` 并自动回退状态追踪，保留图标变暗耗尽兜底），同时修复实机 DX11 下 `x/y` 角标底沿裁切与相邻窗口边框干扰识别的问题 ([b75ddd3](https://github.com/icexiv/icexiv-craft/commit/b75ddd3), [6dbe9b1](https://github.com/icexiv/icexiv-craft/commit/6dbe9b1))
- 升级配方与宇宙探索任务技能识别：结合制作窗数值与版式、顶部配方名称识别及任务指令栏图标与充能信息，准确区分同参不同名和同参不同技能配方，及时刷新配方名、状态分布与任务技能次数 ([fed3524](https://github.com/icexiv/icexiv-craft/commit/fed3524), [b7bf56a](https://github.com/icexiv/icexiv-craft/commit/b7bf56a), [1590127](https://github.com/icexiv/icexiv-craft/commit/1590127))
- 制作窗暂时被遮挡进入「挂起」状态时，左下角实时制作卡片不再折叠隐藏，继续保留配方、进度、耐久、CP、工次与增益信息，仅切换为琥珀色「挂起」提示 ([d0e9b1c](https://github.com/icexiv/icexiv-craft/commit/d0e9b1c))

### 修复
- 修复鼠标悬停或点击热键栏图标产生高光白膜，以及制作前全栏变暗阶段导致专家技能与「工匠的绝技」变灰状态识别失效并继续推荐的问题 ([7a88776](https://github.com/icexiv/icexiv-craft/commit/7a88776))
- 修复宇宙探索配方的目标效用与任务技能状态问题：非收藏品宇宙配方不再误套用三档收藏品目标，改按真实收藏品分档门槛与普通 HQ / 需品质规则计算效用；停止或重启监控、清空历史及遮挡挂起时同步清理任务技能状态与变暗防抖计数，指令栏被遮挡时仍受配方最大充能约束，避免跨炉残留或用光后继续推荐 ([ee164b4](https://github.com/icexiv/icexiv-craft/commit/ee164b4))
- 简化并修复 `icexiv` 制作会话状态机（待机 / 制作中 / 挂起 / 已结单）：统一开炉与中途接管为首次真实操作后再写入历史记录（在终局画面接入不再记空记录），补齐首步即完工或失败后直接关窗的记录补全，并修复单帧假终局误结算及热键栏 GCD 降级后下一炉未自动恢复的问题 ([feb8ac4](https://github.com/icexiv/icexiv-craft/commit/feb8ac4))
- 修复 Windows 自动更新后旧窗口偶发无响应且无法关闭的问题：优化窗口关闭与浮层停机回收流程，替换期间拦截中途关窗与重复触发，并完善杀软占锁退避重试、重启失败原位重试及退出阶段不阻塞遥测上报 ([74a574b](https://github.com/icexiv/icexiv-craft/commit/74a574b), [eff4bcc](https://github.com/icexiv/icexiv-craft/commit/eff4bcc), [#8](https://github.com/icexiv/icexiv-craft/issues/8))
- 修复低等级职业在启发式求解与收尾预判中未校验「崇敬」「模范制作」「坯料制作」等技能解锁等级，导致低于解锁等级时误判可安全完工的问题 ([3fb948c](https://github.com/icexiv/icexiv-craft/commit/3fb948c))
- 修复带有最低品质要求的需品质配方在品质未达标时，求解器因防炸炉保护过早推荐推满进展而导致制作失败的问题；普通配方与收藏品仍保留原有低耐久防炸炉保护 ([8962763](https://github.com/icexiv/icexiv-craft/commit/8962763))

## [0.1.3] - 2026-12-30

### 优化
- 为 Lv.100 通用制作技能「工匠的绝技」接入热键栏不可用变暗检测与 3 帧防抖同步（非专家职业同样生效，绝技增益生效与 GCD 期间防误判），避免中途接入或已用过绝技后仍重复推荐 ([925088a](https://github.com/icexiv/icexiv-craft/commit/925088a))

### 修复
- 移除制作窗口遮挡 10 秒后自动中止并重置状态的超时机制：窗口遮挡或切屏期间仍立即隐藏浮层与高亮，恢复同一炉制作时完整保留「工匠的绝技」、专家技与任务技能已用状态及热键栏亮态基准；仅在制作完成/失败、停止监控/切换职业或档案，或连续多帧确认开启新炉时才结算旧炉并重置状态，避免单帧识别抖动误清空进度 ([7123424](https://github.com/icexiv/icexiv-craft/commit/7123424))
- 修复跨工次跳步兜底推进时残留加工连击状态导致误解锁「精炼加工」，以及增益面板已确认「工匠的绝技」生效时因其他增益 1 回合误差导致单步匹配失败的问题 ([7123424](https://github.com/icexiv/icexiv-craft/commit/7123424))
- 移除推荐技能热键栏高亮框内部半透明底色填充（保留外金内白双描边），避免在 Windows GDI 截屏回退模式下给图标内部染色而影响不可用变暗检测 ([7123424](https://github.com/icexiv/icexiv-craft/commit/7123424))

## [0.1.2] - 2026-12-30

### 新增
- 支持第 11 种制作状态「强韧」：实机直接识别「强韧」状态球与文字，按游戏规则（耐久消耗减半且下个工次必出「结实」）进行求解与推演，并在主界面、浮层、历史复盘、沙盒与本地 API 中展示 ([6b0e8f1](https://github.com/icexiv/icexiv-craft/commit/6b0e8f1))
- 支持读取角色目录 `GEARSET.DAT` 并热重载，结合主手数据自动识别当前职业主手名称、图标及高品质倍率（`1.75×` 卓越/宇宙肝武 vs `1.50×` 常规主手）；套装存在未保存改动时提示「套装未同步」，同时保留局内高品质数值反推兜底 ([85eebe4](https://github.com/icexiv/icexiv-craft/commit/85eebe4), [#1](https://github.com/icexiv/icexiv-craft/issues/1))

### 优化
- 更新日志弹窗改为左侧版本列表加右侧详情双栏布局，默认选中当前版本；主界面右下角新增「更新日志」按钮，升级新版本后显示红点提示并在查看后自动消除 ([8f58dcd](https://github.com/icexiv/icexiv-craft/commit/8f58dcd))
- 将「专家技能」开关从左下角角色属性区与「修正」弹窗移至主界面「决策推荐」标题栏右侧，保持按职业记住开关状态并在切换后即时重算 ([f67bab4](https://github.com/icexiv/icexiv-craft/commit/f67bab4))
- 主界面侧边栏新增主手武器图标、名称与高品质倍率状态展示，将手动倍率覆盖（自动 / `1.75×` / `1.50×`）整合进「修正」弹窗；检测到游戏进程时在后台异步加载本地 `sqpack` 数据，并将界面文案统一为准确的国服译名「卓越/宇宙肝武」 ([85eebe4](https://github.com/icexiv/icexiv-craft/commit/85eebe4))
- 按当前配方 `ConditionsFlag` 过滤不可能出现的状态球，并将全部 11 种制作状态名称与说明对齐国服游戏内官方文案 ([6b0e8f1](https://github.com/icexiv/icexiv-craft/commit/6b0e8f1))

### 修复
- 修复「设计变动」「专心致志」「快速改革」次数用完或缺少能工巧匠图纸后持续推荐并卡死的问题：在稳定结算态实时检测热键栏图标变暗（带 3 帧防抖与遮挡后自愈，GCD 与常规改革期间防误判），清理旧的球色猜测扣次逻辑并修正专家技能提示译名笔误 ([fce9937](https://github.com/icexiv/icexiv-craft/commit/fce9937), [#5](https://github.com/icexiv/icexiv-craft/issues/5))
- 统一热键栏与任务技能栏的不可用变暗检测算法（改用明度与色度同步折半的 `0.50× V + Chroma` 判据），修复宇宙探索任务技能在 0 次变暗时识别不稳定问题，并支持半透明热键栏与多槽位专家技能检测 ([3cb6e75](https://github.com/icexiv/icexiv-craft/commit/3cb6e75))
- 修复未打开制作窗口（如夜间主城场景）时误判制作窗开启并弹出「等待求解…」浮层与上一炉残留走势图的问题：收紧分割线、底色与 OCR 校验门槛，并在未识别配方或关闭防抖期间拦截残缺帧与旧走势图 ([42ce24c](https://github.com/icexiv/icexiv-craft/commit/42ce24c))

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
