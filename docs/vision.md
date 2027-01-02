#import "notist/ssg": Page
#import "figures" as fig

@!Page {
    title: "视觉与图像基础能力",
    description: "icexiv-craft 外部只读视觉栈全景：跨平台抓帧与 Win/macOS 客户区裁剪、FfxivGameFiles 统一本地游戏资源入口、L1 全 8 主题无关视觉原语、L3 多窗口竞争仲裁、能力清单、资源来源与能力边界。",
}

# 视觉与图像基础能力

## 1. 这套视觉栈是什么

`icexiv-craft` 的视觉与图像体系面向《最终幻想 XIV》**国服客户端**（暂不支持国际服），采用**纯 Rust 外部只读架构**：不注入游戏进程、不模拟键鼠输入、不引入第三方神经网络 OCR 运行时（如 `ocrs` / `tesseract`），且识别核心 `crates/vision` 已彻底脱离 `ab_glyph` 与系统 CJK 字体。整个栈按职责拆分为 `platform`、`ffprofile`、`vision`、`overlay` 四个核心基础 crate，并配套 `tools/slot-signal-lab` 与 `tools/ui-synth-lab` 两套开发验证工具：

1. **只读抓帧与客户区裁剪（`platform`）**：低频截取游戏窗口并精确扣除 Windows 标题栏 / 最大化 8px 隐形边框与 macOS 窗口模式标题栏，输出纯客户区画面；
2. **统一本地游戏资源与坐标投影（`ffprofile`）**：通过 `FfxivGameFiles` 统一管理本机 `game/sqpack` 与角色配置目录，提供 `ADDON.DAT` 几何投影、`GEARSET.DAT` 套装解析、`FFXIV.cfg` 主题极性读取与共享 `SqPackReader`；
3. **L1–L3 全 8 主题统一识别管线（`vision`）**：前置 L1 主题无关视觉原语（`P6`/`P1b`、`D4`、`B1`、`M6`、`P4+M4b`），使用本机原生 `ChnAXIS` 点阵字库与三字族数字字库完成识别，再由 L3 `WindowArbiter` 对多窗口假设竞争裁决（算法原理与消融详见[全主题统一视觉识别](vision/theme-agnostic.md)）；
4. **下游消费与 Overlay（`overlay` / `icexiv-craft-helper`）**：驱动实时制作追踪、求解器推荐、回合门控、职业/三围同步与点击穿透浮层。

#fig.metrics((
    Data { label: "核心视觉 Crate", value: "4 个", sub: "platform · ffprofile · vision · overlay", tone: "blue" },
    Data { label: "主题与窗口仲裁", value: "8 主题统一", sub: "L1 原语 + L3 WindowArbiter · 零主题分支", tone: "teal" },
    Data { label: "文字与数字识别", value: "原生 SqPack", sub: "1D-DP 数字 + ChnAXIS 词表 · 零系统字体回退", tone: "blue" },
    Data { label: "版权资产策略", value: "零随包内置", sub: "运行期只读本机 game/sqpack 与角色配置", tone: "amber" },
))

#fig.svg(p"./assets/vision-nodes-current.svg", "图 1：icexiv-craft 视觉能力节点图（当前状态）：资源来源 → 采集 · 资源 · 坐标 → L1 主题无关原语 → 识别器与仲裁 → 用在哪。")

---

## 2. 近期架构演进与能力变化

相对早期面向 T0 深色主题、依赖系统 CJK 字体和 `_Exp` 经验条 OCR 的视觉栈，当前 `main` 已完成以下核心结构演进：

- **彻底移除经验条 `_Exp` OCR**：删除 `vision/exp_bar.rs` 与待机态每帧 `_Exp` 识别；非制作态职业自动切换改由 `GEARSET.DAT` 套装变更边沿驱动（协同 `1.75×/1.50×` 主手倍率同步与专家之证自动判定），等级（`N64` `1..=100`）与职业（`N65`）校准并入 `Character` 角色面板（运行于窗口仲裁之后）。
- **彻底移除识别路径的系统 CJK 字体与 `ab_glyph`**：`crates/vision` 删除 `ab_glyph` 依赖，中文封闭词表匹配切换为本机 SqPack 原生 `ChnAXIS_180.fdt`（回退 `ChnAXIS_360.fdt`）+ `LazyFontAtlas` + `FontGenCache<T>`；无原生字库时严格 **fail-closed**，不再回退系统字体（彻底根治 macOS 缺 `PingFang.ttc` 导致的 Buff 失效与「改革」误判「崇敬」）。GUI 与 `overlay` 文本渲染默认采用内置子集 `Sarasa UI SC`（`Regular + SemiBold`），并挂载系统 CJK 字体回退及设置页切换。
- **建立统一本地资源入口与运行期现算图标资产**：`ffprofile` 新增 `FfxivGameFiles`（`SqPackResources` + `CharacterProfileStore`）与共享 `SqPackReader`；`vision::init_native_assets` 单入口激活全部 6 类视觉资产，热键栏/专精亮暗参考、任务技 30 维描述符与 23 张 Buff/内静官方图标模板改为从 `060000` 运行期现算；UI 物品图标改为本地 SqPack 优先，CDN 退为无游戏目录兜底。
- **零主题分支 L1–L3 切换与 L3 竞争仲裁**：清除 20+ 处暗灰底板/金色角标/暖橙框硬编码启发式，引入 L1 原语（`P6`/`P1b`、`D4`、`B1`、`M6`、`P4+M4b`）与 L3 `WindowArbiter`（`{Synthesis} ⊥ {WksRecipeNotebook, RecipeNote, WksMission}`），打破单向互斥短路死锁。
- **修复 macOS 客户区裁剪与新增 8 主题离线合成评测**：`platform` 新增 `ClientSizeHint` 与 `resolve_macos_client_crop` 消除窗口模式标题栏整体偏移；新增 `tools/ui-synth-lab` 基于本机 SqPack 合成 8 主题 × 4 压力背景 × 3 缩放共 416 帧评测集做量化回归。

#fig.svg(p"./assets/vision-nodes-change.svg", "图 2：icexiv-craft 视觉能力节点图（变化）：实线框为现存能力，红色虚线删除线框为旧基线已删或被取代节点，虚线箭头标注删除、替换、新增与修复关系。")

---

## 3. 能力清单（按 Crate 分组）

### 3.1 `crates/platform`：窗口抓取、Win/macOS 客户区裁剪与原生 Overlay 宿主

负责跨平台只读窗口枚举、单窗口抓帧、窗口/最大化/Retina 客户区精确裁剪，以及透明点击穿透 Overlay 窗口宿主。各平台后端选型与实测进展详见[多平台支持总览](platform/README.md)、[截屏](platform/capture.md)与[Overlay](platform/overlay.md)。

| 能力 | 实现位置 | 读什么 | 用在哪 | 资源 |
| :--- | :--- | :--- | :--- | :--- |
| **窗口枚举与正身份打分** | `crates/platform/src/{lib,primitives,pipeline}.rs`<br>`windows/inspector.rs`、`linux/capture.rs`、`macos/mod.rs` | `HWND` / Hyprland `j/clients` + `/proc/<pid>/cmdline` / `CGWindowListCopyWindowInfo`（按 `NativeId`、可执行文件名、窗口类打分，内置 30+ 浏览器 token 过滤防攻略网页劫持） | `icexiv-craft-helper`、`slot-signal-lab` | 无外部资源（OS 原生 API） |
| **跨平台只读单窗抓帧** | `crates/platform/src/windows/capture.rs`<br>`linux/wayland_capture.rs`、`macos/mod.rs` | Win：WGC（关鼠标/黄框）→ `PrintWindow` → `BitBlt`；Linux：`ext-image-copy-capture-v1` → `hyprland-toplevel-export-v1`；macOS：`CGWindowListCreateImage` | `icexiv-craft-helper` 实时轮询线程、`slot-signal-lab`（`--sim` 不调用） | 无外部资源（OS 原生 API + `image`） |
| **Win & macOS 客户区精确裁剪** | `crates/platform/src/pipeline.rs`（`resolve_windows_client_crop`、`resolve_macos_client_crop`、`FramePostProcessor`）、`primitives.rs`（`ClientSizeHint`、`CropRect`） | Windows 扣除标题栏与最大化 8px 隐形边框并区分混合 DPI；macOS 结合 `FFXIV.cfg` 分辨率与 `ScreenMode=0` 识别 `16..=56` logical pt 顶部标题栏并裁出纯客户区（兼容 1×、Retina 2×、非整数 HiDPI、Wine Retina 及无标题栏全屏/无边框）；`CapturedFrame` 输出 `raw_frame_size` / `client_crop` | 保证窗口模式、最大化、混合 DPI 与 macOS Retina 下几何投影无整体偏移 | 可选 `FFXIV.cfg` 分辨率与 `ScreenMode` 作为 `ClientSizeHint` |
| **点击穿透 Overlay 宿主** | `crates/platform/src/linux/overlay_{wayland,hyprland,host}.rs`、`windows/overlay.rs`、`macos/mod.rs` | 接收 `overlay` 渲染好的预乘 `RGBA8888` 缓冲与脏矩形，提交至 `zwlr_layer_shell_v1`（空 `wl_region` 穿透）或 Win32 `UpdateLayeredWindow`；macOS 当前为占位 | `icexiv-craft-helper` 简洁/调试游戏内浮层 | 无外部资源（OS 原生 API） |

---

### 3.2 `crates/ffprofile`：统一游戏文件入口、配置解析、SqPack 资源与 HUD 投影

以纯安全 Rust（`#![forbid(unsafe_code)]`）只读封装本机国服游戏目录、角色配置、SqPack 资产池与 HUD 几何投影，是整个视觉栈、配方库与 UI 物品图标的单一本地资源入口。

| 能力 | 实现位置 | 读什么 | 用在哪 | 资源 |
| :--- | :--- | :--- | :--- | :--- |
| **统一游戏文件入口（`FfxivGameFiles`）** | `crates/ffprofile/src/game.rs`（`FfxivGameFiles`、`SqPackResources`、`CharacterProfileStore`） | 统一封装游戏安装目录与同位置/覆盖角色配置目录，双向自动推导国服 `game/sqpack` 与 `game/My Games/...` | `icexiv-craft-helper` 后台单线程激活全链路、`tools/ui-synth-lab` | 本机游戏目录 `game/sqpack` + 角色配置目录 |
| **同步定位 I/O SqPack 读取器与懒解码图集** | `crates/ffprofile/src/sqpack/mod.rs`（`resolve_sqpack_dir`、`SqPackReader`、`read_icon_rgba8`、`read_uld_tex_rgba8`、`resolve_themed_uld_tex_path`）、`sqpack/font_atlas.rs`（`LazyFontAtlas`、`FontAtlasLayout::{Standard, Chinese}`） | 32 MiB 索引缓存只读读取 `000000` 字体、`060000` 图标与 8 主题 ULD 贴图、`0a0000` EXD 色板/配方表；图标优先 `_hr1.tex` 回退 `.tex` | 被 `vision::init_native_assets`、`craft-session::RecipeDatabase`、`ItemIconCache` 与 `ui-synth-lab` 共享 | 本机 `game/sqpack` |
| **跨平台目录定位、配置解析与热重载** | `crates/ffprofile/src/{locator,profile,control,watcher}.rs`（`config_dirs_from_game_dir`、`game_dir_from_process_path`、`resolve_config_dir_input`、`color_theme_type_from_cfg`、`ui_asset_type_from_cfg`） | 经 `icexiv-data`（rev `da0ce31f`）解析 `FFXIV.cfg`、`ADDON.DAT`、`HOTBAR.DAT`、`KEYBIND.DAT`、`COMMON.DAT`、`CONTROL0/1.DAT`、`GEARSET.DAT`；200 ms 尾沿防抖热重载；读取 `ColorThemeType`（`0..=7`）供 L1 极性推导 | 自动定位游戏与角色目录、热更新配置快照与主题极性 | 本机角色配置目录（第三方启动器 / Wine prefix 可选覆盖） |
| **`GEARSET.DAT` 套装、主手与专家之证解析** | `crates/ffprofile/src/gearset.rs`（封装 `icexiv_data::dat::gearset`，含 `doh_soul_crystal_item_id` / `gearset_is_doh_specialist`） | 解析套装变更、主手道具与 `SoulCrystal` 槽（`items[13]`），协同 `RecipeDatabase` 工具表识别 `1.75×/1.50×` 主手倍率，并按 8 生产职业精确匹配专家之证道具 ID（`10337..=10344`，排除战斗/采集水晶） | **替代 `_Exp` OCR**：非制作态边沿自动切 8 大生产职业（`class_job_id 8..=15`，保留手动覆盖），并同步主手倍率、专家之证状态（`specialist`）与未保存套装提示 | 本机 `GEARSET.DAT` + `RecipeDatabase` 工具表 |
| **`ADDON.DAT` HUD 几何投影** | `crates/ffprofile/src/geometry.rs`（`AddonGeometryProjector`、`DutyActionLayoutMode`、`GeometryCalibration`） | 按 FF14 引擎真实分辨率门槛折算 `UiHighScale` 逐级回退；投影全部目标窗口、6 种热键栏网格、`_ActionContents` 单/双槽与 `_ParameterWidget`（底层通用 API 仍保留 `HudElement::ExpBar` / `project_exp_bar()`，但视觉生产路径不再调用） | 为所有视觉 Reader 提供像素先验框 `PixelRect` | 本机 `ADDON.DAT` / `FFXIV.cfg` + 源码硬编码 ULD 基准尺寸/边距 |

---

### 3.3 `crates/vision`：L1–L3 全 8 主题统一视觉识别管线

纯安全 Rust 实现，已彻底移除 `ab_glyph` 与系统字体依赖，全部面板类模块已完成零主题分支 L1–L3 切换。

| 能力 | 实现位置 | 读什么 / 怎么做 | 用在哪 | 资源 |
| :--- | :--- | :--- | :--- | :--- |
| **原生资产统一初始化** | `crates/vision/src/lib.rs`（`init_native_assets(&Arc<SqPackReader>)`） | 后台线程一次打开共享 `SqPackReader` 后统一激活全部 6 类视觉资产：数字字库、中文字库、专精/热键栏图标统计、任务技描述符、Buff 图标模板、UI 主题极性表 | `icexiv-craft-helper` `activate_game_dir_async`、`ui-synth-lab` | 共享 `Arc<SqPackReader>` |
| **L1 主题无关视觉原语层** | `crates/vision/src/primitives.rs`（`TextPolarity`、`init_native_ui_color_polarities`、`extract_panel_text_foreground`、`unsigned_gradient_orientation_score`、`detect_structural_line_1d`、`detect_structural_line_vertical_1d`、`detect_empty_panel_median_diff`、`MaskedIconTemplate`、`masked_icon_rgb_grad_zncc`） | 提供 5 组主题无关原语：双极性前景 `P6`/`P1b`（`BlockColMedian1D` / `LocalMedian2D`，缺配置自动 `AutoBlind`）、无符号梯度方向 `P4+M4b`、横/竖形态学结构线 `D4`、2× 降采样中值色差 `B1`、Alpha 遮罩 RGB+梯度 ZNCC `M6` | 统一屏蔽 8 套官方主题（含 3 套浅底反色与 5 套半透明透底）差异，下游零主题分支 | 可选 `FFXIV.cfg` `ColorThemeType` + `exd/uicolor_0.exd`（缺省回退 CN 7.55 极性表或 `AutoBlind`） |
| **数字字库（三字族热加载 + 离线兜底）** | `crates/vision/src/font_bank.rs`（`FontBank`、`init_native_font_bank_from_reader`、`RwLock` 存 `NATIVE_FONT_BANK` + `OnceLock` 存 `OFFLINE_FONT_BANK`） | 共享 `SqPackReader` + `LazyFontAtlas` 加载 `TrumpGothic` / `Meidinger` / `AXIS` 原生 `.fdt` + `font{1..7}.tex`，支持换游戏目录热替换；无游戏目录时自动回退零版权程序化三字族原型 | 支撑全部 1D-DP 数字 OCR | 优先本机 `000000` 字库；回退程序化原型 |
| **1D-DP 连续灰度数字 OCR + `M4b` 灰区仲裁** | `crates/vision/src/digit_ocr.rs`（`DigitReadMode::{Panel(TextPolarity), HudOverlay}`、`read_uint_with_family`、`read_fraction_with_family`、`read_uint_italic_regular`、`read_mmss`） | 前置 L1 `P6`/`P1b`（`BlockColMedian1D`）与 `HudOverlay` 双模式，归一化 `H=16` 后运行零分配生成式 L2 1D-DP；灰区触发同尺度 `P4+M4b` 无符号梯度方向复核 | 制作窗核心数值、CP、Buff 回合/秒数/内静层数、任务技 `x/y` 充能、宇宙笔记库存、角色面板等级/三围 | `FontBank` + L1 `P6`/`P1b` + `P4+M4b` |
| **原生位图中文封闭词表匹配 & 代际缓存** | `crates/vision/src/text_match.rs`（`BitmapTextFont`、`NativeCjkFont`、`PREFERRED_CHN_FDT_PATHS`、`FontGenCache<T>`、`ClosedVocabMatcher::match_panel_roi[_hybrid]`、`match_recipe_title_in_frame_with_polarity`） | 仅使用原生 `ChnAXIS_180.fdt` → `ChnAXIS_360.fdt` + 懒解码 `font_chn_{1..20}.tex`；`FontGenCache<T>` 取代旧 `OnceLock` 支持热重载；配方标题内置 32 槽 LRU + 2-Pass Diff-Span ZNCC；未激活严格 **fail-closed**，单测用内存 `SyntheticBitmapFont` | N47 配方标题消歧、窗口身份标签、状态字、15 Buff 名、笔记/任务板标题与按钮、角色职业/属性标签 | **仅**本机 SqPack `ChnAXIS_180/360`（无系统字体回退）+ 配方词表 |
| **11 态状态球 + 状态文字联合分类** | `crates/vision/src/condition.rs`（`classify_condition_orb`、`analyze_condition_text_with_polarity`、`classify_condition_joint_with_flag_and_polarity`、`fuse_condition_signals_with_flag`） | 四角局部 `bg_rgb` 背景扣除 + 色差加权质心 + 不透明内芯收紧（`r_c <= 0.44/0.46`）HSV；联合 L1 双极性 `ChnAXIS` 12 条状态词表与 `ConditionsFlag` 掩码融合消歧（含 7.55 强韧 `Robust`） | `SynthesisFrameReader` 每帧状态识别与 `runtime.rs` 按精确配方 `ConditionsFlag` 重融合 | 源码 HSV 区间与词表 + `NativeCjkFont` + `ConditionsFlag` |
| **制作窗读取、正身份门控、重定位与物理校验** | `crates/vision/src/reader.rs`、`calibration.rs`（`SynthesisFrameReader`、`refine_origin_via_divider`、`verify_synthesis_identity`、`resolve_effective_rois_with_scores`、`relocate_synthesis_window`、`detect_buff_panel_empty`、`count_lit_durability_blocks`、`measure_cp_bar_fill_ratio`） | L1 `D4` 水平分割线 1px 对准；强制正身份门控（≥2 独有中文标签 + 负词表）；比较 `进展`/`品质` 标签定位判别收藏品 vs 普通 HQ（废弃暖橙框阈值）；4× 水平/垂直边缘梯度双通道积分图全主题重定位；`B1` 空 Buff 检测；8 耐久块相对干净面板底色 `bg_rgb` 校验 + 紫 CP 条校验 | 实时制作会话主视觉输入，输出参与 L3 `WindowArbiter` 裁决 | `ADDON.DAT` + 源码 ROI + `FontBank` + `NativeCjkFont` + L1 原语 |
| **12 槽制作 Buff 面板读取** | `crates/vision/src/buff_reader.rs`（`SynthesisBuffReader`、`init_native_buff_icon_templates`、`classify_buff_slot_joint`、`read_inner_quiet_stack`） | `B1` 空面板判别与活跃行带定位 + `0.55 × M6 图标 + 0.45 × ChnAXIS 名称` 联合打分 + 逐槽容错（单槽未知不丢弃其他高置信 Buff）；分流读回合数、材料奇迹秒数与内静 1..10 层斜体层数 | `SynthesisFrameReader` 内嵌读取 15 种 Buff 与内静层数，校验/覆写追踪器状态 | SqPack 23 张官方状态图标（`ui/icon/*_hr1.tex`，含内静 `217321..=217330`）+ `NativeCjkFont` + `FontBank`（缺图标时平滑降级纯名称） |
| **热键栏 GCD & 一次性专精技能去白膜可用性** | `crates/vision/src/gcd_detector.rs`、`icon_availability.rs`（`init_native_icon_references`、`shipped_icon_reference`、`classify_icon_against_baseline`、`HotbarSpecialistAvailabilityDetector`） | 选常驻制作技采样大面积压暗判定 GCD 并输出同屏亮态增益 `bright_reference_gain`；对 4 个一次性技（设计变动/专心致志/快速改革/工匠的绝技）执行 DX11 `0.50×` RGB 压暗与线性白闪去白膜反演（半透明栏 `alpha < 220` 冷启动保守门控） | `icexiv-craft-helper` 回合门控（`TurnGatePhase`）与中途接管同步、`slot-signal-lab` | 优先从 `060000` 运行期现算 12 项专精亮暗参考 + 11 项热键栏亮态基准；无 SqPack 回退源码离线统计常量 |
| **任务指令（`_ActionContents`）识别与技能映射** | `crates/vision/src/dispatch.rs`、`actions.rs`（`detect_duty_action_layout_mode`、`init_native_duty_icon_descriptors`、`classify_duty_action_left_slot_icon`、`detect_duty_action_charges_for_candidates`、`SkillDispatchTable`） | 左右翼/中缝梯度区分单/双槽；30 维描述符区分「宇宙稳手 / 奇迹之材」；右下角 `x/y` 充能 OCR（`Panel(LightOnDark)`）+ `0.50×` 灰暗耗尽兜底；8 职业 38 技能热键映射 | 宇宙任务充能追踪与按键提示、`slot-signal-lab` | 优先从 `060000` 现算 `1953`/`61277` 30 维描述符（无 SqPack 回退离线常量）+ `HOTBAR.DAT`/`KEYBIND.DAT` + `FontBank` |
| **普通/宇宙制作笔记 & 宇宙任务板（局外）** | `crates/vision/src/craft_log.rs`（`CraftLogReader`）、`cosmic_windows.rs`（`WksMissionBoardReader`、`WksMissionBoardDebouncer`、`WksRecipeNotebookReader`） | 纯局部 ROI、强依赖 `NativeCjkFont`（fail-closed）；`WKSMission` N9 双段 `D4` 检测 + `"探索任务"` ZNCC + 2 帧去抖；`WKSRecipeNotebook` 以 `N53`/`N51` 十字 `D4` 吸附读取库存字段（`N22/N25/N30/N34/N36/N43`）并校验数学恒等式 | 制作结束正向收尾信号、实验性宇宙探索任务状态机，输出参与 L3 竞争仲裁 | `ADDON.DAT`（缺省回退 CN 7.55 ULD 锚点）+ `NativeCjkFont` + `FontBank` + L1 `D4`/`P6`/`P1b` |
| **角色面板（`Character`）职业/等级/三围同步** | `crates/vision/src/character_stats.rs`（`CharacterStatsReader`、`read_character_job_name_with_polarity`、`read_character_level_with_polarity`、`verify_character_structural_dividers`） | 非制作态（**仲裁后**）按 `C` 键自动去抖同步当前生产职业（`N65`）、等级（`N64` `1..=100`）、作业精度、加工精度、最大 CP；支持收紧版紫色 CP 条（`b >= r + 18`）扫描整屏重定位与 `D4` 结构线校验 | 自动校准当前职业、等级与三围属性 | `ADDON.DAT` + 硬编码 `CharacterWindowRois` + `NativeCjkFont` + `FontBank` + L1 `D4`/`P6`/`P1b` |
| **L3 多窗口竞争仲裁器** | `crates/vision/src/arbiter.rs`（`WindowArbiter`、`ArbitratedWindowKind::{Synthesis, WksRecipeNotebook, RecipeNote, WksMission}`、`WindowHypothesis`、`rect_overlap_iou`） | 集成于 `apps/icexiv-craft-helper/src/runtime.rs`：当 `Synthesis` 身份分 `< 0.72` 或未锁配方且与笔记/任务板先验框重叠时同帧挑战裁决，彻底打破单向互斥短路；`CharacterStatsReader` 与宇宙观测器统一置于仲裁之后 | 裁决 `{Synthesis} ⊥ {WksRecipeNotebook, RecipeNote, WksMission}` 并分流至追踪器 / 角色同步 / 宇宙状态机 | 消费各 Reader 输出的 `identity_score`、`negative_margin`、`structure_score` 与投影框 |

#fig.svg(p"./assets/vision-synthesis-roi.svg", "图 3：Synthesis 制作窗口（476×379）与独立 _ParameterWidget 参数条（512×44）归一化 ROI 分区及物理交叉校验位置。")

---

### 3.4 `crates/overlay`：平台无关纯 CPU 离屏渲染与视口映射

零 workspace 依赖、纯安全 Rust，不创建额外 GPU 上下文，避免与游戏争抢显存与渲染队列。它是视觉相关基础 crate 中**唯一**使用 `ab_glyph` 渲染文本的模块（默认消费主程序传入的内置子集 `Sarasa UI SC`，并挂载系统 CJK 字体回退与设置页自选，仅用于绘制 UI/浮层文字，不参与任何图像识别）。

| 能力 | 实现位置 | 读什么 | 用在哪 | 资源 |
| :--- | :--- | :--- | :--- | :--- |
| **2D 矢量/文本离屏渲染与脏矩形** | `crates/overlay/src/{scene,renderer}.rs`（`OverlayRenderer`、`DirtyRect`、`RenderedFrame`） | 消费声明式 `OverlayScene` 与 64-bit `LayerMask`，由 `tiny-skia`（SIMD 软光栅）+ `ab_glyph` 合成预乘 `RGBA8888` 缓冲与增量脏矩形 | `icexiv-craft-helper`（含 `--sim` 与无头渲染审计 `render_audit.rs`） | 内置子集 `Sarasa UI SC`（`Regular + SemiBold`）优先，挂载系统 CJK 字体回退（支持设置页切换）；无可用字体时退化内置 5×7 位图字体 |
| **多屏/分数缩放视口变换** | `crates/overlay/src/viewport.rs`（`OverlayViewport`、`resolve_frame_size_with_lag_guard`） | 统一换算 `WindowFramePixel`、`WindowNormalized`、`OverlayLogical` 三套坐标空间，支持 Wayland 分数缩放、旋转显示器与 64px 改窗滞后保护 | 保证 Overlay 卡片、热键高亮与调试 ROI 框贴合游戏窗口 | 无外部资源（纯几何算法） |

---

### 3.5 全 8 主题验证口径与实测覆盖

- **离线 8 主题合成集（主力回归）**：`tools/ui-synth-lab` 直接消费本机国服 7.55 真实 SqPack（零 leftover `.uld` 解析 + `img01..07` 8 主题贴图 + `exd/uicolor_0.exd` + 原生 `.fdt` + 官方图标）与 DX11 软件着色器，叠加 **4 种压力背景**（`DarkNight` / `BrightSnow` / `SharpSplitBW` / `HighFreqColor`）× **3 档 UI 缩放**（100% / 150% / 200%）合成 **416 帧**全模块数据集，覆盖默认 1-bit 极性模式与 `--blind` 全盲模式。
- **实机 DX11 截图回归（当前仅 T0）**：本机实机回归目前仅覆盖 **T0 深色主题 85 张截图**（`11/11` 制作窗检出、`0/72` 非制作窗误报、`dual_conflicts = 0`）；其余 T1–T7 7 套主题尚未完成实机 DX11 端到端截图校准。

| 识别器 / 能力 | 8 主题验证状态 | `ui-synth-lab` 416 帧量化（默认 1-bit 极性 / `--blind` 盲模式） | 备注 |
| :--- | :--- | :--- | :--- |
| `SynthesisFrameReader`（窗口 + 四核心数值） | 已验证（合成 8 主题 + T0 实机） | 窗口检出 `100.0% / 100.0%`；AllFields `98.7% / 90.1%`（工次/耐久 `99.3%`，进展 `100% / 96.1%`，品质 `100% / 94.1%`） | 稳态平均 `6.69 ms`（盲 `6.86 ms`） |
| 11 态状态球 + 状态文字（`condition.rs`） | 已验证（合成 8 主题 + T0 实机） | `99.3% (151/152)` / 盲 `95.4% (145/152)` | 仅强韧 1 帧丢分（13/14）；T1–T7 动态脉冲实机待补证 |
| 12 槽制作 Buff（`SynthesisBuffReader`） | 已验证（合成 8 主题 + T0 实机） | Buff F1 `99.7% / 99.2%`；BuffSet `98.7% / 96.1%` | 含 `B1` 空面板 + `M6` 图标融合 |
| `CraftLogReader`（`WKSRecipeNotebook` / `RecipeNote`） | 已验证（合成 8 主题 + T0 实机） | `100.0% (56/56)` & `100.0% (16/16)`（默认与盲模式均 100%） | — |
| `WksRecipeNotebookReader`（库存字段） | 已验证（合成 8 主题） | 全字段 `100.0% (56/56)`（默认与盲模式均 100%） | 含 `N53`/`N51` `D4` 吸附 |
| `WksMissionBoardReader`（`WKSMission`） | 已验证（合成 8 主题） | 正样本 `100.0% (64/64)`，负样本 FP `0.0% (0/32)` | 默认与盲模式均 100% |
| `CharacterStatsReader`（三围 + 职业 + 等级 + 重定位） | 已验证（合成 8 主题） | 正样本全字段 `100.0% (64/64)`，重定位 `8/8`，负样本 FP `0.0% (0/32)` | 覆盖 8 生产职业与非属性页负样本 |
| `WindowArbiter`（制作窗 vs 笔记/任务板对抗） | 已验证（合成 8 主题 + T0 实机） | `WKS → Synthesis` 误判 `0.0% (0/56)`（含重叠对抗 `0/16`） | 默认与盲模式均 0 误判 |
| `Synthesis` 整屏重定位 / N47 配方标题消歧 | **未纳入 8 主题 `ui_synth_eval`** | 仅有单元测试与 T0 实机多缩放回归 | 待补 8 主题随机偏移合成评测 |
| `_ParameterWidget` CP / 热键栏 GCD & 专精 / `_ActionContents` | **未纳入 8 主题 `ui_synth_eval`** | 仅有单测、`slot-signal-lab` 与 T0 实机验证 | 贴图跨 8 主题不变，属固定 HUD |

---

## 4. 资源与来源

### 4.1 资产获取与回退口径

1. **目录定位主次口径**：设置页以**「FF14 游戏安装目录」为主配置项**，「角色配置目录（可选覆盖）」置底且可留空自动推导。国服标准安装中 `game/sqpack` 与 `game/My Games/FINAL FANTASY XIV - A Realm Reborn` 同位于游戏目录下，`FfxivGameFiles::open` 与 `config_dirs_from_game_dir` / `game_dir_from_process_path` 双向自动推导；仅第三方启动器、Wine prefix 或分离部署场景需要单独指定配置目录覆盖（`resolve_config_dir_input` 自动归一化 5 级路径）。
2. **原生 SqPack 字体清单与回退顺序**：
   - **中文识别（`text_match.rs`）**：`common/font/ChnAXIS_180.fdt`（18pt，7 页，校验探针字 `结实改革崇敬内静`）→ 回退 `common/font/ChnAXIS_360.fdt`（36pt，20 页），懒解码 `common/font/font_chn_{1..20}.tex` → 均不可用时**严格 fail-closed**（不回退系统字体，在待机首页与设置页告警）。
   - **数字识别（`font_bank.rs`）**：`Condensed`（`TrumpGothic_{34,23,68}.fdt`）、`Geometric`（`Meidinger_{20,40,16}.fdt`）、`Regular`（`AXIS_{18,14,36}.fdt`），经 `LazyFontAtlas` 懒解码 `common/font/font{1..7}.tex` → 不可用时自动回退**零版权程序化三字族原型**（`OFFLINE_FONT_BANK`）。
3. **图标、贴图与色板**：经共享 `Arc<SqPackReader>` 只读提取：图标优先 `ui/icon/{folder:06}/{id:06}_hr1.tex` 回退 `.tex`；色板读 `exd/uicolor_0.exd` 推导 8 主题 1-bit 文字极性（缺省回退 CN 7.55 常量表）；视觉识别在 `init_native_assets` 一次现算 12 项专精/任务技亮暗统计、11 项热键栏亮态基准、2 项任务技 30 维描述符与 23 张 Buff/内静 `M6` 图标模板。
4. **UI 物品图标优先级（`icon_cache.rs`）**：**本地 SqPack `060000` 直读绝对优先**（零网络 I/O、零磁盘写入，热激活后清除失败缓存立即补拉）；仅无游戏目录（如 `--sim`）或本地解码失败时，依次回退本地磁盘 LRU 缓存（`~/.cache/icexiv-craft-helper/icons/{icon_id}.webp`，上限 2000 文件 / 50 MiB）→ 远程 CDN（`https://cdn.icexiv.top/assets/icons/{icon_id}.webp`）。
5. **UI / Overlay 字体与识别路径彻底解耦**：`crates/vision` 识别路径已 100% 脱离非原生字体；`apps/icexiv-craft-helper/src/theme.rs` 与 `crates/overlay/src/renderer.rs` 默认使用内置子集 `Sarasa UI SC`（`Regular + SemiBold`，SIL OFL 1.1，gzip `1.44 MiB`），挂载系统 CJK 字体作生僻字回退，并在设置页提供字体选择器（支持内置默认 / 跟随系统 / 指定系统字体；Overlay 无可用字体时退化 5×7 位图）；`tools/slot-signal-lab/src/theme.rs` 沿用系统字体，均仅用于绘制 UI 与浮层文字，不参与图像识别。

### 4.2 资源来源清单

| 来源 | 内容 | 怎么拿 | 是否随包 |
| :--- | :--- | :--- | :---: |
| **本机国服游戏目录（`game/sqpack`）** | `000000`（`ChnAXIS_180/360`、`TrumpGothic`/`Meidinger`/`AXIS` 与图集）、`060000`（图标与 8 主题 ULD 贴图）、`0a0000`（EXD 配方表与 `exd/uicolor_0.exd` 色板） | 经 `FfxivGameFiles` / `SqPackReader` 只读定位读取（支持 `ICEXIV_FFXIV_SQPACK_DIR` 覆盖），32 MiB 索引缓存 | 否（运行期只读） |
| **本机角色配置目录** | `FFXIV.cfg`（分辨率、`ScreenMode`、`ColorThemeType`、`UiAssetType`）、`ADDON.DAT`、`HOTBAR.DAT`、`KEYBIND.DAT`、`COMMON.DAT`、`CONTROL0/1.DAT`、`GEARSET.DAT` | 国服标准安装位于游戏目录内 `game/My Games/...`，由 `ffprofile` 双向自动推导（第三方启动器 / Wine prefix 可手动覆盖），200 ms 防抖热重载 | 否（运行期只读） |
| **UI / Overlay 字体（内置 + 系统回退）** | 内置默认子集 `Sarasa UI SC`（`Regular + SemiBold`，SIL OFL 1.1，gzip `1.44 MiB`）；系统回退涵盖 HarmonyOS Sans SC / Noto Sans CJK / Source Han Sans SC / `msyh.ttc` / `PingFang.ttc` 等 | 启动时单次解压内置子集并挂载系统 CJK 字体回退，支持设置页字体选择器与环境变量 `ICEXIV_CRAFT_HELPER_FONT` / `ICEXIV_APP_FONT` 覆盖，仅用于 egui 界面与 `overlay` 渲染，**不参与识别** | 内置子集：是；系统回退：否 |
| **源码内校准常量与离线兜底原型** | 各窗口 ULD 坐标表与 6 种热键栏边距、CN 7.55 极性常量表、球色 HSV 区间、15 Buff / 8 职业 / 12 状态词表、专精/热键栏离线统计量与任务技 30 维描述符兜底、8 职业 38 技能 ID 表、零版权程序化三字族数字原型 | 编译期直接编入 Rust 二进制（不含任何游戏图像像素） | 是（纯代码常量） |
| **随包离线 / CI 兜底数据与应用图标** | `crates/craft-session/data/recipes.icexiv.gz`（离线 / CI 兜底配方名词表、`ConditionsFlag`、宇宙任务与工具表）；应用图标 `icexiv-craft-helper.{png,svg,ico,icns}` | `include_bytes!` 内嵌或随构建产物打包 | 是 |
| **远程物品图标 CDN（仅无游戏目录回退）** | `{icon_id}.webp` 物品图标（仅 UI 展示，不参与识别） | `ItemIconCache` 在无本地 SqPack 或本地解码失败时按需从 `https://cdn.icexiv.top/assets/icons/{icon_id}.webp` 拉取并磁盘 LRU 缓存 | 否（按需回退） |

> **不要与非视觉资源混淆**：`models/manifest.json` 管理的 `craft-rl-v2.icxv`（250.5 KiB FP16）与 `craft-rl-v1*.icxv`（509.8 KiB FP16）属于**强化学习决策求解权重**，完全不参与图像识别；`scripts/verify_orb_calibration.py` 则消费本地导出的零 PII 轨迹 JSONL，用于验证球色状态转移参数。

### 4.3 核心外部依赖与许可证要点

`icexiv-craft` 视觉栈主要依赖 `image 0.25.10`（`MIT OR Apache-2.0`）、`tiny-skia 0.11.4`（`BSD-3-Clause`）、`ab_glyph 0.2.33`（`Apache-2.0`，仅用于 GUI 与 `overlay` 文本渲染，不参与识别）、`fontdb 0.23.0`（`MIT`，仅 GUI）、`notify 8.2.2`（`CC0-1.0`）、`windows 0.61.3`（只读子集，`MIT OR Apache-2.0`）、`wayland-client 0.31.15` / `wayland-protocols*`、`core-graphics 0.23.2` 与 `icexiv-data 0.1.0`（git rev `da0ce31f`）。需留意两项合规信息：

- **`wayland-protocols-hyprland 1.2.0`**：许可证为 **`LGPL-3.0-only`**（Linux 打包分发时需留意合规要求）。
- **`icexiv-data 0.1.0`（git rev `da0ce31f`）**：许可证**未确认**（见第 7 节）。

---

## 5. 谁在用

| 消费者 | 复用范围 | 使用方式与职责 |
| :--- | :--- | :--- |
| **`apps/icexiv-craft-helper`**（含 `craft-session`、`telemetry`） | 全部 4 个核心 crate（`platform`、`ffprofile`、`vision`、`overlay`） | 后台单线程 `activate_game_dir_async` 串起 `vision::init_native_assets` + `RecipeDatabase::activate_sqpack_reader` + `ItemIconCache::set_sqpack_reader`；实机轮询线程经 L3 `WindowArbiter` 裁决后驱动 `LiveCraftTracker`、`TurnGatePhase`、`CosmicMissionMachine`、`CharacterStatsReader` 与 `GEARSET.DAT` 切职业，以及简洁/调试 Overlay 与 `render_audit.rs` 渲染审计。`--sim` 沙盒模式不调用实机抓帧，但复用真实 Overlay 渲染管线。 |
| **`tools/slot-signal-lab`** | `platform`、`ffprofile`、`vision`（`gcd_detector`、`icon_availability`、`dispatch`） | 热键栏 GCD、一次性专精技能去白膜与 `_ActionContents` 任务指令的实时示波器、离线信号仿真与 JSONL 录制工具；仅 GUI 渲染使用 `fontdb` 系统字体。 |
| **`tools/ui-synth-lab`** | `ffprofile`（`SqPackReader`）、`vision`（全套识别器与 `WindowArbiter`） | 独立开发期离线 8 主题高保真 UI 合成与回归评测工具：含零 leftover 二进制 `.uld` 解析器、DX11 软件着色器（`PrimitiveUIPS` / `FontEdgePS`）与 `ui_synth_gen` / `ui_synth_eval`，覆及 `Synthesis`、`RecipeNote`、`WKSRecipeNotebook`、`Character`、`WKSMission` 全部 5 类窗口。 |
| **`tomestone`**（关联仓库，沿用历史盘点口径） | 历史上通过本地 path 复用 `platform`、`ffprofile`、`vision`、`overlay`、`craft-session` | 在基础栈之上扩展 `cosmic-vision` 与 `debug-overlay`（另含遗留 `ap-xiv` `ocrs` 路径）。本次现状审计仅限主仓 `icexiv-craft`，未重新核查 `tomestone` 同步进度。 |
| **`craft-solver-bench`**（关联仓库） | **零视觉依赖** | 纯离线制作求解器基准评测框架（对照组），不调用任何截屏、OCR 或 Overlay 能力。 |

---

## 6. 边界：明确不做的

这套视觉栈的取舍刻意围绕「国服客户端、外部只读、原生字库同源、零神经 OCR、零版权风险」划定了硬边界：

1. **仅支持国服客户端**：全部中文词表、原生 `ChnAXIS` 字库路径、ULD 坐标与 `UIColor` 色板均以国服客户端为准，暂不支持国际服。
2. **不注入游戏进程**：不做 DLL 注入、DirectX `Present` Hook 或进程内存读写；`ffprofile`、`vision`、`overlay`、`craft-session`、`telemetry` 等核心库均启用 `#![forbid(unsafe_code)]`。
3. **不模拟键鼠输入**：不引入任何键盘或鼠标注入 API（例如 Windows 侧刻意不启用 `Win32_UI_Input_KeyboardAndMouse`），热键映射仅用于 Overlay 高亮提示与状态观测。
4. **不引入神经网络 OCR 运行时，且识别路径不做系统字体回退**：不依赖 `ocrs` / `rten` / `tesseract` 等外部 OCR 模型；数字采用生成式 L2 1D-DP 连续灰度解码 + `M4b` 复核，中文仅使用本机 SqPack 原生 `ChnAXIS_180/360` 点阵匹配，未激活时严格 fail-closed，不拿系统字体凑合识别。
5. **不再识别经验条 `_Exp`**：经验条受背景与皮肤干扰且已非必需，职业自动切换统一走 `GEARSET.DAT` 套装变更，等级与三围校准统一走仲裁后的 `Character` 角色面板。
6. **不读取透明目的列表（`_ToDoList`）取任务得分**：宇宙探索任务追踪仅依赖 `WKSMission` 关窗边沿去抖与 `WKSRecipeNotebook` 局外库存/产出快照，不读 `_ToDoList`。
7. **发行包不含 FF14 版权字体与图标贴图**：字体、状态/物品图标、色板与 ULD 贴图均在运行期只读本机 `game/sqpack`；随包仅保留零版权程序化数字原型、纯标量离线统计常量与离线/CI 兜底 `recipes.icexiv.gz`，不包含任何游戏像素。

---

## 7. 未确认与未实现

### 7.1 未确认项

| 项目 | 当前状态 | 说明 |
| :--- | :---: | :--- |
| **T1–T7 其余 7 套官方主题的实机 DX11 端到端截图校准** | **未确认** | 当前 8 主题覆盖主要依赖 `tools/ui-synth-lab` 的 416 帧高保真离线合成集，仓库与验证目录中的实机 DX11 截图回归仅覆盖 T0 深色（85 张）；T1/T4/T7 等主题在真机状态球脉冲帧、收藏品发光边与透底后处理下的实拍校验尚未补齐记录。 |
| **`icexiv-data`（`0.1.0`，git rev `da0ce31f`）许可证** | **未确认** | 本机 Cargo 缓存中其 `Cargo.toml` 未声明 `license` 字段，目录内亦无 `LICENSE` 文件。 |
| **Windows / macOS 已编码后端真机覆盖** | **部分待实测** | Windows WGC / `PrintWindow` / `BitBlt`、Win32 `UpdateLayeredWindow` Overlay、macOS CoreGraphics 抓帧与新增 `resolve_macos_client_crop` 客户区裁剪、以及 Win/macOS 目录探测均已编码并有单测，但跨机型与多缩放组合的全面真机验证尚未完结。 |
| **`tomestone/ap-xiv` 外部 `.rten` 模型体积与同步现状** | **未确认** | 本次现状更新范围限定于主仓 `icexiv-craft`，未重新审计关联仓 `tomestone`。 |

### 7.2 未实现与在途项

| 平台 / 模块 | 未实现或在途能力 | 现状与备注 |
| :--- | :--- | :--- |
| **8 主题量化覆盖补齐（`ui-synth-lab`）** | `Synthesis` 整屏重定位、N47 配方标题消歧，以及非换皮固定 HUD（热键栏 GCD/专精、`_ActionContents`、`_ParameterWidget` CP 条） | 固定 HUD 贴图跨 8 主题不变，当前沿用原算法与 `slot-signal-lab` / T0 实机验证；半透明栏叠加高频 3D 场景与制作窗随机偏移重定位尚未纳入 8 主题合成评测集。 |
| **状态球 RGB L2 模板（`O2_core42`）** | 状态球核心采样 RGB L2 模板分类 | 当前 `condition.rs` 采用四角 `bg_rgb` 背景扣除 + 不透明内芯 `r_c <= 0.44/0.46` HSV（合成 8 主题默认 99.3% / 盲 95.4%），尚未切换为实验报告中的 `O2_core42` 遮罩 RGB L2 模板。 |
| **ULD 运行时动态解析与坐标表去硬编码** | `SqPackResources::uld_layout` 接入 `ffprofile` / `vision` | 零 leftover 二进制 `.uld` 解析器目前**仅在 `tools/ui-synth-lab/src/uld.rs` 中实现**；`ffprofile/src/geometry.rs` 与 `vision/src/{calibration,buff_reader,craft_log,cosmic_windows}.rs` 的逻辑坐标与锚点仍为源码硬编码常量。 |
| **Reader 内部状态解耦（可选清理）** | 纯无状态 Reader 与统一 `FrameGeometryContext` | `SynthesisFrameReader` 与 `CharacterStatsReader` 仍内置 `Mutex` 重定位/节流态，尚未拆为纯无状态 Reader，也未抽象统一的每帧只读 `FrameGeometryContext`。 |
| **Linux（GNOME / KDE Wayland）** | 截屏（XDG Desktop Portal `ashpd` + PipeWire） | 规划用于补齐非 Hyprland 的 Wayland 桌面；GNOME Mutter 不支持 `zwlr_layer_shell_v1`，该环境下 Overlay 退回主窗口查看。 |
| **Linux（X11）** | 截屏（XCB `GetImage` / `XShm` / `XComposite`）与 Overlay（ARGB + `XShape`） | 未实现，当前 Linux 仅接入 Hyprland / Wayland。 |
| **Windows** | DXGI Desktop Duplication（DDA）整屏备选截屏 | 未实现；若后续引入，需配合 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` 防自抓 Overlay。 |
| **macOS** | `ScreenCaptureKit` 主截屏方案 & AppKit `NSWindow` Overlay 宿主 | `ScreenCaptureKit` 未实现（当前以 CoreGraphics 过渡）；`macos-nswindow-floating` 目前仍为占位实现，尚未创建真实主线程 `NSWindow`。 |
