#import "notist/ssg": Page

@!Page {
    title: "数据结构",
    description: "local-api（protocol v1）的全部 JSON 结构体字段说明，以及 CraftStatus、CraftCondition、DoHJob、ExpertAction 取值表。",
}

# 数据结构

本页列出 `crates/local-api/src/protocol.rs` 中所有序列化结构体和枚举，并对照 `apps/icexiv-craft-helper/src/local_api_bridge.rs` 注明运行时实际输出的字符串值。

## 1. 健康检查与模型信息

### `HealthResponse`（`GET /v1/health`）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `ok` | `bool` | 服务正常时为 `true` |
| `schema_version` | `u32` | 协议版本，当前为 `1` |
| `monitoring` | `bool` | 后台窗口监控是否开启 |
| `model_info` | `ModelInfo \| null` | 当前加载的 RL 模型信息；未加载权重（回退启发式 MCTS）时为 `null` |
| `connected_clients` | `usize` | 当前连接的 WebSocket 客户端数量 |

### `ModelInfo`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `engine` | `string` | 当前求解引擎标识（`"RL-SH"`、`"RL-PUCT"`、`"Pure-RL"`、`"Heuristic"`）；`ICXV abi=2` 经 `HybridMcts` 推理时对外仍映射为 `"RL-PUCT"` |
| `format_version` | `u32` | `ICXV` ABI 版本号（`1` 或 `2`） |
| `feature_dim` | `usize` | 输入特征维度（`abi=1` 为 `128`；`abi=2` 为 `V_as` 输入维度 `296`） |
| `num_actions` | `usize` | 动作空间大小（`38`） |
| `hidden_dim` | `usize` | 主干隐藏层宽度（`abi=1` 为 `192`；`abi=2` 为 `V_as` 第一隐藏层 `256`） |
| `num_res_blocks` | `usize` | 残差块层数（`abi=1` 为 `3`；`abi=2` 双小网为 `0`） |
| `file_name` | `string` | 权重文件名（如 `"craft-rl-v2.icxv"`、`"craft-rl-v1-1231.icxv"`） |

## 2. 制作状态快照

### `StateSnapshot`（`GET /v1/state` 与 WS `hello.state`）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `schema_version` | `u32` | 协议版本，当前为 `1` |
| `state_seq` | `u64` | 单调递增状态序号，核心状态或推荐更新时 `+1` |
| `monitoring` | `bool` | 是否正在监控游戏窗口 |
| `window_open` | `bool` | 是否检测到 FF14 制作窗口打开 |
| `craft_status` | `CraftStatus` | 当前会话状态：`idle` / `crafting` / `completed` / `broken` / `aborted` |
| `job` | `string` | 制作职业英文简称（`Crp` / `Bsm` / `Arm` / `Gsm` / `Ltw` / `Wvr` / `Alc` / `Cul`） |
| `job_cn` | `string` | 制作职业中文简称（如 `"裁衣"`） |
| `level` | `u8` | 职业等级（`1..=100`） |
| `stats` | `CrafterStatsDto` | 当前生效的面板属性（含食药加成） |
| `recipe` | `RecipeSummaryDto \| null` | 当前配方信息；窗口关闭且无终态数据时为 `null` |
| `craft_state` | `CraftStateDto \| null` | 当前工次、数值、球色与 Buff；窗口关闭且无终态数据时为 `null` |
| `is_casting_transition` | `bool` | 是否处于施法/GCD 过渡中（技能还在结算） |
| `is_settled` | `bool` | 当前帧是否已稳定结算并产出推荐（`window_open && craft_status == "crafting" && !is_casting_transition && !is_pending_solve && solve_output.is_some()`） |
| `recommendation` | `RecommendationPayload \| null` | `is_settled == true` 时非空，否则为 `null` |

### `CraftStatus`

序列化为 `snake_case`：

| JSON 值 | 含义 |
| :--- | :--- |
| `"idle"` | 制作窗口未打开 |
| `"crafting"` | 正在制作中 |
| `"completed"` | 进展达到上限，已完工 |
| `"broken"` | 耐久归零且未完工（炸炉） |
| `"aborted"` | 中途取消或未知原因关闭窗口 |

### `CrafterStatsDto`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `craftsmanship` | `u16` | 作业精度 |
| `control` | `u16` | 加工精度 |
| `max_cp` | `u16` | 最大制作力（CP） |
| `specialist` | `bool` | 是否允许推荐专家技能（`heart_and_soul \|\| quick_innovation`） |
| `manipulation` | `bool` | 是否已解锁掌握（Manipulation） |
| `splendorous_good_bonus` | `bool` | 是否启用卓越/宇宙肝武主手高品质 `1.75×` 加成 |

### `RecipeSummaryDto`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `name_cn` | `string` | 配方中文名 |
| `recipe_id` | `u32 \| null` | 匹配到的 FF14 配方 ID |
| `recipe_level` | `u16` | 配方等级（`rlvl`） |
| `max_progress` | `u32` | 总进展需求 |
| `max_quality` | `u32` | 品质上限 |
| `target_quality` | `u32 \| null` | 收藏品或高难目标品质门槛；无额外门槛时为 `null` |
| `max_durability` | `u16` | 最大耐久 |
| `base_progress` | `u32` | 当前三围对应的基础进展（100% 效率） |
| `base_quality` | `u32` | 当前三围对应的基础品质（100% 效率） |
| `is_expert` | `bool` | 是否高难度配方 |
| `utility_mode` | `string` | 优化目标标签，取值：`"纯完工"` / `"常规HQ"` / `"硬门槛高难"` / `"多档收藏"` |
| `stellar_steady_hand_charges` | `u8` | 宇宙探索「宇宙稳手」初始可用次数 |

### `CraftStateDto`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `step` | `u16` | 当前工次（`1` 表示刚开炉） |
| `durability` | `u16` | 当前耐久 |
| `max_durability` | `u16` | 最大耐久 |
| `progress` | `u32` | 当前进展 |
| `max_progress` | `u32` | 最大进展 |
| `quality` | `u32` | 当前品质 |
| `max_quality` | `u32` | 最大品质 |
| `cp` | `u16` | 当前 CP |
| `max_cp` | `u16` | 最大 CP |
| `condition` | `string` | 状态球英文名（见下方 `CraftCondition` 表） |
| `condition_cn` | `string` | 状态球中文名（见下方 `CraftCondition` 表） |
| `steady_hand_left` | `u8` | 宇宙稳手剩余回合 |
| `steady_hand_charges` | `u8` | 宇宙稳手剩余充能次数 |
| `buffs` | `BuffsDto` | 当前活跃 Buff 与专家技能可用状态 |

### `BuffsDto`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `inner_quiet` | `u8` | 内静层数（`0..=10`） |
| `waste_not` | `u8` | 俭约 / 长期俭约剩余回合 |
| `innovation` | `u8` | 改革剩余回合 |
| `veneration` | `u8` | 崇敬剩余回合 |
| `great_strides` | `u8` | 阔步剩余回合 |
| `muscle_memory` | `u8` | 坚信剩余回合 |
| `manipulation` | `u8` | 掌握剩余回合 |
| `expedience` | `bool` | 是否处于巧手（`Expedience`）触发态 |
| `trained_perfection_available` | `bool` | 精修（`Trained Perfection`）本炉是否还可用 |
| `trained_perfection_active` | `bool` | 精修当前是否激活（下次技能免耗耐久） |
| `heart_and_soul_available` | `bool` | 专心致志本炉是否还可用 |
| `heart_and_soul_active` | `bool` | 专心致志当前是否激活 |
| `quick_innovation_available` | `bool` | 快速改革本炉是否还可用 |
| `careful_observation_charges` | `u8` | 设计变动剩余次数（上限 `3`） |

## 3. 求解推荐与结束事件

### `RecommendationPayload`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `state_seq` | `u64` | 对应的 `StateSnapshot.state_seq` |
| `step` | `u16` | 对应工次 |
| `source` | `string` | 推荐来源：确定性收尾时为 `"DetKillZone"`，否则为引擎名 `"RL-SH"` / `"RL-PUCT"` / `"Pure-RL"` / `"Heuristic"` |
| `in_kill_zone` | `bool` | 是否进入确定性斩杀收尾 |
| `win_prob` | `f32` | 综合达标/满品概率（`0.0..=1.0`） |
| `predicted_completion_prob` | `f32` | 预计完工率（`0.0..=1.0`） |
| `expected_steps` | `f32 \| null` | 预计剩余步数（`ICXV abi=1` 来自 `ESteps` 价值头，`ICXV abi=2` 由 `V_as` `Seconds` 价值头折算，或为启发式估计） |
| `effective_speed_pref` | `f32` | 当前生效的速度偏好 `u ∈ [0.0, 1.0]` |
| `auto_stance_label` | `string` | 自动姿态标签（如 `"自动·均衡"`） |
| `elapsed_us` | `u64` | 求解耗时（微秒） |
| `simulations` | `u64` | 搜索模拟次数 |
| `top3` | `RecommendedActionDto[]` | 按排序给出的前 1–3 个推荐动作 |

### `RecommendedActionDto`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `action_id` | `usize` | `ExpertAction::ALL` 下标（`0..=37`，见下方动作表） |
| `canonical_name` | `string` | 英文枚举名（如 `"Reflect"`） |
| `cn_name` | `string` | 中文技能名（如 `"闲静"`） |
| `keybind` | `string \| null` | 从 `.DAT` 读出的按键文本（如 `"Shift+1"`），未绑定为 `null` |
| `is_mouse_keybind` | `bool` | 是否鼠标按键绑定 |
| `hotbar` | `u8 \| null` | 热键栏号（**从 1 开始**，`1..=10`；未放或超出为 `null`） |
| `slot` | `u8 \| null` | 格位号（**从 1 开始**，`1..=12`） |
| `score` | `f32` | 动作评分（当前 `local_api_bridge.rs` 填的是 `max_quality_prob`） |
| `expected_quality` | `u32` | 预期最终品质 |
| `completion_rate` | `f32` | 预期完工率（`0.0..=1.0`） |
| `max_quality_prob` | `f32` | 预期满品/达标率（`0.0..=1.0`） |
| `expected_steps` | `f32 \| null` | 预期剩余步数 |
| `delta_cp` | `i16` | 本步 CP 变化（消耗为负，恢复为正） |
| `delta_durability` | `i16` | 本步耐久变化（消耗为负，恢复为正） |
| `tag` | `string` | 简短原因标签（如 `"Hybrid-v2"`、`"闲静起手"`、`"斩杀收尾"`） |

### `CraftEndedPayload`（WS `craft_ended.ended`）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `state_seq` | `u64` | 对应的单调序号 |
| `outcome` | `CraftStatus` | 终态结果：`completed` / `broken` / `aborted` |
| `steps` | `u16` | 总工次 |
| `final_progress` | `u32` | 最终进展 |
| `max_progress` | `u32` | 目标进展 |
| `final_quality` | `u32` | 最终品质 |
| `max_quality` | `u32` | 品质上限 |
| `target_quality` | `u32 \| null` | 目标品质门槛 |
| `hit_target` | `bool` | 是否完工并达标（有 `target_quality > 0` 看是否达门槛，否则有 `max_quality > 0` 看是否满品，否则看是否完工） |

## 4. 按键与热键栏绑定

### `BindingsSnapshot`（`GET /v1/bindings`、WS `hello.bindings` / `bindings_updated.bindings`）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `schema_version` | `u32` | 协议版本，当前为 `1` |
| `job` | `string` | 制作职业英文简称 |
| `job_cn` | `string` | 制作职业中文简称 |
| `actions` | `ActionBindingDto[]` | 全部 38 个制作技能的绑定信息（按 `action_id` `0..=37` 排序） |
| `system` | `SystemKeybindsDto` | 从 `KEYBIND.DAT` 读出的系统快捷键 |

### `ActionBindingDto`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `action_id` | `usize` | 动作索引（`0..=37`） |
| `canonical_name` | `string` | 英文名 |
| `cn_name` | `string` | 中文名 |
| `keybind` | `string \| null` | 按键文本；只放在热键栏但没绑键位时为 `null` |
| `is_keyboard_keybind` | `bool` | 是否键盘按键 |
| `is_mouse_keybind` | `bool` | 是否鼠标按键 |
| `hotbar` | `u8 \| null` | 热键栏号（**从 1 开始**，`1..=10`） |
| `slot` | `u8 \| null` | 格位号（**从 1 开始**，`1..=12`） |
| `screen_rect` | `ScreenRectDto \| null` | 在游戏画面坐标下的像素矩形（`{ x, y, width, height }`，均为 `f32`） |

### `SystemKeybindsDto`

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `confirm` | `string \| null` | 确认键 |
| `cancel` | `string \| null` | 取消键 |
| `escape` | `string \| null` | 系统菜单 / Esc 键 |
| `recipe_note` | `string \| null` | 制作笔记键 |
| `duty_action_1` | `string \| null` | 任务指令 1（宇宙探索等场景） |
| `duty_action_2` | `string \| null` | 任务指令 2（宇宙探索等场景） |

## 5. 枚举取值表

### 状态球（`CraftCondition`，11 种）

| `condition` | `condition_cn` | 出现范围 |
| :--- | :--- | :--- |
| `Normal` | `通常` | 常规 4 球 |
| `Good` | `高品质` | 常规 4 球 |
| `Excellent` | `最高品质` | 常规 4 球 |
| `Poor` | `低品质` | 常规 4 球 |
| `Centered` | `安定` | 高难 / 宇宙探索 |
| `Sturdy` | `结实` | 高难 / 宇宙探索 |
| `Pliant` | `高效` | 高难 / 宇宙探索 |
| `Malleable` | `大进展` | 高难 / 宇宙探索 |
| `Primed` | `长持续` | 高难 / 宇宙探索 |
| `GoodOmen` | `好兆头` | 高难 / 宇宙探索 |
| `Robust` | `强韧` | 高难 / 宇宙探索（下工次必出结实） |

### 生产职业（`DoHJob`，8 职业）

| `job` | `job_cn` | FF14 `ClassJob` ID |
| :--- | :--- | :---: |
| `Crp` | `刻木` | `8` |
| `Bsm` | `锻铁` | `9` |
| `Arm` | `铸甲` | `10` |
| `Gsm` | `雕金` | `11` |
| `Ltw` | `制革` | `12` |
| `Wvr` | `裁衣` | `13` |
| `Alc` | `炼金` | `14` |
| `Cul` | `烹调` | `15` |

### 制作动作索引（`ExpertAction::ALL`，38 个）

`action_id` 对应 `craft-sim`（`crates/craft-sim/src/sim.rs`）中的 `ExpertAction::ALL` 下标，以及 `ICXV abi=1` / `ICXV abi=2`（`PiTiny`）策略头输出顺序：

| `action_id` | `canonical_name` | 推进工次 | `action_id` | `canonical_name` | 推进工次 |
| :---: | :--- | :---: | :---: | :--- | :---: |
| `0` | `MuscleMemory` | 是 | `19` | `DelicateSynthesis` | 是 |
| `1` | `Reflect` | 是 | `20` | `Veneration` | 是 |
| `2` | `BasicSynthesis` | 是 | `21` | `Innovation` | 是 |
| `3` | `CarefulSynthesis` | 是 | `22` | `GreatStrides` | 是 |
| `4` | `Groundwork` | 是 | `23` | `Manipulation` | 是 |
| `5` | `RapidSynthesis` | 是 | `24` | `WasteNot` | 是 |
| `6` | `IntensiveSynthesis` | 是 | `25` | `WasteNot2` | 是 |
| `7` | `PrudentSynthesis` | 是 | `26` | `MasterMend` | 是 |
| `8` | `BasicTouch` | 是 | `27` | `ImmaculateMend` | 是 |
| `9` | `StandardTouch` | 是 | `28` | `Observe` | 是 |
| `10` | `AdvancedTouch` | 是 | `29` | `TricksOfTheTrade` | 是 |
| `11` | `PrudentTouch` | 是 | `30` | `HeartAndSoul` | **否**（0 工次专家技） |
| `12` | `PreparatoryTouch` | 是 | `31` | `CarefulObservation` | **否**（0 工次专家技） |
| `13` | `HastyTouch` | 是 | `32` | `TrainedPerfection` | 是 |
| `14` | `DaringTouch` | 是 | `33` | `QuickInnovation` | **否**（0 工次专家技） |
| `15` | `PreciseTouch` | 是 | `34` | `StellarSteadyHand` | 是 |
| `16` | `RefinedTouch` | 是 | `35` | `FinalAppraisal` | **否**（0 工次） |
| `17` | `ByregotsBlessing` | 是 | `36` | `TrainedEye` | 是 |
| `18` | `TrainedFinesse` | 是 | `37` | `MaterialMiracle` | **否**（0 工次任务指令） |
