use std::collections::VecDeque;

use craft_sim::{
    CraftCondition, ExpertAction, ExpertBuffs, ExpertCombo, ExpertRecipeSpec, ExpertSim,
    ExpertState, RecipeMatchSource, infer_utility_profile,
};
use serde::{Deserialize, Serialize};
use vision::{CraftingBuffKind, ObservedCraftingBuffs, SynthesisObservation};

use crate::cosmic::CosmicDutyActionKind;
use crate::session_machine::ActionConfidence;

/// 配方三维上限签名：`(max_progress, max_quality, max_durability)`
pub type RecipeLimits = (u32, u32, u16);

/// 配方上限稳定校验器判定结果
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitsDecision {
    /// 尚未读到任何有效的配方上限
    NoneYet,
    /// 维持当前已锁定的配方上限（未切换）
    Keep { limits: RecipeLimits },
    /// 首次锁定或经 2 帧稳定校验确认切换至新配方上限
    Switch {
        limits: RecipeLimits,
        is_initial: bool,
    },
    /// 检测到单帧上限抖动（如 `11250` 误读成 `1125`），忽略本帧以防误切配方与误清空 Buff
    IgnoreGlitch { committed: RecipeLimits },
}

/// 配方上限 2 帧多数票/稳定校验器
///
/// - 冷启动（尚未锁定配方）时，首帧有效上限立即提交，确保开炉/中途接入零延迟；
/// - 已锁定配方后，若出现与当前锁定上限不同的读数，需在最近 3 帧内至少出现 2 次相同的新上限
///   （即连续 2 帧一致或 3 帧中 2 帧多数票一致）才确认切换配方；单帧 OCR 抖动直接丢弃。
#[derive(Debug, Clone, Default)]
pub struct RecipeLimitsStabilizer {
    committed: Option<RecipeLimits>,
    recent_mismatches: VecDeque<RecipeLimits>,
    locked: bool,
    opening_unlock_streak: u8,
}

impl RecipeLimitsStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn committed(&self) -> Option<RecipeLimits> {
        self.committed
    }

    pub fn is_locked(&self) -> bool {
        self.locked
    }

    /// 锁定当前已提交的配方上限（`Active` 态防 OCR 噪点中途切炉清空 Buff）
    pub fn lock(&mut self) {
        if self.committed.is_some() {
            self.locked = true;
            self.recent_mismatches.clear();
            self.opening_unlock_streak = 0;
        }
    }

    /// 解除配方上限锁定（仅在会话回到 `Idle` / `Finalized` 或连续 2 帧真新开局时调用）
    pub fn unlock(&mut self) {
        self.locked = false;
        self.recent_mismatches.clear();
        self.opening_unlock_streak = 0;
    }

    pub fn clear(&mut self) {
        self.committed = None;
        self.recent_mismatches.clear();
        self.locked = false;
        self.opening_unlock_streak = 0;
    }

    pub fn observe(&mut self, observed: Option<RecipeLimits>) -> LimitsDecision {
        self.observe_with_opening(observed, false)
    }

    /// 观察本帧配方上限；当已处于 `locked`（制作中）状态时：
    /// - 常规帧一律保持已锁定上限（`Keep`），绝不被连续 OCR 误读（如 `12300 -> 32300`）切配方；
    /// - 仅当连续 2 帧同时满足真新开局（`is_opening_frame == true`）才解锁并允许切换。
    pub fn observe_with_opening(
        &mut self,
        observed: Option<RecipeLimits>,
        is_opening_frame: bool,
    ) -> LimitsDecision {
        let Some(lim) = observed else {
            self.opening_unlock_streak = 0;
            return match self.committed {
                Some(limits) => LimitsDecision::Keep { limits },
                None => LimitsDecision::NoneYet,
            };
        };

        // 合理范围保护：进展上限与耐久上限必须非零且耐久不超过 120
        if lim.0 == 0 || lim.2 == 0 || lim.2 > 120 {
            self.opening_unlock_streak = 0;
            return match self.committed {
                Some(committed) => {
                    if self.locked {
                        LimitsDecision::Keep { limits: committed }
                    } else {
                        LimitsDecision::IgnoreGlitch { committed }
                    }
                }
                None => LimitsDecision::NoneYet,
            };
        }

        let Some(cur) = self.committed else {
            self.committed = Some(lim);
            self.recent_mismatches.clear();
            self.opening_unlock_streak = 0;
            return LimitsDecision::Switch {
                limits: lim,
                is_initial: true,
            };
        };

        if lim == cur {
            self.recent_mismatches.clear();
            self.opening_unlock_streak = 0;
            return LimitsDecision::Keep { limits: cur };
        }

        // 物理不变量 1：Active 态锁死配方上限，仅连续 2 帧真新开局解锁
        if self.locked {
            if is_opening_frame {
                self.opening_unlock_streak = self.opening_unlock_streak.saturating_add(1);
                if self.opening_unlock_streak >= 2 {
                    self.locked = false;
                    self.opening_unlock_streak = 0;
                    self.recent_mismatches.clear();
                    self.committed = Some(lim);
                    return LimitsDecision::Switch {
                        limits: lim,
                        is_initial: false,
                    };
                }
            } else {
                self.opening_unlock_streak = 0;
            }
            return LimitsDecision::Keep { limits: cur };
        }

        // Staging/未锁定态：记录最近 3 帧异常/候选上限，满足 2 票即确认切换
        if self.recent_mismatches.len() >= 3 {
            self.recent_mismatches.pop_front();
        }
        self.recent_mismatches.push_back(lim);
        let votes = self
            .recent_mismatches
            .iter()
            .filter(|&&candidate| candidate == lim)
            .count();
        if votes >= 2 {
            self.committed = Some(lim);
            self.recent_mismatches.clear();
            LimitsDecision::Switch {
                limits: lim,
                is_initial: false,
            }
        } else {
            LimitsDecision::IgnoreGlitch { committed: cur }
        }
    }
}

/// 自动检测到肝武 / 宇宙工具主手高品质 1.75× 被动时的友好提示文案
pub const SPLENDOROUS_GOOD_DETECTED_HINT_CN: &str = "✓ 检测到主手高品质 1.75× 被动";

/// 实测基础进展 / 基础品质与模型预测的偏差诊断与在线微调记录
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EfficiencyCalibrationAlert {
    /// 依据实测 Δprogress 反推的 `base_progress`
    pub observed_base_progress: Option<u32>,
    /// 模型按面板 + rLvl 计算的原始 `base_progress`
    pub expected_base_progress: u32,
    /// 进展相对偏差百分比（正值表示实测高于模型）
    pub progress_deviation_pct: Option<f32>,
    /// 依据实测 Δquality 反推的 `base_quality`
    pub observed_base_quality: Option<u32>,
    /// 模型按面板 + rLvl 计算的原始 `base_quality`
    pub expected_base_quality: u32,
    /// 品质相对偏差百分比（正值表示实测高于模型）
    pub quality_deviation_pct: Option<f32>,
    /// 是否已在线微调当前 `spec.base_progress / base_quality`
    pub auto_calibrated: bool,
    /// 偏差超过 5% 时的醒目中文告警文案（用于 UI / Overlay HUD）
    pub warning_cn: Option<String>,
    /// 是否在本炉 `Good` 加工步中自动检测到了肝武 / 宇宙主手高品质 1.75× 被动
    #[serde(default)]
    pub splendorous_good_detected: bool,
    /// 友好状态提示文案（如检测到主手高品质 1.75× 被动，用于绿色提示，绝不触发红色告警）
    #[serde(default)]
    pub info_cn: Option<String>,
}

/// 跟踪器自动推断出的单步历史记录
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferredStep {
    pub from_step: u16,
    pub to_step: u16,
    pub action: ExpertAction,
    pub succeeded: bool,
    /// 匹配残差（0 表示与模拟器数值完全吻合）
    pub residual: i64,
    /// 本拍推断置信度（`Exact` / `Guessed`）
    pub confidence: ActionConfidence,
}

/// 数值完全等价候选（例如无 Buff 文本直读时的 `Veneration` vs `Innovation`）的待消歧平行分支
#[derive(Debug, Clone)]
struct PendingTieBranch {
    tied_history_idx: usize,
    alt_action: ExpertAction,
    alt_state: ExpertState,
}

/// 待 CP 结算的单步回滚快照：
/// 覆盖 0-CP 推测动作（「绝技」/「宇宙稳手」）与 `P/Q/D` 未变时的 `fallback_advance_ticks(1)`，
/// 若后续同工次内观测到 CP 补降（如崇敬/改革）或补升（如秘诀 +20 CP），自动回滚并重跑单步匹配。
#[derive(Debug, Clone, Copy)]
struct PendingCpRollbackSnapshot {
    speculative_action: Option<ExpertAction>,
    prev_state: ExpertState,
    prev_ssh_uses: u8,
}

type SingleStepMatchResult = (InferredStep, ExpertState, Vec<(ExpertAction, ExpertState)>);

/// 连续视觉观测的增量状态跟踪器
///
/// 接收连续帧的 `SynthesisObservation`，自动完成：
/// - 开炉（`step <= 1` 或配方上限变化）自动重置 Buff；
/// - 工次推进时通过 `(Δdur, Δprog, Δqual, Δcp)` 匹配最可能的刚执行技能（区分高速/仓促成败）
///   并同步推进内部 Buff（内静/掌握/俭约/崇敬/改革/阔步/坚信等）；
/// - 检测到首次实际 `Δprogress` / `Δquality`（排除失手 0 增量）时自动校验并在线微调/告警
///   `base_progress` / `base_quality` 偏差，防止错估步数推爆炉子；
/// - 始终将数值字段（耐久/进展/品质/CP/球色/工次）对齐到实机视觉真值；
/// - 支持用户在 UI 中手动微调 Buff 或一键清零重同步。
#[derive(Debug, Clone)]
pub struct ExpertStateTracker {
    spec: ExpertRecipeSpec,
    model_base_progress: u32,
    model_base_quality: u32,
    model_splendorous_good_bonus: bool,
    /// 本炉是否已通过非 `Good` 加工步验证过 `base_quality` 准确（相对残差 < 2%）；
    /// 验证通过后绝不允许后续单步 `Good` 球反向污染 `base_quality`。
    quality_verified_non_good: bool,
    state: ExpertState,
    last_recipe_sig: Option<RecipeLimits>,
    history: Vec<InferredStep>,
    /// 本次 `ingest_observation` 调用针对单拍转移 `s_t -> s_{t+1}` 产出的推断动作与置信度；
    /// 每次调用开头重置为 `None`，绝不复写上一拍旧技能。
    last_transition_action: Option<(ExpertAction, ActionConfidence)>,
    /// 本次 `ingest_observation` 推断动作是否成功（用于区分高速/仓促/大胆成败；无动作时为 `None`）。
    last_transition_succeeded: Option<bool>,
    last_window_open: bool,
    /// 当前是否已观测到本炉进入有效制作状态（用于区分“遮挡后恢复同一炉”与“首次半路接入”）
    has_observed_active_craft: bool,
    joined_mid_craft: bool,
    join_step: u16,
    efficiency_alert: Option<EfficiencyCalibrationAlert>,
    /// 记录最近一次待 CP 结算单步推进前的状态快照与稳手已用次数（含 0-CP 推测技与 P/Q/D 未变回退），
    /// 若下一帧同工次内 CP 延迟刷新（下降或跃升）或 Buff 面板明确否定，可自动回滚并重匹配。
    pending_cp_rollback: Option<PendingCpRollbackSnapshot>,
    /// 本炉内确认施放「宇宙稳手」的累计次数（不含已回滚的 0-CP 误判，单步与 Buff 面板不重复计数）
    steady_hand_uses_this_craft: u8,
    /// 本炉内确认施放「奇迹之材」的累计次数（同工次与 Buff 面板不重复计数）
    material_miracle_uses_this_craft: u8,
    /// 当前是否处于已开搓的 `Active` 同炉锁定期（锁定配方上下限并启用全部 4 条物理硬不变量）
    session_active_locked: bool,
    /// 待 2 帧确认的正向大工次跳变 `(raw_step, progress, quality, durability, cp)`
    pending_large_step_jump: Option<(u16, u32, u32, u16, u16)>,
    /// 待 2 帧确认的真新开局计数（仅在 `Active` 锁定态防止单帧回退切炉）
    pending_new_craft_streak: u8,
    /// 可选上游求解器上一拍推荐的 Top-1 动作（仅在多候选数值残差完全平局时用于打破平局）
    expected_action_hint: Option<ExpertAction>,
    /// 数值完全等价动作（如 `Innovation` vs `Veneration`）的平行待消歧分支，供下一步数值自愈回溯
    pending_tie_alternatives: Vec<PendingTieBranch>,
}

impl ExpertStateTracker {
    pub fn new(spec: ExpertRecipeSpec) -> Self {
        let state = ExpertState::initial(&spec);
        Self {
            last_recipe_sig: Some((spec.max_progress, spec.max_quality, spec.max_durability)),
            model_base_progress: spec.base_progress,
            model_base_quality: spec.base_quality,
            model_splendorous_good_bonus: spec.splendorous_good_bonus,
            quality_verified_non_good: false,
            spec,
            state,
            history: Vec::new(),
            last_transition_action: None,
            last_transition_succeeded: None,
            last_window_open: false,
            has_observed_active_craft: false,
            joined_mid_craft: false,
            join_step: 1,
            efficiency_alert: None,
            pending_cp_rollback: None,
            steady_hand_uses_this_craft: 0,
            material_miracle_uses_this_craft: 0,
            session_active_locked: false,
            pending_large_step_jump: None,
            pending_new_craft_streak: 0,
            expected_action_hint: None,
            pending_tie_alternatives: Vec::new(),
        }
    }

    /// 设置当前拍可选的预期动作提示（例如求解器 Top-1 推荐动作），
    /// 仅在 Buff 面板不可用且多候选数值残差完全平局（如 `Innovation` vs `Veneration`）时用于打破平局。
    pub fn set_expected_action_hint(&mut self, action: Option<ExpertAction>) {
        self.expected_action_hint = action;
    }

    pub fn expected_action_hint(&self) -> Option<ExpertAction> {
        self.expected_action_hint
    }

    /// 同步单一真相源状态机的 `Active` 锁定标志（开搓后锁定配方上限与物理硬不变量）
    pub fn set_session_active(&mut self, active: bool) {
        let was_active = self.session_active_locked;
        self.session_active_locked = active;
        if was_active && !active {
            self.pending_large_step_jump = None;
            self.pending_new_craft_streak = 0;
        }
    }

    pub fn is_session_active_locked(&self) -> bool {
        self.session_active_locked
    }

    pub fn spec(&self) -> &ExpertRecipeSpec {
        &self.spec
    }

    pub fn state(&self) -> &ExpertState {
        &self.state
    }

    /// 返回本炉内跟踪器确认施放指定宇宙探索任务技能的累计次数（已扣除回滚的 0-CP 误判，绝不跨帧重复累加）。
    pub const fn duty_action_uses_this_craft(&self, kind: CosmicDutyActionKind) -> u8 {
        match kind {
            CosmicDutyActionKind::StellarSteadyHand => self.steady_hand_uses_this_craft,
            CosmicDutyActionKind::MaterialMiracle => self.material_miracle_uses_this_craft,
        }
    }

    pub fn buffs_mut(&mut self) -> &mut ExpertBuffs {
        &mut self.state.buffs
    }

    /// 手动微调当前炉剩余宇宙稳手充能次数（同时同步 spec 初始充能上限，供 UI 抽屉调节）
    pub fn set_steady_hand_charges(&mut self, charges: u8) {
        let clamped = charges.min(4);
        self.state.steady_hand_charges = clamped;
        if clamped > self.spec.stellar_steady_hand_charges {
            self.spec.stellar_steady_hand_charges = clamped;
        }
    }

    /// 手动微调当前宇宙稳手 Buff 剩余回合数（供诊断抽屉纠偏）
    pub fn set_steady_hand_left(&mut self, left: u8) {
        self.state.steady_hand_left = left.min(5);
    }

    /// 手动微调或由 `_ActionContents` 实时同步当前炉剩余奇迹之材充能次数
    pub fn set_material_miracle_charges(&mut self, charges: u8) {
        let clamped = charges.min(4);
        self.state.material_miracle_charges = clamped;
        if clamped > self.spec.material_miracle_charges {
            self.spec.material_miracle_charges = clamped;
        }
    }

    /// 手动微调当前奇迹之材 Buff 剩余秒数（供诊断抽屉纠偏）
    pub fn set_material_miracle_left(&mut self, left: u8) {
        self.state.material_miracle_left = left.min(45);
    }

    /// 由热键栏可用性视觉检测同步当前炉「设计变动」剩余次数（返回状态是否实际改变）
    pub fn set_careful_observation_charges(&mut self, charges: u8) -> bool {
        let target = if !self.spec.specialist || self.spec.job_level < 55 {
            0
        } else {
            charges.min(3)
        };
        if self.state.buffs.careful_observation_charges == target {
            return false;
        }
        self.state.buffs.careful_observation_charges = target;
        true
    }

    /// 清除「专心致志」激活标记（用于热键栏物理不变量证伪：例如「专心致志」图标亮起或非红/彩球下
    /// 0 蓝条件技「秘诀」置暗不可用）。返回状态是否实际改变。
    pub fn clear_heart_and_soul_active(&mut self) -> bool {
        if !self.state.buffs.heart_and_soul_active {
            return false;
        }
        self.state.buffs.heart_and_soul_active = false;
        true
    }

    /// 由热键栏可用性视觉检测同步当前炉「专心致志」可用状态（返回状态是否实际改变）
    pub fn set_heart_and_soul_available(&mut self, available: bool) -> bool {
        let target = if !self.spec.specialist
            || self.spec.job_level < 86
            || self.state.buffs.heart_and_soul_active
        {
            false
        } else {
            available
        };
        if self.state.buffs.heart_and_soul_available == target {
            return false;
        }
        self.state.buffs.heart_and_soul_available = target;
        true
    }

    /// 由热键栏可用性视觉检测同步当前炉「快速改革」可用状态（返回状态是否实际改变）
    pub fn set_quick_innovation_available(&mut self, available: bool) -> bool {
        let target = if !self.spec.specialist || self.spec.job_level < 96 {
            false
        } else {
            available
        };
        if self.state.buffs.quick_innovation_available == target {
            return false;
        }
        self.state.buffs.quick_innovation_available = target;
        true
    }

    /// 由热键栏可用性视觉检测同步当前炉「工匠的绝技」可用状态（返回状态是否实际改变）
    pub fn set_trained_perfection_available(&mut self, available: bool) -> bool {
        let target = if self.spec.job_level < 100 || self.state.buffs.trained_perfection_active {
            false
        } else {
            available
        };
        if self.state.buffs.trained_perfection_available == target {
            return false;
        }
        self.state.buffs.trained_perfection_available = target;
        true
    }

    pub fn history(&self) -> &[InferredStep] {
        &self.history
    }

    /// 返回最近一次 `ingest_observation` 调用对本拍 `s_t -> s_{t+1}` 的干净单步推断结果
    /// （静置帧、跨 `>=2` 工次跳变、半路接入首帧与失配帧一律返回 `None`）。
    pub fn last_transition_action(&self) -> Option<(ExpertAction, ActionConfidence)> {
        self.last_transition_action
    }

    /// 返回最近一次 `ingest_observation` 推断动作是否成功（`Some(false)` 表示高速/仓促/大胆失手）。
    pub fn last_transition_succeeded(&self) -> Option<bool> {
        self.last_transition_succeeded
    }

    pub fn efficiency_alert(&self) -> Option<&EfficiencyCalibrationAlert> {
        self.efficiency_alert.as_ref()
    }

    /// 本炉是否在 `Good` 加工步中自动检测到了主手高品质 1.75× 被动
    pub fn splendorous_good_detected(&self) -> bool {
        self.efficiency_alert
            .as_ref()
            .is_some_and(|a| a.splendorous_good_detected)
    }

    /// 若本炉自动检测到主手高品质 1.75× 被动，返回绿色友好提示文案
    pub fn splendorous_good_hint_cn(&self) -> Option<&str> {
        self.efficiency_alert
            .as_ref()
            .and_then(|a| a.info_cn.as_deref())
    }

    /// 更换配方规格（若配方上限变化则自动重置内部 Buff；
    /// 逻辑字段完全一致时严格 no-op；未换炉但属性/开关变化时无条件覆盖作业/加工/CP 与 1.75×/专家技开关，
    /// 无论调高还是调低均立即生效，并在手动修正后清除效率偏差告警）。
    pub fn set_spec(&mut self, spec: ExpertRecipeSpec) {
        let _ = self.set_spec_if_changed(spec);
    }

    /// 更换配方规格并返回是否发生实际变更：
    /// 当配方上限与全部逻辑规格字段均与当前 `self.spec` 一致时，严格 no-op 并返回 `false`（零状态污染）。
    pub fn set_spec_if_changed(&mut self, spec: ExpertRecipeSpec) -> bool {
        let new_sig = (spec.max_progress, spec.max_quality, spec.max_durability);
        let changed = self.last_recipe_sig != Some(new_sig);
        if !changed && self.spec == spec {
            return false;
        }
        if changed {
            self.model_base_progress = spec.base_progress;
            self.model_base_quality = spec.base_quality;
            self.model_splendorous_good_bonus = spec.splendorous_good_bonus;
            self.spec = spec;
            self.reset();
            return true;
        }

        let stats_or_toggles_changed = spec.base_progress != self.spec.base_progress
            || spec.base_quality != self.spec.base_quality
            || spec.max_cp != self.spec.max_cp
            || spec.splendorous_good_bonus != self.spec.splendorous_good_bonus
            || spec.specialist != self.spec.specialist;
        let prev_charges_spec = self.spec.stellar_steady_hand_charges;
        let prev_mm_charges_spec = self.spec.material_miracle_charges;
        let prev_specialist = self.spec.specialist;

        self.model_base_progress = spec.base_progress;
        self.model_base_quality = spec.base_quality;
        self.model_splendorous_good_bonus = spec.splendorous_good_bonus;
        self.spec = spec;
        if stats_or_toggles_changed {
            self.quality_verified_non_good = false;
            self.efficiency_alert = None;
        }

        // 同上限配方消歧/重解析时同步任务技能充能（绝不破坏当前工次、进度、品质、耐久、CP 与活跃 Buff）：
        // - 静态上限降为 0 或降低时立即钳制/清零当前剩余次数；
        // - 从 0 升级为正数（例如高难 rlvl=742 由无技能 36207 消歧为奇迹之材 36205）且当前剩余为 0 时补齐上限；
        // - 从较低正上限升为更高正上限（例如 1 -> 2）且尚未使用过时同步抬升至新上限。
        if self.spec.stellar_steady_hand_charges != prev_charges_spec {
            if self.spec.stellar_steady_hand_charges == 0 {
                self.state.steady_hand_charges = 0;
            } else if (prev_charges_spec == 0 && self.state.steady_hand_charges == 0)
                || (self.spec.stellar_steady_hand_charges > prev_charges_spec
                    && self.state.steady_hand_charges == prev_charges_spec)
            {
                self.state.steady_hand_charges = self.spec.stellar_steady_hand_charges;
            } else {
                self.state.steady_hand_charges = self
                    .state
                    .steady_hand_charges
                    .min(self.spec.stellar_steady_hand_charges);
            }
        }
        if self.spec.material_miracle_charges != prev_mm_charges_spec {
            if self.spec.material_miracle_charges == 0 {
                self.state.material_miracle_charges = 0;
            } else if (prev_mm_charges_spec == 0 && self.state.material_miracle_charges == 0)
                || (self.spec.material_miracle_charges > prev_mm_charges_spec
                    && self.state.material_miracle_charges == prev_mm_charges_spec)
            {
                self.state.material_miracle_charges = self.spec.material_miracle_charges;
            } else {
                self.state.material_miracle_charges = self
                    .state
                    .material_miracle_charges
                    .min(self.spec.material_miracle_charges);
            }
        }
        // 同步专家证开关变更：关闭时立刻清零专家可用次数，开启时按职业等级补齐可用次数
        if !self.spec.specialist {
            self.state.buffs.heart_and_soul_available = false;
            self.state.buffs.heart_and_soul_active = false;
            self.state.buffs.quick_innovation_available = false;
            self.state.buffs.careful_observation_charges = 0;
        } else if !prev_specialist {
            self.state.buffs.heart_and_soul_available = self.spec.job_level >= 86;
            self.state.buffs.quick_innovation_available = self.spec.job_level >= 96;
            self.state.buffs.careful_observation_charges =
                if self.spec.job_level >= 55 { 3 } else { 0 };
        }
        true
    }

    /// 原子同步后台线程已经计算好的权威状态快照（避免 UI 线程重复执行 `ingest_observation` 导致 Buff 错推）
    pub fn sync_from_snapshot(
        &mut self,
        mut spec: ExpertRecipeSpec,
        state: ExpertState,
        history: Vec<InferredStep>,
        window_open: bool,
        efficiency_alert: Option<EfficiencyCalibrationAlert>,
    ) {
        spec.max_cp = spec.max_cp.max(state.cp);
        spec.max_durability = spec.max_durability.max(state.durability);
        self.last_recipe_sig = Some((spec.max_progress, spec.max_quality, spec.max_durability));
        if let Some(ref alert) = efficiency_alert {
            self.model_base_progress = alert.expected_base_progress;
            self.model_base_quality = alert.expected_base_quality;
            self.model_splendorous_good_bonus = if alert.splendorous_good_detected {
                false
            } else {
                spec.splendorous_good_bonus
            };
        } else {
            self.model_base_progress = spec.base_progress;
            self.model_base_quality = spec.base_quality;
            self.model_splendorous_good_bonus = spec.splendorous_good_bonus;
        }
        self.spec = spec;
        self.state = state;
        self.history = history;
        self.last_transition_action = None;
        self.last_transition_succeeded = None;
        self.last_window_open = window_open;
        self.has_observed_active_craft = window_open
            || state.step > 1
            || state.progress > 0
            || state.quality > 0
            || (self.spec.max_durability > 0 && state.durability < self.spec.max_durability)
            || !state.active_buff_capsules().is_empty();
        self.efficiency_alert = efficiency_alert;
        self.pending_cp_rollback = None;
        self.expected_action_hint = None;
        self.pending_tie_alternatives.clear();
        self.steady_hand_uses_this_craft = self
            .history
            .iter()
            .filter(|s| s.action == ExpertAction::StellarSteadyHand)
            .count()
            .min(usize::from(u8::MAX)) as u8;
        self.material_miracle_uses_this_craft = self
            .history
            .iter()
            .filter(|s| s.action == ExpertAction::MaterialMiracle)
            .count()
            .min(usize::from(u8::MAX)) as u8;
    }

    /// 一键重置为开炉初始状态
    pub fn reset(&mut self) {
        self.spec.base_progress = self.model_base_progress;
        self.spec.base_quality = self.model_base_quality;
        self.spec.splendorous_good_bonus = self.model_splendorous_good_bonus;
        self.state = ExpertState::initial(&self.spec);
        self.last_recipe_sig = Some((
            self.spec.max_progress,
            self.spec.max_quality,
            self.spec.max_durability,
        ));
        self.history.clear();
        self.last_transition_action = None;
        self.last_transition_succeeded = None;
        self.has_observed_active_craft = false;
        self.joined_mid_craft = false;
        self.join_step = 1;
        self.quality_verified_non_good = false;
        self.efficiency_alert = None;
        self.pending_cp_rollback = None;
        self.steady_hand_uses_this_craft = 0;
        self.material_miracle_uses_this_craft = 0;
        self.session_active_locked = false;
        self.pending_large_step_jump = None;
        self.pending_new_craft_streak = 0;
        self.expected_action_hint = None;
        self.pending_tie_alternatives.clear();
    }

    /// 判断一帧观测是否具备「真新开局」4 字段物理特征
    /// （`step == 1 && progress == 0 && quality == 0 && dur == max_dur` 且无活跃 Buff）
    fn obs_looks_like_true_new_craft(obs: &SynthesisObservation) -> bool {
        obs.step == Some(1)
            && obs.progress.is_some_and(|p| p.current == 0)
            && obs.quality.is_some_and(|q| q.current == 0)
            && obs
                .durability
                .is_some_and(|d| d.max > 0 && d.current == d.max)
            && obs
                .observed_buffs
                .as_ref()
                .is_none_or(|b| !b.is_high_confidence() || b.is_empty())
    }

    /// 对视觉观测执行 4 条 FF14 物理硬不变量校验与兜底纠偏：
    /// 1) `Active` 锁定态覆写配方上下限（拦截 `12300 -> 32300` / `4500 -> 111` 抖动）；
    /// 2) 耐久单步降幅护栏（同工次禁降，单步最大降幅 `<= 20`，跨步 `<= 20 * step_diff`）；
    /// 3) 工次单调性与跳变上限护栏（`1↔7` 纠偏、`>+2` 需 2 帧+数值变动确认、非真新开局禁回退）；
    /// 4) 进展/品质单调不减与单步进展物理上界护栏（防丢位与多读一位假完工）+ 内静一致性。
    pub fn sanitize_observation(&self, obs: &SynthesisObservation) -> SynthesisObservation {
        self.sanitize_observation_inner(obs, false, &[])
    }

    /// 带 `step_alternatives`（视觉 OCR 备选工次列表）的观测物理校验与纠偏
    pub fn sanitize_observation_with_step_alternatives(
        &self,
        obs: &SynthesisObservation,
        step_alternatives: &[u16],
    ) -> SynthesisObservation {
        self.sanitize_observation_inner(obs, false, step_alternatives)
    }

    fn sanitize_observation_inner(
        &self,
        obs: &SynthesisObservation,
        step_jump_confirmed: bool,
        step_alternatives: &[u16],
    ) -> SynthesisObservation {
        if !obs.window_open {
            return obs.clone();
        }
        let mut out = obs.clone();

        let continuous_or_locked = self.last_window_open || self.session_active_locked;
        let is_active_craft = continuous_or_locked
            && (self.session_active_locked
                || self.state.step > 1
                || self.state.progress > 0
                || self.state.quality > 0
                || (self.spec.max_durability > 0
                    && self.state.durability < self.spec.max_durability));

        let true_new_craft = Self::obs_looks_like_true_new_craft(&out);
        let new_craft_confirmed =
            true_new_craft && (!self.session_active_locked || self.pending_new_craft_streak >= 1);

        // 物理不变量 1：Active 态锁死配方上下限（除非已确认连续 2 帧真新开局）
        if self.session_active_locked && !new_craft_confirmed && self.spec.max_progress > 0 {
            if let Some(ref mut p) = out.progress {
                p.max = self.spec.max_progress;
            }
            if let Some(ref mut q) = out.quality {
                q.max = self.spec.max_quality;
            }
            if let Some(ref mut d) = out.durability
                && self.spec.max_durability > 0
            {
                d.max = u32::from(self.spec.max_durability);
            }
        }

        let at_zero_pq_full_dur = out.progress.is_some_and(|p| p.current == 0)
            && out.quality.is_some_and(|q| q.current == 0)
            && out
                .durability
                .is_some_and(|d| d.max > 0 && d.current == d.max);
        let confirmed_empty_buffs = out
            .observed_buffs
            .as_ref()
            .is_some_and(|b| b.is_high_confidence() && b.is_empty());

        let obs_sig = match (out.progress, out.quality, out.durability) {
            (Some(p), Some(q), Some(d)) => Some((p.max, q.max, d.max as u16)),
            _ => None,
        };
        let same_recipe = obs_sig.is_none() || obs_sig == self.last_recipe_sig;

        // 物理不变量 3：工次单调性与跳变上限护栏（支持 `step_alternatives` 连续性消歧：优先 prev+1，其次 prev）
        let alt_tie_break = |prev_step: u16| -> Option<u16> {
            let next_step = prev_step.saturating_add(1);
            if step_alternatives.contains(&next_step) {
                Some(next_step)
            } else if step_alternatives.contains(&prev_step) {
                Some(prev_step)
            } else {
                None
            }
        };
        if at_zero_pq_full_dur && confirmed_empty_buffs && (!is_active_craft || new_craft_confirmed)
        {
            out.step = Some(1);
        } else if continuous_or_locked && same_recipe {
            if let Some(raw_step) = out.step {
                let mut eff =
                    correct_step_one_to_seven_jump(self.state.step, raw_step).unwrap_or(raw_step);

                // 正向大跳变 (> +2)：若 OCR 备选包含 `prev + 1` 优先按步数连续性消歧；
                // 否则需连续 2 帧读到同一工次且伴随数值变动才放行，未确认则按备选或保持前工次
                if eff > self.state.step.saturating_add(2) {
                    let next_step = self.state.step.saturating_add(1);
                    if step_alternatives.contains(&next_step) {
                        eff = next_step;
                    } else {
                        let stat_changed = out
                            .progress
                            .is_some_and(|p| p.current != self.state.progress)
                            || out.quality.is_some_and(|q| q.current != self.state.quality)
                            || out
                                .durability
                                .is_some_and(|d| d.current != u32::from(self.state.durability))
                            || out
                                .cp
                                .is_some_and(|c| c.current != u32::from(self.state.cp));
                        let confirmed_two_frames = stat_changed
                            && (step_jump_confirmed
                                || self
                                    .pending_large_step_jump
                                    .is_some_and(|(prev_jump, _, _, _, _)| prev_jump == eff));
                        if !confirmed_two_frames {
                            eff = alt_tie_break(self.state.step).unwrap_or(self.state.step);
                        }
                    }
                } else if eff < self.state.step && !new_craft_confirmed {
                    // 逆向回退：非真新开局一律视为 OCR 噪点，优先以 `step_alternatives`（prev+1 > prev）消歧，否则钳回前工次
                    eff = alt_tie_break(self.state.step).unwrap_or(self.state.step);
                }

                out.step = Some(eff);
            } else if !new_craft_confirmed && let Some(rescued) = alt_tie_break(self.state.step) {
                out.step = Some(rescued);
            }
        }

        let eff_step = out.step.unwrap_or(self.state.step);
        let restarted = eff_step <= 1
            && new_craft_confirmed
            && (self.state.step > 1 || self.state.progress > 0 || self.state.quality > 0);

        // 物理不变量 2：耐久降幅护栏（未确认同工次禁降；2 帧确认同工次分歧放行 <= 20，单步最大降幅 <= 20，跨步 <= 20 * step_diff）
        if continuous_or_locked && same_recipe && !restarted && eff_step >= self.state.step {
            let step_diff = eff_step.saturating_sub(self.state.step);
            if let Some(ref mut d) = out.durability {
                let prev_dur = u32::from(self.state.durability);
                let max_drop = if step_diff == 0 {
                    if step_jump_confirmed { 20 } else { 0 }
                } else {
                    u32::from(step_diff.saturating_mul(20))
                };
                if prev_dur.saturating_sub(d.current) > max_drop {
                    d.current = prev_dur.min(d.max);
                }
            }
        }

        // 物理不变量 4：进展 / 品质单调不减守恒 + 粘连丢位纠偏 + 单步进展物理上界护栏
        if continuous_or_locked && same_recipe && !restarted && eff_step >= self.state.step {
            let step_diff = eff_step.saturating_sub(self.state.step);
            if let Some(p) = out.progress {
                if p.current < self.state.progress {
                    let recovered = if eff_step == self.state.step + 1 {
                        self.recover_regressed_progress(&out, p.current)
                    } else {
                        self.state.progress
                    };
                    out.progress = Some(vision::ValuePair::new(recovered.min(p.max), p.max));
                } else if step_diff <= 1
                    && self.spec.base_progress > 0
                    && p.current > self.state.progress
                {
                    let delta_p = p.current - self.state.progress;
                    let max_legal_gain = ExpertAction::ALL
                        .iter()
                        .map(|&a| ExpertSim::progress_gain(&self.state, &self.spec, a))
                        .max()
                        .unwrap_or(0);
                    let phys_cap = max_legal_gain
                        .saturating_mul(2)
                        .max(self.spec.base_progress.saturating_mul(10));
                    if delta_p > phys_cap {
                        out.progress = Some(vision::ValuePair::new(
                            self.state.progress.min(p.max),
                            p.max,
                        ));
                    }
                }
            }
            if let Some(q) = out.quality
                && q.current < self.state.quality
            {
                let recovered = if eff_step == self.state.step + 1 {
                    self.recover_regressed_quality(&out, q.current)
                } else {
                    self.state.quality
                };
                out.quality = Some(vision::ValuePair::new(recovered.min(q.max), q.max));
            }
        }

        // 5. 「内静」物理一致性校验：
        //    - 品质为 0 时物理上不可能有内静（强制 IQ = 0）；
        //    - 常规步进内静单步最多 +2，若低置信（< 0.85）读出 7 且超出前序内静物理可达上限
        //      （如 0->7 或保持 1 期间连续误读为 7），优先按物理合法值（1 或 0）纠正。
        let obs_quality = out.quality.map(|q| q.current);
        if let Some(ref mut ob) = out.observed_buffs {
            if obs_quality == Some(0) && ob.inner_quiet > 0 {
                ob.inner_quiet = 0;
                ob.slots.retain(|s| s.kind != CraftingBuffKind::InnerQuiet);
            } else if ob.inner_quiet == 7
                && continuous_or_locked
                && same_recipe
                && !restarted
                && !(step_jump_confirmed
                    && (ob.is_high_confidence() || ob.has_confident_inner_quiet()))
            {
                let iq_conf = ob
                    .inner_quiet_self_heal_confidence()
                    .unwrap_or(ob.confidence);
                let step_diff = eff_step.saturating_sub(self.state.step);
                let prev_iq = self.state.buffs.inner_quiet;
                let max_reachable_iq =
                    prev_iq.saturating_add((step_diff.min(5) as u8).saturating_mul(2));
                if iq_conf < 0.85 && step_diff <= 2 && 7 > max_reachable_iq {
                    let actual_dq = obs_quality
                        .map(|q| q.saturating_sub(self.state.quality))
                        .unwrap_or(0);
                    let corrected_iq = if actual_dq == 0 {
                        prev_iq.min(1)
                    } else if prev_iq == 0 {
                        1
                    } else {
                        prev_iq.saturating_add(1).min(max_reachable_iq)
                    };
                    ob.inner_quiet = corrected_iq;
                    for slot in &mut ob.slots {
                        if slot.kind == CraftingBuffKind::InnerQuiet {
                            slot.value = Some(corrected_iq);
                        }
                    }
                }
            }
        }

        out
    }

    /// 当视觉确认制作窗口下半区 Buff 列表为空时，立即清空全部可显示的活跃 Buff，杜绝幻觉减耐/掌握残留
    pub fn notify_buff_panel_empty(&mut self) {
        let b = &mut self.state.buffs;
        b.inner_quiet = 0;
        b.waste_not = 0;
        b.innovation = 0;
        b.veneration = 0;
        b.great_strides = 0;
        b.muscle_memory = 0;
        b.manipulation = 0;
        b.trained_perfection_active = false;
        b.heart_and_soul_active = false;
        b.expedience = false;
        b.final_appraisal = 0;
        self.state.material_miracle_left = 0;
        self.pending_cp_rollback = None;
        self.pending_tie_alternatives.clear();
    }

    /// 吸收一帧新的视觉观测，返回是否发生了有意义的制作状态变化（用于触发重求解）
    pub fn ingest_observation(&mut self, raw_obs: &SynthesisObservation) -> bool {
        self.ingest_observation_inner(raw_obs, false, &[])
    }

    /// 吸收一帧带 `step_alternatives` 备选工次的视觉观测
    pub fn ingest_observation_with_step_alternatives(
        &mut self,
        raw_obs: &SynthesisObservation,
        step_alternatives: &[u16],
    ) -> bool {
        self.ingest_observation_inner(raw_obs, false, step_alternatives)
    }

    /// 吸收一帧已由上层管线完成 2 帧工次稳定确认的视觉观测（跳过重复的 `pending_large_step_jump` 二次缓冲）
    pub fn ingest_confirmed_observation(&mut self, raw_obs: &SynthesisObservation) -> bool {
        self.ingest_observation_inner(raw_obs, true, &[])
    }

    /// 吸收一帧已由上层管线完成 2 帧稳定确认且带 `step_alternatives` 备选工次的视觉观测
    pub fn ingest_confirmed_observation_with_step_alternatives(
        &mut self,
        raw_obs: &SynthesisObservation,
        step_alternatives: &[u16],
    ) -> bool {
        self.ingest_observation_inner(raw_obs, true, step_alternatives)
    }

    fn ingest_observation_inner(
        &mut self,
        raw_obs: &SynthesisObservation,
        step_jump_confirmed: bool,
        step_alternatives: &[u16],
    ) -> bool {
        self.last_transition_action = None;
        self.last_transition_succeeded = None;
        if !raw_obs.window_open {
            let changed = self.last_window_open;
            self.last_window_open = false;
            self.pending_large_step_jump = None;
            self.pending_new_craft_streak = 0;
            return changed;
        }

        let sanitized =
            self.sanitize_observation_inner(raw_obs, step_jump_confirmed, step_alternatives);
        // 更新 2 帧确认计数器（大工次跳变 / Active 态真新开局）
        if self.last_window_open || self.session_active_locked {
            if Self::obs_looks_like_true_new_craft(raw_obs)
                && (self.state.step > 1 || self.state.progress > 0 || self.state.quality > 0)
            {
                self.pending_new_craft_streak = self.pending_new_craft_streak.saturating_add(1);
            } else {
                self.pending_new_craft_streak = 0;
            }

            if let Some(raw_step) = raw_obs.step {
                let eff_raw =
                    correct_step_one_to_seven_jump(self.state.step, raw_step).unwrap_or(raw_step);
                if eff_raw > self.state.step.saturating_add(2) {
                    let stat_changed = raw_obs
                        .progress
                        .is_some_and(|p| p.current != self.state.progress)
                        || raw_obs
                            .quality
                            .is_some_and(|q| q.current != self.state.quality)
                        || raw_obs
                            .durability
                            .is_some_and(|d| d.current != u32::from(self.state.durability))
                        || raw_obs
                            .cp
                            .is_some_and(|c| c.current != u32::from(self.state.cp));
                    if sanitized.step == Some(eff_raw)
                        || sanitized.step == Some(self.state.step.saturating_add(1))
                    {
                        self.pending_large_step_jump = None;
                    } else if stat_changed {
                        self.pending_large_step_jump = Some((
                            eff_raw,
                            raw_obs.progress.map_or(self.state.progress, |p| p.current),
                            raw_obs.quality.map_or(self.state.quality, |q| q.current),
                            raw_obs
                                .durability
                                .map_or(self.state.durability, |d| d.current as u16),
                            raw_obs.cp.map_or(self.state.cp, |c| c.current as u16),
                        ));
                    } else {
                        self.pending_large_step_jump = None;
                    }
                } else {
                    self.pending_large_step_jump = None;
                }
            }
        }
        let obs = &sanitized;

        let prev_state = self.state;
        let prev_max_cp = self.spec.max_cp;
        let was_closed = !self.last_window_open;
        self.last_window_open = true;

        // 1. 检测新配方或重新开炉
        let obs_sig = match (obs.progress, obs.quality, obs.durability) {
            (Some(p), Some(q), Some(d)) => Some((p.max, q.max, d.max as u16)),
            _ => None,
        };
        let recipe_changed = obs_sig.is_some() && obs_sig != self.last_recipe_sig;
        let obs_step = obs.step.unwrap_or(self.state.step);
        let is_unconsumed_opening = obs.progress.is_some_and(|p| p.current == 0)
            && obs.quality.is_some_and(|q| q.current == 0)
            && obs
                .durability
                .is_some_and(|d| d.max > 0 && d.current == d.max)
            && obs.observed_buffs.as_ref().is_none_or(|b| b.is_empty());
        let restarted = obs_step <= 1
            && (self.state.step > 1 || self.state.progress > 0 || self.state.quality > 0);
        let lock_opening_cp =
            obs_step == 1 || ((was_closed || recipe_changed || restarted) && is_unconsumed_opening);

        if recipe_changed || restarted {
            if let Some((mp, mq, md)) = obs_sig {
                let quality_changed = self.spec.max_quality != mq;
                self.spec.max_progress = mp;
                self.spec.max_quality = mq;
                self.spec.max_durability = md;
                if quality_changed {
                    let (tiers, weights) = infer_utility_profile(
                        mq,
                        self.spec.target_quality.filter(|&q| q <= mq),
                        self.spec.is_expert,
                        self.spec.is_collectable,
                        self.spec.stellar_steady_hand_charges > 0
                            || self.spec.material_miracle_charges > 0,
                    );
                    self.spec.quality_tiers = tiers;
                    self.spec.utility_weights = weights;
                }
            }
            self.reset();
            let reset_cp = self.state.cp;
            self.snap_observed_fields(obs, lock_opening_cp, reset_cp, false, false);
            return true;
        }

        // 1.5 中途接入正在进行的制作（窗口此前未观测且直接落在工次 > 1，或首帧漏读工次但已有进展/扣耐/Buff）：
        // 仅在首次半路接入（无既有同炉活跃/挂起状态，或上一炉已到达终态）时重置；
        // 若此前已跟踪同一炉且遮挡后在相同或更后工次重开，严禁 `self.reset()`，完整保留绝技/专家/任务技能次数与历史！
        let looks_mid_craft = obs_step > 1
            || obs.progress.is_some_and(|p| p.current > 0)
            || obs
                .durability
                .is_some_and(|d| d.max > 0 && d.current < d.max)
            || obs.observed_buffs.as_ref().is_some_and(|b| !b.is_empty());
        let is_same_suspended_craft = (self.has_observed_active_craft
            || self.session_active_locked)
            && !self.state.is_terminal(&self.spec)
            && !recipe_changed
            && !restarted
            && obs_step >= self.state.step
            && obs
                .progress
                .is_none_or(|p| p.current >= self.state.progress)
            && obs.quality.is_none_or(|q| q.current >= self.state.quality);
        if was_closed && looks_mid_craft && !is_same_suspended_craft {
            self.reset();
            self.joined_mid_craft = true;
            let effective_join_step = if obs_step > 1 { obs_step } else { 2 };
            self.join_step = effective_join_step;
            let reset_cp = self.state.cp;
            self.snap_observed_fields(obs, lock_opening_cp, reset_cp, false, false);
            if obs.step.is_none() && self.state.step <= 1 {
                self.state.step = 2;
            }
            self.has_observed_active_craft = true;
            return true;
        }

        // 若原始视觉观测出现同炉进展/品质倒退（说明本帧 OCR 发生了粘连或丢位，已由 sanitize_observation 物理纠偏），
        // 严禁该帧触发在线效率自校准，彻底防止错把精密制作当标准加工而污染准确的三围基础效率！
        let raw_pq_regressed = !was_closed
            && !recipe_changed
            && !restarted
            && (raw_obs
                .progress
                .is_some_and(|p| p.current < prev_state.progress)
                || raw_obs
                    .quality
                    .is_some_and(|q| q.current < prev_state.quality));

        // 2. 若工次递增：尝试精确匹配单步或两步动作以推进内部 Buff
        let mut calibrated_this_step = false;
        let mut consumed_ssh_this_ingest = false;
        let mut consumed_mm_this_ingest = false;
        if obs_step > self.state.step {
            self.pending_cp_rollback = None;
            let step_diff = obs_step - self.state.step;
            if step_diff == 1 {
                let normal_match = self.match_single_step_detailed(&self.state, obs);
                // 若当前状态带有减耐/掌握/绝技 Buff，但单步匹配出现耐久误差（或直接失配），
                // 优先对比「清空高危减耐 Buff 后」的匹配残差：若清掉后明显更吻合，立刻自愈纠正！
                let dur_mismatched = normal_match.as_ref().is_some_and(|(_, ns, _)| {
                    obs.durability
                        .is_some_and(|d| d.current as u16 != ns.durability)
                });
                let healed_match = if normal_match.is_none() || dur_mismatched {
                    self.try_match_without_durability_buffs(obs)
                        .map(|(st, ns)| (st, ns, Vec::new()))
                } else {
                    None
                };
                let mut primary_chosen = match (normal_match, healed_match) {
                    (Some((ns_step, _ns_state, _)), Some((h_step, h_state, h_alts)))
                        if h_step.residual < ns_step.residual =>
                    {
                        Some((h_step, h_state, h_alts))
                    }
                    (Some(m), _) => Some(m),
                    (None, Some(h)) => Some(h),
                    (None, None) => None,
                };

                // 若上一拍存在数值完全平局的平行候选分支（例如 `Veneration` vs `Innovation`），
                // 利用本拍的真实数值变化（如加工步 1.5x 品质或作业步 1.5x 进展）自动回溯消歧！
                let mut effective_prev_state = prev_state;
                let mut resolved_tie_branch = false;
                if !self.pending_tie_alternatives.is_empty() {
                    let prev_branches = std::mem::take(&mut self.pending_tie_alternatives);
                    let primary_res = primary_chosen
                        .as_ref()
                        .map(|(s, _, _)| s.residual)
                        .unwrap_or(i64::MAX);
                    let mut best_alt: Option<(PendingTieBranch, InferredStep, ExpertState)> = None;
                    let mut surviving_branches: Vec<PendingTieBranch> = Vec::new();

                    for branch in prev_branches {
                        if let Some((a_step, a_next, _)) =
                            self.match_single_step_detailed(&branch.alt_state, obs)
                        {
                            if best_alt
                                .as_ref()
                                .is_none_or(|(_, bs, _)| a_step.residual < bs.residual)
                            {
                                best_alt = Some((branch.clone(), a_step.clone(), a_next));
                            }
                            if a_next.buffs.innovation > 0 || a_next.buffs.veneration > 0 {
                                surviving_branches.push(PendingTieBranch {
                                    tied_history_idx: branch.tied_history_idx,
                                    alt_action: branch.alt_action,
                                    alt_state: a_next,
                                });
                            }
                        }
                    }

                    if let Some((win_branch, win_step, win_next)) = best_alt {
                        let primary_folded_zero =
                            primary_chosen.as_ref().is_some_and(|(_, pn, _)| {
                                (prev_state.buffs.quick_innovation_available
                                    && !pn.buffs.quick_innovation_available)
                                    || (prev_state.buffs.heart_and_soul_available
                                        && !pn.buffs.heart_and_soul_available)
                            });
                        let alt_folded_zero =
                            (win_branch.alt_state.buffs.quick_innovation_available
                                && !win_next.buffs.quick_innovation_available)
                                || (win_branch.alt_state.buffs.heart_and_soul_available
                                    && !win_next.buffs.heart_and_soul_available);
                        let alt_beats_folded_primary = primary_folded_zero
                            && !alt_folded_zero
                            && win_step.residual <= primary_res.saturating_add(5);
                        if win_step.residual.saturating_add(15) < primary_res
                            || (primary_chosen.is_none() && win_step.residual <= 40)
                            || alt_beats_folded_primary
                        {
                            if let Some(h) = self.history.get_mut(win_branch.tied_history_idx) {
                                h.action = win_branch.alt_action;
                            }
                            effective_prev_state = win_branch.alt_state;
                            primary_chosen = Some((win_step, win_next, Vec::new()));
                            resolved_tie_branch = true;
                        } else if primary_res.saturating_add(15) < win_step.residual
                            || (!primary_folded_zero && alt_folded_zero)
                        {
                            // 主分支已被本拍数值显著证实，丢弃平行分支
                            resolved_tie_branch = true;
                        } else {
                            // 本拍仍为非区分动作（如再开阔步/精修/俭约），继续携带平行分支等待后续步骤消歧
                            self.pending_tie_alternatives = surviving_branches;
                        }
                    }
                }

                // 单步推进一步后清空上拍预期提示，防止旧提示跨拍污染
                self.expected_action_hint = None;

                if let Some((best_step, next_state, new_tied_alts)) = primary_chosen {
                    let prev_ssh_uses = self.steady_hand_uses_this_craft;
                    let pqd_unchanged = obs
                        .progress
                        .is_none_or(|p| p.current == effective_prev_state.progress)
                        && obs
                            .quality
                            .is_none_or(|q| q.current == effective_prev_state.quality)
                        && obs
                            .durability
                            .is_none_or(|d| d.current as u16 == effective_prev_state.durability);
                    if matches!(
                        best_step.action,
                        ExpertAction::TrainedPerfection | ExpertAction::StellarSteadyHand
                    ) || (pqd_unchanged && best_step.residual >= 100)
                    {
                        self.pending_cp_rollback = Some(PendingCpRollbackSnapshot {
                            speculative_action: Some(best_step.action),
                            prev_state: effective_prev_state,
                            prev_ssh_uses,
                        });
                    }
                    let act = best_step.action;
                    let conf = best_step.confidence;
                    let succ = best_step.succeeded;
                    self.state = next_state;
                    if act == ExpertAction::StellarSteadyHand {
                        self.steady_hand_uses_this_craft =
                            self.steady_hand_uses_this_craft.saturating_add(1);
                        consumed_ssh_this_ingest = true;
                    }
                    let history_idx = self.history.len();
                    self.history.push(best_step);
                    if !new_tied_alts.is_empty() && !resolved_tie_branch {
                        self.pending_tie_alternatives = new_tied_alts
                            .into_iter()
                            .map(|(alt_action, alt_state)| PendingTieBranch {
                                tied_history_idx: history_idx,
                                alt_action,
                                alt_state,
                            })
                            .collect();
                    }
                    self.last_transition_action = Some((act, conf));
                    self.last_transition_succeeded = Some(succ);
                    let folded_zero_step = (effective_prev_state.buffs.quick_innovation_available
                        && !self.state.buffs.quick_innovation_available)
                        || (effective_prev_state.buffs.heart_and_soul_available
                            && !self.state.buffs.heart_and_soul_available);
                    if !raw_pq_regressed && !folded_zero_step {
                        calibrated_this_step = self.check_and_calibrate_efficiency(
                            &effective_prev_state,
                            act,
                            succ,
                            obs,
                        );
                    }
                } else if let Some((struct_step, next_state)) =
                    self.match_single_step_structural(obs)
                {
                    // 当面板/食物/职业或未收录配方估算 rLvl 导致 Δprogress/Δquality 与模型偏差较大
                    // （残差 > 140）时，利用精确的 (Δdur, Δcp, 进展/品质方向) 仍可锁定真实技能并完成在线校准。
                    self.pending_tie_alternatives.clear();
                    let act = struct_step.action;
                    let conf = struct_step.confidence;
                    let succ = struct_step.succeeded;
                    self.state = next_state;
                    if act == ExpertAction::StellarSteadyHand {
                        self.steady_hand_uses_this_craft =
                            self.steady_hand_uses_this_craft.saturating_add(1);
                        consumed_ssh_this_ingest = true;
                    }
                    self.history.push(struct_step);
                    self.last_transition_action = Some((act, conf));
                    self.last_transition_succeeded = Some(succ);
                    if !raw_pq_regressed {
                        calibrated_this_step =
                            self.check_and_calibrate_efficiency(&prev_state, act, succ, obs);
                    }
                } else {
                    self.pending_tie_alternatives.clear();
                    let pqd_unchanged = obs
                        .progress
                        .is_none_or(|p| p.current == prev_state.progress)
                        && obs.quality.is_none_or(|q| q.current == prev_state.quality)
                        && obs
                            .durability
                            .is_none_or(|d| d.current as u16 == prev_state.durability);
                    if pqd_unchanged {
                        self.pending_cp_rollback = Some(PendingCpRollbackSnapshot {
                            speculative_action: None,
                            prev_state,
                            prev_ssh_uses: self.steady_hand_uses_this_craft,
                        });
                    }
                    self.fallback_advance_ticks(1);
                    self.reconcile_durability_buff_contradictions(&prev_state, obs);
                }
            } else {
                // 跨 >= 2 工次跳变：严禁双步盲猜，直接保守推进 Buff 回合数并严格记 `None`
                self.expected_action_hint = None;
                self.pending_tie_alternatives.clear();
                self.fallback_advance_ticks(step_diff);
            }
        } else if obs_step == self.state.step {
            // 若上一帧工次递增时因 CP HUD 延迟刷新被误判为 0 蓝的「绝技」/「宇宙稳手」，或因 P/Q/D 未变
            // 落入 `fallback_advance_ticks(1)`，而本帧同工次内 CP 补降（如崇敬/改革/掌握/阔步）或补升
            // （如秘诀 +20 CP），自动回滚并按真实 CP 差值重匹配（同时清除已消耗的 `heart_and_soul_active`）。
            if let Some(snap) = self.pending_cp_rollback
                && let Some(c) = obs.cp
                && (c.current as u16) != snap.prev_state.cp
            {
                self.pending_cp_rollback = None;
                self.state = snap.prev_state;
                self.steady_hand_uses_this_craft = snap.prev_ssh_uses;
                if let Some(spec_act) = snap.speculative_action
                    && self.history.last().is_some_and(|h| h.action == spec_act)
                {
                    self.history.pop();
                }
                if let Some((revised_step, revised_state)) = self.match_single_step(obs) {
                    let act = revised_step.action;
                    let conf = revised_step.confidence;
                    let succ = revised_step.succeeded;
                    self.state = revised_state;
                    if act == ExpertAction::StellarSteadyHand {
                        self.steady_hand_uses_this_craft =
                            self.steady_hand_uses_this_craft.saturating_add(1);
                        consumed_ssh_this_ingest = true;
                    }
                    self.history.push(revised_step);
                    self.last_transition_action = Some((act, conf));
                    self.last_transition_succeeded = Some(succ);
                    calibrated_this_step =
                        self.check_and_calibrate_efficiency(&snap.prev_state, act, succ, obs);
                } else {
                    self.fallback_advance_ticks(1);
                }
            }
            // 同工次内可能使用了不推进工次的技能（专心致志 / 快速改革 / 设计变动 / 最终确认 / 奇迹之材）
            if let Some((zero_act, zero_conf)) = self.detect_non_advancing_action(obs) {
                if zero_act == ExpertAction::MaterialMiracle {
                    consumed_mm_this_ingest = true;
                }
                self.last_transition_action = Some((zero_act, zero_conf));
                self.last_transition_succeeded = Some(true);
            }
        }

        // 3. 始终将数值、球色与高置信直读 Buff 对齐到视觉观测真值
        self.snap_observed_fields(
            obs,
            lock_opening_cp,
            prev_state.cp,
            consumed_ssh_this_ingest,
            consumed_mm_this_ingest,
        );
        if self.state.step > 1
            || self.state.progress > 0
            || self.state.quality > 0
            || (self.spec.max_durability > 0 && self.state.durability < self.spec.max_durability)
            || !self.state.active_buff_capsules().is_empty()
        {
            self.has_observed_active_craft = true;
        }

        was_closed
            || calibrated_this_step
            || self.spec.max_cp != prev_max_cp
            || self.state.step != prev_state.step
            || self.state.condition != prev_state.condition
            || self.state.progress != prev_state.progress
            || self.state.quality != prev_state.quality
            || self.state.durability != prev_state.durability
            || self.state.cp != prev_state.cp
            || self.state.buffs != prev_state.buffs
            || self.state.steady_hand_left != prev_state.steady_hand_left
            || self.state.steady_hand_charges != prev_state.steady_hand_charges
            || self.state.material_miracle_left != prev_state.material_miracle_left
            || self.state.material_miracle_charges != prev_state.material_miracle_charges
    }

    fn snap_observed_fields(
        &mut self,
        obs: &SynthesisObservation,
        lock_opening_cp: bool,
        prev_cp: u16,
        consumed_ssh_this_ingest: bool,
        consumed_mm_this_ingest: bool,
    ) {
        let cp_decreased = obs
            .cp
            .is_some_and(|c| i64::from(prev_cp) - i64::from(c.current) > 2);
        if let Some(step) = obs.step {
            self.state.step = step;
        }
        if let Some(d) = obs.durability {
            self.state.durability = (d.current as u16).min(self.spec.max_durability);
        }
        if let Some(p) = obs.progress {
            self.state.progress = p.current.min(self.spec.max_progress);
        }
        if let Some(q) = obs.quality {
            self.state.quality = q.current.min(self.spec.max_quality);
        }
        if let Some(c) = obs.cp {
            const MAX_PLAUSIBLE_CP: u16 = 1200;
            let cur_cp = (c.current as u16).min(MAX_PLAUSIBLE_CP);
            if lock_opening_cp && cur_cp > 0 {
                // 开炉首步拦截 < 80 CP 的明显 OCR 噪点（如 `12`），绝不暗中篡改或锁死 `spec.max_cp`
                if cur_cp >= 80 || self.spec.max_cp < 200 {
                    self.state.cp = cur_cp;
                }
            } else {
                self.state.cp = cur_cp;
            }
        }
        if let Some(cond) = obs.condition {
            self.state.condition = cond;
        }
        if let Some(ref ob) = obs.observed_buffs {
            self.sync_observed_buffs(
                ob,
                cp_decreased,
                consumed_ssh_this_ingest,
                consumed_mm_this_ingest,
            );
        }
        // 终极物理兜底：品质为 0 时绝不允许残留内静层数
        if self.state.quality == 0 {
            self.state.buffs.inner_quiet = 0;
        }
    }

    /// 以制作窗口 Buff 面板无状态直读结果为真源同步内部 Buff：
    /// - 高置信整面板可读（含空面板）：全量对齐所有可见 Buff（彻底根治猜错崇敬/改革、CP 延迟漏判与中途接入漂移）；
    /// - 局部槽位受遮挡（存在未识别槽位）：仅同步已高置信读出的具体槽位，不盲目清零其余 Buff。
    fn sync_observed_buffs(
        &mut self,
        ob: &ObservedCraftingBuffs,
        cp_decreased: bool,
        consumed_ssh_this_ingest: bool,
        consumed_mm_this_ingest: bool,
    ) {
        let prev_innovation = self.state.buffs.innovation;
        if ob.is_high_confidence() {
            let prev_steady_left = self.state.steady_hand_left;
            let obs_steady = ob.cosmic_steady_hand.min(5);
            let prev_miracle_left = self.state.material_miracle_left;
            let obs_miracle = ob.material_miracle.min(45);
            {
                let b = &mut self.state.buffs;
                b.inner_quiet = ob.inner_quiet.min(10);
                b.muscle_memory = ob.muscle_memory;
                b.manipulation = ob.manipulation;
                b.waste_not = ob.waste_not;
                b.veneration = ob.veneration;
                b.innovation = ob.innovation;
                b.great_strides = ob.great_strides;
                b.final_appraisal = ob.final_appraisal.min(7);
                b.heart_and_soul_active = ob.heart_and_soul_active;
                b.trained_perfection_active = ob.trained_perfection_active;
                b.expedience = ob.expedience;
                if ob.observed && b.combo == ExpertCombo::None {
                    b.combo = ExpertCombo::StandardTouch;
                }
                if ob.trained_perfection_active {
                    b.trained_perfection_available = false;
                }
                if ob.heart_and_soul_active {
                    b.heart_and_soul_available = false;
                }
                // 快速改革（0 步 0 CP，赋予 1 回合「改革」，长持续 Primed 下赋予 3 回合）：
                // 1) 开炉第 1 步出现任意「改革」（常规改革必定推进至第 2 步）；
                // 2) 非中途接入且无 CP 扣减时改革从 0 直接跳至 1 或 3（常规 18 CP 改革赋予 4/6 回合，绝不误伤）。
                if (self.state.step <= 1 && ob.innovation > 0)
                    || (prev_innovation == 0
                        && matches!(ob.innovation, 1 | 3)
                        && !cp_decreased
                        && !self.joined_mid_craft)
                {
                    b.quick_innovation_available = false;
                }
            }
            if obs_steady == 0 {
                // 若上一帧仅靠 0-CP 猜了「宇宙稳手」，而本帧高置信 Buff 面板无此状态，撤销误扣的充能与次数
                if let Some(PendingCpRollbackSnapshot {
                    speculative_action: Some(ExpertAction::StellarSteadyHand),
                    prev_state: prev_st,
                    prev_ssh_uses,
                }) = self.pending_cp_rollback
                {
                    self.state.steady_hand_charges = prev_st.steady_hand_charges;
                    self.steady_hand_uses_this_craft = prev_ssh_uses;
                }
                self.state.steady_hand_left = 0;
            } else {
                // Buff 面板新出现「宇宙稳手」或回合数向上刷新（且本帧单步推断未提前扣减）时自动扣减 1 次充能
                if !consumed_ssh_this_ingest && obs_steady > prev_steady_left {
                    self.state.steady_hand_charges =
                        self.state.steady_hand_charges.saturating_sub(1);
                    self.steady_hand_uses_this_craft =
                        self.steady_hand_uses_this_craft.saturating_add(1);
                }
                self.state.steady_hand_left = obs_steady;
            }
            if obs_miracle == 0 {
                self.state.material_miracle_left = 0;
            } else {
                if !consumed_mm_this_ingest && prev_miracle_left == 0 {
                    self.state.material_miracle_charges =
                        self.state.material_miracle_charges.saturating_sub(1);
                    self.material_miracle_uses_this_craft =
                        self.material_miracle_uses_this_craft.saturating_add(1);
                }
                self.state.material_miracle_left = obs_miracle;
            }
            if self
                .pending_cp_rollback
                .is_some_and(|s| s.speculative_action.is_some())
            {
                self.pending_cp_rollback = None;
            }
            self.pending_tie_alternatives.clear();
            return;
        }

        // 面板槽位身份完整但部分数值槽暂缺数字时，仍以面板为真源对称同步布尔 Buff（存在即置 true，缺失即清 false），
        // 彻底消除「只拉起、不清零」单向锁存；数值槽保持原值不误清。
        if ob.has_complete_identities() {
            let b = &mut self.state.buffs;
            b.heart_and_soul_active = ob.heart_and_soul_active;
            b.trained_perfection_active = ob.trained_perfection_active;
            b.expedience = ob.expedience;
            if ob.heart_and_soul_active {
                b.heart_and_soul_available = false;
            }
            if ob.trained_perfection_active {
                b.trained_perfection_available = false;
            }
        }

        // 部分遮挡/单槽容错降级路径：
        // - 内静优先使用单槽自愈置信度（不受其他无关/低分槽位拖累，同时拒绝数字低置信噪点误覆写）；
        if ob.has_confident_inner_quiet() {
            let best_iq = ob
                .slots
                .iter()
                .filter(|s| s.kind == CraftingBuffKind::InnerQuiet && s.value.is_some())
                .max_by(|a, b| a.slot_confidence().total_cmp(&b.slot_confidence()))
                .and_then(|s| s.value)
                .unwrap_or(ob.inner_quiet);
            if best_iq > 0 {
                self.state.buffs.inner_quiet = best_iq.min(10);
            }
        }
        // - 其余 Buff 逐槽容错：仅同步达到单槽高置信门槛的槽位，绝不因其他槽位未识别而全包丢弃
        for slot in ob.confident_slots() {
            if slot.kind == CraftingBuffKind::InnerQuiet {
                continue;
            }
            match slot.kind {
                CraftingBuffKind::InnerQuiet => unreachable!(),
                CraftingBuffKind::MuscleMemory => {
                    if let Some(v) = slot.value {
                        self.state.buffs.muscle_memory = v;
                    }
                }
                CraftingBuffKind::Manipulation => {
                    if let Some(v) = slot.value {
                        self.state.buffs.manipulation = v;
                    }
                }
                CraftingBuffKind::WasteNot | CraftingBuffKind::WasteNot2 => {
                    if let Some(v) = slot.value {
                        self.state.buffs.waste_not = v;
                    }
                }
                CraftingBuffKind::Veneration => {
                    if let Some(v) = slot.value {
                        self.state.buffs.veneration = v;
                        self.pending_tie_alternatives.clear();
                    }
                }
                CraftingBuffKind::Innovation => {
                    if let Some(v) = slot.value {
                        if (self.state.step <= 1 && v > 0)
                            || (prev_innovation == 0
                                && matches!(v, 1 | 3)
                                && !cp_decreased
                                && !self.joined_mid_craft)
                        {
                            self.state.buffs.quick_innovation_available = false;
                        }
                        self.state.buffs.innovation = v;
                        self.pending_tie_alternatives.clear();
                    }
                }
                CraftingBuffKind::GreatStrides => {
                    if let Some(v) = slot.value {
                        self.state.buffs.great_strides = v;
                    }
                }
                CraftingBuffKind::Observed => {
                    if self.state.buffs.combo == ExpertCombo::None {
                        self.state.buffs.combo = ExpertCombo::StandardTouch;
                    }
                }
                CraftingBuffKind::HeartAndSoul => {
                    self.state.buffs.heart_and_soul_active = true;
                    self.state.buffs.heart_and_soul_available = false;
                }
                CraftingBuffKind::TrainedPerfection => {
                    self.state.buffs.trained_perfection_active = true;
                    self.state.buffs.trained_perfection_available = false;
                }
                CraftingBuffKind::Expedience => {
                    self.state.buffs.expedience = true;
                }
                CraftingBuffKind::CosmicSteadyHand => {
                    let obs_v = slot.value.unwrap_or(1).clamp(1, 5);
                    if !consumed_ssh_this_ingest && obs_v > self.state.steady_hand_left {
                        self.state.steady_hand_charges =
                            self.state.steady_hand_charges.saturating_sub(1);
                        self.steady_hand_uses_this_craft =
                            self.steady_hand_uses_this_craft.saturating_add(1);
                    }
                    self.state.steady_hand_left = obs_v;
                }
                CraftingBuffKind::FinalAppraisal => {
                    if let Some(v) = slot.value {
                        self.state.buffs.final_appraisal = v.min(7);
                    }
                }
                CraftingBuffKind::MaterialMiracle => {
                    let obs_v = slot.value.unwrap_or(1).clamp(1, 45);
                    if !consumed_mm_this_ingest && self.state.material_miracle_left == 0 {
                        self.state.material_miracle_charges =
                            self.state.material_miracle_charges.saturating_sub(1);
                        self.material_miracle_uses_this_craft =
                            self.material_miracle_uses_this_craft.saturating_add(1);
                    }
                    self.state.material_miracle_left = obs_v;
                }
            }
        }
    }

    fn recover_regressed_progress(&self, obs: &SynthesisObservation, raw_p: u32) -> u32 {
        let next_cond = obs.condition.unwrap_or(CraftCondition::Normal);
        let mut best_drop: Option<(i64, u32)> = None;
        let mut best_any: Option<(i64, u32)> = None;

        for &action in ExpertAction::ALL {
            if !action.advances_step() || !ExpertSim::is_legal(&self.state, &self.spec, action) {
                continue;
            }
            let outcomes: &[bool] = if ExpertSim::success_rate(&self.state, action) < 100 {
                &[true, false]
            } else {
                &[true]
            };
            for &succeeded in outcomes {
                let Some(out) =
                    ExpertSim::apply_step(&self.state, &self.spec, action, succeeded, next_cond)
                else {
                    continue;
                };
                if let Some(d) = obs.durability
                    && i64::from(out.next_state.durability) != i64::from(d.current)
                {
                    continue;
                }
                if let Some(c) = obs.cp
                    && (i64::from(out.next_state.cp) - i64::from(c.current)).abs() > 2
                {
                    continue;
                }
                let qual_err = obs
                    .quality
                    .filter(|q| q.current >= self.state.quality)
                    .map(|q| (i64::from(out.next_state.quality) - i64::from(q.current)).abs())
                    .unwrap_or(0);
                let cp_err = obs
                    .cp
                    .map(|c| (i64::from(out.next_state.cp) - i64::from(c.current)).abs())
                    .unwrap_or(0);
                let non_prog_res = qual_err + cp_err * 8;
                let cand_p = out.next_state.progress.max(self.state.progress);

                if is_digit_drop_of(raw_p, cand_p)
                    && best_drop.is_none_or(|(br, _)| non_prog_res < br)
                {
                    best_drop = Some((non_prog_res, cand_p));
                }
                if best_any.is_none_or(|(br, _)| non_prog_res < br) {
                    best_any = Some((non_prog_res, cand_p));
                }
            }
        }

        if let Some((res, p)) = best_drop
            && res <= 40
        {
            return p;
        }
        if let Some((res, p)) = best_any
            && res <= 12
        {
            return p;
        }
        self.state.progress
    }

    fn recover_regressed_quality(&self, obs: &SynthesisObservation, raw_q: u32) -> u32 {
        let next_cond = obs.condition.unwrap_or(CraftCondition::Normal);
        let mut best_drop: Option<(i64, u32)> = None;
        let mut best_any: Option<(i64, u32)> = None;

        for &action in ExpertAction::ALL {
            if !action.advances_step() || !ExpertSim::is_legal(&self.state, &self.spec, action) {
                continue;
            }
            let outcomes: &[bool] = if ExpertSim::success_rate(&self.state, action) < 100 {
                &[true, false]
            } else {
                &[true]
            };
            for &succeeded in outcomes {
                let Some(out) =
                    ExpertSim::apply_step(&self.state, &self.spec, action, succeeded, next_cond)
                else {
                    continue;
                };
                if let Some(d) = obs.durability
                    && i64::from(out.next_state.durability) != i64::from(d.current)
                {
                    continue;
                }
                if let Some(c) = obs.cp
                    && (i64::from(out.next_state.cp) - i64::from(c.current)).abs() > 2
                {
                    continue;
                }
                let prog_err = obs
                    .progress
                    .filter(|p| p.current >= self.state.progress)
                    .map(|p| (i64::from(out.next_state.progress) - i64::from(p.current)).abs())
                    .unwrap_or(0);
                let cp_err = obs
                    .cp
                    .map(|c| (i64::from(out.next_state.cp) - i64::from(c.current)).abs())
                    .unwrap_or(0);
                let non_qual_res = prog_err + cp_err * 8;
                let cand_q = out.next_state.quality.max(self.state.quality);

                if is_digit_drop_of(raw_q, cand_q)
                    && best_drop.is_none_or(|(br, _)| non_qual_res < br)
                {
                    best_drop = Some((non_qual_res, cand_q));
                }
                if best_any.is_none_or(|(br, _)| non_qual_res < br) {
                    best_any = Some((non_qual_res, cand_q));
                }
            }
        }

        if let Some((res, q)) = best_drop
            && res <= 40
        {
            return q;
        }
        if let Some((res, q)) = best_any
            && res <= 12
        {
            return q;
        }
        self.state.quality
    }

    /// 数值残差完全平局时的语境优先序（数值越小越优先）：
    /// 1. 若命中上游求解器上一拍 Top-1 推荐动作（`expected_action_hint`），优先采纳；
    /// 2. 对数值完全等价的 `Innovation`（改革）与 `Veneration`（崇敬），结合当前阶段与既有 Buff
    ///    （品质是否已满、是否已有崇敬/改革/坚信/阔步/内静、进展是否已收口）做出合理判别，
    ///    避免因 `ExpertAction::ALL` 枚举顺序而盲目偏向 `Veneration`。
    fn tie_break_rank_from(&self, from_state: &ExpertState, action: ExpertAction) -> u8 {
        if self.expected_action_hint == Some(action) {
            return 0;
        }
        match action {
            ExpertAction::Innovation | ExpertAction::Veneration => {
                let quality_done =
                    self.spec.max_quality == 0 || from_state.quality >= self.spec.max_quality;
                if quality_done {
                    return if action == ExpertAction::Veneration {
                        10
                    } else {
                        50
                    };
                }
                if from_state.buffs.veneration > 0 && from_state.buffs.innovation == 0 {
                    return if action == ExpertAction::Innovation {
                        10
                    } else {
                        50
                    };
                }
                if from_state.buffs.innovation > 0 && from_state.buffs.veneration == 0 {
                    return if action == ExpertAction::Veneration {
                        10
                    } else {
                        50
                    };
                }
                if from_state.buffs.muscle_memory > 0 {
                    return if action == ExpertAction::Veneration {
                        15
                    } else {
                        45
                    };
                }
                if from_state.buffs.great_strides > 0 {
                    return if action == ExpertAction::Innovation {
                        15
                    } else {
                        45
                    };
                }
                if from_state.buffs.inner_quiet > 0 {
                    return if action == ExpertAction::Innovation {
                        20
                    } else {
                        40
                    };
                }
                let rem_prog = self.spec.max_progress.saturating_sub(from_state.progress);
                let one_synth_margin = ((f64::from(self.spec.base_progress) * 1.25).ceil() as u32)
                    .max(self.spec.base_progress);
                if rem_prog <= one_synth_margin {
                    return if action == ExpertAction::Innovation {
                        20
                    } else {
                        40
                    };
                }
                30
            }
            _ => 30,
        }
    }

    fn match_single_step(&self, obs: &SynthesisObservation) -> Option<(InferredStep, ExpertState)> {
        self.match_single_step_detailed(&self.state, obs)
            .map(|(step, next_state, _)| (step, next_state))
    }

    fn match_single_step_detailed(
        &self,
        from_state: &ExpertState,
        obs: &SynthesisObservation,
    ) -> Option<SingleStepMatchResult> {
        let next_cond = obs.condition.unwrap_or(CraftCondition::Normal);
        let mut candidates: Vec<(i64, u8, ExpertAction, bool, ExpertState)> =
            Vec::with_capacity(40);

        for &action in ExpertAction::ALL {
            if !action.advances_step() || !ExpertSim::is_legal(from_state, &self.spec, action) {
                continue;
            }
            let outcomes: &[bool] = if ExpertSim::success_rate(from_state, action) < 100 {
                &[true, false]
            } else {
                &[true]
            };
            for &succeeded in outcomes {
                let Some(out) =
                    ExpertSim::apply_step(from_state, &self.spec, action, succeeded, next_cond)
                else {
                    continue;
                };
                let mut res = score_observation_match(&out.next_state, obs);
                // 原则：绝不轻易臆造减耐/保命 Buff（俭约/长期俭约/掌握），防止低耐久动作看起来不致命！
                // 推断此类 Buff 必须同时具备有效 CP 与耐久观测，且 CP 与耐久均完全零误差吻合。
                // 对于 0 蓝 0 耗耐的「工匠的绝技」（TrainedPerfection），采用与「宇宙稳手」一致的
                // `buff_confirmed / buff_denied` 判据：若 Buff 面板直接确认 `trained_perfection_active`，
                // 允许存在其他无关 Buff 1 回合误差而不要求严格 `res == 0`；无面板确认时仍要求精确吻合。
                if is_durability_saving_action(action) {
                    if action == ExpertAction::TrainedPerfection {
                        let buff_confirmed = obs.observed_buffs.as_ref().is_some_and(|ob| {
                            ob.trained_perfection_active
                                || ob.has_confident_slot(CraftingBuffKind::TrainedPerfection)
                        });
                        let buff_denied = obs.observed_buffs.as_ref().is_some_and(|ob| {
                            ob.has_complete_identities() && !ob.trained_perfection_active
                        });
                        if buff_denied
                            || (!buff_confirmed
                                && (obs.cp.is_none()
                                    || obs.durability.is_none()
                                    || i64::from(out.next_state.cp)
                                        != i64::from(obs.cp.unwrap().current)
                                    || i64::from(out.next_state.durability)
                                        != i64::from(obs.durability.unwrap().current)
                                    || res != 0))
                        {
                            continue;
                        }
                    } else {
                        let (Some(c), Some(d)) = (obs.cp, obs.durability) else {
                            continue;
                        };
                        if i64::from(out.next_state.cp) != i64::from(c.current)
                            || i64::from(out.next_state.durability) != i64::from(d.current)
                        {
                            continue;
                        }
                    }
                }
                // 宇宙稳手同样为 0 蓝 0 耗耐动作：若 Buff 面板高置信可读但无稳手，严禁猜测；
                // 无 Buff 面板时需精确吻合 CP 与耐久（res == 0）。
                if action == ExpertAction::StellarSteadyHand {
                    let buff_confirmed = obs.observed_buffs.as_ref().is_some_and(|ob| {
                        ob.cosmic_steady_hand > 0
                            || ob.has_confident_slot(CraftingBuffKind::CosmicSteadyHand)
                    });
                    let buff_denied = obs
                        .observed_buffs
                        .as_ref()
                        .is_some_and(|ob| ob.is_high_confidence() && ob.cosmic_steady_hand == 0);
                    if buff_denied
                        || (!buff_confirmed
                            && (obs.cp.is_none() || obs.durability.is_none() || res != 0))
                    {
                        continue;
                    }
                }
                // 纯 Buff/观察类（无耐久/进展/品质变化）：缺少 CP 观测时禁止凭空猜 Buff，有 CP 时要求 ±2 内；
                // 例外：非红/彩球且 `heart_and_soul_active` 处于激活态时，若完整身份 Buff 面板确认
                // 「专心致志」已消失，即使 `obs.cp` 暂时缺失或滞后 1 帧仍允许「秘诀」参与打分并清除专心致志。
                let no_numeric_delta = out.progress_gain == 0
                    && out.quality_gain == 0
                    && out.durability_cost == 0
                    && out.next_state.durability == from_state.durability;
                let hs_consumed_by_tricks = action == ExpertAction::TricksOfTheTrade
                    && from_state.buffs.heart_and_soul_active
                    && !matches!(
                        from_state.condition,
                        CraftCondition::Good | CraftCondition::Excellent
                    )
                    && obs.observed_buffs.as_ref().is_some_and(|ob| {
                        ob.has_complete_identities() && !ob.heart_and_soul_active
                    });
                if no_numeric_delta {
                    if hs_consumed_by_tricks {
                        if let Some(c) = obs.cp {
                            let cp_matches_next =
                                (i64::from(out.next_state.cp) - i64::from(c.current)).abs() <= 2;
                            let cp_lagged_at_prev =
                                (i64::from(from_state.cp) - i64::from(c.current)).abs() <= 2;
                            if !cp_matches_next && !cp_lagged_at_prev {
                                continue;
                            }
                            if !cp_matches_next && cp_lagged_at_prev {
                                let cp_penalty =
                                    (i64::from(out.next_state.cp) - i64::from(c.current)).abs()
                                        * 12;
                                res = (res - cp_penalty).max(0) + 10;
                            }
                        }
                    } else {
                        let Some(c) = obs.cp else {
                            continue;
                        };
                        if (i64::from(out.next_state.cp) - i64::from(c.current)).abs() > 2 {
                            continue;
                        }
                    }
                }
                let rank = self.tie_break_rank_from(from_state, action);
                candidates.push((res, rank, action, succeeded, out.next_state));
            }
        }

        candidates.sort_by_key(|c| (c.0, c.1));
        let mut tied_alts: Vec<(ExpertAction, ExpertState)> = Vec::new();
        let mut best: Option<(i64, InferredStep, ExpertState)> =
            candidates
                .first()
                .map(|&(res, _rank, action, succeeded, next_state)| {
                    // 三级置信度判定：低残差 (<= 15) 且无近似并列次优不同动作候选 (gap > 15) -> Exact，否则 Guessed
                    let runner_up_res = candidates.iter().find(|c| c.2 != action).map(|c| c.0);
                    let has_near_tie = runner_up_res.is_some_and(|r2| r2 <= res.saturating_add(15));
                    let confidence = if res <= 15 && !has_near_tie {
                        ActionConfidence::Exact
                    } else {
                        ActionConfidence::Guessed
                    };
                    // 收集数值残差完全平局且产生不同 Buff 状态的平行候选（例如 Innovation vs Veneration），
                    // 供下一步观测到实际品质/进展增量后自动回溯消歧
                    for &(cand_res, _, cand_act, _, cand_state) in candidates.iter().skip(1) {
                        if cand_res == res
                            && cand_act != action
                            && cand_state.buffs != next_state.buffs
                            && !tied_alts.iter().any(|(a, _)| *a == cand_act)
                        {
                            tied_alts.push((cand_act, cand_state));
                        }
                    }
                    (
                        res,
                        InferredStep {
                            from_step: from_state.step,
                            to_step: next_state.step,
                            action,
                            succeeded,
                            residual: res,
                            confidence,
                        },
                        next_state,
                    )
                });

        // 兜底 1：玩家在单帧抓帧间隔内连按「快速改革 + 加工类技能」（跳过同工次 innovation=1 中间帧）
        if self.spec.specialist
            && from_state.buffs.quick_innovation_available
            && from_state.buffs.innovation == 0
            && obs.quality.is_some_and(|q| q.current > from_state.quality)
            && let Some(qi_out) = ExpertSim::apply_step(
                from_state,
                &self.spec,
                ExpertAction::QuickInnovation,
                true,
                from_state.condition,
            )
        {
            let normal_best_res = best.as_ref().map(|(r, _, _)| *r).unwrap_or(i64::MAX);
            let mut qi_best: Option<(i64, InferredStep, ExpertState)> = None;
            for &action in ExpertAction::ALL {
                if !action.advances_step()
                    || !ExpertSim::is_legal(&qi_out.next_state, &self.spec, action)
                {
                    continue;
                }
                let Some(out) =
                    ExpertSim::apply_step(&qi_out.next_state, &self.spec, action, true, next_cond)
                else {
                    continue;
                };
                if out.quality_gain == 0 {
                    continue;
                }
                let res = score_observation_match(&out.next_state, obs);
                if qi_best.as_ref().is_none_or(|(br, _, _)| res < *br) {
                    qi_best = Some((
                        res,
                        InferredStep {
                            from_step: from_state.step,
                            to_step: out.next_state.step,
                            action,
                            succeeded: true,
                            residual: res,
                            confidence: ActionConfidence::Guessed,
                        },
                        out.next_state,
                    ));
                }
            }
            if let Some((qi_res, qi_step, qi_st)) = qi_best
                && qi_res <= 30
                && qi_res.saturating_add(80) < normal_best_res
            {
                best = Some((qi_res, qi_step, qi_st));
                tied_alts.clear();
            }
        }

        // 兜底 2：玩家在非红/彩球单帧抓帧间隔内连按「专心致志 + 集中加工/集中制作/秘诀」
        if self.spec.specialist
            && from_state.buffs.heart_and_soul_available
            && !from_state.buffs.heart_and_soul_active
            && !matches!(
                from_state.condition,
                CraftCondition::Good | CraftCondition::Excellent
            )
            && let Some(hs_out) = ExpertSim::apply_step(
                from_state,
                &self.spec,
                ExpertAction::HeartAndSoul,
                true,
                from_state.condition,
            )
        {
            let normal_best_res = best.as_ref().map(|(r, _, _)| *r).unwrap_or(i64::MAX);
            let mut hs_best: Option<(i64, InferredStep, ExpertState)> = None;
            for action in [
                ExpertAction::PreciseTouch,
                ExpertAction::IntensiveSynthesis,
                ExpertAction::TricksOfTheTrade,
            ] {
                if !ExpertSim::is_legal(&hs_out.next_state, &self.spec, action) {
                    continue;
                }
                let Some(out) =
                    ExpertSim::apply_step(&hs_out.next_state, &self.spec, action, true, next_cond)
                else {
                    continue;
                };
                let res = score_observation_match(&out.next_state, obs);
                if hs_best.as_ref().is_none_or(|(br, _, _)| res < *br) {
                    hs_best = Some((
                        res,
                        InferredStep {
                            from_step: from_state.step,
                            to_step: out.next_state.step,
                            action,
                            succeeded: true,
                            residual: res,
                            confidence: ActionConfidence::Guessed,
                        },
                        out.next_state,
                    ));
                }
            }
            if let Some((hs_res, hs_step, hs_st)) = hs_best
                && hs_res <= 20
                && hs_res.saturating_add(60) < normal_best_res
            {
                best = Some((hs_res, hs_step, hs_st));
                tied_alts.clear();
            }
        }

        // 残差过大说明可能状态脱同步，退回保守推进或结构匹配而非强行套用无关 Buff
        best.and_then(|(res, step, st)| (res <= 140).then_some((step, st, tied_alts)))
    }

    /// 结构化单步匹配（仅在常规数值匹配残差 > 140 且观测到实际非零 `Δprogress`/`Δquality` 时启用）：
    /// 依赖精确 `(Δdurability, Δcp, 进展/品质方向)` 识别刚按下的技能，防止因基础效率偏差过大导致 Buff 跟踪失效。
    fn match_single_step_structural(
        &self,
        obs: &SynthesisObservation,
    ) -> Option<(InferredStep, ExpertState)> {
        let actual_dp = obs
            .progress
            .map(|p| p.current.saturating_sub(self.state.progress))
            .unwrap_or(0);
        let actual_dq = obs
            .quality
            .map(|q| q.current.saturating_sub(self.state.quality))
            .unwrap_or(0);
        if actual_dp == 0 && actual_dq == 0 {
            return None;
        }
        let prog_capped = obs
            .progress
            .is_some_and(|p| p.current >= self.spec.max_progress);
        let qual_capped = obs
            .quality
            .is_some_and(|q| self.spec.max_quality > 0 && q.current >= self.spec.max_quality);
        let next_cond = obs.condition.unwrap_or(CraftCondition::Normal);

        let mut best: Option<(f64, InferredStep, ExpertState)> = None;
        for &action in ExpertAction::ALL {
            if !action.advances_step() || !ExpertSim::is_legal(&self.state, &self.spec, action) {
                continue;
            }
            let Some(out) = ExpertSim::apply_step(&self.state, &self.spec, action, true, next_cond)
            else {
                continue;
            };
            if let Some(d) = obs.durability
                && i64::from(out.next_state.durability) != i64::from(d.current)
            {
                continue;
            }
            if let Some(c) = obs.cp
                && (i64::from(out.next_state.cp) - i64::from(c.current)).abs() > 2
            {
                continue;
            }
            if !prog_capped && (actual_dp > 0) != (out.progress_gain > 0) {
                continue;
            }
            if !qual_capped && (actual_dq > 0) != (out.quality_gain > 0) {
                continue;
            }

            let mut log_err = 0.0f64;
            let mut terms = 0u32;
            if actual_dp > 0 && !prog_capped && out.progress_gain > 0 {
                let ratio = actual_dp as f64 / out.progress_gain as f64;
                if !(0.35..=3.0).contains(&ratio) {
                    continue;
                }
                log_err += ratio.ln().abs();
                terms += 1;
            }
            if actual_dq > 0 && !qual_capped && out.quality_gain > 0 {
                let ratio = actual_dq as f64 / out.quality_gain as f64;
                if !(0.35..=3.0).contains(&ratio) {
                    continue;
                }
                log_err += ratio.ln().abs();
                terms += 1;
            }
            if terms == 0 {
                continue;
            }
            let score = log_err / f64::from(terms);
            let res = score_observation_match(&out.next_state, obs);
            if best.as_ref().is_none_or(|(b_score, _, _)| score < *b_score) {
                best = Some((
                    score,
                    InferredStep {
                        from_step: self.state.step,
                        to_step: out.next_state.step,
                        action,
                        succeeded: true,
                        residual: res,
                        confidence: ActionConfidence::Guessed,
                    },
                    out.next_state,
                ));
            }
        }
        best.map(|(_, step, st)| (step, st))
    }

    /// 校验实测非零 `Δprogress` / `Δquality`（排除失手 0 增量与满条截断）：
    /// 严禁暗中改写 `spec.base_progress` / `spec.base_quality` 系数；
    /// 发现 >5% 偏差时仅触发明确 `efficiency_alert` 告警（提示检查三围 / 1.75x 开关并点「修正」）。
    fn check_and_calibrate_efficiency(
        &mut self,
        prev_state: &ExpertState,
        action: ExpertAction,
        succeeded: bool,
        obs: &SynthesisObservation,
    ) -> bool {
        if !succeeded {
            return false;
        }
        let actual_dp = obs
            .progress
            .map(|p| p.current.saturating_sub(prev_state.progress))
            .unwrap_or(0);
        let actual_dq = obs
            .quality
            .map(|q| q.current.saturating_sub(prev_state.quality))
            .unwrap_or(0);
        let prog_capped = obs
            .progress
            .is_some_and(|p| p.current >= self.spec.max_progress);
        let qual_capped = obs
            .quality
            .is_some_and(|q| self.spec.max_quality > 0 && q.current >= self.spec.max_quality);
        if (actual_dp == 0 || prog_capped) && (actual_dq == 0 || qual_capped) {
            return false;
        }

        let mut model_spec = self.spec.clone();
        model_spec.base_progress = self.model_base_progress;
        model_spec.base_quality = self.model_base_quality;
        let next_cond = obs.condition.unwrap_or(CraftCondition::Normal);
        let Some(model_out) =
            ExpertSim::apply_step(prev_state, &model_spec, action, true, next_cond)
        else {
            return false;
        };

        let is_fallback = matches!(
            self.spec.match_source,
            RecipeMatchSource::AutoFallbackEstimated { .. }
        );
        let has_direct_buffs = obs
            .observed_buffs
            .as_ref()
            .is_some_and(|b| b.is_high_confidence());
        let early_mid_join = !has_direct_buffs
            && self.joined_mid_craft
            && prev_state.step.saturating_sub(self.join_step) < 5;
        let alert_threshold = 0.05;

        let mut alert = self
            .efficiency_alert
            .clone()
            .unwrap_or(EfficiencyCalibrationAlert {
                observed_base_progress: None,
                expected_base_progress: self.model_base_progress,
                progress_deviation_pct: None,
                observed_base_quality: None,
                expected_base_quality: self.model_base_quality,
                quality_deviation_pct: None,
                auto_calibrated: false,
                warning_cn: None,
                splendorous_good_detected: false,
                info_cn: None,
            });
        alert.auto_calibrated = false;

        if actual_dp > 0 && !prog_capped && model_out.progress_gain > 0 {
            let ratio = actual_dp as f64 / model_out.progress_gain as f64;
            let looks_like_prejoin_buff = early_mid_join
                && !is_fallback
                && ((ratio - 1.5).abs() < 0.06
                    || (ratio - 2.0).abs() < 0.06
                    || (ratio - 2.5).abs() < 0.06);
            if !looks_like_prejoin_buff && (0.35..=3.0).contains(&ratio) {
                let implied = (ratio * f64::from(self.model_base_progress))
                    .round()
                    .clamp(1.0, 20_000.0) as u32;
                let dev = (f64::from(implied) - f64::from(self.model_base_progress))
                    / f64::from(self.model_base_progress.max(1));
                if dev.abs() > alert_threshold {
                    alert.observed_base_progress = Some(implied);
                    alert.progress_deviation_pct = Some((dev * 100.0) as f32);
                }
            }
        }

        if actual_dq > 0 && !qual_capped && model_out.quality_gain > 0 {
            let ratio = actual_dq as f64 / model_out.quality_gain as f64;
            let looks_like_prejoin_buff = early_mid_join && !is_fallback && ratio > 1.08;
            let is_good_step = prev_state.condition == CraftCondition::Good;

            if is_good_step {
                let mut handled_splendorous = false;
                if !self.spec.splendorous_good_bonus && !looks_like_prejoin_buff {
                    let cur_expected_dq = ExpertSim::quality_gain(prev_state, &self.spec, action);
                    if cur_expected_dq > 0 {
                        let good_ratio = actual_dq as f64 / cur_expected_dq as f64;
                        if (1.14..=1.19).contains(&good_ratio) {
                            alert.splendorous_good_detected = true;
                            alert.info_cn = Some(SPLENDOROUS_GOOD_DETECTED_HINT_CN.to_string());
                            handled_splendorous = true;
                        }
                    }
                }
                if !handled_splendorous
                    && !self.quality_verified_non_good
                    && alert.observed_base_quality.is_none()
                    && !looks_like_prejoin_buff
                    && (0.35..=3.0).contains(&ratio)
                {
                    let implied = (ratio * f64::from(self.model_base_quality))
                        .round()
                        .clamp(1.0, 20_000.0) as u32;
                    let dev = (f64::from(implied) - f64::from(self.model_base_quality))
                        / f64::from(self.model_base_quality.max(1));
                    if dev.abs() > alert_threshold {
                        alert.observed_base_quality = Some(implied);
                        alert.quality_deviation_pct = Some((dev * 100.0) as f32);
                    }
                }
            } else {
                if (ratio - 1.0).abs() < 0.02 {
                    self.quality_verified_non_good = true;
                }
                if !looks_like_prejoin_buff && (0.35..=3.0).contains(&ratio) {
                    let implied = (ratio * f64::from(self.model_base_quality))
                        .round()
                        .clamp(1.0, 20_000.0) as u32;
                    let dev = (f64::from(implied) - f64::from(self.model_base_quality))
                        / f64::from(self.model_base_quality.max(1));
                    if dev.abs() > alert_threshold {
                        alert.observed_base_quality = Some(implied);
                        alert.quality_deviation_pct = Some((dev * 100.0) as f32);
                    }
                }
            }
        }

        let p_warn = alert
            .progress_deviation_pct
            .filter(|pct| pct.abs() > 5.0)
            .map(|pct| {
                let obs_p = alert
                    .observed_base_progress
                    .unwrap_or(self.spec.base_progress);
                format!(
                    "基础进展偏差 ({pct:+.1}%，实测≈{obs_p} vs 模型{})",
                    alert.expected_base_progress
                )
            });
        let q_warn = alert
            .quality_deviation_pct
            .filter(|pct| pct.abs() > 5.0)
            .map(|pct| {
                let obs_q = alert
                    .observed_base_quality
                    .unwrap_or(self.spec.base_quality);
                format!(
                    "基础品质偏差 ({pct:+.1}%，实测≈{obs_q} vs 模型{})",
                    alert.expected_base_quality
                )
            });

        alert.warning_cn = match (p_warn, q_warn) {
            (Some(pw), Some(qw)) => {
                Some(format!("{pw}；{qw}，请核对职业/三围/1.75x开关并点「修正」"))
            }
            (Some(pw), None) => Some(format!("{pw}，请核对职业/三围/1.75x开关并点「修正」")),
            (None, Some(qw)) => Some(format!("{qw}，请核对职业/三围/1.75x开关并点「修正」")),
            (None, None) => None,
        };

        if alert.warning_cn.is_some() || alert.splendorous_good_detected || alert.info_cn.is_some()
        {
            self.efficiency_alert = Some(alert);
        }

        // 严禁隐式篡改 spec 效率系数
        false
    }

    fn detect_non_advancing_action(
        &mut self,
        obs: &SynthesisObservation,
    ) -> Option<(ExpertAction, ActionConfidence)> {
        let mut detected: Option<(ExpertAction, ActionConfidence)> = None;
        if let Some(ref ob) = obs.observed_buffs {
            let buff_conf = if ob.is_high_confidence() {
                ActionConfidence::Exact
            } else {
                ActionConfidence::Guessed
            };
            let obs_mm = if ob.is_high_confidence() {
                (ob.material_miracle > 0).then_some(ob.material_miracle)
            } else {
                ob.slots
                    .iter()
                    .find(|s| s.kind == CraftingBuffKind::MaterialMiracle && s.name_score >= 0.55)
                    .map(|s| s.value.unwrap_or(45))
            };
            if let Some(mm_secs) = obs_mm
                && self.state.material_miracle_left == 0
            {
                self.state.material_miracle_left = mm_secs.min(45);
                self.state.material_miracle_charges =
                    self.state.material_miracle_charges.saturating_sub(1);
                self.material_miracle_uses_this_craft =
                    self.material_miracle_uses_this_craft.saturating_add(1);
                self.state.buffs.combo = craft_sim::ExpertCombo::None;
                self.history.push(InferredStep {
                    from_step: self.state.step,
                    to_step: self.state.step,
                    action: ExpertAction::MaterialMiracle,
                    succeeded: true,
                    residual: 0,
                    confidence: buff_conf,
                });
                detected = Some((ExpertAction::MaterialMiracle, buff_conf));
            }

            let obs_fa = if ob.is_high_confidence() {
                (ob.final_appraisal > 0).then_some(ob.final_appraisal)
            } else {
                ob.slots
                    .iter()
                    .find(|s| s.kind == CraftingBuffKind::FinalAppraisal && s.name_score >= 0.55)
                    .and_then(|s| s.value)
            };
            let cp_drop_fa = obs.cp.is_none_or(|c| {
                let d = i64::from(self.state.cp) - i64::from(c.current);
                (0..=1).contains(&d)
            });
            if let Some(fa_turns) = obs_fa
                && self.state.buffs.final_appraisal == 0
                && cp_drop_fa
            {
                self.state.buffs.final_appraisal = fa_turns.min(7);
                self.state.buffs.combo = craft_sim::ExpertCombo::None;
                self.history.push(InferredStep {
                    from_step: self.state.step,
                    to_step: self.state.step,
                    action: ExpertAction::FinalAppraisal,
                    succeeded: true,
                    residual: 0,
                    confidence: buff_conf,
                });
                detected = Some((ExpertAction::FinalAppraisal, buff_conf));
            }
        }

        let cp_unchanged = obs
            .cp
            .is_none_or(|c| (i64::from(c.current) - i64::from(self.state.cp)).abs() <= 2);

        let Some(ref ob) = obs.observed_buffs else {
            return detected;
        };
        let buff_conf = if ob.is_high_confidence() {
            ActionConfidence::Exact
        } else {
            ActionConfidence::Guessed
        };
        let obs_innovation = if ob.is_high_confidence() {
            Some(ob.innovation)
        } else {
            ob.slots
                .iter()
                .find(|s| s.kind == CraftingBuffKind::Innovation && s.name_score >= 0.55)
                .and_then(|s| s.value)
        };
        let obs_heart_and_soul = if ob.is_high_confidence() {
            ob.heart_and_soul_active
        } else {
            ob.slots
                .iter()
                .any(|s| s.kind == CraftingBuffKind::HeartAndSoul && s.name_score >= 0.55)
        };

        // 同工次内改革从 0 跃迁为正数且无常规改革 CP 扣减 → 精确扣除「快速改革」一次性次数
        if let Some(inno) = obs_innovation
            && self.state.buffs.innovation == 0
            && inno > 0
            && cp_unchanged
        {
            self.state.buffs.innovation = inno;
            self.state.buffs.quick_innovation_available = false;
            self.history.push(InferredStep {
                from_step: self.state.step,
                to_step: self.state.step,
                action: ExpertAction::QuickInnovation,
                succeeded: true,
                residual: 0,
                confidence: buff_conf,
            });
            detected = Some((ExpertAction::QuickInnovation, buff_conf));
        }

        // 同工次内出现「专心致志」Buff → 精确扣除「专心致志」一次性次数
        if obs_heart_and_soul && !self.state.buffs.heart_and_soul_active {
            self.state.buffs.heart_and_soul_active = true;
            self.state.buffs.heart_and_soul_available = false;
            self.history.push(InferredStep {
                from_step: self.state.step,
                to_step: self.state.step,
                action: ExpertAction::HeartAndSoul,
                succeeded: true,
                residual: 0,
                confidence: buff_conf,
            });
            detected = Some((ExpertAction::HeartAndSoul, buff_conf));
        }

        detected
    }

    fn fallback_advance_ticks(&mut self, steps: u16) {
        let dec = steps.min(255) as u8;
        self.state.buffs.waste_not = self.state.buffs.waste_not.saturating_sub(dec);
        self.state.buffs.innovation = self.state.buffs.innovation.saturating_sub(dec);
        self.state.buffs.veneration = self.state.buffs.veneration.saturating_sub(dec);
        self.state.buffs.great_strides = self.state.buffs.great_strides.saturating_sub(dec);
        self.state.buffs.muscle_memory = self.state.buffs.muscle_memory.saturating_sub(dec);
        self.state.buffs.manipulation = self.state.buffs.manipulation.saturating_sub(dec);
        self.state.buffs.final_appraisal = self.state.buffs.final_appraisal.saturating_sub(dec);
        self.state.steady_hand_left = self.state.steady_hand_left.saturating_sub(dec);
        self.state.material_miracle_left = self
            .state
            .material_miracle_left
            .saturating_sub(dec.saturating_mul(3));
        self.state.buffs.expedience = false;
        self.state.buffs.combo = ExpertCombo::None;
    }

    /// 当当前追踪状态带有减耐/掌握 Buff 却无法匹配单步观测时，尝试清空这些高危 Buff 后重新匹配，
    /// 若残差极低（<= 40）说明原有减耐 Buff 为脱同步幻觉，立刻自愈纠正。
    fn try_match_without_durability_buffs(
        &self,
        obs: &SynthesisObservation,
    ) -> Option<(InferredStep, ExpertState)> {
        let b = self.state.buffs;
        if b.waste_not == 0 && b.manipulation == 0 && !b.trained_perfection_active {
            return None;
        }
        let mut clean = self.clone();
        clean.state.buffs.waste_not = 0;
        clean.state.buffs.manipulation = 0;
        clean.state.buffs.trained_perfection_active = false;
        let (step, next_state) = clean.match_single_step(obs)?;
        (step.residual <= 40).then_some((step, next_state))
    }

    /// 回退推进后按实测耐久变化清理与事实直接矛盾的减耐/掌握 Buff
    fn reconcile_durability_buff_contradictions(
        &mut self,
        prev_state: &ExpertState,
        obs: &SynthesisObservation,
    ) {
        let Some(d) = obs.durability else {
            return;
        };
        let obs_dur = d.current as u16;
        if prev_state.buffs.trained_perfection_active && obs_dur < prev_state.durability {
            self.state.buffs.trained_perfection_active = false;
        }
        let dur_drop = prev_state.durability.saturating_sub(obs_dur);
        // 单步掉耐 >= 10 且非减半，说明不存在俭约/掌握/绝技（至少在常规 10 耐动作下直接矛盾）
        if dur_drop >= 10 {
            self.state.buffs.waste_not = 0;
            self.state.buffs.manipulation = 0;
            self.state.buffs.trained_perfection_active = false;
        } else if dur_drop == 0 && obs_dur == prev_state.durability {
            let no_pq = obs
                .progress
                .is_none_or(|p| p.current == prev_state.progress)
                && obs.quality.is_none_or(|q| q.current == prev_state.quality);
            if no_pq && prev_state.durability < self.spec.max_durability {
                // 0 耗耐动作却没有获得掌握 +5 回耐，说明掌握并未生效
                self.state.buffs.manipulation = 0;
            }
        }
    }
}

#[inline]
fn is_one_to_seven_confusion(expected: u16, observed: u16) -> bool {
    if expected == observed {
        return false;
    }
    let exp_s = expected.to_string();
    let obs_s = observed.to_string();
    if exp_s.len() != obs_s.len() {
        return false;
    }
    let mut saw_1_to_7 = false;
    for (e, o) in exp_s.bytes().zip(obs_s.bytes()) {
        if e == o {
            continue;
        }
        if e == b'1' && o == b'7' {
            saw_1_to_7 = true;
        } else {
            return false;
        }
    }
    saw_1_to_7
}

#[inline]
fn correct_step_one_to_seven_jump(prev_step: u16, raw_step: u16) -> Option<u16> {
    if raw_step <= prev_step.saturating_add(2) {
        return None;
    }
    for delta in [1u16, 2u16] {
        let cand = prev_step.saturating_add(delta);
        if is_one_to_seven_confusion(cand, raw_step) {
            return Some(cand);
        }
    }
    None
}

#[inline]
fn is_durability_saving_action(action: ExpertAction) -> bool {
    matches!(
        action,
        ExpertAction::WasteNot
            | ExpertAction::WasteNot2
            | ExpertAction::Manipulation
            | ExpertAction::TrainedPerfection
    )
}

fn score_observation_match(candidate: &ExpertState, obs: &SynthesisObservation) -> i64 {
    let mut err = 0i64;
    if let Some(d) = obs.durability {
        err += (i64::from(candidate.durability) - i64::from(d.current)).abs() * 14;
    }
    if let Some(c) = obs.cp {
        err += (i64::from(candidate.cp) - i64::from(c.current)).abs() * 12;
    }
    if let Some(p) = obs.progress {
        let dp = (i64::from(candidate.progress) - i64::from(p.current)).abs();
        // 允许极小浮点取整偏差（±2）
        err += (dp - 2).max(0);
    }
    if let Some(q) = obs.quality {
        let dq = (i64::from(candidate.quality) - i64::from(q.current)).abs();
        err += (dq - 2).max(0);
    }
    if let Some(ref ob) = obs.observed_buffs {
        if ob.is_high_confidence() {
            let b = &candidate.buffs;
            err += (i64::from(b.inner_quiet) - i64::from(ob.inner_quiet)).abs() * 30;
            err += (i64::from(b.muscle_memory) - i64::from(ob.muscle_memory)).abs() * 35;
            err += (i64::from(b.manipulation) - i64::from(ob.manipulation)).abs() * 35;
            err += (i64::from(b.waste_not) - i64::from(ob.waste_not)).abs() * 35;
            err += (i64::from(b.veneration) - i64::from(ob.veneration)).abs() * 40;
            err += (i64::from(b.innovation) - i64::from(ob.innovation)).abs() * 40;
            err += (i64::from(b.great_strides) - i64::from(ob.great_strides)).abs() * 35;
            if b.heart_and_soul_active != ob.heart_and_soul_active {
                err += 40;
            }
            if b.trained_perfection_active != ob.trained_perfection_active {
                err += 40;
            }
            if b.expedience != ob.expedience {
                err += 35;
            }
            err += (i64::from(b.final_appraisal) - i64::from(ob.final_appraisal)).abs() * 35;
            err += (i64::from(candidate.steady_hand_left) - i64::from(ob.cosmic_steady_hand)).abs()
                * 40;
            let cand_mm = candidate.material_miracle_left;
            let obs_mm = ob.material_miracle;
            if (cand_mm > 0) != (obs_mm > 0) {
                err += 45;
            } else if cand_mm > 0 {
                let mm_diff = (i64::from(cand_mm) - i64::from(obs_mm)).abs();
                err += (mm_diff - 3).max(0) * 5;
            }
        } else {
            // 逐槽容错打分：即使面板上存在其他未识别槽位（`unrecognized_slots > 0`），
            // 仍用每一个高置信识别出的槽位参与候选动作打分（例如在有遮挡槽时依然能区分改革 vs 崇敬）。
            let b = &candidate.buffs;
            if ob.has_confident_inner_quiet()
                && let Some(obs_iq) = ob.confident_slot_value(CraftingBuffKind::InnerQuiet)
            {
                err += (i64::from(b.inner_quiet) - i64::from(obs_iq.min(10))).abs() * 30;
            }
            if let Some(v) = ob.confident_slot_value(CraftingBuffKind::MuscleMemory) {
                err += (i64::from(b.muscle_memory) - i64::from(v)).abs() * 35;
            }
            if let Some(v) = ob.confident_slot_value(CraftingBuffKind::Manipulation) {
                err += (i64::from(b.manipulation) - i64::from(v)).abs() * 35;
            }
            let obs_wn = match (
                ob.confident_slot_value(CraftingBuffKind::WasteNot),
                ob.confident_slot_value(CraftingBuffKind::WasteNot2),
            ) {
                (Some(a), Some(b_v)) => Some(a.max(b_v)),
                (Some(a), None) => Some(a),
                (None, Some(b_v)) => Some(b_v),
                (None, None) => None,
            };
            if let Some(v) = obs_wn {
                err += (i64::from(b.waste_not) - i64::from(v)).abs() * 35;
            }
            if let Some(v) = ob.confident_slot_value(CraftingBuffKind::Veneration) {
                err += (i64::from(b.veneration) - i64::from(v)).abs() * 40;
            }
            if let Some(v) = ob.confident_slot_value(CraftingBuffKind::Innovation) {
                err += (i64::from(b.innovation) - i64::from(v)).abs() * 40;
            }
            if let Some(v) = ob.confident_slot_value(CraftingBuffKind::GreatStrides) {
                err += (i64::from(b.great_strides) - i64::from(v)).abs() * 35;
            }
            if ob.has_complete_identities() {
                if b.heart_and_soul_active != ob.heart_and_soul_active {
                    err += 40;
                }
                if b.trained_perfection_active != ob.trained_perfection_active {
                    err += 40;
                }
                if b.expedience != ob.expedience {
                    err += 35;
                }
            } else {
                if ob.has_confident_slot(CraftingBuffKind::HeartAndSoul) && !b.heart_and_soul_active
                {
                    err += 40;
                }
                if ob.has_confident_slot(CraftingBuffKind::TrainedPerfection)
                    && !b.trained_perfection_active
                {
                    err += 40;
                }
                if ob.has_confident_slot(CraftingBuffKind::Expedience) && !b.expedience {
                    err += 35;
                }
            }
            if let Some(v) = ob.confident_slot_value(CraftingBuffKind::FinalAppraisal) {
                err += (i64::from(b.final_appraisal) - i64::from(v.min(7))).abs() * 35;
            }
            if let Some(slot) = ob.confident_slot(CraftingBuffKind::CosmicSteadyHand) {
                let v = slot.value.unwrap_or(1).clamp(1, 5);
                err += (i64::from(candidate.steady_hand_left) - i64::from(v)).abs() * 40;
            }
            if let Some(slot) = ob.confident_slot(CraftingBuffKind::MaterialMiracle) {
                let cand_mm = candidate.material_miracle_left;
                if cand_mm == 0 {
                    err += 45;
                } else if let Some(obs_mm) = slot.value {
                    let mm_diff = (i64::from(cand_mm) - i64::from(obs_mm.min(45))).abs();
                    err += (mm_diff - 3).max(0) * 5;
                }
            }
        }
    }
    err
}

fn u32_to_ascii_digits(mut val: u32) -> ([u8; 10], usize) {
    let mut rev = [0u8; 10];
    let mut len = 0usize;
    if val == 0 {
        rev[0] = b'0';
        return (rev, 1);
    }
    while val > 0 && len < rev.len() {
        rev[len] = b'0' + (val % 10) as u8;
        val /= 10;
        len += 1;
    }
    let mut out = [0u8; 10];
    for i in 0..len {
        out[i] = rev[len - 1 - i];
    }
    (out, len)
}

/// 判断 `raw` 是否是 `candidate` 在 OCR 丢高位（如 `4410 -> 410`、`11250 -> 1250`）
/// 或粘连吞掉任意 1 位数字（如 `3440 -> 340`、`14410 -> 1410`）后的结果。
fn is_digit_drop_of(raw: u32, candidate: u32) -> bool {
    if candidate <= raw {
        return false;
    }
    let (raw_buf, raw_len) = u32_to_ascii_digits(raw);
    let (cand_buf, cand_len) = u32_to_ascii_digits(candidate);
    let r = &raw_buf[..raw_len];
    let c = &cand_buf[..cand_len];
    if cand_len > raw_len && c.ends_with(r) {
        return true;
    }
    if cand_len == raw_len + 1 {
        let mut ri = 0usize;
        let mut skipped = false;
        for &ch in c {
            if ri < raw_len && ch == r[ri] {
                ri += 1;
            } else if !skipped {
                skipped = true;
            } else {
                return false;
            }
        }
        return ri == raw_len;
    }
    false
}
