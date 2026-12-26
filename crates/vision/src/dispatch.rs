use craft_sim::{CraftActionMask, DoHJob, ExpertAction};
use ffprofile::Shortcut;
use ffprofile::{AddonGeometryProjector, FfxivProfileSnapshot, GeometryCalibration, PixelRect};
use serde::{Deserialize, Serialize};

use crate::actions::{action_level_requirement, resolve_hotbar_action};

/// 单个制作技能的外部执行通道
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ActionDispatch {
    /// 优先：已绑定快捷键（含可选槽位预测框用于可视化调试）
    Keybind {
        shortcut: Shortcut,
        bar: u8,
        slot: u8,
        projected_rect: Option<PixelRect>,
    },
    /// 兜底：无快捷键但在热键栏可见，使用预测像素框点击
    HotbarClick {
        bar: u8,
        slot: u8,
        projected_rect: PixelRect,
    },
    /// 未出现在该职业生效热键栏中
    Missing,
}

impl ActionDispatch {
    pub fn is_available(&self) -> bool {
        !matches!(self, Self::Missing)
    }

    pub fn is_keybind(&self) -> bool {
        matches!(self, Self::Keybind { .. })
    }

    fn priority_rank(&self) -> u8 {
        match self {
            Self::Keybind { shortcut, .. } if shortcut.key.is_keyboard_key() => 3,
            Self::Keybind { .. } => 2,
            Self::HotbarClick { .. } => 1,
            Self::Missing => 0,
        }
    }
}

/// 某职业在特定窗口分辨率下的完整技能派发表
#[derive(Debug, Clone)]
pub struct SkillDispatchTable {
    pub job: DoHJob,
    pub frame_size: (u32, u32),
    entries: Vec<(ExpertAction, ActionDispatch)>,
}

impl SkillDispatchTable {
    /// 从已解码的 FF14 配置快照构建某生产职业的技能派发表（包含全量 35 个 [`ExpertAction`]）
    pub fn build(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
    ) -> Self {
        Self::build_with_scale(job, snapshot, frame_size, calibration, 1.0)
    }

    /// 使用显式 `buffer_to_game_scale` 构建某生产职业的技能派发表
    pub fn build_with_scale(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) -> Self {
        let projector =
            AddonGeometryProjector::new(&snapshot.addon, &snapshot.cfg, frame_size, calibration)
                .with_buffer_to_game_scale(buffer_to_game_scale);
        let effective_slots = snapshot
            .hotbar
            .effective_slots_for_job(job.class_job_id(), &snapshot.common);

        let mut best: Vec<(ExpertAction, ActionDispatch)> = ExpertAction::ALL
            .iter()
            .copied()
            .map(|action| (action, ActionDispatch::Missing))
            .collect();

        for slot in effective_slots {
            let Some(action) = resolve_hotbar_action(job, slot.cmd_type, slot.cmd_id) else {
                continue;
            };
            let rect = projector.project_hotbar_slot(slot.hotbar_id, slot.slot_id);
            let candidate = if let Some(shortcut) = snapshot
                .keybind
                .hotbar_shortcut(slot.hotbar_id, slot.slot_id)
            {
                ActionDispatch::Keybind {
                    shortcut,
                    bar: slot.hotbar_id,
                    slot: slot.slot_id,
                    projected_rect: rect,
                }
            } else if let Some(projected_rect) = rect {
                ActionDispatch::HotbarClick {
                    bar: slot.hotbar_id,
                    slot: slot.slot_id,
                    projected_rect,
                }
            } else {
                continue;
            };

            if let Some((_, existing)) = best.iter_mut().find(|(a, _)| *a == action)
                && candidate.priority_rank() > existing.priority_rank()
            {
                *existing = candidate;
            }
        }

        // 冒进（DaringTouch）在 FF14 7.0 中不能单独拖上热键栏，由仓促（HastyTouch）在「冒进预备」时原位替换，
        // 因此只要热键栏摆放了仓促，冒进即自动继承其槽位、快捷键与 Overlay 高亮坐标。
        let hasty_dispatch = best
            .iter()
            .find(|(a, _)| *a == ExpertAction::HastyTouch)
            .map(|(_, d)| d.clone())
            .unwrap_or(ActionDispatch::Missing);
        if let Some((_, daring)) = best
            .iter_mut()
            .find(|(a, _)| *a == ExpertAction::DaringTouch)
            && hasty_dispatch.is_available()
            && hasty_dispatch.priority_rank() >= daring.priority_rank()
        {
            *daring = hasty_dispatch;
        }

        // 若宇宙稳手（任务指令 2）未放在常规热键栏但绑定了 HOTBAR_CONTENTS_ACT_R，则接入快捷键
        if let Some((_, steady)) = best
            .iter_mut()
            .find(|(a, _)| *a == ExpertAction::StellarSteadyHand)
            && !steady.is_available()
            && let Some(shortcut) = snapshot.keybind.duty_action_2_shortcut()
        {
            *steady = ActionDispatch::Keybind {
                shortcut,
                bar: 255,
                slot: 1,
                projected_rect: None,
            };
        }

        Self {
            job,
            frame_size,
            entries: best,
        }
    }

    /// 供测试或自定义构造直接创建派发表
    pub fn from_entries(
        job: DoHJob,
        frame_size: (u32, u32),
        entries: Vec<(ExpertAction, ActionDispatch)>,
    ) -> Self {
        Self {
            job,
            frame_size,
            entries,
        }
    }

    pub fn get(&self, action: ExpertAction) -> &ActionDispatch {
        self.entries
            .iter()
            .find(|(a, _)| *a == action)
            .map(|(_, d)| d)
            .unwrap_or(&ActionDispatch::Missing)
    }

    pub fn entries(&self) -> &[(ExpertAction, ActionDispatch)] {
        &self.entries
    }

    /// 定位专精技能「设计变动」在当前职业热键栏中的派发通道
    pub fn find_careful_observation(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
    ) -> ActionDispatch {
        Self::build(job, snapshot, frame_size, calibration)
            .get(ExpertAction::CarefulObservation)
            .clone()
    }

    /// 生成 [`CraftActionMask`]（仅包含热键栏实际可派发的技能；
    /// 只要热键栏有 `HastyTouch`，`DaringTouch` 自动原位继承可用）
    pub fn action_mask(&self) -> CraftActionMask {
        let mut mask = CraftActionMask::none();
        for (action, dispatch) in &self.entries {
            if dispatch.is_available() {
                mask = mask.add(*action);
            }
        }
        if mask.has(ExpertAction::HastyTouch) {
            mask = mask.add(ExpertAction::DaringTouch);
        }
        mask
    }

    /// 按职业等级过滤生成 [`CraftActionMask`]（热键栏有 `HastyTouch` 且等级 >= 96 时自动包含 `DaringTouch`）
    pub fn action_mask_for_level(&self, job_level: u8) -> CraftActionMask {
        let mut mask = CraftActionMask::none();
        for (action, dispatch) in &self.entries {
            if dispatch.is_available() && action_level_requirement(*action) <= job_level {
                mask = mask.add(*action);
            }
        }
        if mask.has(ExpertAction::HastyTouch)
            && action_level_requirement(ExpertAction::DaringTouch) <= job_level
        {
            mask = mask.add(ExpertAction::DaringTouch);
        }
        mask
    }

    /// 统计 `(快捷键数, 仅点击数, 缺失数)`
    pub fn summary_counts(&self) -> (usize, usize, usize) {
        let mut keybind = 0;
        let mut click = 0;
        let mut missing = 0;
        for (_, d) in &self.entries {
            match d {
                ActionDispatch::Keybind { .. } => keybind += 1,
                ActionDispatch::HotbarClick { .. } => click += 1,
                ActionDispatch::Missing => missing += 1,
            }
        }
        (keybind, click, missing)
    }

    /// 检查在目标职业等级下缺失的关键常用制作技能
    pub fn missing_core_actions(&self, job_level: u8) -> Vec<ExpertAction> {
        const CORE: &[ExpertAction] = &[
            ExpertAction::BasicSynthesis,
            ExpertAction::BasicTouch,
            ExpertAction::MasterMend,
            ExpertAction::WasteNot,
            ExpertAction::Veneration,
            ExpertAction::StandardTouch,
            ExpertAction::GreatStrides,
            ExpertAction::Innovation,
            ExpertAction::WasteNot2,
            ExpertAction::ByregotsBlessing,
            ExpertAction::MuscleMemory,
            ExpertAction::CarefulSynthesis,
            ExpertAction::Manipulation,
            ExpertAction::PrudentTouch,
            ExpertAction::AdvancedTouch,
            ExpertAction::Reflect,
            ExpertAction::PreparatoryTouch,
            ExpertAction::Groundwork,
            ExpertAction::DelicateSynthesis,
            ExpertAction::PrudentSynthesis,
            ExpertAction::TrainedFinesse,
            ExpertAction::RefinedTouch,
            ExpertAction::ImmaculateMend,
            ExpertAction::TrainedPerfection,
        ];

        CORE.iter()
            .copied()
            .filter(|&a| action_level_requirement(a) <= job_level && !self.get(a).is_available())
            .collect()
    }
}
