use craft_sim::{CraftActionMask, DoHJob, ExpertAction};
use ffprofile::{
    AddonGeometryProjector, DutyActionLayoutMode, FfxivProfileSnapshot, GeometryCalibration,
    PixelRect, Shortcut,
};
use icexiv_data::dat::KeybindData;
use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::actions::{action_level_requirement, resolve_hotbar_action};

/// 直接从 `KEYBIND.DAT` 的公开 `bindings` 字段读取任务指令 1（左格 / 宇宙稳手）快捷键：
/// 优先 `HOTBAR_CONTENTS_ACT_L`，兼容回退 `CONTENT_ACTION_1` / `CONTENTS_ACTION_1`。
pub fn duty_action_1_shortcut(keybind: &KeybindData) -> Option<Shortcut> {
    for key in [
        "HOTBAR_CONTENTS_ACT_L",
        "CONTENT_ACTION_1",
        "CONTENTS_ACTION_1",
    ] {
        if let Some(s) = keybind
            .bindings
            .get(key)
            .and_then(|b| b.preferred_shortcut())
        {
            return Some(s);
        }
    }
    None
}

/// 约 0.05ms 轻量视觉判别 `_ActionContents` 当前为单槽（`Single`）或双槽（`Dual`）形态：
/// - 在 180×120 逻辑空间的 `y ∈ [26..74]` 上测量左翼 `[38..66]`、中缝 `[87..92]`、
///   右翼 `[118..141]` 以及单槽中心框 `[68..116]` 的边缘梯度能量；
/// - 视觉低置信或区域越界/遮挡时安全回退语义先验 `prior`。
pub fn detect_duty_action_layout_mode(
    frame: &RgbaImage,
    widget_rect: PixelRect,
    prior: DutyActionLayoutMode,
) -> (DutyActionLayoutMode, f32) {
    let (fw, fh) = frame.dimensions();
    if widget_rect.width < 36.0
        || widget_rect.height < 24.0
        || widget_rect.x < 0.0
        || widget_rect.y < 0.0
        || widget_rect.x + widget_rect.width > fw as f32 + 1.0
        || widget_rect.y + widget_rect.height > fh as f32 + 1.0
    {
        return (prior, 0.0);
    }

    let sx = widget_rect.width / DutyActionLayoutMode::WIDGET_BASE_WIDTH;
    let sy = widget_rect.height / DutyActionLayoutMode::WIDGET_BASE_HEIGHT;

    let sample_luma = |lx: f32, ly: f32| -> f32 {
        let px = (widget_rect.x + lx * sx)
            .round()
            .clamp(0.0, (fw.saturating_sub(1)) as f32) as u32;
        let py = (widget_rect.y + ly * sy)
            .round()
            .clamp(0.0, (fh.saturating_sub(1)) as f32) as u32;
        let p = frame.get_pixel(px, py);
        0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
    };

    let band_edge_energy = |lx0: f32, lx1: f32, ly0: f32, ly1: f32| -> f32 {
        let mut sum = 0.0f32;
        let mut cnt = 0u32;
        let mut ly = ly0;
        while ly <= ly1 {
            let mut lx = lx0;
            while lx <= lx1 {
                let c = sample_luma(lx, ly);
                let rx = sample_luma((lx + 2.0).min(179.0), ly);
                let dy = sample_luma(lx, (ly + 2.0).min(119.0));
                sum += (rx - c).abs() + (dy - c).abs();
                cnt += 1;
                lx += 3.0;
            }
            ly += 3.0;
        }
        if cnt > 0 { sum / cnt as f32 } else { 0.0 }
    };

    // 左右双槽外翼带（仅双槽在此区间有按钮金框与技能图标）
    let left_wing = band_edge_energy(38.0, 65.0, 26.0, 74.0);
    let right_wing = band_edge_energy(118.0, 141.0, 26.0, 74.0);
    // 单槽正中图标与边框带
    let center_box = band_edge_energy(70.0, 114.0, 26.0, 74.0);
    // 双槽两按钮之间的中缝带（双槽为空隙，单槽为唯一图标正中心）
    let center_gap = band_edge_energy(87.0, 92.0, 30.0, 68.0);
    // 顶部空白区作为背景噪声基线
    let bg_noise = band_edge_energy(30.0, 150.0, 4.0, 16.0);

    let min_wing = left_wing.min(right_wing);
    let max_wing = left_wing.max(right_wing);
    let wing_excess = (min_wing - bg_noise).max(0.0);
    let center_excess = (center_box - bg_noise).max(0.0);
    let gap_ratio = center_gap / min_wing.max(1.0);

    // 双槽判定：左右两翼同时具有显著高于背景的边缘能量（且中缝能量不压过双翼）
    if wing_excess >= 10.0 && min_wing >= 12.0 && gap_ratio <= 1.25 {
        let conf = ((wing_excess / (wing_excess + 12.0)) * (1.2 - 0.2 * gap_ratio.min(1.0)))
            .clamp(0.55, 0.99);
        return (DutyActionLayoutMode::Dual, conf);
    }

    // 单槽判定：正中区域有清晰按钮边缘，而左右两翼均明显安静
    if center_excess >= 10.0 && center_box >= 12.0 && max_wing < center_box * 0.50 {
        let ratio = (1.0 - max_wing / center_box.max(1.0)).clamp(0.0, 1.0);
        let conf = (0.55 + 0.44 * ratio).clamp(0.55, 0.99);
        return (DutyActionLayoutMode::Single, conf);
    }

    // 遮挡或背景纹理过杂时安全回退语义先验
    (prior, 0.25)
}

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

    /// 使用显式 `buffer_to_game_scale` 构建某生产职业的技能派发表（默认双槽 `_ActionContents` 先验）
    pub fn build_with_scale(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
    ) -> Self {
        Self::build_with_scale_and_duty_mode(
            job,
            snapshot,
            frame_size,
            calibration,
            buffer_to_game_scale,
            DutyActionLayoutMode::Dual,
        )
    }

    /// 使用显式 `buffer_to_game_scale` 与 `_ActionContents` 单/双槽模式构建某生产职业的技能派发表
    pub fn build_with_scale_and_duty_mode(
        job: DoHJob,
        snapshot: &FfxivProfileSnapshot,
        frame_size: (u32, u32),
        calibration: GeometryCalibration,
        buffer_to_game_scale: f32,
        duty_mode: DutyActionLayoutMode,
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

        // 宇宙稳手（StellarSteadyHand）派发优先级：
        // 1. 常规热键栏已放 `Action 46843` / `GeneralAction 26` 且绑定了快捷键（保持原状）；
        // 2. `_ActionContents` 任务指令 1（双槽左格 / 单槽居中格）：
        //    - 已绑 `HOTBAR_CONTENTS_ACT_L` -> `Keybind { bar: 255, slot: 0, projected_rect }`；
        //    - 未绑快捷键但 `_ActionContents` 可投影 -> `HotbarClick { bar: 255, slot: 0, projected_rect }`
        //      （绝不误报「未在快捷栏」，且 Overlay 精准高亮按钮）；
        // 3. 常规热键栏未绑快捷键的 `46843` / `GeneralAction 26` -> `HotbarClick`（若 `_ActionContents` 不可用）。
        if let Some((_, steady)) = best
            .iter_mut()
            .find(|(a, _)| *a == ExpertAction::StellarSteadyHand)
            && !steady.is_keybind()
        {
            let duty_rect = projector.project_duty_action_slot(duty_mode, 0);
            if let Some(shortcut) = duty_action_1_shortcut(&snapshot.keybind) {
                *steady = ActionDispatch::Keybind {
                    shortcut,
                    bar: 255,
                    slot: 0,
                    projected_rect: duty_rect,
                };
            } else if let Some(projected_rect) = duty_rect {
                *steady = ActionDispatch::HotbarClick {
                    bar: 255,
                    slot: 0,
                    projected_rect,
                };
            }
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
