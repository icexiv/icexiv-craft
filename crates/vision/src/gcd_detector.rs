use std::time::Instant;

use craft_sim::ExpertAction;
use ffprofile::PixelRect;
use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::icon_availability::{
    BRIGHT_REFERENCE_GAIN_DARK_REJECT_MIN, BRIGHT_REFERENCE_GAIN_MAX, BRIGHT_REFERENCE_GAIN_MIN,
    IconSampleRegion, sample_icon_luminance_chroma, sample_region_within_frame,
    shipped_job_invariant_hotbar_bright_v,
};
use crate::{ActionDispatch, SkillDispatchTable};

/// 永远可用、无前提条件/无回合限制/不受俭约与球色置灰影响的常驻制作技能及其基础 CP 消耗
///
/// 排序优先覆盖 0 CP 与低 CP 技能，确保即便在制作尾声低 CP 时仍尽可能保留足够多的亮态监控槽位。
/// 刻意避开：
/// - 条件球技（秘诀 / 集中加工 / 集中制作）
/// - 仅首步可用（坚信 / 闲静 / 工匠的神技）
/// - 依赖内静层数（比尔格的祝福 / 坯料精加工）
/// - 一次性专精/高难技（工匠的绝技 / 专心致志 / 快捷改革 / 宇宙稳手）
/// - 俭约期间会变灰的技能（俭约制作 / 俭约加工）
/// - 连击前提技能（精炼加工）
pub const ALWAYS_AVAILABLE_GCD_ACTIONS: &[(ExpertAction, u16)] = &[
    (ExpertAction::BasicSynthesis, 0),
    (ExpertAction::HastyTouch, 0),
    (ExpertAction::RapidSynthesis, 0),
    (ExpertAction::CarefulSynthesis, 7),
    (ExpertAction::Observe, 7),
    (ExpertAction::BasicTouch, 18),
    (ExpertAction::Groundwork, 18),
    (ExpertAction::Veneration, 18),
    (ExpertAction::Innovation, 18),
    (ExpertAction::GreatStrides, 32),
    (ExpertAction::DelicateSynthesis, 32),
    (ExpertAction::PreparatoryTouch, 40),
    (ExpertAction::WasteNot, 56),
    (ExpertAction::MasterMend, 88),
    (ExpertAction::Manipulation, 96),
    (ExpertAction::WasteNot2, 98),
    (ExpertAction::ImmaculateMend, 112),
    (ExpertAction::StandardTouch, 32),
    (ExpertAction::AdvancedTouch, 46),
];

/// 查询某制作技能是否属于「无前提条件常驻可用」技能；若是则返回其保守基础 CP 消耗
pub const fn unconditional_action_cp_cost(action: ExpertAction) -> Option<u16> {
    match action {
        ExpertAction::BasicSynthesis | ExpertAction::HastyTouch | ExpertAction::RapidSynthesis => {
            Some(0)
        }
        ExpertAction::CarefulSynthesis | ExpertAction::Observe => Some(7),
        ExpertAction::BasicTouch
        | ExpertAction::Groundwork
        | ExpertAction::Veneration
        | ExpertAction::Innovation => Some(18),
        ExpertAction::GreatStrides
        | ExpertAction::DelicateSynthesis
        | ExpertAction::StandardTouch => Some(32),
        ExpertAction::PreparatoryTouch => Some(40),
        ExpertAction::AdvancedTouch => Some(46),
        ExpertAction::WasteNot => Some(56),
        ExpertAction::MasterMend => Some(88),
        ExpertAction::Manipulation => Some(96),
        ExpertAction::WasteNot2 => Some(98),
        ExpertAction::ImmaculateMend => Some(112),
        _ => None,
    }
}

/// 单个被监控的热键栏制作技能格
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HotbarGcdSlot {
    pub action: ExpertAction,
    pub bar: u8,
    pub slot: u8,
    pub rect: PixelRect,
    /// 保守基础 CP 消耗（按当前实测 CP 过滤，排除因缺蓝变暗的技能格）
    pub cp_cost: u16,
}

/// `HotbarGcdDetector` 参数配置
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HotbarGcdConfig {
    /// 图标内部裁剪左边界比例（避开外框与左上快捷键文字）
    pub inner_x0: f32,
    /// 图标内部裁剪右边界比例
    pub inner_x1: f32,
    /// 图标内部裁剪上边界比例（避开左上快捷键文字）
    pub inner_y0: f32,
    /// 图标内部裁剪下边界比例（避开左下粉色 CP 数字）
    pub inner_y1: f32,
    /// 判定单格处于 GCD 压暗状态的亮度比阈值（`mean_v / baseline_v < dim_ratio_threshold`）
    pub dim_ratio_threshold: f32,
    /// 判定单格压暗的最小绝对亮度降幅（防止极暗槽位因轻微噪声误判）
    pub min_abs_v_drop: f32,
    /// 参与判定的最小有效基线亮度（过滤全黑/越界/被遮挡槽位）
    pub min_valid_baseline_v: f32,
    /// 触发 `gcd_active` 所需的最小变暗技能格数量
    pub min_dimmed_slots: usize,
    /// 触发 `gcd_active` 所需的最小变暗技能格占比（`dimmed / eligible >= min_dimmed_fraction`）
    pub min_dimmed_fraction: f32,
    /// 最多挑选多少个常驻技能格参与检测（典型 4..=12）
    pub max_monitored_slots: usize,
}

impl Default for HotbarGcdConfig {
    fn default() -> Self {
        Self {
            inner_x0: 0.22,
            inner_x1: 0.78,
            inner_y0: 0.28,
            inner_y1: 0.72,
            dim_ratio_threshold: 0.72,
            min_abs_v_drop: 0.045,
            min_valid_baseline_v: 0.08,
            min_dimmed_slots: 3,
            min_dimmed_fraction: 0.60,
            max_monitored_slots: 12,
        }
    }
}

/// 单帧热键栏 GCD 大面积变灰检测结果
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HotbarGcdReading {
    /// 是否检测到当前处于技能施法/GCD 冷却大面积变灰状态
    pub gcd_active: bool,
    /// 本帧够蓝且具备有效空闲基线的技能格数量
    pub eligible_slots: u8,
    /// 本帧相对基线显著压暗的技能格数量
    pub dimmed_slots: u8,
    /// 压暗技能格占比（`dimmed_slots / eligible_slots`，范围 `0.0..=1.0`）
    pub dimmed_ratio: f32,
    /// 参与判定技能格的相对亮度比（`mean_v / baseline_v`）中位数
    pub median_v_ratio: f32,
    /// 是否已具备足够多的合格基线槽位（`eligible_slots >= min_dimmed_slots`）
    pub baseline_ready: bool,
    /// 本帧热键栏 GCD 检测耗时（毫秒）
    pub elapsed_ms: f32,
}

impl HotbarGcdReading {
    /// 紧凑中文诊断文案（供 UI / Overlay / 日志展示）
    pub fn diagnostic_label(&self) -> String {
        if self.gcd_active {
            format!(
                "GCD变暗 {}/{} (亮度{:.0}%)",
                self.dimmed_slots,
                self.eligible_slots,
                self.median_v_ratio * 100.0
            )
        } else if self.baseline_ready {
            format!(
                "热键栏空闲 ({}/{}亮 · 亮度{:.0}%)",
                self.eligible_slots.saturating_sub(self.dimmed_slots),
                self.eligible_slots,
                self.median_v_ratio * 100.0
            )
        } else {
            format!("热键栏采样中 ({}格)", self.eligible_slots)
        }
    }
}

#[derive(Debug, Clone)]
struct TrackedSlot {
    slot: HotbarGcdSlot,
    baseline_v: Option<f32>,
    last_v: Option<f32>,
    idle_samples: u32,
}

/// 热键栏制作技能图标「大面积变灰 / GCD 冷却中」自适应亮度检测器
///
/// 通过对当前职业热键栏上 4–12 个常驻无前提条件制作技能的图标中心内缩区持续采样 HSV `V`
/// 平均亮度，维护每个技能格的自适应空闲亮态基准 `baseline_v`，并在按当前实测 CP
/// 排除缺蓝变暗技能后，判断剩余理应完全亮着的技能格是否出现同步大面积压暗。
#[derive(Debug, Clone)]
pub struct HotbarGcdDetector {
    config: HotbarGcdConfig,
    slots: Vec<TrackedSlot>,
    /// 强制重置基线后需额外稳定 1 帧再激活检测（防止 3.2s 超时重置后在抖动画面上立刻二次误触发）
    min_idle_samples_required: u32,
    /// 运行时看门狗本炉降级标志（置位后本炉持续返回 `baseline_ready = false, gcd_active = false`；
    /// 新炉开局 / 待机重置时由 [`Self::clear_demotion`] 解除以恢复 `GcdDriven`）
    demoted: bool,
}

impl HotbarGcdDetector {
    /// 使用显式技能格列表构造检测器（便于单元测试与自定义坐标）
    pub fn new(slots: Vec<HotbarGcdSlot>, config: HotbarGcdConfig) -> Self {
        let tracked = slots
            .into_iter()
            .take(config.max_monitored_slots.max(1))
            .map(|slot| TrackedSlot {
                slot,
                baseline_v: None,
                last_v: None,
                idle_samples: 0,
            })
            .collect();
        Self {
            config,
            slots: tracked,
            min_idle_samples_required: 1,
            demoted: false,
        }
    }

    /// 直接从 `SkillDispatchTable` 自动挑选当前职业 4–12 个常驻无条件制作技能槽位
    pub fn from_dispatch_table(table: &SkillDispatchTable) -> Self {
        Self::from_dispatch_table_with_config(table, HotbarGcdConfig::default())
    }

    /// 同 [`Self::from_dispatch_table`]，允许自定义阈值配置
    pub fn from_dispatch_table_with_config(
        table: &SkillDispatchTable,
        config: HotbarGcdConfig,
    ) -> Self {
        let (fw, fh) = table.frame_size;
        let max_slots = config.max_monitored_slots.max(1);
        let mut selected: Vec<HotbarGcdSlot> = Vec::with_capacity(max_slots);

        for &(action, cp_cost) in ALWAYS_AVAILABLE_GCD_ACTIONS {
            if selected.len() >= max_slots {
                break;
            }
            let (bar, slot, rect) = match table.get(action) {
                ActionDispatch::Keybind {
                    bar,
                    slot,
                    projected_rect: Some(rect),
                    ..
                } => (*bar, *slot, *rect),
                ActionDispatch::HotbarClick {
                    bar,
                    slot,
                    projected_rect,
                } => (*bar, *slot, *projected_rect),
                _ => continue,
            };

            // 排除 HUD 隐藏的热键栏（隐藏栏坐标落在 3D 场景/草地/聊天框上，绝不可进入 GCD 采样）
            if !table.is_hotbar_hud_visible(bar) {
                continue;
            }
            if rect.width < 8.0 || rect.height < 8.0 {
                continue;
            }
            // 拒绝任意被窗口边缘部分裁切的槽位：要求完整中心内缩采样矩形严格落入 `[0..fw, 0..fh]`，
            // 防止截断后钳位到顶部亮白快捷键文字残片而误判基线。
            if fw > 0 && fh > 0 && !inner_sample_rect_within_frame(rect, fw, fh, &config) {
                continue;
            }
            // 避免同一热键栏槽位重复计入（例如仓促/冒进共用槽位）
            if selected
                .iter()
                .any(|existing| existing.bar == bar && existing.slot == slot)
            {
                continue;
            }

            selected.push(HotbarGcdSlot {
                action,
                bar,
                slot,
                rect,
                cp_cost,
            });
        }

        Self::new(selected, config)
    }

    pub fn config(&self) -> HotbarGcdConfig {
        self.config
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn slots(&self) -> impl Iterator<Item = &HotbarGcdSlot> {
        self.slots.iter().map(|s| &s.slot)
    }

    /// 获取每个监控槽位当前学习到的空闲基线亮度（用于诊断与单元测试）
    pub fn baselines(&self) -> Vec<(ExpertAction, Option<f32>)> {
        self.slots
            .iter()
            .map(|s| (s.slot.action, s.baseline_v))
            .collect()
    }

    /// 清空全部槽位的自适应亮态基线（关窗/换配方/手动重置/3.2s 安全超时解冻时调用）
    pub fn reset_baselines(&mut self) {
        for slot in &mut self.slots {
            slot.baseline_v = None;
            slot.last_v = None;
            slot.idle_samples = 0;
        }
        // 重置后要求至少连续 2 帧稳定样本再允许触发 GCD，避免超时解冻后瞬间反复抽搐
        self.min_idle_samples_required = 2;
    }

    /// 降级当前检测器实例（供运行时看门狗在检测到本炉失灵 GCD 时干净回退至 `StepOnly`），
    /// 清空基线并确保在调用 [`Self::clear_demotion`] 前 `observe_frame` 始终返回 `baseline_ready = false, gcd_active = false`。
    pub fn force_demote(&mut self) {
        self.demoted = true;
        self.reset_baselines();
    }

    /// 解除本炉看门狗降级标志并重置亮态基线（新炉开局 / 切回待机 / 断开重连时调用），
    /// 使下一炉重新采样亮态基线并恢复 `GcdDriven` 模式。
    pub fn clear_demotion(&mut self) {
        if self.demoted {
            self.demoted = false;
            self.reset_baselines();
        }
    }

    /// 当前检测器实例是否已被运行时看门狗降级
    pub fn is_demoted(&self) -> bool {
        self.demoted
    }

    /// 计算当前热键栏常驻亮态技能相对客户端原生贴图的同屏亮态参照增益（中位数 `baseline_v / shipped_v`），
    /// 供 `HotbarSpecialistAvailabilityDetector` 与 `_ActionContents` 冷启动判暗自动适配 HDR / ReShade / 显示器亮度差异。
    pub fn bright_reference_gain(&self) -> Option<f32> {
        if self.demoted {
            return None;
        }
        let mut gains: Vec<f32> = self
            .slots
            .iter()
            .filter_map(|tracked| {
                let shipped_v = shipped_job_invariant_hotbar_bright_v(tracked.slot.action)?;
                let base_v = tracked.baseline_v?;
                if base_v < self.config.min_valid_baseline_v
                    || tracked.idle_samples < self.min_idle_samples_required
                    || shipped_v <= 1e-4
                {
                    return None;
                }
                let ratio = base_v / shipped_v;
                // 制作前全栏处于 0.50× 置暗态时 ratio ≈ 0.50，绝不能将其误当成显示增益
                if !ratio.is_finite() || ratio < BRIGHT_REFERENCE_GAIN_DARK_REJECT_MIN {
                    return None;
                }
                Some(ratio.clamp(BRIGHT_REFERENCE_GAIN_MIN, BRIGHT_REFERENCE_GAIN_MAX))
            })
            .collect();
        if gains.is_empty() {
            return None;
        }
        gains.sort_by(|a, b| a.total_cmp(b));
        let mid = gains.len() / 2;
        let median = if gains.len() % 2 == 1 {
            gains[mid]
        } else {
            0.5 * (gains[mid - 1] + gains[mid])
        };
        Some(median)
    }

    /// 分析单帧热键栏亮度，返回本帧是否处于 GCD 大面积变灰状态与诊断统计。
    ///
    /// - `current_cp`: 本帧视觉读出的当前剩余 CP；所有 `cp_cost > current_cp` 的技能格将被排除，
    ///   绝不会把缺蓝变暗的技能误判为 GCD 施法中。
    pub fn observe_frame(
        &mut self,
        frame: &RgbaImage,
        current_cp: Option<u32>,
    ) -> HotbarGcdReading {
        let start = Instant::now();
        if self.demoted || self.slots.is_empty() {
            return HotbarGcdReading {
                elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                ..Default::default()
            };
        }

        let cfg = self.config;
        let mut measured: Vec<Option<f32>> = vec![None; self.slots.len()];
        let mut ratios: Vec<f32> = Vec::with_capacity(self.slots.len());
        let mut eligible_slots: usize = 0;
        let mut dimmed_slots: usize = 0;
        let mut brightened_slots: usize = 0;

        for (idx, tracked) in self.slots.iter_mut().enumerate() {
            // 仅观察当前够蓝理应完全亮着的技能格
            if let Some(cp) = current_cp
                && u32::from(tracked.slot.cp_cost) > cp
            {
                continue;
            }
            let Some(mean_v) = measure_slot_inner_mean_v(frame, tracked.slot.rect, &cfg) else {
                continue;
            };
            tracked.last_v = Some(mean_v);
            measured[idx] = Some(mean_v);

            if let Some(base) = tracked.baseline_v
                && base >= cfg.min_valid_baseline_v
                && tracked.idle_samples >= self.min_idle_samples_required
            {
                let ratio = (mean_v / base).clamp(0.0, 2.0);
                ratios.push(ratio);
                eligible_slots += 1;
                if ratio < cfg.dim_ratio_threshold && (base - mean_v) >= cfg.min_abs_v_drop {
                    dimmed_slots += 1;
                } else if ratio > 1.15 && (mean_v - base) >= cfg.min_abs_v_drop {
                    brightened_slots += 1;
                }
            }
        }

        let baseline_ready = eligible_slots >= cfg.min_dimmed_slots;
        let dimmed_ratio = if eligible_slots > 0 {
            dimmed_slots as f32 / eligible_slots as f32
        } else {
            0.0
        };
        // 真实 FF14 GCD 扫暗会使所有可用技能同步压暗，不会同时出现其他技能格明显变亮；
        // 若出现双向亮度跳变（典型表现为热键栏错位采到 3D 场景/人物走动），抑制误判。
        let coherent_dim = brightened_slots == 0 || dimmed_ratio >= 0.85;
        let gcd_active = baseline_ready
            && coherent_dim
            && dimmed_slots >= cfg.min_dimmed_slots
            && dimmed_ratio >= cfg.min_dimmed_fraction;

        let median_v_ratio = if ratios.is_empty() {
            1.0
        } else {
            ratios.sort_by(|a, b| a.total_cmp(b));
            let mid = ratios.len() / 2;
            if ratios.len() % 2 == 1 {
                ratios[mid]
            } else {
                0.5 * (ratios[mid - 1] + ratios[mid])
            }
        };

        // 更新自适应空闲亮态基准：
        // - 尚未初始化的够蓝槽位直接记录首帧样本；
        // - 处于 GCD 变灰期时冻结全部已有基线，绝不让压暗帧拉低亮态基准；
        // - 空闲期向上快速追随（若首帧碰巧落在暗态，1~2 帧内即可恢复真实亮态基准），
        //   对轻微亮态漂移做极缓慢向下适配，同时忽略单格被鼠标遮挡导致的异常骤暗。
        for (idx, tracked) in self.slots.iter_mut().enumerate() {
            let Some(mean_v) = measured[idx] else {
                continue;
            };
            match tracked.baseline_v {
                None => {
                    tracked.baseline_v = Some(mean_v);
                    tracked.idle_samples = 1;
                }
                Some(base) if !gcd_active => {
                    if mean_v > base {
                        let next_base = if tracked.idle_samples <= 2 || mean_v > base * 1.12 {
                            mean_v
                        } else {
                            base * 0.30 + mean_v * 0.70
                        };
                        tracked.baseline_v = Some(next_base);
                    } else if base > 1e-4 && (mean_v / base) >= 0.85 {
                        tracked.baseline_v = Some(base * 0.985 + mean_v * 0.015);
                    }
                    tracked.idle_samples = tracked.idle_samples.saturating_add(1);
                }
                Some(_) => {
                    // GCD 期间冻结基线
                }
            }
        }

        HotbarGcdReading {
            gcd_active,
            eligible_slots: eligible_slots.min(u8::MAX as usize) as u8,
            dimmed_slots: dimmed_slots.min(u8::MAX as usize) as u8,
            dimmed_ratio,
            median_v_ratio,
            baseline_ready,
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
        }
    }
}

fn gcd_sample_region(cfg: &HotbarGcdConfig) -> IconSampleRegion {
    IconSampleRegion {
        x0: cfg.inner_x0,
        x1: cfg.inner_x1,
        y0: cfg.inner_y0,
        y1: cfg.inner_y1,
        exclude_bottom_right: None,
    }
}

/// 校验槽位中心内缩采样矩形 `[inner_x0..inner_x1, inner_y0..inner_y1]` 是否严格完整落入 `[0..fw, 0..fh]`
/// （不接受任何边缘裁切与钳位，彻底防止仅露出的顶部快捷键亮白残片混入 GCD 检测）。
fn inner_sample_rect_within_frame(
    rect: PixelRect,
    fw: u32,
    fh: u32,
    cfg: &HotbarGcdConfig,
) -> bool {
    sample_region_within_frame(rect, fw, fh, gcd_sample_region(cfg))
}

/// 裁取单个热键栏图标的中心内缩区（避开边框、左上快捷键文字与左下粉色 CP 数字），
/// 复用统一 [`sample_icon_luminance_chroma`] 统计像素平均明度 `V`（范围 `0.0..=1.0`）。
/// 若中心内缩采样区任意一边超出画面边界（槽位被窗口边缘部分裁切），直接返回 `None` 而绝不钳位采样。
pub fn measure_slot_inner_mean_v(
    frame: &RgbaImage,
    rect: PixelRect,
    cfg: &HotbarGcdConfig,
) -> Option<f32> {
    sample_icon_luminance_chroma(frame, rect, gcd_sample_region(cfg)).map(|s| s.mean_v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn make_synthetic_hotbar_frame(slot_brightness: &[u8]) -> (RgbaImage, Vec<HotbarGcdSlot>) {
        let actions = [
            (ExpertAction::BasicSynthesis, 0u16),
            (ExpertAction::HastyTouch, 0),
            (ExpertAction::RapidSynthesis, 0),
            (ExpertAction::CarefulSynthesis, 7),
            (ExpertAction::Observe, 7),
            (ExpertAction::BasicTouch, 18),
            (ExpertAction::Veneration, 18),
            (ExpertAction::Manipulation, 96),
        ];
        let count = slot_brightness.len().min(actions.len());
        let width = (count as u32) * 70 + 40;
        let height = 100u32;
        let mut img = RgbaImage::from_pixel(width, height, Rgba([22, 24, 28, 255]));
        let mut slots = Vec::with_capacity(count);

        for (i, &bright) in slot_brightness.iter().take(count).enumerate() {
            let x = 20.0 + (i as f32) * 70.0;
            let y = 20.0;
            let w = 56.0;
            let h = 56.0;
            let (action, cp_cost) = actions[i];
            slots.push(HotbarGcdSlot {
                action,
                bar: 0,
                slot: i as u8,
                rect: PixelRect::new(x, y, w, h),
                cp_cost,
            });
            for py in (y as u32)..((y + h) as u32) {
                for px in (x as u32)..((x + w) as u32) {
                    img.put_pixel(
                        px,
                        py,
                        Rgba([
                            bright,
                            bright.saturating_sub(18),
                            bright.saturating_sub(36),
                            255,
                        ]),
                    );
                }
            }
            // 在左上角模拟快捷键亮字、左下角模拟粉色 CP 数字，验证中心内缩区正确避开它们
            for py in (y as u32)..(y as u32 + 12) {
                for px in (x as u32)..(x as u32 + 12) {
                    img.put_pixel(px, py, Rgba([255, 255, 255, 255]));
                }
            }
            for py in ((y + h) as u32 - 12)..((y + h) as u32) {
                for px in (x as u32)..(x as u32 + 18) {
                    img.put_pixel(px, py, Rgba([255, 130, 220, 255]));
                }
            }
        }

        (img, slots)
    }

    #[test]
    fn baseline_learning_gcd_dimming_and_low_cp_filtering() {
        // 1. 正常满蓝亮态：首帧学习基线，次帧保持空闲
        let bright_vals = [180u8, 165, 190, 175, 160, 200, 170, 185];
        let (bright_frame, slots) = make_synthetic_hotbar_frame(&bright_vals);
        let mut detector = HotbarGcdDetector::new(slots, HotbarGcdConfig::default());

        let r0 = detector.observe_frame(&bright_frame, Some(600));
        assert!(!r0.gcd_active, "首帧冷启动采样不得误判 GCD");

        let r1 = detector.observe_frame(&bright_frame, Some(600));
        assert!(r1.baseline_ready);
        assert_eq!(r1.eligible_slots, 8);
        assert_eq!(r1.dimmed_slots, 0);
        assert!(!r1.gcd_active);
        assert!((r1.median_v_ratio - 1.0).abs() < 0.02);

        // 2. 模拟 GCD 同步压暗 45%（亮度保留 55%）-> 立即判定 gcd_active = true
        let dimmed_vals: Vec<u8> = bright_vals
            .iter()
            .map(|&v| (f32::from(v) * 0.55).round() as u8)
            .collect();
        let (dimmed_frame, _) = make_synthetic_hotbar_frame(&dimmed_vals);
        let r_gcd = detector.observe_frame(&dimmed_frame, Some(600));
        assert!(r_gcd.gcd_active, "45% 压暗必须触发 gcd_active: {r_gcd:?}");
        assert_eq!(r_gcd.eligible_slots, 8);
        assert_eq!(r_gcd.dimmed_slots, 8);
        assert!((r_gcd.dimmed_ratio - 1.0).abs() < 1e-4);
        assert!(r_gcd.median_v_ratio < 0.60);

        // 连续多帧 GCD 压暗期间基线必须冻结，不得被压暗帧拉低
        for _ in 0..5 {
            let r_hold = detector.observe_frame(&dimmed_frame, Some(600));
            assert!(r_hold.gcd_active, "持续 GCD 帧不应因基线漂移提前退出");
        }

        // 恢复亮态 -> 立即退出 GCD
        let r_idle = detector.observe_frame(&bright_frame, Some(600));
        assert!(!r_idle.gcd_active);
        assert_eq!(r_idle.dimmed_slots, 0);

        // 3. 低 CP 场景（cp = 2）：仅前 3 个 0 CP 技能（制作/仓促/高速制作）亮着，其余 5 个因缺蓝变灰（45% 亮度）
        let mut low_cp_vals = bright_vals;
        for v in &mut low_cp_vals[3..] {
            *v = (f32::from(*v) * 0.45).round() as u8;
        }
        let (low_cp_frame, _) = make_synthetic_hotbar_frame(&low_cp_vals);
        let r_low_cp = detector.observe_frame(&low_cp_frame, Some(2));
        assert!(
            !r_low_cp.gcd_active,
            "cp=2 时仅缺蓝技能变灰绝不能误触发 GCD: {r_low_cp:?}"
        );
        assert_eq!(
            r_low_cp.eligible_slots, 3,
            "cp=2 时应只监控 3 个 0 CP 技能格"
        );
        assert_eq!(r_low_cp.dimmed_slots, 0);

        // 在 cp=2 时真正按下 0 CP 技能（如仓促）：连同 3 个 0 CP 技能格一起压暗 45% -> 正确触发 GCD！
        let low_cp_gcd_vals: Vec<u8> = bright_vals
            .iter()
            .map(|&v| (f32::from(v) * 0.52).round() as u8)
            .collect();
        let (low_cp_gcd_frame, _) = make_synthetic_hotbar_frame(&low_cp_gcd_vals);
        let r_low_cp_gcd = detector.observe_frame(&low_cp_gcd_frame, Some(2));
        assert!(
            r_low_cp_gcd.gcd_active,
            "cp=2 按 0 CP 技能导致全部 0 CP 技能格变暗应触发 GCD: {r_low_cp_gcd:?}"
        );
        assert_eq!(r_low_cp_gcd.eligible_slots, 3);
        assert_eq!(r_low_cp_gcd.dimmed_slots, 3);
    }

    #[test]
    fn conditional_actions_are_excluded_from_dispatch_selection() {
        use craft_sim::DoHJob;
        let mk = |idx: u8| ActionDispatch::HotbarClick {
            bar: 0,
            slot: idx,
            projected_rect: PixelRect::new(f32::from(idx) * 60.0, 100.0, 52.0, 52.0),
        };
        let table = SkillDispatchTable::from_entries(
            DoHJob::Wvr,
            (1920, 1080),
            vec![
                (ExpertAction::TricksOfTheTrade, mk(0)),
                (ExpertAction::PreciseTouch, mk(1)),
                (ExpertAction::MuscleMemory, mk(2)),
                (ExpertAction::Reflect, mk(3)),
                (ExpertAction::ByregotsBlessing, mk(4)),
                (ExpertAction::TrainedPerfection, mk(5)),
                (ExpertAction::PrudentTouch, mk(6)),
                (ExpertAction::BasicSynthesis, mk(7)),
                (ExpertAction::CarefulSynthesis, mk(8)),
                (ExpertAction::BasicTouch, mk(9)),
                (ExpertAction::Veneration, mk(10)),
                (ExpertAction::HastyTouch, mk(11)),
                // DaringTouch 与 HastyTouch 共用 slot 11，必须去重
                (ExpertAction::DaringTouch, mk(11)),
            ],
        );

        let det = HotbarGcdDetector::from_dispatch_table(&table);
        let picked: Vec<ExpertAction> = det.slots().map(|s| s.action).collect();
        assert_eq!(
            picked,
            vec![
                ExpertAction::BasicSynthesis,
                ExpertAction::HastyTouch,
                ExpertAction::CarefulSynthesis,
                ExpertAction::BasicTouch,
                ExpertAction::Veneration,
            ]
        );
    }

    #[test]
    fn hotbar_gcd_detector_suppresses_bidirectional_motion_and_post_reset_flicker() {
        let base_vals = vec![200u8; 6];
        let (base_frame, slots) = make_synthetic_hotbar_frame(&base_vals);
        let mut detector = HotbarGcdDetector::new(slots, HotbarGcdConfig::default());

        // Learn idle baseline on 2 clean frames
        assert!(!detector.observe_frame(&base_frame, Some(664)).gcd_active);
        assert!(!detector.observe_frame(&base_frame, Some(664)).gcd_active);

        // Bidirectional brightness change (4 slots dim, 2 slots brighten) = 3D background motion under
        // a misaligned hotbar, NOT a uniform UI GCD sweep -> must be suppressed!
        let mixed_vals = vec![100u8, 100, 100, 100, 245, 245];
        let (mixed_frame, _) = make_synthetic_hotbar_frame(&mixed_vals);
        let r_mixed = detector.observe_frame(&mixed_frame, Some(664));
        assert!(
            !r_mixed.gcd_active,
            "mixed dim+brighten motion must NOT trigger GCD: {r_mixed:?}"
        );

        // After reset_baselines() (e.g. 3.2s safety timeout), 1 idle frame followed by a dip must NOT
        // immediately re-trigger GCD until 2 stable idle frames have re-warmed the baseline.
        detector.reset_baselines();
        assert!(!detector.observe_frame(&base_frame, Some(664)).gcd_active);
        let dimmed_vals = vec![110u8; 6];
        let (dimmed_frame, _) = make_synthetic_hotbar_frame(&dimmed_vals);
        let r_after_1 = detector.observe_frame(&dimmed_frame, Some(664));
        assert!(
            !r_after_1.gcd_active,
            "1-frame post-reset dip must wait for 2-frame baseline warmup: {r_after_1:?}"
        );

        // Once 2 clean idle frames re-warm the baseline, a uniform GCD sweep triggers cleanly
        assert!(!detector.observe_frame(&base_frame, Some(664)).gcd_active);
        assert!(!detector.observe_frame(&base_frame, Some(664)).gcd_active);
        let r_real_gcd = detector.observe_frame(&dimmed_frame, Some(664));
        assert!(
            r_real_gcd.gcd_active,
            "uniform GCD sweep after warmup must trigger: {r_real_gcd:?}"
        );
    }

    #[test]
    fn force_demote_blocks_until_clear_demotion_restores_gcd_detection() {
        let base_vals = vec![200u8; 6];
        let dimmed_vals = vec![105u8; 6];
        let (base_frame, slots) = make_synthetic_hotbar_frame(&base_vals);
        let (dimmed_frame, _) = make_synthetic_hotbar_frame(&dimmed_vals);
        let mut detector = HotbarGcdDetector::new(slots, HotbarGcdConfig::default());

        let _ = detector.observe_frame(&base_frame, Some(664));
        assert!(
            detector
                .observe_frame(&base_frame, Some(664))
                .baseline_ready
        );

        // Watchdog demotes for current craft; reset_baselines alone must NOT undo demotion.
        detector.force_demote();
        assert!(detector.is_demoted());
        detector.reset_baselines();
        assert!(detector.is_demoted());
        for _ in 0..3 {
            let r = detector.observe_frame(&base_frame, Some(664));
            assert!(!r.baseline_ready);
            assert!(!r.gcd_active);
        }

        // Next craft clears demotion; after 2-frame warmup baseline_ready & gcd_active recover!
        detector.clear_demotion();
        assert!(!detector.is_demoted());
        assert!(
            !detector
                .observe_frame(&base_frame, Some(664))
                .baseline_ready
        );
        assert!(
            !detector
                .observe_frame(&base_frame, Some(664))
                .baseline_ready
        );
        let r_ready = detector.observe_frame(&base_frame, Some(664));
        assert!(r_ready.baseline_ready);
        assert!(!r_ready.gcd_active);
        let r_gcd = detector.observe_frame(&dimmed_frame, Some(664));
        assert!(r_gcd.baseline_ready);
        assert!(r_gcd.gcd_active);
    }
}
