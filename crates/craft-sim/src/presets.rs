use serde::{Deserialize, Serialize};

use crate::profile::CrafterProfile;
use crate::sim::{CalibratedOrbModel, ConditionWeights, ExpertRecipeSpec, RecipeMatchSource};
use crate::utility::UtilityWeights;

/// UI 与测试可用的内置高难/实时预设模式（默认自动从实机画面反查识别配方）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertRecipePreset {
    /// 自动从实机截屏读出的 `(max_progress, max_quality, max_durability)` 反查识别当前配方（默认）
    #[default]
    AutoFromObservation,
    /// 手动固定：100级5星高难「损毁的水道部件」（rLvl=776, 难度 11250, 品质 31520, 耐久 60, 作业要求 5620）
    DamagedWaterwayComponent,
    /// 手动固定：实机抓帧配方「强化菜刀用的握柄材料」（rLvl=770, 难度 5622, 品质 14204, 耐久 35）
    ReinforcedCleaverHandle,
}

impl ExpertRecipePreset {
    pub const ALL: [Self; 3] = [
        Self::AutoFromObservation,
        Self::DamagedWaterwayComponent,
        Self::ReinforcedCleaverHandle,
    ];

    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::AutoFromObservation => "自动识别配方（从实时画面反查，默认）",
            Self::DamagedWaterwayComponent => "手动固定：损毁的水道部件 (100级5星高难)",
            Self::ReinforcedCleaverHandle => "手动固定：强化菜刀用的握柄材料 (rLvl 770)",
        }
    }
}

/// 7.55 100级5星高难（rLvl=776，「损毁的水道部件」等）的真实 FF14 `RecipeLevelTable.ConditionsFlag`：
/// `1523 = 0b0101_1111_0011`（含 Normal/Good/Centered/Sturdy/Pliant/Malleable/Primed/Robust，**无 GoodOmen**）
pub const WATERWAY_CONDITIONS_FLAG: u16 = 1523;

/// FF14 标准非高难配方默认 `RecipeLevelTable.ConditionsFlag`（Normal/Good/Excellent/Poor）
pub const STANDARD_CONDITIONS_FLAG: u16 = 15;

/// FF14 官方 `RecipeLevelTable` 全部非标准 `ConditionsFlag` 映射表（按 `rlvl` 升序排列）
///
/// 数据直接核对自 FF14 `RecipeLevelTable` EXD（覆盖 5.x 伊修加德复兴、6.x 高难与 7.x 宇宙探索 / 100 级 5 星高难）。
pub const EXPERT_RLVL_CONDITIONS_FLAGS: &[(u16, u16)] = &[
    (481, 115),
    (511, 115),
    (512, 115),
    (513, 483),
    (514, 115),
    (515, 483),
    (516, 499),
    (611, 435),
    (621, 499),
    (641, 995),
    (642, 627),
    (643, 995),
    (644, 1011),
    (702, 115),
    (703, 115),
    (704, 19),
    (705, 67),
    (706, 35),
    (722, 627),
    (723, 627),
    (724, 515),
    (725, 259),
    (726, 131),
    (727, 1363),
    (728, 499),
    (729, 1491),
    (742, 995),
    (743, 995),
    (744, 995),
    (745, 1011),
    (746, 243),
    (747, 435),
    (748, 1011),
    (751, 995),
    (752, 499),
    (753, 243),
    (754, 435),
    (755, 1011),
    (756, 1491),
    (757, 1459),
    (758, 1011),
    (759, 1523),
    (769, 1523),
    (772, 1491),
    (773, 1523),
    (774, 995),
    (775, 515),
    (776, 1523),
];

/// 按配方 `RecipeLevelTable` ID 查询真实 FF14 `ConditionsFlag`（仅非标准高难/特殊球表返回 `Some`）
pub fn conditions_flag_for_rlvl(rlvl: u16) -> Option<u16> {
    EXPERT_RLVL_CONDITIONS_FLAGS
        .binary_search_by_key(&rlvl, |&(id, _)| id)
        .ok()
        .map(|idx| EXPERT_RLVL_CONDITIONS_FLAGS[idx].1)
}

/// 按配方类型自动填充四类统一效用语义 `(quality_tiers, utility_weights)`：
/// 1. 纯完工（`max_quality == 0`）：`tiers = [0, 0, 0]`, `w = (0, 1, 0, 0)`
/// 2. 收藏品三档阶梯（`is_collectable`）：`tiers = [0.50*Q, 0.75*Q, Q]`, `w = (0, 0.25, 0.30, 0.45)`
///    （宇宙收藏品真实 `refin_thresholds` 见 [`infer_cosmic_utility_profile`]；非收藏品宇宙配方不再强行套用 3 档收藏品）
/// 3. 硬门槛高难 / 需品质（`is_expert || target_quality.is_some()`）：`tiers = [Q_req; 3]`, `w = (0, 0, 0, 1)`
/// 4. 常规可 HQ（非高难/非收藏/无硬门槛）：`tiers = [Q_max; 3]`, `w = (0.75, 0, 0, 0.25)`（连续 HQ 概率 + 满品偏好）
pub fn infer_utility_profile(
    max_quality: u32,
    target_quality: Option<u32>,
    is_expert: bool,
    is_collectable: bool,
    _is_cosmic: bool,
) -> ([u32; 3], UtilityWeights) {
    if max_quality == 0 {
        return ([0, 0, 0], UtilityWeights::pure_completion());
    }
    if is_collectable {
        let q3 = target_quality
            .filter(|&q| q > 0)
            .unwrap_or(max_quality)
            .min(max_quality)
            .max(1);
        let q1 = ((q3 as f32 * 0.50).round() as u32).clamp(1, q3);
        let q2 = ((q3 as f32 * 0.75).round() as u32).clamp(q1, q3);
        return ([q1, q2, q3], UtilityWeights::multi_tier(0.25, 0.30, 0.45));
    }
    if is_expert || target_quality.is_some() {
        let qt = target_quality
            .filter(|&q| q > 0)
            .unwrap_or(max_quality)
            .min(max_quality);
        return ([qt, qt, qt], UtilityWeights::hard_threshold());
    }
    (
        [max_quality, max_quality, max_quality],
        UtilityWeights::hq_with_full_bonus(0.25),
    )
}

/// 宇宙探索配方的精确效用语义推断（接入 `WKSMissionToDoEvalutionRefin` 三档门槛与普通 HQ / 硬门槛区分）：
/// 1. 纯完工（`max_quality == 0`）：`tiers = [0, 0, 0]`, `w = (0, 1, 0, 0)`；
/// 2. 宇宙收藏品（`is_collectable == true`）：
///    - 若存在有效 `refin_thresholds = Some([low, mid, high])`（全非零且 `low < mid < high < 100`）：
///      映射宇宙收藏品三大得分阶跃断点 `[mid% (300分), high% (700分), 100% (1000分)]`：
///      `q1 = ceil(max_q * mid / 100)`、`q2 = ceil(max_q * high / 100)`、`q3 = max_q`，
///      权重 `UtilityWeights::multi_tier(0.30, 0.40, 0.30)`（精确对齐 `300 / 700 / 1000` 得分曲线，
///      且 `goal_q = q3 = max_q` 与 `model-v1` 多档特征分布完全自洽）；
///    - 缺失或异常 `refin_thresholds` 时回退到标准收藏品 `[50%, 75%, 100%]` + `multi_tier(0.25, 0.30, 0.45)`；
/// 3. 硬品质门槛（`target_quality.filter(|&q| q > 0).is_some()`）：
///    `tiers = [Q_req; 3]`, `w = UtilityWeights::hard_threshold()`；
/// 4. 非收藏品宇宙普通 HQ（`!is_collectable && can_be_hq && required_quality == 0`，
///    包括高难 HQ 如 U31 成品与常规 HQ 如 U583/U1523/U1527）：
///    `tiers = [max_q; 3]`, `w = UtilityWeights::hq_with_full_bonus(0.25)`；
/// 5. 其余回退到 [`infer_utility_profile`]。
pub fn infer_cosmic_utility_profile(
    max_quality: u32,
    target_quality: Option<u32>,
    is_expert: bool,
    is_collectable: bool,
    can_be_hq: bool,
    refin_thresholds: Option<[u16; 3]>,
) -> ([u32; 3], UtilityWeights) {
    if max_quality == 0 {
        return ([0, 0, 0], UtilityWeights::pure_completion());
    }
    let hard_req = target_quality
        .filter(|&q| q > 0)
        .map(|q| q.min(max_quality));
    if is_collectable {
        if let Some([_low, mid, high]) = refin_thresholds
            .filter(|&[low, mid, high]| low > 0 && mid > low && high > mid && high < 100)
        {
            let q3 = max_quality.max(1);
            let q1 = ((u64::from(mid) * u64::from(q3)).div_ceil(100) as u32).clamp(1, q3);
            let q2 = ((u64::from(high) * u64::from(q3)).div_ceil(100) as u32).clamp(q1, q3);
            return ([q1, q2, q3], UtilityWeights::multi_tier(0.30, 0.40, 0.30));
        }
        return infer_utility_profile(max_quality, hard_req, is_expert, true, true);
    }
    if let Some(qt) = hard_req {
        return ([qt, qt, qt], UtilityWeights::hard_threshold());
    }
    if can_be_hq {
        return (
            [max_quality, max_quality, max_quality],
            UtilityWeights::hq_with_full_bonus(0.25),
        );
    }
    infer_utility_profile(max_quality, None, is_expert, false, true)
}

/// 依据配方 `rlvl`、制作者等级、显式 `conditions_flag` 与 `is_expert` 解析实机校准归一化状态球权重表
pub fn resolve_condition_weights(
    rlvl: u16,
    job_level: u8,
    is_expert: bool,
    override_flag: Option<u16>,
) -> ConditionWeights {
    let cal = CalibratedOrbModel::cn_live_755();
    if let Some(flag) = override_flag.or_else(|| conditions_flag_for_rlvl(rlvl)) {
        ConditionWeights::calibrated_from_conditions_flag(flag, job_level, rlvl, &cal)
    } else if is_expert {
        ConditionWeights::expert_7x_default()
    } else {
        ConditionWeights::calibrated_standard_for_level(job_level, rlvl, &cal)
    }
}

/// 内置重点高难/当前版本配方条目（优先命名及新版本高难精确覆盖）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinExpertPresetEntry {
    pub name_cn: &'static str,
    pub recipe_id: Option<u32>,
    /// 适用的 0..=7 生产职业索引列表（空切片表示全生产职业通用）
    pub job_ids: &'static [u8],
    pub recipe_level: u16,
    pub max_progress: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub req_craftsmanship: u16,
    pub is_expert: bool,
    pub conditions_flag: Option<u16>,
    pub stellar_steady_hand_charges: u8,
}

/// 内置当前版本重点高难与实机样本配方表
pub const EXPERT_PRESETS: &[BuiltinExpertPresetEntry] = &[
    // 7.55 100级5星高难：损毁的水道部件（刻木/制革/裁衣）
    BuiltinExpertPresetEntry {
        name_cn: "损毁的水道部件",
        recipe_id: Some(38251),
        job_ids: &[0, 4, 5],
        recipe_level: 776,
        max_progress: 11250,
        max_quality: 31520,
        target_quality: Some(31500),
        max_durability: 60,
        req_craftsmanship: 5620,
        is_expert: true,
        conditions_flag: Some(WATERWAY_CONDITIONS_FLAG),
        stellar_steady_hand_charges: 0,
    },
    // 7.55 100级5星高难：损毁的水道金属材料（锻铁/铸甲/雕金）
    BuiltinExpertPresetEntry {
        name_cn: "损毁的水道金属材料",
        recipe_id: Some(38247),
        job_ids: &[1, 2, 3],
        recipe_level: 776,
        max_progress: 11250,
        max_quality: 31520,
        target_quality: Some(31500),
        max_durability: 60,
        req_craftsmanship: 5620,
        is_expert: true,
        conditions_flag: Some(WATERWAY_CONDITIONS_FLAG),
        stellar_steady_hand_charges: 0,
    },
    // 7.55 100级5星高难：损毁的水道炼金树脂（炼金/烹调）
    BuiltinExpertPresetEntry {
        name_cn: "损毁的水道炼金树脂",
        recipe_id: Some(38252),
        job_ids: &[6, 7],
        recipe_level: 776,
        max_progress: 11250,
        max_quality: 31520,
        target_quality: Some(31500),
        max_durability: 60,
        req_craftsmanship: 5620,
        is_expert: true,
        conditions_flag: Some(WATERWAY_CONDITIONS_FLAG),
        stellar_steady_hand_charges: 0,
    },
    // 7.55 实机常见样本：强化菜刀用的握柄材料（刻木/制革/裁衣）
    BuiltinExpertPresetEntry {
        name_cn: "强化菜刀用的握柄材料",
        recipe_id: Some(38243),
        job_ids: &[0, 4, 5],
        recipe_level: 770,
        max_progress: 5622,
        max_quality: 14204,
        target_quality: Some(14200),
        max_durability: 35,
        req_craftsmanship: 5620,
        is_expert: false,
        conditions_flag: Some(STANDARD_CONDITIONS_FLAG),
        stellar_steady_hand_charges: 0,
    },
    // 7.55 实机常见样本：强化菜刀用的合金（锻铁/铸甲/雕金，完成所需品质 ♦ 14200~）
    BuiltinExpertPresetEntry {
        name_cn: "强化菜刀用的合金",
        recipe_id: Some(38241),
        job_ids: &[1, 2, 3],
        recipe_level: 770,
        max_progress: 5622,
        max_quality: 14204,
        target_quality: Some(14200),
        max_durability: 35,
        req_craftsmanship: 5620,
        is_expert: false,
        conditions_flag: Some(STANDARD_CONDITIONS_FLAG),
        stellar_steady_hand_charges: 0,
    },
    // 7.55 实机常见样本：研磨菜刀用的磨刀油（炼金/烹调，完成所需品质 ♦ 14200~）
    BuiltinExpertPresetEntry {
        name_cn: "研磨菜刀用的磨刀油",
        recipe_id: Some(38244),
        job_ids: &[6, 7],
        recipe_level: 770,
        max_progress: 5622,
        max_quality: 14204,
        target_quality: Some(14200),
        max_durability: 35,
        req_craftsmanship: 5620,
        is_expert: false,
        conditions_flag: Some(STANDARD_CONDITIONS_FLAG),
        stellar_steady_hand_charges: 0,
    },
];

/// 构造内置高难预设：「损毁的水道部件」（100级5星 `rLvl=776`, `ConditionsFlag=1523` 无好兆头、含强韧）
pub fn damaged_waterway_component_preset(profile: &CrafterProfile) -> ExpertRecipeSpec {
    // RecipeLevelTable[776]: job_level=100, progress_div=180, quality_div=180, progress_mod=100, quality_mod=100
    let (craftsmanship, control, cp) = profile.effective_stats();
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        profile.level,
        100,
        180,
        180,
        100,
        100,
    );
    ExpertRecipeSpec {
        name_cn: "损毁的水道部件".to_string(),
        recipe_level: 776,
        max_progress: 11250,
        max_quality: 31520,
        max_durability: 60,
        base_progress,
        base_quality,
        req_craftsmanship: 5620,
        job_level: profile.level.clamp(1, 100),
        max_cp: cp,
        is_expert: true,
        is_collectable: false,
        manipulation_unlocked: profile.manipulation,
        specialist: profile.heart_and_soul || profile.quick_innovation,
        conditions: ConditionWeights::calibrated_from_conditions_flag(
            WATERWAY_CONDITIONS_FLAG,
            profile.level.clamp(1, 100),
            776,
            &CalibratedOrbModel::cn_live_755(),
        ),
        recipe_id: Some(38251),
        target_quality: Some(31500),
        recipe_job_level: 100,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: profile.splendorous_good_bonus,
        quality_tiers: [31500, 31500, 31500],
        utility_weights: UtilityWeights::hard_threshold(),
    }
}

/// 构造实机样本配方：「强化菜刀用的握柄材料」（`rLvl=770`, `5622 / 14204 / 35`）
pub fn handle_material_preset(profile: &CrafterProfile) -> ExpertRecipeSpec {
    // RecipeLevelTable[770]: job_level=100, progress_div=170, quality_div=150, progress_mod=90, quality_mod=75
    let (craftsmanship, control, cp) = profile.effective_stats();
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        profile.level,
        100,
        170,
        150,
        90,
        75,
    );
    ExpertRecipeSpec {
        name_cn: "强化菜刀用的握柄材料".to_string(),
        recipe_level: 770,
        max_progress: 5622,
        max_quality: 14204,
        max_durability: 35,
        base_progress,
        base_quality,
        req_craftsmanship: 5620,
        job_level: profile.level.clamp(1, 100),
        max_cp: cp,
        is_expert: false,
        is_collectable: false,
        manipulation_unlocked: profile.manipulation,
        specialist: profile.heart_and_soul || profile.quick_innovation,
        conditions: ConditionWeights::calibrated_standard_for_level(
            profile.level.clamp(1, 100),
            770,
            &CalibratedOrbModel::cn_live_755(),
        ),
        recipe_id: Some(38243),
        target_quality: Some(14200),
        recipe_job_level: 100,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: profile.splendorous_good_bonus,
        quality_tiers: [14200, 14200, 14200],
        utility_weights: UtilityWeights::hard_threshold(),
    }
}

/// 低胜率防呆告警严重度（主界面 Hero 边框/提示条 + Overlay HUD 提示槽共用）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowWinrateSeverity {
    /// 开局（step <= 2）满品率 < 30% 或完工率 < 80%：大概率三围/食物/配方异常，强红警
    OpeningCritical,
    /// 中盘（step >= 3）满品率 < 25% 或完工率 < 70%：琥珀/红警提示核对状态或止损
    MidCraftWarning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowWinrateAlert {
    pub severity: LowWinrateSeverity,
    pub message: String,
}

/// 统一评估是否需要点亮醒目低胜率告警（纯完工配方 `has_quality_goal == false` 仅检查完工率）。
pub fn evaluate_low_winrate_alert(
    step: u16,
    has_quality_goal: bool,
    in_kill_zone: bool,
    p_full: f32,
    p_comp: f32,
) -> Option<LowWinrateAlert> {
    if in_kill_zone {
        return None;
    }
    let pf = p_full.clamp(0.0, 1.0);
    let pc = p_comp.clamp(0.0, 1.0);
    if step <= 2 {
        let triggered = (has_quality_goal && pf < 0.30) || pc < 0.80;
        if triggered {
            let msg = if has_quality_goal {
                format!(
                    "⚠ 开局胜率异常过低（满品 {:.0}%），请立刻核对三围 / 食物 / 配方！",
                    pf * 100.0
                )
            } else {
                format!(
                    "⚠ 开局完工率异常过低（完工 {:.0}%），请立刻核对三围 / 食物 / 配方！",
                    pc * 100.0
                )
            };
            return Some(LowWinrateAlert {
                severity: LowWinrateSeverity::OpeningCritical,
                message: msg,
            });
        }
    } else {
        let triggered = (has_quality_goal && pf < 0.25) || pc < 0.70;
        if triggered {
            let msg = if has_quality_goal {
                format!(
                    "⚠ 胜率过低（满品 {:.0}% · 完工 {:.0}%），注意核对状态或止损",
                    pf * 100.0,
                    pc * 100.0
                )
            } else {
                format!(
                    "⚠ 完工率过低（完工 {:.0}%），注意核对状态或止损",
                    pc * 100.0
                )
            };
            return Some(LowWinrateAlert {
                severity: LowWinrateSeverity::MidCraftWarning,
                message: msg,
            });
        }
    }
    None
}
