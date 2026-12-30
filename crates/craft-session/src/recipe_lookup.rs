use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::OnceLock;

use craft_sim::{
    CalibratedOrbModel, ConditionWeights, CraftCondition, CrafterProfile, DoHJob, EXPERT_PRESETS,
    ExpertAction, ExpertRecipeSpec, RecipeMatchSource, UtilityWeights, conditions_flag_for_rlvl,
    infer_cosmic_utility_profile, infer_utility_profile, resolve_condition_weights,
};
use vision::{DutyActionIconKind, SynthesisObservation, ValuePair};

use crate::cosmic::CosmicMissionRecord;
use crate::recipe_db::RecipeDatabase;

/// `_ActionContents` 任务指令 1 观测结果映射出的配方消歧提示。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DutyActionDisambiguationHint {
    /// 单槽模式（仅有宇宙返回，无左格任务制作技能）-> 仅保留 `ssh == 0 && mm == 0` 候选。
    SingleSlotNoDutyAction,
    /// 双槽模式（存在左格任务制作技能）-> 保留具备对应技能类型与/或静态充能上限 `y` 的候选。
    DualSlot {
        kind: Option<DutyActionIconKind>,
        max_charges: Option<u8>,
    },
}

/// 3 路精准配方消歧提示：融合 `Synthesis` N47 配方标题匹配与 `_ActionContents` 任务技能观测。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecipeDisambiguationHints<'a> {
    pub matched_recipe_name: Option<&'a str>,
    pub duty_action: Option<DutyActionDisambiguationHint>,
}

/// 碰撞组内出现的一种非零任务制作技能变体 `(action, max_charges)`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CandidateDutyActionVariant {
    pub action: ExpertAction,
    pub max_charges: u8,
}

/// `(job, P, Q, D, layout)` 同参碰撞组元数据，供调用方按需触发 N47 标题识别与 `_ActionContents` 观测。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecipeCollisionInfo {
    /// 应用当前消歧提示后剩余的同参候选数量（`1` 表示已唯一锁定）
    pub matched_count: usize,
    /// 是否由跨职业回退路径命中
    pub is_cross_job: bool,
    /// 当前候选集合中去重后的配方名列表（确定顺序，可直接作为 N47 封闭词表与缓存键）
    pub distinct_candidate_names: Vec<String>,
    /// 候选集合中是否存在任意具备任务制作技能（宇宙稳手 / 奇迹之材）的配方
    pub any_candidate_has_duty_charges: bool,
    /// 候选集合中全部去重后的非零任务技能变体（供多候选 `_ActionContents` 观测）
    pub candidate_duty_variants: Vec<CandidateDutyActionVariant>,
    /// 候选集合内部是否存在任务技能类型或充能上限分歧（含「有技能 vs 无技能」）
    pub has_duty_action_ambiguity: bool,
}

/// 带碰撞组元数据的完整配方识别结果。
#[derive(Debug, Clone)]
pub struct RecipeIdentificationResult {
    pub spec: ExpertRecipeSpec,
    pub collision: RecipeCollisionInfo,
    /// When the resolved primary recipe is a Cosmic Exploration recipe (`is_cosmic`),
    /// its owning `WKSMissionUnit.RowId` (`None` for non-Cosmic or fallback recipes).
    pub cosmic_mission_id: Option<u16>,
}

/// Alias matching design/domain terminology for [`RecipeIdentificationResult`].
pub type RecipeLookupResult = RecipeIdentificationResult;

impl RecipeIdentificationResult {
    /// Look up the full static [`CosmicMissionRecord`] from the active global [`RecipeDatabase`],
    /// if this result resolved to a Cosmic Exploration recipe.
    pub fn cosmic_mission(&self) -> Option<CosmicMissionRecord> {
        let db = RecipeDatabase::global();
        self.cosmic_mission_in(&db).cloned()
    }

    /// Look up the full static [`CosmicMissionRecord`] from a specific [`RecipeDatabase`].
    pub fn cosmic_mission_in<'a>(&self, db: &'a RecipeDatabase) -> Option<&'a CosmicMissionRecord> {
        self.cosmic_mission_id
            .and_then(|mid| db.cosmic_mission(mid))
            .or_else(|| {
                self.spec
                    .recipe_id
                    .and_then(|rid| db.cosmic_mission_for_recipe(rid))
            })
    }
}

/// 根据配方 rlvl 与工匠三围计算 `(base_progress, base_quality)`（查 `icexiv-data` 配方库 `RecipeLevelTable`）。
pub fn base_efficiency_for_rlvl(rlvl: u16, profile: &CrafterProfile) -> (u32, u32) {
    let db = RecipeDatabase::global();
    let (craftsmanship, control, _) = profile.effective_stats();
    let row = db
        .rlvl(rlvl)
        .or_else(|| db.rlvl(776))
        .expect("RecipeLevelTable must contain fallback rlvl 776");
    ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        profile.level.clamp(1, 100),
        row.job_level,
        row.progress_div,
        row.quality_div,
        row.progress_mod,
        row.quality_mod,
    )
}

/// 按精确 `recipe_id` 从 `RecipeDatabase`（由 `icexiv-data` 解码真实 FFXIV 数据）构造完整 `ExpertRecipeSpec`。
pub fn recipe_spec_from_id(recipe_id: u32, profile: &CrafterProfile) -> Option<ExpertRecipeSpec> {
    let db = RecipeDatabase::global();
    let r = db.recipe(recipe_id)?;
    let crafter_level = profile.level.clamp(1, 100);
    let (craftsmanship, control, cp) = profile.effective_stats();
    let (effective_rlvl, base_dur, level_synced_to) = if r.max_level_scaling != 0 {
        let synced_lv = crafter_level.min(r.max_level_scaling);
        let rlvl_id = db.level_adjust(synced_lv)?;
        (rlvl_id, 80u16, Some(synced_lv))
    } else {
        let rlvl_rec = db.rlvl(r.recipe_level)?;
        (r.recipe_level, rlvl_rec.max_durability, None)
    };
    let rlvl = db.rlvl(effective_rlvl)?;
    let max_progress = rlvl.max_progress * u32::from(r.progress_factor) / 100;
    let max_quality = rlvl.max_quality * u32::from(r.quality_factor) / 100;
    let max_durability = (u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16;
    if max_progress == 0 || max_durability == 0 {
        return None;
    }

    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        crafter_level,
        rlvl.job_level,
        rlvl.progress_div,
        rlvl.quality_div,
        rlvl.progress_mod,
        rlvl.quality_mod,
    );
    let name_cn = db.item_name(r.item_id).unwrap_or("实机配方").to_string();
    let is_cosmic = r.is_cosmic;
    let stellar_steady_hand_charges = r.stellar_steady_hand_charges;
    let material_miracle_charges = r.material_miracle_charges;
    let is_collectable = db.is_item_collectable(r.item_id);
    let builtin_hit = EXPERT_PRESETS
        .iter()
        .find(|entry| entry.recipe_id == Some(recipe_id));
    let target_quality = builtin_hit
        .and_then(|e| e.target_quality)
        .or_else(|| (r.required_quality > 0).then_some(r.required_quality));
    let conditions_flag = builtin_hit
        .and_then(|e| e.conditions_flag)
        .or_else(|| {
            (rlvl.conditions_flag != 0 && rlvl.conditions_flag != 15)
                .then_some(rlvl.conditions_flag)
        })
        .or_else(|| conditions_flag_for_rlvl(effective_rlvl));
    let (quality_tiers, utility_weights) = infer_spec_utility_profile(
        &db,
        Some(recipe_id),
        max_quality,
        target_quality,
        r.is_expert,
        is_collectable,
        is_cosmic,
    );

    Some(ExpertRecipeSpec {
        name_cn,
        recipe_level: effective_rlvl,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: r.req_craftsmanship,
        job_level: crafter_level,
        max_cp: cp,
        is_expert: r.is_expert,
        is_collectable,
        manipulation_unlocked: profile.manipulation,
        specialist: profile.heart_and_soul || profile.quick_innovation,
        conditions: resolve_condition_weights(
            effective_rlvl,
            crafter_level,
            r.is_expert,
            conditions_flag,
        ),
        recipe_id: Some(recipe_id),
        target_quality,
        recipe_job_level: rlvl.job_level,
        stellar_steady_hand_charges,
        material_miracle_charges,
        match_source: RecipeMatchSource::AutoExactJob {
            recipe_id: Some(recipe_id),
            matched_count: 1,
            level_synced_to,
            stellar_steady_hand_charges,
        },
        splendorous_good_bonus: profile.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    })
}

/// 选取一个真实 Lv100 常规 750 HQ 配方（70 耐久，标准 4 球模型），供 `--sim` 调试沙盒使用
pub fn normal_750_recipe_preset(job: DoHJob, profile: &CrafterProfile) -> ExpertRecipeSpec {
    let db = RecipeDatabase::global();
    let job_id = job.job_index();
    let find_recipe = |target_rlvl: u16, match_job: bool| -> Option<u32> {
        for r in db.recipes() {
            if r.is_expert || r.max_level_scaling != 0 || r.recipe_level != target_rlvl {
                continue;
            }
            if match_job && r.job_id != job_id {
                continue;
            }
            if db.is_item_collectable(r.item_id) || r.required_quality > 0 {
                continue;
            }
            let Some(rlvl) = db.rlvl(r.recipe_level) else {
                continue;
            };
            let dur = u32::from(rlvl.max_durability) * u32::from(r.durability_factor) / 100;
            let qual = rlvl.max_quality * u32::from(r.quality_factor) / 100;
            if dur >= 70 && qual > 0 {
                return Some(r.id);
            }
        }
        None
    };

    for target_rlvl in [750u16, 740, 745, 730, 710] {
        if let Some(rid) =
            find_recipe(target_rlvl, true).or_else(|| find_recipe(target_rlvl, false))
            && let Some(spec) = recipe_spec_from_id(rid, profile)
        {
            return spec;
        }
    }

    let (craftsmanship, control, cp) = profile.effective_stats();
    let rlvl_id = if db.rlvl(750).is_some() { 750 } else { 740 };
    let rlvl = db.rlvl(rlvl_id).expect("fallback rlvl must exist");
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        profile.level.clamp(1, 100),
        rlvl.job_level,
        rlvl.progress_div,
        rlvl.quality_div,
        rlvl.progress_mod,
        rlvl.quality_mod,
    );
    let max_quality = rlvl.max_quality.max(16500);
    ExpertRecipeSpec {
        name_cn: "750级常规制作配方".to_string(),
        recipe_level: rlvl_id,
        max_progress: rlvl.max_progress.max(7500),
        max_quality,
        max_durability: 70,
        base_progress,
        base_quality,
        req_craftsmanship: 5380,
        job_level: profile.level.clamp(1, 100),
        max_cp: cp,
        is_expert: false,
        is_collectable: false,
        manipulation_unlocked: profile.manipulation,
        specialist: profile.is_specialist(),
        conditions: ConditionWeights::calibrated_standard_for_level(
            profile.level.clamp(1, 100),
            rlvl_id,
            &CalibratedOrbModel::cn_live_755(),
        ),
        recipe_id: None,
        target_quality: None,
        recipe_job_level: rlvl.job_level,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::ManualPreset,
        splendorous_good_bonus: profile.splendorous_good_bonus,
        quality_tiers: [max_quality, max_quality, max_quality],
        utility_weights: UtilityWeights::hq_with_full_bonus(0.25),
    }
}

#[derive(Debug, Clone)]
struct MatchedRecipeCandidate {
    recipe_id: Option<u32>,
    name_cn: String,
    job: DoHJob,
    effective_rlvl: u16,
    rlvl_job_level: u8,
    req_craftsmanship: u16,
    is_expert: bool,
    is_collectable: bool,
    is_cosmic: bool,
    conditions_flag: Option<u16>,
    target_quality: Option<u32>,
    level_synced_to: Option<u8>,
    stellar_steady_hand_charges: u8,
    material_miracle_charges: u8,
    is_builtin_preset: bool,
}

/// 自动根据视觉观测到的 `(max_progress, max_quality, max_durability)` 反查识别当前配方。
pub fn recipe_spec_from_observation(
    obs: &SynthesisObservation,
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    treat_unknown_as_expert: bool,
) -> Option<ExpertRecipeSpec> {
    recipe_spec_from_observation_with_layout(obs, profile, job, treat_unknown_as_expert, None)
}

/// 同 [`recipe_spec_from_observation`]，额外接入视觉版式信号（`Some(true)` = 收藏/硬门槛橙框版式，`Some(false)` = 普通 HQ 版式）。
pub fn recipe_spec_from_observation_with_layout(
    obs: &SynthesisObservation,
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
) -> Option<ExpertRecipeSpec> {
    let max_progress = obs.progress?.max;
    let max_quality = obs.quality?.max;
    let max_durability = obs.durability?.max as u16;
    identify_recipe_from_limits_with_layout(
        (max_progress, max_quality, max_durability),
        profile,
        job,
        obs.cp,
        obs.condition,
        treat_unknown_as_expert,
        is_collectable_layout,
    )
}

/// 基于实机画面上限 `(max_progress, max_quality, max_durability)` + 职业 + 等级执行 3 级反查识别。
pub fn identify_recipe_from_limits(
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
) -> Option<ExpertRecipeSpec> {
    identify_recipe_from_limits_with_layout(
        limits,
        profile,
        job,
        obs_cp,
        obs_condition,
        treat_unknown_as_expert,
        None,
    )
}

/// 安全两维降级反查：当 `durability` 暂未读出但 `(max_progress, max_quality)` 已知时，
/// 仅当全库中按 `(max_progress, max_quality)`（及职业/高难/版式信号）命中的所有候选配方具有
/// **唯一确定的 `max_durability`** 时，才补全该 `max_durability` 并委托
/// [`identify_recipe_from_limits_with_layout`] 返回配方；若对应多种不同耐久或无匹配，严格返回 `None`，绝不猜测。
#[allow(clippy::too_many_arguments)]
pub fn identify_recipe_from_pq_with_layout(
    pq_limits: (u32, u32),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
) -> Option<ExpertRecipeSpec> {
    identify_recipe_from_pq_detailed(
        pq_limits,
        profile,
        job,
        obs_cp,
        obs_condition,
        treat_unknown_as_expert,
        is_collectable_layout,
        &RecipeDisambiguationHints::default(),
    )
    .map(|r| r.spec)
}

/// 同 [`identify_recipe_from_pq_with_layout`]，支持接入 3 路消歧提示并返回碰撞组元数据。
#[allow(clippy::too_many_arguments)]
pub fn identify_recipe_from_pq_detailed(
    pq_limits: (u32, u32),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
    hints: &RecipeDisambiguationHints<'_>,
) -> Option<RecipeIdentificationResult> {
    let (max_progress, max_quality) = pq_limits;
    if max_progress == 0 {
        return None;
    }

    let db = RecipeDatabase::global();
    let crafter_level = profile.level.clamp(1, 100);
    let target_job_id = job.map(DoHJob::job_index);
    let obs_implies_expert = obs_condition.is_some_and(ExpertRecipeSpec::is_expert_only_condition);

    #[derive(Clone, Copy)]
    struct PqHit {
        dur: u16,
        is_expert: bool,
        is_compact_layout: bool,
    }

    let mut exact_job_hits: Vec<PqHit> = Vec::new();
    let mut cross_job_hits: Vec<PqHit> = Vec::new();
    let mut seen_recipe_ids: HashSet<u32> = HashSet::new();

    for r in db.recipes() {
        let (effective_rlvl, base_dur) = if r.max_level_scaling != 0 {
            let synced_lv = crafter_level.min(r.max_level_scaling);
            let Some(rlvl_id) = db.level_adjust(synced_lv) else {
                continue;
            };
            (rlvl_id, 80u16)
        } else {
            let Some(rlvl_rec) = db.rlvl(r.recipe_level) else {
                continue;
            };
            (r.recipe_level, rlvl_rec.max_durability)
        };

        let Some(rlvl_rec) = db.rlvl(effective_rlvl) else {
            continue;
        };
        let p = rlvl_rec.max_progress * u32::from(r.progress_factor) / 100;
        let q = rlvl_rec.max_quality * u32::from(r.quality_factor) / 100;
        let d = (u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16;
        if p != max_progress || q != max_quality || d == 0 || d > 120 {
            continue;
        }
        seen_recipe_ids.insert(r.id);

        let is_collectable = db.is_item_collectable(r.item_id);
        let is_compact_layout = is_collectable || r.required_quality > 0;
        let hit = PqHit {
            dur: d,
            is_expert: r.is_expert,
            is_compact_layout,
        };
        let is_same_job = target_job_id.is_none_or(|jid| jid == r.job_id);
        if is_same_job {
            exact_job_hits.push(hit);
        } else {
            cross_job_hits.push(hit);
        }
    }

    for entry in EXPERT_PRESETS {
        if entry.max_progress != max_progress
            || entry.max_quality != max_quality
            || entry.max_durability == 0
            || entry.max_durability > 120
        {
            continue;
        }
        if entry
            .recipe_id
            .is_some_and(|rid| seen_recipe_ids.contains(&rid))
        {
            continue;
        }
        let hit = PqHit {
            dur: entry.max_durability,
            is_expert: entry.is_expert,
            is_compact_layout: entry.target_quality.is_some(),
        };
        let same_job = match target_job_id {
            None => true,
            Some(jid) => entry.job_ids.is_empty() || entry.job_ids.contains(&jid),
        };
        if same_job {
            exact_job_hits.push(hit);
        } else {
            cross_job_hits.push(hit);
        }
    }

    let pool = if !exact_job_hits.is_empty() {
        exact_job_hits
    } else {
        cross_job_hits
    };
    if pool.is_empty() {
        return None;
    }

    let filtered: Vec<PqHit> = if obs_implies_expert {
        let exp: Vec<PqHit> = pool.iter().copied().filter(|h| h.is_expert).collect();
        if exp.is_empty() { pool } else { exp }
    } else {
        pool
    };
    let filtered: Vec<PqHit> = match is_collectable_layout {
        Some(vis_coll) => {
            let lay: Vec<PqHit> = filtered
                .iter()
                .copied()
                .filter(|h| h.is_compact_layout == vis_coll)
                .collect();
            if lay.is_empty() { filtered } else { lay }
        }
        None => filtered,
    };

    let first_dur = filtered.first()?.dur;
    if filtered.iter().any(|h| h.dur != first_dur) {
        return None;
    }

    identify_recipe_detailed(
        (max_progress, max_quality, first_dur),
        profile,
        job,
        obs_cp,
        obs_condition,
        treat_unknown_as_expert,
        is_collectable_layout,
        hints,
    )
}

/// 配方查找上下文键：一旦配方上限、职业或玩家面板三围/等级任一项发生变化（如新炉切换或手动修正三围/CP），
/// 立即重置实测高水位 CP 缓存，确保手动调高/调低 CP（Item 816）即时生效而绝不卡死在旧食物 CP。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ObservedCpContextKey {
    limits: (u32, u32, u16),
    job_id: Option<u8>,
    crafter_level: u8,
    craftsmanship: u16,
    control: u16,
    profile_cp: u16,
}

/// 实测 `obs_cp` 防抖高水位器：
/// - 在同一 `(limits, job, profile)` 上下文内，若单帧或多帧 `_ParameterWidget` OCR 瞬时漏读（`obs_cp == None`），
///   保持已观测到的食物/药水有效 CP 上限，绝不回落到裸档案 CP 导致 `cfg_sig` 反复翻转与高频重复求解风暴；
/// - 只要配方上限、职业或玩家档案三围/等级/CP 发生显式变更（调高或调低），立即清空旧高水位并采用新档案 CP。
#[derive(Debug, Clone, Default)]
pub struct ObservedCpDebouncer {
    last_key: Option<ObservedCpContextKey>,
    observed_high_cp: Option<u16>,
}

impl ObservedCpDebouncer {
    pub const fn new() -> Self {
        Self {
            last_key: None,
            observed_high_cp: None,
        }
    }

    pub fn reset(&mut self) {
        self.last_key = None;
        self.observed_high_cp = None;
    }

    /// 依据当前上下文与本帧 `obs_cp` 计算防抖后的 `effective_max_cp`。
    pub fn resolve(
        &mut self,
        limits: (u32, u32, u16),
        profile: &CrafterProfile,
        job: Option<DoHJob>,
        obs_cp: Option<ValuePair>,
    ) -> u16 {
        let crafter_level = profile.level.clamp(1, 100);
        let (craftsmanship, control, profile_cp) = profile.effective_stats();
        let key = ObservedCpContextKey {
            limits,
            job_id: job.map(DoHJob::job_index),
            crafter_level,
            craftsmanship,
            control,
            profile_cp,
        };
        if self.last_key != Some(key) {
            self.last_key = Some(key);
            self.observed_high_cp = None;
        }
        if let Some(c) = obs_cp {
            let obs_val = (c.max.max(c.current) as u16).min(3000);
            if obs_val > profile_cp {
                self.observed_high_cp = Some(
                    self.observed_high_cp
                        .map_or(obs_val, |prev| prev.max(obs_val)),
                );
            }
        }
        resolve_effective_max_cp_with_floor(profile_cp, obs_cp, self.observed_high_cp)
    }
}

thread_local! {
    static OBSERVED_CP_DEBOUNCE: RefCell<ObservedCpDebouncer> =
        const { RefCell::new(ObservedCpDebouncer::new()) };
}

/// 清空当前线程的 `obs_cp` 防抖高水位缓存（例如制作窗口关闭、切换会话或离线单测隔离时调用）。
pub fn reset_observed_cp_debounce() {
    OBSERVED_CP_DEBOUNCE.with(|cell| {
        if let Ok(mut debouncer) = cell.try_borrow_mut() {
            debouncer.reset();
        }
    });
}

/// 无状态辅助函数：结合基础档案 CP、本帧观测 `obs_cp` 以及可选高水位下限 `cp_floor` 计算 `effective_max_cp`。
#[inline]
pub fn resolve_effective_max_cp_with_floor(
    profile_cp: u16,
    obs_cp: Option<ValuePair>,
    cp_floor: Option<u16>,
) -> u16 {
    let obs_val = obs_cp
        .map(|c| (c.max.max(c.current) as u16).min(3000))
        .unwrap_or(0);
    let floor_val = cp_floor.unwrap_or(0).min(3000);
    profile_cp.max(obs_val).max(floor_val)
}

/// 同 [`identify_recipe_from_limits`]，额外传入视觉版式信号 `is_collectable_layout`。
///
/// 内置单线程防抖高水位：同一 `(limits, job, profile)` 下瞬时 `obs_cp == None` OCR 漏读不会令
/// `effective_max_cp` 从食物/药水 CP 跌回裸档案 CP；当玩家显式修改档案三围/CP 或切换配方/职业时自动重置。
#[allow(clippy::too_many_arguments)]
pub fn identify_recipe_from_limits_with_layout(
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
) -> Option<ExpertRecipeSpec> {
    identify_recipe_detailed(
        limits,
        profile,
        job,
        obs_cp,
        obs_condition,
        treat_unknown_as_expert,
        is_collectable_layout,
        &RecipeDisambiguationHints::default(),
    )
    .map(|r| r.spec)
}

/// 3 路精准配方识别入口：按 `(job, P, Q, D, layout)` 检索候选，在决胜排序前应用
/// `Synthesis` N47 配方名提示与 `_ActionContents` 任务技能提示过滤同参碰撞，并返回
/// 完整 [`RecipeIdentificationResult`]（含碰撞候选名与任务技能变体元数据）。
#[allow(clippy::too_many_arguments)]
pub fn identify_recipe_detailed(
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
    hints: &RecipeDisambiguationHints<'_>,
) -> Option<RecipeIdentificationResult> {
    let (max_progress, _, max_durability) = limits;
    if max_progress == 0 || max_durability == 0 {
        return None;
    }
    let effective_max_cp = OBSERVED_CP_DEBOUNCE.with(|cell| {
        if let Ok(mut debouncer) = cell.try_borrow_mut() {
            debouncer.resolve(limits, profile, job, obs_cp)
        } else {
            let (_, _, cp) = profile.effective_stats();
            resolve_effective_max_cp_with_floor(cp, obs_cp, None)
        }
    });
    identify_recipe_from_limits_with_effective_cp(
        limits,
        profile,
        job,
        effective_max_cp,
        obs_condition,
        treat_unknown_as_expert,
        is_collectable_layout,
        hints,
    )
}

/// 同 [`identify_recipe_detailed`]，仅返回识别出的 [`ExpertRecipeSpec`]。
#[allow(clippy::too_many_arguments)]
pub fn identify_recipe_from_limits_with_hints(
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
    hints: &RecipeDisambiguationHints<'_>,
) -> Option<ExpertRecipeSpec> {
    identify_recipe_detailed(
        limits,
        profile,
        job,
        obs_cp,
        obs_condition,
        treat_unknown_as_expert,
        is_collectable_layout,
        hints,
    )
    .map(|r| r.spec)
}

/// 无状态显式版本：由调用方显式传入已防抖的 `cp_floor`（例如当前炉已锁定的高水位 `max_cp`），
/// 不读写线程局部状态，便于并发调用方、会话状态机或只读预览路径显式管理 CP 生命周期。
#[allow(clippy::too_many_arguments)]
pub fn identify_recipe_detailed_with_cp_floor(
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    cp_floor: Option<u16>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
    hints: &RecipeDisambiguationHints<'_>,
) -> Option<RecipeIdentificationResult> {
    let (max_progress, _, max_durability) = limits;
    if max_progress == 0 || max_durability == 0 {
        return None;
    }
    let (_, _, cp) = profile.effective_stats();
    let effective_max_cp = resolve_effective_max_cp_with_floor(cp, obs_cp, cp_floor);
    identify_recipe_from_limits_with_effective_cp(
        limits,
        profile,
        job,
        effective_max_cp,
        obs_condition,
        treat_unknown_as_expert,
        is_collectable_layout,
        hints,
    )
}

/// 无状态显式版本：由调用方显式传入已防抖的 `cp_floor`（例如当前炉已锁定的高水位 `max_cp`），
/// 不读写线程局部状态，便于并发调用方或会话状态机显式管理 CP 生命周期。
#[allow(clippy::too_many_arguments)]
pub fn identify_recipe_from_limits_with_layout_and_cp_floor(
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    obs_cp: Option<ValuePair>,
    cp_floor: Option<u16>,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
) -> Option<ExpertRecipeSpec> {
    identify_recipe_detailed_with_cp_floor(
        limits,
        profile,
        job,
        obs_cp,
        cp_floor,
        obs_condition,
        treat_unknown_as_expert,
        is_collectable_layout,
        &RecipeDisambiguationHints::default(),
    )
    .map(|r| r.spec)
}

#[allow(clippy::too_many_arguments)]
fn identify_recipe_from_limits_with_effective_cp(
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    job: Option<DoHJob>,
    effective_max_cp: u16,
    obs_condition: Option<CraftCondition>,
    treat_unknown_as_expert: bool,
    is_collectable_layout: Option<bool>,
    hints: &RecipeDisambiguationHints<'_>,
) -> Option<RecipeIdentificationResult> {
    let (max_progress, max_quality, max_durability) = limits;
    if max_progress == 0 || max_durability == 0 {
        return None;
    }

    let db = RecipeDatabase::global();
    let crafter_level = profile.level.clamp(1, 100);
    let (craftsmanship, control, _) = profile.effective_stats();
    let target_job_id = job.map(DoHJob::job_index);
    let obs_implies_expert = obs_condition.is_some_and(ExpertRecipeSpec::is_expert_only_condition);

    let mut exact_job_matches: Vec<MatchedRecipeCandidate> = Vec::new();
    let mut cross_job_matches: Vec<MatchedRecipeCandidate> = Vec::new();
    let mut seen_recipe_ids: HashSet<u32> = HashSet::new();

    // 1. 扫描全量 `RecipeDatabase`（包含普通配方、高难配方、宇宙探索等级同步配方）
    for r in db.recipes() {
        let (effective_rlvl, base_dur, level_synced_to) = if r.max_level_scaling != 0 {
            let synced_lv = crafter_level.min(r.max_level_scaling);
            let Some(rlvl_id) = db.level_adjust(synced_lv) else {
                continue;
            };
            (rlvl_id, 80u16, Some(synced_lv))
        } else {
            let Some(rlvl_rec) = db.rlvl(r.recipe_level) else {
                continue;
            };
            (r.recipe_level, rlvl_rec.max_durability, None)
        };

        let Some(rlvl_rec) = db.rlvl(effective_rlvl) else {
            continue;
        };
        let p = rlvl_rec.max_progress * u32::from(r.progress_factor) / 100;
        let q = rlvl_rec.max_quality * u32::from(r.quality_factor) / 100;
        let d = (u32::from(base_dur) * u32::from(r.durability_factor) / 100) as u16;
        if p != max_progress || q != max_quality || d != max_durability {
            continue;
        }

        let Some(matched_job) = DoHJob::from_job_index(r.job_id) else {
            continue;
        };
        let name_cn = db
            .item_name(r.item_id)
            .unwrap_or("实机识别配方")
            .to_string();
        let is_cosmic = r.is_cosmic;
        let stellar_steady_hand_charges = r.stellar_steady_hand_charges;
        let material_miracle_charges = r.material_miracle_charges;
        let is_collectable = db.is_item_collectable(r.item_id);
        let builtin_hit = EXPERT_PRESETS.iter().find(|entry| {
            entry.max_progress == max_progress
                && entry.max_quality == max_quality
                && entry.max_durability == max_durability
                && entry.name_cn == name_cn
                && (entry.job_ids.is_empty() || entry.job_ids.contains(&r.job_id))
        });
        let is_builtin_preset = builtin_hit.is_some();
        let target_quality = builtin_hit
            .and_then(|e| e.target_quality)
            .or_else(|| (r.required_quality > 0).then_some(r.required_quality));
        let conditions_flag = builtin_hit
            .and_then(|e| e.conditions_flag)
            .or_else(|| {
                (rlvl_rec.conditions_flag != 0 && rlvl_rec.conditions_flag != 15)
                    .then_some(rlvl_rec.conditions_flag)
            })
            .or_else(|| conditions_flag_for_rlvl(effective_rlvl));

        seen_recipe_ids.insert(r.id);
        let cand = MatchedRecipeCandidate {
            recipe_id: Some(r.id),
            name_cn,
            job: matched_job,
            effective_rlvl,
            rlvl_job_level: rlvl_rec.job_level,
            req_craftsmanship: r.req_craftsmanship,
            is_expert: r.is_expert,
            is_collectable,
            is_cosmic,
            conditions_flag,
            target_quality,
            level_synced_to,
            stellar_steady_hand_charges,
            material_miracle_charges,
            is_builtin_preset,
        };

        let is_same_job = target_job_id.is_none_or(|jid| jid == r.job_id);
        if is_same_job {
            exact_job_matches.push(cand);
        } else {
            cross_job_matches.push(cand);
        }
    }

    // 2. 补充扫描内置 `EXPERT_PRESETS`（确保尚未更新快照的新版本高难同样精确命中）
    for entry in EXPERT_PRESETS {
        if entry.max_progress != max_progress
            || entry.max_quality != max_quality
            || entry.max_durability != max_durability
        {
            continue;
        }
        if entry
            .recipe_id
            .is_some_and(|rid| seen_recipe_ids.contains(&rid))
        {
            continue;
        }
        let Some(rlvl_rec) = db.rlvl(entry.recipe_level) else {
            continue;
        };
        let same_job = match target_job_id {
            None => true,
            Some(jid) => entry.job_ids.is_empty() || entry.job_ids.contains(&jid),
        };
        let matched_job = if same_job {
            job.or_else(|| {
                entry
                    .job_ids
                    .first()
                    .copied()
                    .and_then(DoHJob::from_job_index)
            })
            .unwrap_or(DoHJob::Wvr)
        } else {
            entry
                .job_ids
                .first()
                .copied()
                .and_then(DoHJob::from_job_index)
                .unwrap_or(DoHJob::Wvr)
        };
        let cand = MatchedRecipeCandidate {
            recipe_id: entry.recipe_id,
            name_cn: entry.name_cn.to_string(),
            job: matched_job,
            effective_rlvl: entry.recipe_level,
            rlvl_job_level: rlvl_rec.job_level,
            req_craftsmanship: entry.req_craftsmanship,
            is_expert: entry.is_expert,
            is_collectable: false,
            is_cosmic: entry.stellar_steady_hand_charges > 0,
            conditions_flag: entry
                .conditions_flag
                .or_else(|| conditions_flag_for_rlvl(entry.recipe_level)),
            target_quality: entry.target_quality,
            level_synced_to: None,
            stellar_steady_hand_charges: entry.stellar_steady_hand_charges,
            material_miracle_charges: 0,
            is_builtin_preset: true,
        };
        if same_job {
            exact_job_matches.push(cand);
        } else {
            cross_job_matches.push(cand);
        }
    }

    // 优先级 1：同职业精确命中
    if !exact_job_matches.is_empty() {
        return Some(resolve_candidate_pool(
            &db,
            exact_job_matches,
            false,
            limits,
            profile,
            craftsmanship,
            control,
            effective_max_cp,
            crafter_level,
            obs_implies_expert,
            is_collectable_layout,
            hints,
        ));
    }

    // 优先级 2：跨职业精确命中
    if !cross_job_matches.is_empty() {
        return Some(resolve_candidate_pool(
            &db,
            cross_job_matches,
            true,
            limits,
            profile,
            craftsmanship,
            control,
            effective_max_cp,
            crafter_level,
            obs_implies_expert,
            is_collectable_layout,
            hints,
        ));
    }

    // 优先级 3：新版本未收录配方兜底（保留实读上限，按最接近同等级段 rLvl 估算）
    let is_expert = obs_implies_expert || treat_unknown_as_expert;
    let estimated_rlvl = select_closest_rlvl(
        &db,
        crafter_level,
        max_progress,
        max_quality,
        max_durability,
        is_expert,
    );
    let rlvl = db
        .rlvl(estimated_rlvl)
        .or_else(|| db.rlvl(776))
        .expect("fallback rlvl must exist");
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        crafter_level,
        rlvl.job_level,
        rlvl.progress_div,
        rlvl.quality_div,
        rlvl.progress_mod,
        rlvl.quality_mod,
    );
    // 未知配方兜底：FF14 收藏品与「完成所需品质 > 0」配方共用无 HQ% 橙框，不能单凭版式推定为收藏品
    let (quality_tiers, utility_weights) =
        infer_utility_profile(max_quality, None, is_expert, false, false);
    let spec = ExpertRecipeSpec {
        name_cn: format!("未收录配方 ({max_progress}/{max_quality}/{max_durability})"),
        recipe_level: estimated_rlvl,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: 0,
        job_level: crafter_level,
        max_cp: effective_max_cp,
        is_expert,
        is_collectable: false,
        manipulation_unlocked: profile.manipulation,
        specialist: profile.heart_and_soul || profile.quick_innovation,
        conditions: resolve_condition_weights(estimated_rlvl, crafter_level, is_expert, None),
        recipe_id: None,
        target_quality: None,
        recipe_job_level: 0,
        stellar_steady_hand_charges: 0,
        material_miracle_charges: 0,
        match_source: RecipeMatchSource::AutoFallbackEstimated { estimated_rlvl },
        splendorous_good_bonus: profile.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    };
    Some(RecipeIdentificationResult {
        spec,
        collision: RecipeCollisionInfo::default(),
        cosmic_mission_id: None,
    })
}

fn filter_candidates_by_duty_hint(
    candidates: &[MatchedRecipeCandidate],
    hint: DutyActionDisambiguationHint,
) -> Vec<MatchedRecipeCandidate> {
    match hint {
        DutyActionDisambiguationHint::SingleSlotNoDutyAction => candidates
            .iter()
            .filter(|c| c.stellar_steady_hand_charges == 0 && c.material_miracle_charges == 0)
            .cloned()
            .collect(),
        DutyActionDisambiguationHint::DualSlot { kind, max_charges } => {
            let matches_all = |c: &MatchedRecipeCandidate| -> bool {
                if c.stellar_steady_hand_charges == 0 && c.material_miracle_charges == 0 {
                    return false;
                }
                match (kind, max_charges) {
                    (Some(DutyActionIconKind::StellarSteadyHand), Some(y)) => {
                        c.stellar_steady_hand_charges == y
                    }
                    (Some(DutyActionIconKind::MaterialMiracle), Some(y)) => {
                        c.material_miracle_charges == y
                    }
                    (Some(DutyActionIconKind::StellarSteadyHand), None) => {
                        c.stellar_steady_hand_charges > 0
                    }
                    (Some(DutyActionIconKind::MaterialMiracle), None) => {
                        c.material_miracle_charges > 0
                    }
                    (Some(DutyActionIconKind::Unknown) | None, Some(y)) => {
                        c.stellar_steady_hand_charges == y || c.material_miracle_charges == y
                    }
                    (Some(DutyActionIconKind::Unknown) | None, None) => true,
                }
            };
            let strict: Vec<_> = candidates
                .iter()
                .filter(|c| matches_all(c))
                .cloned()
                .collect();
            if !strict.is_empty() {
                return strict;
            }
            // 若 (kind, max_charges) 组合过严无命中，先退回仅按 max_charges 过滤，再退回仅按 kind，最后退回任意有技能候选
            if let Some(y) = max_charges {
                let by_max: Vec<_> = candidates
                    .iter()
                    .filter(|c| {
                        c.stellar_steady_hand_charges == y || c.material_miracle_charges == y
                    })
                    .cloned()
                    .collect();
                if !by_max.is_empty() {
                    return by_max;
                }
            }
            if let Some(k) = kind.filter(|&k| k != DutyActionIconKind::Unknown) {
                let by_kind: Vec<_> = candidates
                    .iter()
                    .filter(|c| match k {
                        DutyActionIconKind::StellarSteadyHand => c.stellar_steady_hand_charges > 0,
                        DutyActionIconKind::MaterialMiracle => c.material_miracle_charges > 0,
                        DutyActionIconKind::Unknown => false,
                    })
                    .cloned()
                    .collect();
                if !by_kind.is_empty() {
                    return by_kind;
                }
            }
            candidates
                .iter()
                .filter(|c| c.stellar_steady_hand_charges > 0 || c.material_miracle_charges > 0)
                .cloned()
                .collect()
        }
    }
}

fn collect_collision_info(
    candidates: &[MatchedRecipeCandidate],
    is_cross_job: bool,
) -> RecipeCollisionInfo {
    let mut distinct_candidate_names: Vec<String> = Vec::new();
    let mut candidate_duty_variants: Vec<CandidateDutyActionVariant> = Vec::new();
    let mut first_duty_sig: Option<(u8, u8)> = None;
    let mut has_duty_action_ambiguity = false;

    for c in candidates {
        if !distinct_candidate_names.contains(&c.name_cn) {
            distinct_candidate_names.push(c.name_cn.clone());
        }
        if c.stellar_steady_hand_charges > 0 {
            let v = CandidateDutyActionVariant {
                action: ExpertAction::StellarSteadyHand,
                max_charges: c.stellar_steady_hand_charges,
            };
            if !candidate_duty_variants.contains(&v) {
                candidate_duty_variants.push(v);
            }
        }
        if c.material_miracle_charges > 0 {
            let v = CandidateDutyActionVariant {
                action: ExpertAction::MaterialMiracle,
                max_charges: c.material_miracle_charges,
            };
            if !candidate_duty_variants.contains(&v) {
                candidate_duty_variants.push(v);
            }
        }
        let sig = (c.stellar_steady_hand_charges, c.material_miracle_charges);
        match first_duty_sig {
            None => first_duty_sig = Some(sig),
            Some(prev) if prev != sig => has_duty_action_ambiguity = true,
            _ => {}
        }
    }

    RecipeCollisionInfo {
        matched_count: candidates.len(),
        is_cross_job,
        distinct_candidate_names,
        any_candidate_has_duty_charges: !candidate_duty_variants.is_empty(),
        candidate_duty_variants,
        has_duty_action_ambiguity,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_candidate_pool(
    db: &RecipeDatabase,
    mut pool: Vec<MatchedRecipeCandidate>,
    is_cross_job: bool,
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    craftsmanship: u16,
    control: u16,
    effective_max_cp: u16,
    crafter_level: u8,
    obs_implies_expert: bool,
    is_collectable_layout: Option<bool>,
    hints: &RecipeDisambiguationHints<'_>,
) -> RecipeIdentificationResult {
    // 1. 先按已确认视觉物理特征（高难状态球、收藏/紧凑橙框版式）收窄候选池（仅在有匹配时收窄）
    if obs_implies_expert {
        let exp: Vec<_> = pool.iter().filter(|c| c.is_expert).cloned().collect();
        if !exp.is_empty() {
            pool = exp;
        }
    }
    if let Some(vis_collectable) = is_collectable_layout {
        let lay: Vec<_> = pool
            .iter()
            .filter(|c| (c.is_collectable || c.target_quality.is_some()) == vis_collectable)
            .cloned()
            .collect();
        if !lay.is_empty() {
            pool = lay;
        }
    }

    // 2. 在决胜排序前应用 N47 配方标题提示与 `_ActionContents` 任务技能提示
    if let Some(name) = hints.matched_recipe_name {
        let by_name: Vec<_> = pool.iter().filter(|c| c.name_cn == name).cloned().collect();
        if !by_name.is_empty() {
            pool = by_name;
        }
    }
    if let Some(duty_hint) = hints.duty_action {
        let by_duty = filter_candidates_by_duty_hint(&pool, duty_hint);
        if !by_duty.is_empty() {
            pool = by_duty;
        }
    }

    // 3. 排序并汇总剩余碰撞元数据
    sort_candidates(
        &mut pool,
        crafter_level,
        obs_implies_expert,
        is_collectable_layout,
    );
    let collision = collect_collision_info(&pool, is_cross_job);
    let matched_count = pool.len();
    let primary = &pool[0];
    let spec = build_matched_spec(
        db,
        primary,
        matched_count,
        is_cross_job,
        limits,
        profile,
        craftsmanship,
        control,
        effective_max_cp,
        is_collectable_layout,
    );
    let cosmic_mission_id = primary.recipe_id.and_then(|rid| {
        db.recipe(rid)
            .and_then(|r| r.cosmic_mission_id)
            .or_else(|| db.cosmic_mission_for_recipe(rid).map(|m| m.mission_id))
    });
    RecipeIdentificationResult {
        spec,
        collision,
        cosmic_mission_id,
    }
}

fn sort_candidates(
    candidates: &mut [MatchedRecipeCandidate],
    crafter_level: u8,
    obs_implies_expert: bool,
    is_collectable_layout: Option<bool>,
) {
    candidates.sort_by(|a, b| {
        let expert_match_a = !obs_implies_expert || a.is_expert;
        let expert_match_b = !obs_implies_expert || b.is_expert;
        let layout_match_a = match is_collectable_layout {
            Some(vis_collectable) => {
                let cand_compact = a.is_collectable || a.target_quality.is_some();
                cand_compact == vis_collectable
            }
            None => true,
        };
        let layout_match_b = match is_collectable_layout {
            Some(vis_collectable) => {
                let cand_compact = b.is_collectable || b.target_quality.is_some();
                cand_compact == vis_collectable
            }
            None => true,
        };
        let reachable_a = a.rlvl_job_level <= crafter_level;
        let reachable_b = b.rlvl_job_level <= crafter_level;
        let lvl_gap_a = a.rlvl_job_level.abs_diff(crafter_level);
        let lvl_gap_b = b.rlvl_job_level.abs_diff(crafter_level);

        expert_match_b
            .cmp(&expert_match_a)
            .then_with(|| reachable_b.cmp(&reachable_a))
            .then_with(|| layout_match_b.cmp(&layout_match_a))
            .then_with(|| lvl_gap_a.cmp(&lvl_gap_b))
            .then_with(|| b.is_builtin_preset.cmp(&a.is_builtin_preset))
            .then_with(|| b.effective_rlvl.cmp(&a.effective_rlvl))
            .then_with(|| b.recipe_id.cmp(&a.recipe_id))
    });
}

#[allow(clippy::too_many_arguments)]
fn build_matched_spec(
    db: &RecipeDatabase,
    primary: &MatchedRecipeCandidate,
    matched_count: usize,
    is_cross_job: bool,
    limits: (u32, u32, u16),
    profile: &CrafterProfile,
    craftsmanship: u16,
    control: u16,
    effective_max_cp: u16,
    is_collectable_layout: Option<bool>,
) -> ExpertRecipeSpec {
    let (max_progress, max_quality, max_durability) = limits;
    let rlvl = db
        .rlvl(primary.effective_rlvl)
        .expect("matched candidate rlvl must exist");
    let crafter_level = profile.level.clamp(1, 100);
    let (base_progress, base_quality) = ExpertRecipeSpec::compute_base_efficiency(
        craftsmanship,
        control,
        crafter_level,
        rlvl.job_level,
        rlvl.progress_div,
        rlvl.quality_div,
        rlvl.progress_mod,
        rlvl.quality_mod,
    );

    let name_cn = if matched_count > 1 {
        format!("{} 等 {matched_count} 个同参配方", primary.name_cn)
    } else {
        primary.name_cn.clone()
    };

    let match_source = if is_cross_job {
        RecipeMatchSource::AutoCrossJob {
            recipe_id: primary.recipe_id,
            matched_job: primary.job,
            matched_count,
            level_synced_to: primary.level_synced_to,
            stellar_steady_hand_charges: primary.stellar_steady_hand_charges,
        }
    } else {
        RecipeMatchSource::AutoExactJob {
            recipe_id: primary.recipe_id,
            matched_count,
            level_synced_to: primary.level_synced_to,
            stellar_steady_hand_charges: primary.stellar_steady_hand_charges,
        }
    };

    // 严格以数据库 `Item.AlwaysCollectable` 为准，绝不因共享橙框版式把 `required_quality > 0`
    // 或普通配方误推为收藏品
    let effective_is_collectable = primary.is_collectable;
    let effective_target_quality = if is_collectable_layout == Some(false) && !primary.is_expert {
        None
    } else {
        primary.target_quality
    };
    let (quality_tiers, utility_weights) = infer_spec_utility_profile(
        db,
        primary.recipe_id,
        max_quality,
        effective_target_quality,
        primary.is_expert,
        effective_is_collectable,
        primary.is_cosmic,
    );

    ExpertRecipeSpec {
        name_cn,
        recipe_level: primary.effective_rlvl,
        max_progress,
        max_quality,
        max_durability,
        base_progress,
        base_quality,
        req_craftsmanship: primary.req_craftsmanship,
        job_level: crafter_level,
        max_cp: effective_max_cp,
        is_expert: primary.is_expert,
        is_collectable: effective_is_collectable,
        manipulation_unlocked: profile.manipulation,
        specialist: profile.heart_and_soul || profile.quick_innovation,
        conditions: resolve_condition_weights(
            primary.effective_rlvl,
            crafter_level,
            primary.is_expert,
            primary.conditions_flag,
        ),
        recipe_id: primary.recipe_id,
        target_quality: effective_target_quality,
        recipe_job_level: rlvl.job_level,
        stellar_steady_hand_charges: primary.stellar_steady_hand_charges,
        material_miracle_charges: primary.material_miracle_charges,
        match_source,
        splendorous_good_bonus: profile.splendorous_good_bonus,
        quality_tiers,
        utility_weights,
    }
}

/// Resolve `(quality_tiers, utility_weights)` for a matched/known recipe, consulting
/// `CosmicMissionRecipeEntry` (`refin_thresholds`, `can_be_hq`, `is_collectable`) for Cosmic recipes
/// while leaving all non-Cosmic recipes 100% unchanged.
fn infer_spec_utility_profile(
    db: &RecipeDatabase,
    recipe_id: Option<u32>,
    max_quality: u32,
    target_quality: Option<u32>,
    is_expert: bool,
    is_collectable: bool,
    is_cosmic: bool,
) -> ([u32; 3], UtilityWeights) {
    if let Some((_, entry)) = recipe_id
        .filter(|_| is_cosmic)
        .and_then(|rid| db.cosmic_recipe_entry(rid))
    {
        return infer_cosmic_utility_profile(
            max_quality,
            target_quality,
            is_expert,
            is_collectable || entry.is_collectable,
            entry.can_be_hq,
            entry.refin_thresholds,
        );
    }
    infer_utility_profile(
        max_quality,
        target_quality,
        is_expert,
        is_collectable,
        is_cosmic,
    )
}

fn active_recipe_levels(db: &RecipeDatabase) -> &'static [(u16, bool)] {
    static CACHE: OnceLock<Vec<(u16, bool)>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut seen = vec![(false, false); db.rlvls().len()];
        for r in db.recipes() {
            let idx = usize::from(r.recipe_level);
            if idx < seen.len() {
                seen[idx].0 = true;
                seen[idx].1 |= r.is_expert;
            }
        }
        for entry in EXPERT_PRESETS {
            let idx = usize::from(entry.recipe_level);
            if idx < seen.len() {
                seen[idx].0 = true;
                seen[idx].1 |= entry.is_expert;
            }
        }
        seen.into_iter()
            .enumerate()
            .filter_map(|(idx, (used, has_expert))| used.then_some((idx as u16, has_expert)))
            .collect()
    })
}

fn select_closest_rlvl(
    db: &RecipeDatabase,
    crafter_level: u8,
    max_progress: u32,
    max_quality: u32,
    max_durability: u16,
    is_expert: bool,
) -> u16 {
    let mut best: Option<(f64, u16)> = None;
    let is_short_dur = max_durability <= 40;

    for &(rlvl_id, has_expert) in active_recipe_levels(db) {
        let Some(rlvl) = db.rlvl(rlvl_id) else {
            continue;
        };
        if rlvl.job_level > crafter_level || rlvl.max_progress == 0 {
            continue;
        }
        let (exp_p, exp_q) = if is_short_dur && rlvl.max_durability >= 60 {
            (
                rlvl.max_progress as f64 * 0.56,
                rlvl.max_quality as f64 * 0.67,
            )
        } else {
            (rlvl.max_progress as f64, rlvl.max_quality as f64)
        };

        let p_err = ((max_progress as f64 - exp_p) / exp_p.max(1.0)).abs();
        let q_err = if max_quality > 0 && exp_q > 0.0 {
            ((max_quality as f64 - exp_q) / exp_q).abs()
        } else {
            0.0
        };
        let level_penalty = f64::from(crafter_level.saturating_sub(rlvl.job_level)) * 0.04;
        let expert_penalty = if is_expert && !has_expert { 0.12 } else { 0.0 };
        let score = p_err + q_err + level_penalty + expert_penalty;

        if best.is_none_or(|(best_score, _)| score < best_score) {
            best = Some((score, rlvl_id));
        }
    }

    best.map(|(_, id)| id)
        .unwrap_or(if is_expert { 776 } else { 770 })
}
