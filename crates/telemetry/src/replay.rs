//! Offline craft session JSONL log parsing, corpus statistics, and solver replay comparison.
//!
//! Merged from the legacy `solver::expert::telemetry` module into the unified `telemetry` crate
//! (dropping the redundant JSONL file recorder wrapper in favor of SQLite WAL `HistoryDb`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use craft_sim::{
    ConditionWeights, ConsumableSelection, CraftCondition, CraftSessionOutcome, CrafterProfile,
    DoHJob, ExpertAction, ExpertRecipeSpec, ExpertSim, ExpertState, RecipeMatchSource,
    infer_utility_profile,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use vision::{
    ConditionClassification, ConditionTextAnalysis, HotbarGcdReading, ObservedCraftingBuffs,
    OrbHsvStats, SynthesisLayoutKind, SynthesisObservation, ValuePair,
};

/// 结构化轨迹日志 JSONL Schema 版本号
pub const TELEMETRY_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum CraftLogError {
    #[error("读写轨迹日志 I/O 失败: {0}")]
    Io(#[from] std::io::Error),
    #[error("轨迹日志第 {line} 行 JSON 解析失败: {source}")]
    Json {
        line: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error("轨迹日志缺少 SessionStart 事件")]
    MissingSessionStart,
    #[error("不支持的轨迹日志 schema_version={0}")]
    UnsupportedSchemaVersion(u32),
}

/// 返回当前 Unix 纪元毫秒时间戳
pub fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// 状态球英文键名（用于日志分布与转移矩阵）
pub const fn condition_key(cond: CraftCondition) -> &'static str {
    match cond {
        CraftCondition::Normal => "Normal",
        CraftCondition::Good => "Good",
        CraftCondition::Excellent => "Excellent",
        CraftCondition::Poor => "Poor",
        CraftCondition::Centered => "Centered",
        CraftCondition::Sturdy => "Sturdy",
        CraftCondition::Pliant => "Pliant",
        CraftCondition::Malleable => "Malleable",
        CraftCondition::Primed => "Primed",
        CraftCondition::GoodOmen => "GoodOmen",
        CraftCondition::Robust => "Robust",
    }
}

/// 轨迹日志中记录的制作者属性快照
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryCrafterStats {
    pub craftsmanship: u16,
    pub control: u16,
    pub max_cp: u16,
    pub specialist: bool,
    pub manipulation: bool,
    pub food: Option<ConsumableSelection>,
    pub potion: Option<ConsumableSelection>,
    #[serde(default)]
    pub splendorous_good_bonus: bool,
}

impl TelemetryCrafterStats {
    pub fn from_profile(profile: &CrafterProfile, spec_max_cp: u16) -> Self {
        let (eff_c, eff_ctrl, eff_cp) = profile.effective_stats();
        Self {
            craftsmanship: eff_c,
            control: eff_ctrl,
            max_cp: eff_cp.max(spec_max_cp),
            specialist: profile.heart_and_soul || profile.quick_innovation,
            manipulation: profile.manipulation,
            food: profile.food,
            potion: profile.potion,
            splendorous_good_bonus: profile.splendorous_good_bonus,
        }
    }
}

/// 轨迹日志中记录的配方规格元数据
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryRecipeMeta {
    pub name: String,
    pub recipe_id: Option<u32>,
    pub rlvl: u16,
    pub is_expert: bool,
    #[serde(default)]
    pub is_collectable: bool,
    pub max_progress: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub base_progress: u32,
    pub base_quality: u32,
    pub detect_source: RecipeMatchSource,
    #[serde(default)]
    pub req_craftsmanship: u16,
    #[serde(default)]
    pub stellar_steady_hand_charges: u8,
    #[serde(default = "ConditionWeights::expert_7x_default")]
    pub conditions: ConditionWeights,
}

impl TelemetryRecipeMeta {
    pub fn from_spec(spec: &ExpertRecipeSpec) -> Self {
        Self {
            name: spec.name_cn.clone(),
            recipe_id: spec.recipe_id,
            rlvl: spec.recipe_level,
            is_expert: spec.is_expert,
            is_collectable: spec.is_collectable,
            max_progress: spec.max_progress,
            max_quality: spec.max_quality,
            target_quality: spec.target_quality,
            max_durability: spec.max_durability,
            base_progress: spec.base_progress,
            base_quality: spec.base_quality,
            detect_source: spec.match_source.clone(),
            req_craftsmanship: spec.req_craftsmanship,
            stellar_steady_hand_charges: spec.stellar_steady_hand_charges,
            conditions: spec.conditions.clone(),
        }
    }
}

/// 状态文字匹配诊断摘要（紧凑可序列化）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryTextMatchDiag {
    pub estimated_char_count: u8,
    pub block_count: u8,
    pub aspect_ratio: f32,
    pub char_count_confidence: f32,
    pub used_template_matching: bool,
    pub top_label: Option<String>,
    pub top_condition: Option<CraftCondition>,
    pub top_score: Option<f32>,
    pub second_label: Option<String>,
    pub second_score: Option<f32>,
    pub summary: String,
}

impl TelemetryTextMatchDiag {
    pub fn from_classification(diag: &ConditionClassification) -> Option<Self> {
        let text: &ConditionTextAnalysis = diag.text.as_ref()?;
        Some(Self {
            estimated_char_count: text.estimated_char_count,
            block_count: text.block_count,
            aspect_ratio: text.aspect_ratio,
            char_count_confidence: text.char_count_confidence,
            used_template_matching: text.used_template_matching,
            top_label: text.top_candidate.as_ref().map(|c| c.label.clone()),
            top_condition: text.top_candidate.as_ref().map(|c| c.condition),
            top_score: text.top_candidate.as_ref().map(|c| c.score),
            second_label: text.second_candidate.as_ref().map(|c| c.label.clone()),
            second_score: text.second_candidate.as_ref().map(|c| c.score),
            summary: diag.diagnostic_summary(),
        })
    }
}

/// 单步视觉实测观测摘要
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryObservation {
    pub durability: Option<ValuePair>,
    pub progress: Option<ValuePair>,
    pub quality: Option<ValuePair>,
    pub cp: Option<ValuePair>,
    pub condition: Option<CraftCondition>,
    pub condition_confidence: Option<f32>,
    pub orb_hsv: Option<OrbHsvStats>,
    pub text_match_diag: Option<TelemetryTextMatchDiag>,
    pub observed_buffs: Option<ObservedCraftingBuffs>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hotbar_gcd: Option<HotbarGcdReading>,
    pub layout_kind: SynthesisLayoutKind,
    pub relocation_offset: (f32, f32),
    pub capture_ms: f32,
    pub read_ms: f32,
}

impl TelemetryObservation {
    pub fn from_sample(
        obs: &SynthesisObservation,
        cond_diag: Option<&ConditionClassification>,
        hotbar_gcd: Option<HotbarGcdReading>,
        layout_kind: SynthesisLayoutKind,
        relocation_offset: (f32, f32),
        capture_ms: f32,
        read_ms: f32,
    ) -> Self {
        Self {
            durability: obs.durability,
            progress: obs.progress,
            quality: obs.quality,
            cp: obs.cp,
            condition: obs.condition,
            condition_confidence: cond_diag.map(|d| d.confidence).or(Some(obs.confidence)),
            orb_hsv: cond_diag.map(|d| d.orb.stats),
            text_match_diag: cond_diag.and_then(TelemetryTextMatchDiag::from_classification),
            observed_buffs: obs.observed_buffs.clone(),
            hotbar_gcd,
            layout_kind,
            relocation_offset,
            capture_ms,
            read_ms,
        }
    }
}

/// 实际喂给求解器的完整输入（含全部 Buff 层数/回合数与在线校准后的基础效率）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetrySolverInput {
    pub state: ExpertState,
    pub base_progress: u32,
    pub base_quality: u32,
    pub max_cp: u16,
    pub auto_calibrated: bool,
    #[serde(default)]
    pub splendorous_good_bonus: bool,
}

/// 单条推荐动作的轨迹日志记录
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryRecommendation {
    pub action: ExpertAction,
    pub name_cn: String,
    pub score: f32,
    pub expected_quality: u32,
    pub completion_rate: f32,
    #[serde(default)]
    pub max_quality_prob: f32,
    pub visit_count: u64,
    pub tag: String,
    pub early_completion_warning: bool,
}

/// 求解器输出摘要（Top-3 推荐）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySolverOutput {
    pub elapsed_ms: u64,
    pub simulations: u64,
    pub in_kill_zone: bool,
    pub recommendations: Vec<TelemetryRecommendation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_prob: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
}

impl TelemetrySolverOutput {
    pub fn top1_action(&self) -> Option<ExpertAction> {
        self.recommendations.first().map(|r| r.action)
    }
}

pub fn is_early_completion_action(
    state: &ExpertState,
    spec: &ExpertRecipeSpec,
    action: ExpertAction,
    target_quality: u32,
) -> bool {
    if target_quality == 0 || state.quality >= target_quality {
        return false;
    }
    let p_gain = ExpertSim::progress_gain(state, spec, action);
    if p_gain == 0 {
        return false;
    }
    let q_gain = ExpertSim::quality_gain(state, spec, action);
    state.progress.saturating_add(p_gain) >= spec.max_progress
        && state.quality.saturating_add(q_gain) < target_quality
}

/// 模拟器预测与实机观测的逐步数值残差（`actual - predicted`）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionResidual {
    pub delta_durability_err: i32,
    pub delta_progress_err: i32,
    pub delta_quality_err: i32,
    pub delta_cp_err: i32,
    pub total_abs_residual: i64,
}

/// 事件 1：开炉会话开始
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionStartEvent {
    pub ts_ms: u64,
    pub session_id: String,
    pub job: DoHJob,
    pub level: u8,
    pub crafter_stats: TelemetryCrafterStats,
    pub recipe: TelemetryRecipeMeta,
    pub action_mask_bits: u64,
}

/// 事件 2：有效状态/求解变化快照
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepSnapshotEvent {
    pub ts_ms: u64,
    pub seq: u32,
    pub step: u16,
    pub observation: TelemetryObservation,
    pub solver_input: TelemetrySolverInput,
    pub solver_output: Option<TelemetrySolverOutput>,
}

/// 事件 3：工次推进转移记录
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepTransitionEvent {
    pub ts_ms: u64,
    pub from_step: u16,
    pub to_step: u16,
    pub from_condition: CraftCondition,
    pub to_condition: CraftCondition,
    pub delta_durability: i32,
    pub delta_progress: i32,
    pub delta_quality: i32,
    pub delta_cp: i32,
    pub inferred_action: Option<ExpertAction>,
    #[serde(default)]
    pub inferred_succeeded: Option<bool>,
    pub matched_prev_top1: Option<bool>,
    pub top1_action: Option<ExpertAction>,
    pub predicted_vs_actual_residual: Option<TransitionResidual>,
}

/// 事件 4：炉次收尾统计汇总
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionEndEvent {
    pub ts_ms: u64,
    pub outcome: CraftSessionOutcome,
    pub total_steps: u16,
    pub final_progress: u32,
    pub final_quality: u32,
    pub target_quality: Option<u32>,
    pub reached_target_quality: bool,
    pub final_durability: u16,
    pub final_cp: u16,
    pub duration_secs: f32,
    pub followed_top1_steps: u32,
    pub total_transition_steps: u32,
    pub condition_counts: BTreeMap<String, u32>,
}

/// JSONL 4 类事件枚举
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum CraftLogEvent {
    SessionStart(SessionStartEvent),
    StepSnapshot(Box<StepSnapshotEvent>),
    StepTransition(StepTransitionEvent),
    SessionEnd(SessionEndEvent),
}

/// 单行自描述 JSONL 记录（恒定携带 `schema_version`）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CraftLogRecord {
    pub schema_version: u32,
    #[serde(flatten)]
    pub event: CraftLogEvent,
}

impl CraftLogRecord {
    pub fn new(event: CraftLogEvent) -> Self {
        Self {
            schema_version: TELEMETRY_SCHEMA_VERSION,
            event,
        }
    }
}

/// 反序列化后的单炉完整制作轨迹会话
#[derive(Debug, Clone, PartialEq)]
pub struct CraftLogSession {
    pub path: Option<PathBuf>,
    pub schema_version: u32,
    pub start: SessionStartEvent,
    pub snapshots: Vec<StepSnapshotEvent>,
    pub transitions: Vec<StepTransitionEvent>,
    pub end: Option<SessionEndEvent>,
}

impl CraftLogSession {
    /// 依据 `SessionStart` 元数据与某步 `StepSnapshot.solver_input` 重建该步求解器输入 `ExpertRecipeSpec`
    pub fn reconstruct_spec(&self, snap: &StepSnapshotEvent) -> ExpertRecipeSpec {
        let r = &self.start.recipe;
        let is_collectable = r.is_collectable;
        let is_cosmic = r.stellar_steady_hand_charges > 0;
        let (quality_tiers, utility_weights) = infer_utility_profile(
            r.max_quality,
            r.target_quality,
            r.is_expert,
            is_collectable,
            is_cosmic,
        );
        ExpertRecipeSpec {
            name_cn: r.name.clone(),
            recipe_level: r.rlvl,
            max_progress: r.max_progress,
            max_quality: r.max_quality,
            max_durability: r.max_durability,
            base_progress: snap.solver_input.base_progress,
            base_quality: snap.solver_input.base_quality,
            req_craftsmanship: r.req_craftsmanship,
            job_level: self.start.level,
            max_cp: snap.solver_input.max_cp,
            is_expert: r.is_expert,
            is_collectable,
            manipulation_unlocked: self.start.crafter_stats.manipulation,
            specialist: self.start.crafter_stats.specialist,
            conditions: r.conditions.clone(),
            recipe_id: r.recipe_id,
            target_quality: r.target_quality,
            recipe_job_level: 0,
            stellar_steady_hand_charges: r.stellar_steady_hand_charges,
            material_miracle_charges: 0,
            match_source: r.detect_source.clone(),
            splendorous_good_bonus: snap.solver_input.splendorous_good_bonus
                || self.start.crafter_stats.splendorous_good_bonus,
            quality_tiers,
            utility_weights,
        }
    }
}

/// 从 JSONL 文件加载单炉制作轨迹
pub fn read_craft_log(path: &Path) -> Result<CraftLogSession, CraftLogError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut session = parse_craft_log_lines(reader.lines())?;
    session.path = Some(path.to_path_buf());
    Ok(session)
}

/// 从 JSONL 字符串解析单炉制作轨迹
pub fn parse_craft_log_str(content: &str) -> Result<CraftLogSession, CraftLogError> {
    parse_craft_log_lines(content.lines().map(|l| Ok(l.to_string())))
}

fn parse_craft_log_lines<I>(lines: I) -> Result<CraftLogSession, CraftLogError>
where
    I: IntoIterator<Item = Result<String, std::io::Error>>,
{
    let mut schema_version: Option<u32> = None;
    let mut start: Option<SessionStartEvent> = None;
    let mut snapshots = Vec::new();
    let mut transitions = Vec::new();
    let mut end: Option<SessionEndEvent> = None;

    for (idx, line_res) in lines.into_iter().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: CraftLogRecord =
            serde_json::from_str(trimmed).map_err(|source| CraftLogError::Json {
                line: idx + 1,
                source,
            })?;
        if rec.schema_version != TELEMETRY_SCHEMA_VERSION {
            return Err(CraftLogError::UnsupportedSchemaVersion(rec.schema_version));
        }
        schema_version.get_or_insert(rec.schema_version);
        match rec.event {
            CraftLogEvent::SessionStart(ev) => start = Some(ev),
            CraftLogEvent::StepSnapshot(ev) => snapshots.push(*ev),
            CraftLogEvent::StepTransition(ev) => transitions.push(ev),
            CraftLogEvent::SessionEnd(ev) => end = Some(ev),
        }
    }

    let start = start.ok_or(CraftLogError::MissingSessionStart)?;
    Ok(CraftLogSession {
        path: None,
        schema_version: schema_version.unwrap_or(TELEMETRY_SCHEMA_VERSION),
        start,
        snapshots,
        transitions,
        end,
    })
}

/// 模拟器预测 vs 实机观测偏差聚合统计
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResidualSummary {
    pub evaluated_transitions: usize,
    pub exact_match_count: usize,
    pub mean_abs_durability_err: f32,
    pub mean_abs_progress_err: f32,
    pub mean_abs_quality_err: f32,
    pub mean_abs_cp_err: f32,
    pub max_abs_progress_err: i32,
    pub max_abs_quality_err: i32,
}

/// 单炉或多炉轨迹日志的离线统计摘要（含真实球态频率、球态转移矩阵与模拟器残差）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CraftLogCorpusSummary {
    pub session_count: usize,
    pub completed_count: usize,
    pub failed_count: usize,
    pub aborted_count: usize,
    pub reached_target_quality_count: usize,
    pub total_snapshots: usize,
    pub total_transitions: usize,
    pub condition_counts: BTreeMap<String, u32>,
    pub condition_frequencies: BTreeMap<String, f32>,
    pub transition_condition_matrix: BTreeMap<String, BTreeMap<String, u32>>,
    pub followed_top1_steps: u32,
    pub compared_top1_steps: u32,
    pub top1_follow_rate: Option<f32>,
    pub residual_summary: ResidualSummary,
}

/// 聚合统计单炉或多炉历史 JSONL 的球态经验分布与模拟器偏差摘要
pub fn summarize_craft_logs(sessions: &[CraftLogSession]) -> CraftLogCorpusSummary {
    let mut summary = CraftLogCorpusSummary {
        session_count: sessions.len(),
        ..Default::default()
    };

    let mut sum_dur_err = 0u64;
    let mut sum_prog_err = 0u64;
    let mut sum_qual_err = 0u64;
    let mut sum_cp_err = 0u64;

    for sess in sessions {
        summary.total_snapshots += sess.snapshots.len();
        summary.total_transitions += sess.transitions.len();

        if let Some(end) = &sess.end {
            match end.outcome {
                CraftSessionOutcome::Completed => summary.completed_count += 1,
                CraftSessionOutcome::Failed => summary.failed_count += 1,
                CraftSessionOutcome::AbortedOrUnknown => summary.aborted_count += 1,
            }
            if end.reached_target_quality {
                summary.reached_target_quality_count += 1;
            }
            for (k, &v) in &end.condition_counts {
                *summary.condition_counts.entry(k.clone()).or_insert(0) += v;
            }
        } else {
            let mut last_sc: Option<(u16, CraftCondition)> = None;
            for snap in &sess.snapshots {
                let sc = (snap.step, snap.solver_input.state.condition);
                if last_sc != Some(sc) {
                    *summary
                        .condition_counts
                        .entry(condition_key(sc.1).to_string())
                        .or_insert(0) += 1;
                    last_sc = Some(sc);
                }
            }
        }

        for tr in &sess.transitions {
            *summary
                .transition_condition_matrix
                .entry(condition_key(tr.from_condition).to_string())
                .or_default()
                .entry(condition_key(tr.to_condition).to_string())
                .or_insert(0) += 1;

            if let Some(matched) = tr.matched_prev_top1 {
                summary.compared_top1_steps += 1;
                if matched {
                    summary.followed_top1_steps += 1;
                }
            }

            if let Some(res) = tr.predicted_vs_actual_residual {
                summary.residual_summary.evaluated_transitions += 1;
                if res.total_abs_residual == 0 {
                    summary.residual_summary.exact_match_count += 1;
                }
                let ad = res.delta_durability_err.abs();
                let ap = res.delta_progress_err.abs();
                let aq = res.delta_quality_err.abs();
                let ac = res.delta_cp_err.abs();
                sum_dur_err += ad as u64;
                sum_prog_err += ap as u64;
                sum_qual_err += aq as u64;
                sum_cp_err += ac as u64;
                summary.residual_summary.max_abs_progress_err =
                    summary.residual_summary.max_abs_progress_err.max(ap);
                summary.residual_summary.max_abs_quality_err =
                    summary.residual_summary.max_abs_quality_err.max(aq);
            }
        }
    }

    let total_conds: u32 = summary.condition_counts.values().copied().sum();
    if total_conds > 0 {
        for (k, &v) in &summary.condition_counts {
            summary
                .condition_frequencies
                .insert(k.clone(), v as f32 / total_conds as f32);
        }
    }

    if summary.compared_top1_steps > 0 {
        summary.top1_follow_rate =
            Some(summary.followed_top1_steps as f32 / summary.compared_top1_steps as f32);
    }

    let n = summary.residual_summary.evaluated_transitions;
    if n > 0 {
        let nf = n as f32;
        summary.residual_summary.mean_abs_durability_err = sum_dur_err as f32 / nf;
        summary.residual_summary.mean_abs_progress_err = sum_prog_err as f32 / nf;
        summary.residual_summary.mean_abs_quality_err = sum_qual_err as f32 / nf;
        summary.residual_summary.mean_abs_cp_err = sum_cp_err as f32 / nf;
    }

    summary
}

/// 单步离线回放对比条目
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayStepComparison {
    pub seq: u32,
    pub step: u16,
    pub condition: CraftCondition,
    pub logged_top1: Option<ExpertAction>,
    pub replayed_top1: Option<ExpertAction>,
    pub top1_changed: bool,
    pub logged_expected_quality: Option<u32>,
    pub replayed_expected_quality: Option<u32>,
    pub logged_in_kill_zone: Option<bool>,
    pub replayed_in_kill_zone: bool,
    pub replayed_simulations: u64,
    pub replayed_elapsed_ms: u64,
}

/// 整炉离线回放与求解器 Top-1 推荐对比报告
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayComparisonReport {
    pub session_id: String,
    pub recipe_name: String,
    pub total_snapshots: usize,
    pub compared_steps: usize,
    pub top1_agreement_count: usize,
    pub top1_agreement_rate: Option<f32>,
    pub steps: Vec<ReplayStepComparison>,
}

impl ReplayComparisonReport {
    /// 过滤出 Top-1 推荐与历史记录存在差异的步骤列表
    pub fn changed_steps(&self) -> Vec<&ReplayStepComparison> {
        self.steps.iter().filter(|s| s.top1_changed).collect()
    }
}

/// 把历史 JSONL 中每步 `solver_input` 重新喂给外部求解回调，对比新旧 Top-1 推荐差异
pub fn replay_and_compare<F>(session: &CraftLogSession, mut solve_fn: F) -> ReplayComparisonReport
where
    F: FnMut(&ExpertState, &ExpertRecipeSpec) -> TelemetrySolverOutput,
{
    let mut steps = Vec::with_capacity(session.snapshots.len());
    let mut compared_steps = 0usize;
    let mut agreement = 0usize;

    for snap in &session.snapshots {
        let spec = session.reconstruct_spec(snap);
        let state = snap.solver_input.state;
        let out = solve_fn(&state, &spec);

        let logged_top1 = snap
            .solver_output
            .as_ref()
            .and_then(TelemetrySolverOutput::top1_action);
        let replayed_top1 = out.top1_action();
        let logged_expected_quality = snap
            .solver_output
            .as_ref()
            .and_then(|o| o.recommendations.first())
            .map(|r| r.expected_quality);
        let replayed_expected_quality = out.recommendations.first().map(|r| r.expected_quality);
        let logged_in_kill_zone = snap.solver_output.as_ref().map(|o| o.in_kill_zone);

        let top1_changed = match (logged_top1, replayed_top1) {
            (Some(a), Some(b)) => {
                compared_steps += 1;
                if a == b {
                    agreement += 1;
                    false
                } else {
                    true
                }
            }
            (None, None) => false,
            _ => {
                compared_steps += 1;
                true
            }
        };

        steps.push(ReplayStepComparison {
            seq: snap.seq,
            step: snap.step,
            condition: state.condition,
            logged_top1,
            replayed_top1,
            top1_changed,
            logged_expected_quality,
            replayed_expected_quality,
            logged_in_kill_zone,
            replayed_in_kill_zone: out.in_kill_zone,
            replayed_simulations: out.simulations,
            replayed_elapsed_ms: out.elapsed_ms,
        });
    }

    let top1_agreement_rate =
        (compared_steps > 0).then_some(agreement as f32 / compared_steps as f32);

    ReplayComparisonReport {
        session_id: session.start.session_id.clone(),
        recipe_name: session.start.recipe.name.clone(),
        total_snapshots: session.snapshots.len(),
        compared_steps,
        top1_agreement_count: agreement,
        top1_agreement_rate,
        steps,
    }
}
