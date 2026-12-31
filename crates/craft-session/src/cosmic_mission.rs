//! Pure, zero-UI Cosmic Exploration mission-level state machine and timeless DualBox adapter.
//!
//! Tracks multi-craft Cosmic Exploration missions end-to-end across all 9 CN 7.55 archetypes
//! (`1,240` crafting missions), certifies clean starts from `WKSMission` board closure and/or
//! full-stock `WKSRecipeNotebook` snapshots, falls back cleanly to single-craft defaults on
//! incomplete/mid-craft joins or inventory mismatches, and emits timeless DualBox per-craft
//! solver directives (`(b_low, b_high)`, `dualbox_tau`, chain Bellman metadata, and exact
//! multi-tier Bronze/Silver/Gold collectable deficit goals — zero countdown or rough timer).

use craft_sim::{ExpertRecipeSpec, UtilityWeights};
use serde::{Deserialize, Serialize};

use crate::cosmic::{
    CosmicDutyActionKind, CosmicMissionArchetype, CosmicMissionRecipeEntry, CosmicMissionRecord,
    CosmicMissionStage, CosmicRecipeRole, apply_stage_multiplier, max_single_craft_score,
    score_normal_hq, score_single_craft_with_multiplier,
};
use crate::recipe_db::RecipeDatabase;

/// Inactivity timeout after which an open/completed Cosmic mission resets to `Idle` (25 minutes).
pub const COSMIC_MISSION_IDLE_TIMEOUT_MS: u64 = 25 * 60 * 1_000;

/// Maximum number of completed missions retained in memory per session for the sidebar tree view.
pub const COSMIC_MISSION_HISTORY_LIMIT: usize = 24;

/// Default DualBox spending threshold `tau` on `V(b_high) - V(b_low)`.
pub const COSMIC_DUALBOX_DEFAULT_TAU: f32 = 0.12;

/// Reason why the mission state machine fell back to standard single-craft mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CosmicFallbackReason {
    /// Assistant was enabled or first observed a Cosmic craft already in progress without a clean start.
    MidCraftJoin,
    /// First observed `WKSRecipeNotebook` already had depleted crates, held outputs, or a non-entry chain recipe.
    IncompleteStartInventory,
    /// `_ActionContents` reported fewer remaining charges than expected with no matching local usage.
    DutyChargeMismatch,
    /// Opportunistic `WKSRecipeNotebook` inventory reading contradicted the local craft ledger.
    InventoryLedgerMismatch,
    /// Recipe did not map to a known `CosmicMissionRecord`.
    UnknownMission,
}

impl CosmicFallbackReason {
    pub const fn short_label_cn(self) -> &'static str {
        match self {
            Self::MidCraftJoin => "中途开启 · 已回退单炉模式",
            Self::IncompleteStartInventory => "素材非满编 · 已回退单炉模式",
            Self::DutyChargeMismatch => "技能余量不一致 · 已回退单炉模式",
            Self::InventoryLedgerMismatch => "库存状态脱轨 · 已回退单炉模式",
            Self::UnknownMission => "未识别任务 · 已回退单炉模式",
        }
    }
}

/// Terminal outcome of one individual craft inside a Cosmic mission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CosmicCraftOutcome {
    Completed,
    Failed,
    Aborted,
}

impl CosmicCraftOutcome {
    pub const fn badge_cn(self, reached_full: bool, is_hq: Option<bool>) -> &'static str {
        match self {
            Self::Completed => match is_hq {
                Some(true) => "HQ",
                Some(false) => "NQ",
                None if reached_full => "满品",
                None => "完工",
            },
            Self::Failed => "炸炉",
            Self::Aborted => "中止",
        }
    }
}

/// Estimated medal tier for a Cosmic mission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CosmicStarTier {
    None,
    Bronze,
    Silver,
    Gold,
}

impl CosmicStarTier {
    pub const fn label_cn(self) -> &'static str {
        match self {
            Self::None => "进行中",
            Self::Bronze => "铜星",
            Self::Silver => "银星",
            Self::Gold => "金星",
        }
    }
}

/// Opportunistic inventory reading extracted from `WKSRecipeNotebook` (inter-craft / pre-craft).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CosmicNotebookObservation {
    pub mission_id: u16,
    pub recipe_id: u32,
    /// `N34` (`可制作数量`).
    pub craftable_count: u16,
    /// `N36` row 1 (NQ held count).
    pub held_nq: u16,
    /// `N36` row 2 (HQ or Collectable held count; `0` if absent).
    pub held_hq_or_collectable: u16,
    /// `N43 N4` required material per craft (if readable).
    pub material_req_per_craft: Option<u16>,
    /// `N43 N12` owned NQ material count (if readable).
    pub material_owned_nq: Option<u16>,
    /// `N43 N15` owned HQ material count (if readable).
    pub material_owned_hq: Option<u16>,
    /// Whether `N34 == floor((N12 + N15) / N4)` self-consistency passed.
    pub material_self_consistent: bool,
    /// Optional `_ActionContents` remaining charges observed on the same frame.
    pub observed_duty_charges: Option<u8>,
}

impl CosmicNotebookObservation {
    #[inline]
    pub const fn total_held(&self) -> u16 {
        self.held_nq.saturating_add(self.held_hq_or_collectable)
    }
}

/// Per-recipe progress ledger inside an active Cosmic mission (supports 1, 2-chain, and 3-parallel recipes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CosmicRecipeProgress {
    pub recipe_id: u32,
    pub recipe_name: String,
    pub role: CosmicRecipeRole,
    pub item_id: u32,
    pub eval_category: u8,
    pub can_be_hq: bool,
    pub is_collectable: bool,
    pub required_quality: u32,
    pub refin_thresholds: Option<[u16; 3]>,
    pub required_deliverables: u8,
    pub completed_count: u16,
    pub failed_count: u16,
    pub aborted_count: u16,
    pub held_nq: u16,
    pub held_hq_or_collectable: u16,
    /// Number of Normal HQ crafts completed with `< 100%` quality whose NQ vs HQ roll has not yet
    /// been confirmed by `WKSRecipeNotebook` `N36`.
    pub pending_hq_confirm: u8,
}

impl CosmicRecipeProgress {
    fn from_entry(
        mission: &CosmicMissionRecord,
        entry: &CosmicMissionRecipeEntry,
        db: &RecipeDatabase,
    ) -> Self {
        let recipe_name = db
            .item_name(entry.item_id)
            .unwrap_or("宇宙配方")
            .to_string();
        let required_deliverables = mission
            .deliverables
            .iter()
            .find(|d| d.item_id == entry.item_id)
            .map_or(0, |d| d.required_qty);
        Self {
            recipe_id: entry.recipe_id,
            recipe_name,
            role: entry.role,
            item_id: entry.item_id,
            eval_category: entry.eval_category,
            can_be_hq: entry.can_be_hq,
            is_collectable: entry.is_collectable,
            required_quality: entry.required_quality,
            refin_thresholds: entry.refin_thresholds,
            required_deliverables,
            completed_count: 0,
            failed_count: 0,
            aborted_count: 0,
            held_nq: 0,
            held_hq_or_collectable: 0,
            pending_hq_confirm: 0,
        }
    }

    pub fn to_recipe_entry(&self) -> CosmicMissionRecipeEntry {
        CosmicMissionRecipeEntry {
            recipe_id: self.recipe_id,
            role: self.role,
            item_id: self.item_id,
            amount_result: 1,
            can_be_hq: self.can_be_hq,
            is_collectable: self.is_collectable,
            material_quality_factor: 0,
            required_quality: self.required_quality,
            eval_category: self.eval_category,
            refin_thresholds: self.refin_thresholds,
        }
    }
}

/// Record of one finished craft attached to a Cosmic mission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CosmicMissionCraftRecord {
    pub seq: u16,
    pub recipe_id: u32,
    pub recipe_name: String,
    pub role: CosmicRecipeRole,
    pub outcome: CosmicCraftOutcome,
    pub final_quality: u32,
    pub max_quality: u32,
    /// `Some(true)` = confirmed HQ, `Some(false)` = confirmed NQ, `None` = collectable / reqQ / unconfirmed.
    pub is_hq: Option<bool>,
    /// True when this Normal HQ craft finished with `< 100%` quality and awaits `N36` NQ/HQ reconciliation.
    pub provisional_hq_uncertain: bool,
    pub score_delta: u32,
    pub duty_uses: u8,
    pub steps: u16,
    pub duration_ms: u64,
    pub session_id: Option<String>,
}

/// Live stub representing the currently open craft inside an `ActiveCosmicMission`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CosmicActiveCraftStub {
    pub seq: u16,
    pub recipe_id: u32,
    pub recipe_name: String,
    pub role: CosmicRecipeRole,
    pub max_quality: u32,
    pub started_at_ms: u64,
    pub duty_uses_in_craft: u8,
    /// Pool charges snapshot right when this craft started, so incremental `CraftDutyUsed`
    /// updates remain idempotent and never double-subtract.
    pub charges_at_craft_start: u8,
}

/// Full live ledger for an active, certified Cosmic Exploration mission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveCosmicMission {
    pub instance_id: u64,
    pub mission_id: u16,
    pub mission_name: String,
    pub archetype: CosmicMissionArchetype,
    pub rank: u8,
    pub todo_mode: u8,
    pub started_at_ms: u64,
    pub last_activity_ms: u64,
    pub time_limit_secs: u16,
    pub bronze_score: u32,
    pub silver_score: u32,
    pub gold_score: u32,
    pub initial_supply: u16,
    pub crates_left: u16,
    pub intermediates_held_nq: u16,
    pub intermediates_held_hq: u16,
    pub recipe_progress: Vec<CosmicRecipeProgress>,
    pub estimated_score: u32,
    /// `【超难】` 3-stage index: `0` (`1.0x`), `1` (`1.5x`), `2` (`2.0x`).
    pub stage_idx: u8,
    pub stage_multiplier_pct: u16,
    pub stages: Vec<CosmicMissionStage>,
    pub total_recovered_time_secs: u16,
    pub total_recovered_charges: u8,
    /// Set immediately when crossing a `Mastery3Stage` threshold refunds charges, so the next
    /// `_ActionContents` observation showing increased charges is accepted as expected refill.
    pub just_refilled: bool,
    pub duty_action_kind: Option<CosmicDutyActionKind>,
    pub duty_initial_charges: u8,
    pub duty_charges_left: u8,
    pub duty_charges_max_known: u8,
    pub crafts: Vec<CosmicMissionCraftRecord>,
    pub active_craft: Option<CosmicActiveCraftStub>,
}

impl ActiveCosmicMission {
    fn from_record(
        instance_id: u64,
        record: &CosmicMissionRecord,
        db: &RecipeDatabase,
        now_ms: u64,
    ) -> Self {
        let archetype = record.archetype();
        let recipe_progress = record
            .recipes
            .iter()
            .map(|e| CosmicRecipeProgress::from_entry(record, e, db))
            .collect();
        let duty_action_kind = CosmicDutyActionKind::from_action_id(record.duty_action_id);
        let stage_multiplier_pct = record
            .stages
            .first()
            .map_or(100, |s| s.score_multiplier_pct.max(100));
        Self {
            instance_id,
            mission_id: record.mission_id,
            mission_name: record.name_cn.clone(),
            archetype,
            rank: record.rank,
            todo_mode: record.todo_mode,
            started_at_ms: now_ms,
            last_activity_ms: now_ms,
            time_limit_secs: record.time_limit_secs,
            bronze_score: record.bronze_score,
            silver_score: record.silver_score,
            gold_score: record.gold_score,
            initial_supply: record.supply_count,
            crates_left: record.supply_count,
            intermediates_held_nq: 0,
            intermediates_held_hq: 0,
            recipe_progress,
            estimated_score: 0,
            stage_idx: 0,
            stage_multiplier_pct,
            stages: record.stages.clone(),
            total_recovered_time_secs: 0,
            total_recovered_charges: 0,
            just_refilled: false,
            duty_action_kind,
            duty_initial_charges: record.duty_action_charges,
            duty_charges_left: record.duty_action_charges,
            duty_charges_max_known: record.duty_action_charges,
            crafts: Vec::new(),
            active_craft: None,
        }
    }

    pub fn has_intermediate_recipe(&self) -> bool {
        self.recipe_progress
            .iter()
            .any(|r| r.role == CosmicRecipeRole::Intermediate)
    }

    pub fn total_intermediates_held(&self) -> u16 {
        self.intermediates_held_nq
            .saturating_add(self.intermediates_held_hq)
    }

    pub fn recipe_progress(&self, recipe_id: u32) -> Option<&CosmicRecipeProgress> {
        self.recipe_progress
            .iter()
            .find(|r| r.recipe_id == recipe_id)
    }

    pub fn recipe_progress_mut(&mut self, recipe_id: u32) -> Option<&mut CosmicRecipeProgress> {
        self.recipe_progress
            .iter_mut()
            .find(|r| r.recipe_id == recipe_id)
    }

    /// Current estimated star tier (`Gold` / `Silver` / `Bronze` / `None`).
    pub fn star_tier(&self) -> CosmicStarTier {
        if self.archetype == CosmicMissionArchetype::Mastery3Stage {
            return match self.stage_idx {
                2 => CosmicStarTier::Gold,
                1 => CosmicStarTier::Silver,
                _ if self.estimated_score > 0 => CosmicStarTier::Bronze,
                _ => CosmicStarTier::None,
            };
        }
        if self.gold_score > 0 && self.estimated_score >= self.gold_score {
            CosmicStarTier::Gold
        } else if self.silver_score > 0 && self.estimated_score >= self.silver_score {
            CosmicStarTier::Silver
        } else if self.bronze_score > 0 && self.estimated_score >= self.bronze_score {
            CosmicStarTier::Bronze
        } else {
            CosmicStarTier::None
        }
    }

    /// Effective score target displayed in the progress strip (Gold for standard missions, or
    /// next stage threshold for 3-stage `【超难】` missions).
    pub fn display_target_score(&self) -> u32 {
        if self.archetype == CosmicMissionArchetype::Mastery3Stage {
            if let Some(st) = self.stages.get(usize::from(self.stage_idx))
                && st.target_score > 0
            {
                return st.target_score;
            }
            return self
                .stages
                .get(1)
                .map_or(2_500, |s| s.target_score.max(2_500));
        }
        if self.gold_score > 0 {
            self.gold_score
        } else {
            self.bronze_score
        }
    }

    /// Whether all required deliverables (`todo_mode == 3`) have been completed.
    pub fn all_deliverables_met(&self) -> bool {
        if self.todo_mode != 3 {
            return false;
        }
        let mut any_req = false;
        for rp in &self.recipe_progress {
            if rp.required_deliverables > 0 {
                any_req = true;
                if rp.completed_count < u16::from(rp.required_deliverables) {
                    return false;
                }
            }
        }
        any_req
    }

    /// Total deliverables still needed across all recipes (`todo_mode == 3`).
    pub fn remaining_deliverables_needed(&self) -> u16 {
        self.recipe_progress
            .iter()
            .map(|rp| u16::from(rp.required_deliverables).saturating_sub(rp.completed_count))
            .sum()
    }

    /// Evaluate whether the mission has reached a natural completion condition.
    pub fn should_complete_naturally(&self) -> bool {
        if self.archetype == CosmicMissionArchetype::Mastery3Stage {
            return self.crates_left == 0;
        }
        if self.archetype == CosmicMissionArchetype::StandardSingle {
            return self.crates_left == 0 || self.all_deliverables_met();
        }
        if self.todo_mode == 4 {
            let hit_gold = self.gold_score > 0 && self.estimated_score >= self.gold_score;
            return hit_gold || self.crates_left == 0;
        }
        if self.todo_mode == 3 {
            let all_deliv = self.all_deliverables_met();
            let hit_gold = self.gold_score > 0 && self.estimated_score >= self.gold_score;
            if all_deliv && (hit_gold || self.gold_score == 0) {
                return true;
            }
            if self.crates_left == 0 && self.total_intermediates_held() == 0 {
                return true;
            }
            return false;
        }
        // Emergency (`todo_mode == 5`) or other modes:
        let hit_bronze = self.bronze_score > 0 && self.estimated_score >= self.bronze_score;
        hit_bronze || (self.crates_left == 0 && self.total_intermediates_held() == 0)
    }

    /// Count how many *subsequent* crafts after the current `recipe_id` remain in this mission
    /// based purely on inventory/deliverables (timeless — never consults elapsed or remaining clock).
    pub fn future_crafts_after_current(&self, current_recipe_id: u32) -> u8 {
        let cur_role = self
            .recipe_progress(current_recipe_id)
            .map(|r| r.role)
            .unwrap_or(CosmicRecipeRole::Repeatable);

        match self.archetype {
            CosmicMissionArchetype::StandardSingle => 0,
            CosmicMissionArchetype::ZeroRetryChain => {
                if cur_role == CosmicRecipeRole::Intermediate {
                    1
                } else {
                    0
                }
            }
            CosmicMissionArchetype::SpareRetryChain => {
                if cur_role == CosmicRecipeRole::Intermediate {
                    // Current round's Final + any spare supply boxes after this craft.
                    let spare_after = self.crates_left.saturating_sub(1);
                    1u16.saturating_add(spare_after).min(u16::from(u8::MAX)) as u8
                } else {
                    // On Final craft: `crates_left` holds remaining unused spare supply boxes.
                    self.crates_left.min(u16::from(u8::MAX)) as u8
                }
            }
            CosmicMissionArchetype::DualBoxGold1000 => {
                self.crates_left.saturating_sub(1).min(u16::from(u8::MAX)) as u8
            }
            CosmicMissionArchetype::FixedZeroSpareMulti => {
                if self.todo_mode == 3 {
                    self.remaining_deliverables_needed()
                        .saturating_sub(1)
                        .min(self.crates_left.saturating_sub(1))
                        .min(u16::from(u8::MAX)) as u8
                } else {
                    self.crates_left.saturating_sub(1).min(u16::from(u8::MAX)) as u8
                }
            }
            CosmicMissionArchetype::SpareSingleOrMulti => {
                if self.todo_mode == 3 {
                    self.remaining_deliverables_needed()
                        .saturating_sub(1)
                        .min(self.crates_left.saturating_sub(1))
                        .min(u16::from(u8::MAX)) as u8
                } else {
                    let gap = self.gold_score.saturating_sub(self.estimated_score);
                    let single_max = self
                        .recipe_progress(current_recipe_id)
                        .map(|rp| max_single_craft_score(&rp.to_recipe_entry()))
                        .unwrap_or(1_000)
                        .max(1);
                    let crafts_needed = gap.div_ceil(single_max);
                    crafts_needed
                        .saturating_sub(1)
                        .min(u32::from(self.crates_left.saturating_sub(1)))
                        .min(u32::from(u8::MAX)) as u8
                }
            }
            CosmicMissionArchetype::Mastery3Stage => {
                self.crates_left.saturating_sub(1).min(u16::from(u8::MAX)) as u8
            }
            CosmicMissionArchetype::DualClass | CosmicMissionArchetype::Emergency => {
                self.crates_left.saturating_sub(1).min(3) as u8
            }
        }
    }

    /// Snapshot this active mission into a `CompletedCosmicMission` summary.
    pub fn into_completed(self, ended_at_ms: u64, manually_ended: bool) -> CompletedCosmicMission {
        let star_tier = self.star_tier();
        let target_score = self.display_target_score();
        CompletedCosmicMission {
            instance_id: self.instance_id,
            mission_id: self.mission_id,
            mission_name: self.mission_name,
            archetype: self.archetype,
            rank: self.rank,
            started_at_ms: self.started_at_ms,
            ended_at_ms,
            estimated_score: self.estimated_score,
            silver_score: self.silver_score,
            gold_score: self.gold_score,
            target_score,
            star_tier,
            stage_idx: self.stage_idx,
            crafts: self.crafts,
            manually_ended,
        }
    }
}

/// Archived summary of a completed Cosmic mission (displayed as a collapsible parent row in sidebar).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletedCosmicMission {
    pub instance_id: u64,
    pub mission_id: u16,
    pub mission_name: String,
    pub archetype: CosmicMissionArchetype,
    pub rank: u8,
    pub started_at_ms: u64,
    pub ended_at_ms: u64,
    pub estimated_score: u32,
    pub silver_score: u32,
    pub gold_score: u32,
    pub target_score: u32,
    pub star_tier: CosmicStarTier,
    pub stage_idx: u8,
    pub crafts: Vec<CosmicMissionCraftRecord>,
    pub manually_ended: bool,
}

/// Top-level state of [`CosmicMissionMachine`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CosmicMissionState {
    #[default]
    Idle,
    /// `WKSMission` board is currently open (`board_open: true`) or was closed (`board_open: false`).
    /// Remains armed indefinitely until a Cosmic craft opens (`CraftOpened` / `NotebookObserved`),
    /// a non-Cosmic craft opens, the mission machine is reset, or the user clicks cancel.
    ArmedFromMissionBoard { board_open: bool, armed_at_ms: u64 },
    /// Certified clean-start Cosmic mission actively tracked across crafts.
    Active(ActiveCosmicMission),
    /// Incomplete start or ledger divergence: transparently falls back to default single-craft logic.
    FallbackSingleCraft {
        mission_id: Option<u16>,
        mission_name: String,
        reason: CosmicFallbackReason,
    },
    /// Most recent Cosmic mission finished naturally (retained for summary display until next mission).
    Completed(CompletedCosmicMission),
}

impl CosmicMissionState {
    pub fn should_show_strip(&self) -> bool {
        matches!(
            self,
            Self::ArmedFromMissionBoard { .. }
                | Self::Active(_)
                | Self::FallbackSingleCraft { .. }
                | Self::Completed(_)
        )
    }

    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    pub fn is_fallback(&self) -> bool {
        matches!(self, Self::FallbackSingleCraft { .. })
    }

    pub fn active(&self) -> Option<&ActiveCosmicMission> {
        match self {
            Self::Active(m) => Some(m),
            _ => None,
        }
    }
}

/// Per-craft solver quality objective emitted by [`CosmicMissionMachine::craft_directive`].
///
/// Replaces single-threshold cliff overrides with exact CN 7.55 multi-tier Bronze/Silver/Gold
/// deficit goals, Silver-protecting Craft #1 weights (`U1392`), Normal HQ weights (`U31`),
/// and hard `required_quality` thresholds (`U586`/`U1067`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CosmicQualityGoal {
    /// Primary target quality (`None` for pure completion or Normal HQ).
    pub target_quality: Option<u32>,
    /// 3-tier quality thresholds `[t0, t1, t2]`.
    pub quality_tiers: [u32; 3],
    /// Utility weights `[w_hq, w_t0, w_t1, w_t2]` matching [`UtilityWeights::as_array`].
    pub utility_weights: [f32; 4],
    /// Reduced display target quality for UI KPI (`Some(0)` = pure completion, `Some(q)` =
    /// makeup target `< max_quality`, `None` = standard full quality).
    pub display_target_quality: Option<u32>,
}

impl CosmicQualityGoal {
    #[inline]
    pub fn from_weights(
        target_quality: Option<u32>,
        quality_tiers: [u32; 3],
        weights: UtilityWeights,
        display_target_quality: Option<u32>,
    ) -> Self {
        Self {
            target_quality,
            quality_tiers,
            utility_weights: weights.as_array(),
            display_target_quality,
        }
    }

    /// Apply this quality objective onto a local copy of [`ExpertRecipeSpec`] at the solver boundary.
    pub fn apply_to_spec(self, spec: &mut ExpertRecipeSpec) {
        spec.target_quality = self.target_quality;
        spec.quality_tiers = self.quality_tiers;
        spec.utility_weights = UtilityWeights {
            w_hq: self.utility_weights[0],
            w_tiers: [
                self.utility_weights[1],
                self.utility_weights[2],
                self.utility_weights[3],
            ],
        };
    }

    #[inline]
    pub fn weights_bits(self) -> [u32; 4] {
        [
            self.utility_weights[0].to_bits(),
            self.utility_weights[1].to_bits(),
            self.utility_weights[2].to_bits(),
            self.utility_weights[3].to_bits(),
        ]
    }
}

/// Exact CN 7.55 minimum raw quality `Q` required to achieve at least `need_score` on a
/// collectable with `refin` (`[low, mid, high]` integer percentages, e.g. `[50, 60, 85]`).
/// Returns `None` if `need_score > 1000` (unreachable in a single craft).
pub fn min_quality_for_collectable_score(
    need_score: u32,
    max_quality: u32,
    refin: [u16; 3],
) -> Option<u32> {
    if need_score == 0 {
        return Some(0);
    }
    if need_score > 1_000 || max_quality == 0 || refin[2] >= 100 {
        return None;
    }
    let pct_to_q = |pct: u32| -> u32 {
        ((u64::from(pct.min(100)) * u64::from(max_quality)).div_ceil(100) as u32).min(max_quality)
    };
    if need_score <= 100 {
        return Some(pct_to_q(u32::from(refin[0])));
    }
    if need_score <= 300 {
        return Some(pct_to_q(u32::from(refin[1])));
    }
    if need_score <= 700 {
        return Some(pct_to_q(u32::from(refin[2])));
    }
    let high = u32::from(refin[2]);
    let span = 100 - high;
    let step = 300 / span;
    if step == 0 {
        return Some(max_quality);
    }
    let extra_steps = (need_score - 700).div_ceil(step);
    let pct_need = (high + extra_steps).min(100);
    Some(pct_to_q(pct_need))
}

/// Build an exact CN 7.55 multi-tier collectable deficit goal (`Bronze` / `Silver` / `Gold`),
/// preserving soft lower-tier anchors so the solver never collapses to 0-score crafts when
/// bad RNG puts the top tier out of reach.
pub fn build_collectable_deficit_goal(
    max_quality: u32,
    refin: [u16; 3],
    current_score: u32,
    bronze_score: u32,
    silver_score: u32,
    gold_score: u32,
) -> CosmicQualityGoal {
    let need_gold = gold_score.saturating_sub(current_score);
    let need_silver = silver_score.saturating_sub(current_score);
    let need_bronze = bronze_score.saturating_sub(current_score);

    let q_gold_opt = if gold_score > 0 {
        min_quality_for_collectable_score(need_gold, max_quality, refin)
    } else {
        None
    };
    let q_silver_opt = if silver_score > 0 {
        min_quality_for_collectable_score(need_silver, max_quality, refin)
    } else {
        None
    };
    let q_bronze_opt = if bronze_score > 0 {
        min_quality_for_collectable_score(need_bronze, max_quality, refin)
    } else {
        Some(0)
    };
    let low_floor_q = min_quality_for_collectable_score(100, max_quality, refin).unwrap_or(0);

    match (q_gold_opt, q_silver_opt) {
        (Some(0), _) => CosmicQualityGoal::from_weights(
            None,
            [0, 0, 0],
            UtilityWeights::pure_completion(),
            Some(0),
        ),
        (Some(qg), Some(qs)) if qs > 0 && qs < qg => {
            let qb = q_bronze_opt.unwrap_or(0).min(qs);
            let disp = (qg < max_quality).then_some(qg);
            if qb > 0 && qb < qs {
                CosmicQualityGoal::from_weights(
                    Some(qg),
                    [qb, qs, qg],
                    UtilityWeights::multi_tier(0.10, 0.25, 0.65),
                    disp,
                )
            } else {
                CosmicQualityGoal::from_weights(
                    Some(qg),
                    [qs, qs, qg],
                    UtilityWeights::multi_tier(0.25, 0.0, 0.75),
                    disp,
                )
            }
        }
        (Some(qg), _) => {
            let qb = q_bronze_opt.unwrap_or(0).min(qg);
            let disp = (qg < max_quality).then_some(qg);
            if qb > 0 && qb < qg {
                CosmicQualityGoal::from_weights(
                    Some(qg),
                    [qb, qg, qg],
                    UtilityWeights::multi_tier(0.15, 0.0, 0.85),
                    disp,
                )
            } else if low_floor_q > 0 && low_floor_q < qg {
                CosmicQualityGoal::from_weights(
                    Some(qg),
                    [low_floor_q, qg, qg],
                    UtilityWeights::multi_tier(0.05, 0.0, 0.95),
                    disp,
                )
            } else {
                CosmicQualityGoal::from_weights(
                    Some(qg),
                    [qg, qg, qg],
                    UtilityWeights::hard_threshold(),
                    disp,
                )
            }
        }
        (None, Some(0)) => CosmicQualityGoal::from_weights(
            None,
            [0, 0, 0],
            UtilityWeights::pure_completion(),
            Some(0),
        ),
        (None, Some(qs)) => {
            let qb = q_bronze_opt.unwrap_or(0).min(qs);
            let disp = (qs < max_quality).then_some(qs);
            if qb > 0 && qb < qs {
                CosmicQualityGoal::from_weights(
                    Some(qs),
                    [qb, qs, qs],
                    UtilityWeights::multi_tier(0.20, 0.0, 0.80),
                    disp,
                )
            } else if low_floor_q > 0 && low_floor_q < qs {
                CosmicQualityGoal::from_weights(
                    Some(qs),
                    [low_floor_q, qs, qs],
                    UtilityWeights::multi_tier(0.05, 0.0, 0.95),
                    disp,
                )
            } else {
                CosmicQualityGoal::from_weights(
                    Some(qs),
                    [qs, qs, qs],
                    UtilityWeights::hard_threshold(),
                    disp,
                )
            }
        }
        (None, None) => {
            if let Some(qb) = q_bronze_opt
                && qb > 0
            {
                let disp = (qb < max_quality).then_some(qb);
                CosmicQualityGoal::from_weights(
                    Some(qb),
                    [qb, qb, qb],
                    UtilityWeights::hard_threshold(),
                    disp,
                )
            } else {
                CosmicQualityGoal::from_weights(
                    None,
                    [0, 0, 0],
                    UtilityWeights::pure_completion(),
                    Some(0),
                )
            }
        }
    }
}

/// Automatic per-craft timeless DualBox solver directive produced by
/// [`CosmicMissionMachine::craft_directive`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CosmicCraftDirective {
    /// `true` iff experimental mission mode is actively governing this craft (`State::Active`).
    /// When `false`, the caller MUST use default single-craft behavior (`cap1-litas1` / manual limit).
    pub active: bool,
    /// Active Cosmic duty action kind for this mission (`None` if mission has no duty action).
    pub duty_action: Option<CosmicDutyActionKind>,
    /// Lower candidate per-craft charge budget (`save` slot, total uses allowed in this craft).
    pub b_low: u8,
    /// Upper candidate per-craft charge budget (`spend` slot, total uses allowed in this craft).
    pub b_high: u8,
    /// DualBox spending threshold `tau` on `V(b_high) - V(b_low)` when not using chain Bellman.
    pub dualbox_tau: f32,
    /// `true` on chain Intermediate crafts that should use multiplicative Bellman
    /// (`P_inter(b_high) * F_final(0) > P_inter(b_low) * F_final(1) + 0.01`).
    pub use_chain_bellman: bool,
    /// Paired Final recipe ID for zero-shot NN calibration when `use_chain_bellman == true`.
    pub chain_final_recipe_id: Option<u32>,
    /// `true` when the paired chain Final is a Normal HQ recipe (`hq_with_full_bonus(0.25)`).
    pub chain_final_is_normal_hq: bool,
    /// Set on `Mastery3Stage` crafts (`Some(0 | 1 | 2)`) so the solver pool may refine
    /// `(b_low, b_high, tau)` once per craft using zero-shot NN calibration (timeless).
    pub mastery_stage_idx: Option<u8>,
    /// Mission pool charges at the start of the current craft (invariant across steps of a craft).
    pub pool_charges_at_craft_start: u8,
    /// Optional per-craft quality objective adjustment (`None` = keep default recipe spec objective).
    pub quality_goal: Option<CosmicQualityGoal>,
    /// Compact badge rendered in the right-pane Cosmic Mission strip.
    pub decision_badge_cn: String,
    /// Hover tooltip explaining the automatic scheduling decision.
    pub detail_cn: String,
}

impl CosmicCraftDirective {
    /// Passive no-op directive (identical to default single-craft mode).
    pub fn inactive() -> Self {
        Self {
            active: false,
            duty_action: None,
            b_low: 0,
            b_high: 0,
            dualbox_tau: COSMIC_DUALBOX_DEFAULT_TAU,
            use_chain_bellman: false,
            chain_final_recipe_id: None,
            chain_final_is_normal_hq: false,
            mastery_stage_idx: None,
            pool_charges_at_craft_start: 0,
            quality_goal: None,
            decision_badge_cn: String::new(),
            detail_cn: String::new(),
        }
    }

    /// Whether this craft permits using at least 1 Cosmic duty charge (`b_high > 0`).
    #[inline]
    pub const fn allow_duty_action(&self) -> bool {
        self.b_high > 0
    }

    /// Optional reduced display target quality (`Some(0)` = pure completion, `Some(q)` = makeup target).
    #[inline]
    pub fn display_target_quality(&self) -> Option<u32> {
        self.quality_goal.and_then(|g| g.display_target_quality)
    }

    /// Compute the effective remaining charge bracket `(rem_low, rem_high)` for this step,
    /// subtracting `used_this_craft` from the craft-level `(b_low, b_high)` budgets and clamping
    /// by live `pool_remaining` (strictly preventing Craft #1 from stealing Craft #2's charges).
    #[inline]
    pub fn effective_step_bracket(
        &self,
        override_bracket: Option<(u8, u8)>,
        used_this_craft: u8,
        live_pool_remaining: u8,
    ) -> (u8, u8) {
        let (b_low, b_high) = override_bracket.unwrap_or((self.b_low, self.b_high));
        let rem_low = b_low
            .saturating_sub(used_this_craft)
            .min(live_pool_remaining);
        let rem_high = b_high
            .saturating_sub(used_this_craft)
            .min(live_pool_remaining)
            .max(rem_low);
        (rem_low, rem_high)
    }
}

/// Input events fed into [`CosmicMissionMachine::handle_input`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CosmicMissionInput {
    /// 2-frame debounced `WKSMission` (mission board) is confirmed open.
    /// Immediately enters `ArmedFromMissionBoard { board_open: true, armed_at_ms: now_ms }`
    /// from `Idle`, `ArmedFromMissionBoard`, `FallbackSingleCraft`, or `Completed` (clearing
    /// any stale banner), while leaving `Active` untouched.
    MissionBoardOpened { now_ms: u64 },
    /// 2-frame debounced `WKSMission` (mission board) transitioned from open -> closed.
    MissionBoardClosed { now_ms: u64 },
    /// Opportunistic `WKSRecipeNotebook` reading observed while out of craft.
    NotebookObserved {
        obs: CosmicNotebookObservation,
        now_ms: u64,
    },
    /// A Cosmic recipe craft opened (or was identified) in `Synthesis`.
    CraftOpened {
        recipe_id: u32,
        max_quality: u32,
        /// `true` iff the craft was first seen at fresh Step #1 opening (`step <= 1 && progress == 0`).
        is_opening_step1: bool,
        observed_duty_charges: Option<u8>,
        now_ms: u64,
    },
    /// In-craft Cosmic duty action usage update (`uses_this_craft` is total uses so far in this craft).
    CraftDutyUsed {
        kind: CosmicDutyActionKind,
        uses_this_craft: u8,
        observed_pool_remaining: Option<u8>,
        now_ms: u64,
    },
    /// Active Cosmic craft settled to `Completed` / `Failed` / `Aborted`.
    CraftFinished {
        recipe_id: u32,
        outcome: CosmicCraftOutcome,
        final_quality: u32,
        max_quality: u32,
        duty_uses: u8,
        steps: u16,
        duration_ms: u64,
        observed_pool_remaining: Option<u8>,
        session_id: Option<String>,
        now_ms: u64,
    },
    /// `_ActionContents` observation (in-craft or out-of-craft).
    ActionContentsObserved {
        remaining_charges: u8,
        max_charges: u8,
        dimmed_exhausted: bool,
        now_ms: u64,
    },
    /// Player started a non-Cosmic craft.
    NonCosmicCraftOpened { now_ms: u64 },
    /// Periodic wall-clock tick to expire long idle active/completed sessions (does not expire
    /// `ArmedFromMissionBoard`).
    Tick { now_ms: u64 },
    /// User clicked「结束本轮」in the Cosmic Mission strip.
    ManualFinish { now_ms: u64 },
    /// Hard reset (e.g. toggling experimental mode off or switching character/job).
    Reset,
}

/// Read-only projection sent to UI / sidebar / local state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CosmicMissionUiSnapshot {
    pub state: CosmicMissionState,
    pub directive: Option<CosmicCraftDirective>,
    pub history: Vec<CompletedCosmicMission>,
}

/// Pure, synchronous, zero-UI Cosmic Exploration mission-level state machine.
#[derive(Debug, Clone)]
pub struct CosmicMissionMachine {
    state: CosmicMissionState,
    history: Vec<CompletedCosmicMission>,
    next_instance_id: u64,
}

impl Default for CosmicMissionMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl CosmicMissionMachine {
    pub fn new() -> Self {
        Self {
            state: CosmicMissionState::Idle,
            history: Vec::new(),
            next_instance_id: 1,
        }
    }

    pub fn state(&self) -> &CosmicMissionState {
        &self.state
    }

    pub fn history(&self) -> &[CompletedCosmicMission] {
        &self.history
    }

    pub fn ui_snapshot(
        &self,
        active_directive: Option<CosmicCraftDirective>,
    ) -> CosmicMissionUiSnapshot {
        CosmicMissionUiSnapshot {
            state: self.state.clone(),
            directive: active_directive,
            history: self.history.clone(),
        }
    }

    fn alloc_instance_id(&mut self) -> u64 {
        let id = self.next_instance_id;
        self.next_instance_id = self.next_instance_id.wrapping_add(1).max(1);
        id
    }

    fn archive_active(&mut self, now_ms: u64, manually_ended: bool) {
        if let CosmicMissionState::Active(active) =
            std::mem::replace(&mut self.state, CosmicMissionState::Idle)
            && !active.crafts.is_empty()
        {
            let completed = active.into_completed(now_ms, manually_ended);
            self.push_history(completed);
        }
    }

    fn push_history(&mut self, completed: CompletedCosmicMission) {
        self.history
            .retain(|m| m.instance_id != completed.instance_id);
        self.history.insert(0, completed);
        if self.history.len() > COSMIC_MISSION_HISTORY_LIMIT {
            self.history.truncate(COSMIC_MISSION_HISTORY_LIMIT);
        }
    }

    fn is_armed(&self) -> bool {
        matches!(self.state, CosmicMissionState::ArmedFromMissionBoard { .. })
    }

    fn expire_stale_state(&mut self, now_ms: u64) {
        match &self.state {
            CosmicMissionState::Active(m)
                if m.active_craft.is_none()
                    && now_ms.saturating_sub(m.last_activity_ms)
                        > COSMIC_MISSION_IDLE_TIMEOUT_MS =>
            {
                self.archive_active(now_ms, false);
                self.state = CosmicMissionState::Idle;
            }
            CosmicMissionState::Completed(c)
                if now_ms.saturating_sub(c.ended_at_ms) > COSMIC_MISSION_IDLE_TIMEOUT_MS =>
            {
                self.state = CosmicMissionState::Idle;
            }
            _ => {}
        }
    }

    /// Process one deterministic event against `db`.
    pub fn handle_input(&mut self, input: CosmicMissionInput, db: &RecipeDatabase) {
        match input {
            CosmicMissionInput::Reset => {
                self.state = CosmicMissionState::Idle;
            }
            CosmicMissionInput::Tick { now_ms } => {
                self.expire_stale_state(now_ms);
            }
            CosmicMissionInput::ManualFinish { now_ms } => {
                match std::mem::replace(&mut self.state, CosmicMissionState::Idle) {
                    CosmicMissionState::Active(m) => {
                        let done = m.into_completed(now_ms, true);
                        self.push_history(done.clone());
                        self.state = CosmicMissionState::Completed(done);
                    }
                    CosmicMissionState::FallbackSingleCraft { .. }
                    | CosmicMissionState::Completed(_)
                    | CosmicMissionState::ArmedFromMissionBoard { .. }
                    | CosmicMissionState::Idle => {
                        self.state = CosmicMissionState::Idle;
                    }
                }
            }
            CosmicMissionInput::NonCosmicCraftOpened { now_ms } => {
                self.archive_active(now_ms, false);
                self.state = CosmicMissionState::Idle;
            }
            CosmicMissionInput::MissionBoardOpened { now_ms } => {
                if matches!(
                    self.state,
                    CosmicMissionState::Idle
                        | CosmicMissionState::ArmedFromMissionBoard { .. }
                        | CosmicMissionState::FallbackSingleCraft { .. }
                        | CosmicMissionState::Completed(_)
                ) {
                    self.state = CosmicMissionState::ArmedFromMissionBoard {
                        board_open: true,
                        armed_at_ms: now_ms,
                    };
                }
            }
            CosmicMissionInput::MissionBoardClosed { now_ms } => {
                self.archive_active(now_ms, false);
                self.state = CosmicMissionState::ArmedFromMissionBoard {
                    board_open: false,
                    armed_at_ms: now_ms,
                };
            }
            CosmicMissionInput::NotebookObserved { obs, now_ms } => {
                self.expire_stale_state(now_ms);
                self.handle_notebook_observed(obs, now_ms, db);
            }
            CosmicMissionInput::CraftOpened {
                recipe_id,
                max_quality,
                is_opening_step1,
                observed_duty_charges,
                now_ms,
            } => {
                self.expire_stale_state(now_ms);
                self.handle_craft_opened(
                    recipe_id,
                    max_quality,
                    is_opening_step1,
                    observed_duty_charges,
                    now_ms,
                    db,
                );
            }
            CosmicMissionInput::CraftDutyUsed {
                kind,
                uses_this_craft,
                observed_pool_remaining,
                now_ms,
            } => {
                self.handle_craft_duty_used(kind, uses_this_craft, observed_pool_remaining, now_ms);
            }
            CosmicMissionInput::CraftFinished {
                recipe_id,
                outcome,
                final_quality,
                max_quality,
                duty_uses,
                steps,
                duration_ms,
                observed_pool_remaining,
                session_id,
                now_ms,
            } => {
                self.handle_craft_finished(
                    recipe_id,
                    outcome,
                    final_quality,
                    max_quality,
                    duty_uses,
                    steps,
                    duration_ms,
                    observed_pool_remaining,
                    session_id,
                    now_ms,
                );
            }
            CosmicMissionInput::ActionContentsObserved {
                remaining_charges,
                max_charges,
                dimmed_exhausted,
                now_ms,
            } => {
                self.handle_action_contents_observed(
                    remaining_charges,
                    max_charges,
                    dimmed_exhausted,
                    now_ms,
                );
            }
        }
    }

    fn is_clean_full_start_notebook(
        record: &CosmicMissionRecord,
        obs: &CosmicNotebookObservation,
    ) -> bool {
        let Some(entry) = record.recipe_entry(obs.recipe_id) else {
            return false;
        };
        let has_intermediate = record
            .recipes
            .iter()
            .any(|r| r.role == CosmicRecipeRole::Intermediate);
        // For a 2-recipe chain, the entry recipe must be the Intermediate (not Final).
        if has_intermediate && entry.role == CosmicRecipeRole::Final {
            return false;
        }
        // Full crates & zero held outputs (supports recipes consuming >1 supply crate per craft).
        let expected_full = record.supply_count;
        let full_crates = expected_full > 0
            && (obs.craftable_count == expected_full
                || obs.material_req_per_craft.is_some_and(|req| {
                    req > 0 && obs.craftable_count.saturating_mul(req) == expected_full
                }));
        let zero_held = obs.total_held() == 0;
        let duty_ok = match (record.duty_action_charges, obs.observed_duty_charges) {
            (0, _) => true,
            (init, Some(x)) => x == init,
            (_, None) => true,
        };
        full_crates && zero_held && duty_ok
    }

    fn enter_fallback(
        &mut self,
        mission_id: Option<u16>,
        mission_name: impl Into<String>,
        reason: CosmicFallbackReason,
        now_ms: u64,
    ) {
        self.archive_active(now_ms, false);
        self.state = CosmicMissionState::FallbackSingleCraft {
            mission_id,
            mission_name: mission_name.into(),
            reason,
        };
    }

    fn start_active_mission(
        &mut self,
        record: &CosmicMissionRecord,
        db: &RecipeDatabase,
        now_ms: u64,
    ) {
        let id = self.alloc_instance_id();
        let active = ActiveCosmicMission::from_record(id, record, db, now_ms);
        self.state = CosmicMissionState::Active(active);
    }

    fn handle_notebook_observed(
        &mut self,
        obs: CosmicNotebookObservation,
        now_ms: u64,
        db: &RecipeDatabase,
    ) {
        let Some(record) = db.cosmic_mission(obs.mission_id) else {
            return;
        };
        let is_full_clean = Self::is_clean_full_start_notebook(record, &obs);

        // 1. Check if we are in Idle / Armed / Completed / Fallback: can this certify a Clean Start?
        let armed = self.is_armed();
        let has_intermediate = record
            .recipes
            .iter()
            .any(|r| r.role == CosmicRecipeRole::Intermediate);
        let is_unstarted_chain_final = has_intermediate
            && record
                .recipe_entry(obs.recipe_id)
                .is_some_and(|e| e.role == CosmicRecipeRole::Final)
            && obs.craftable_count == 0
            && obs.total_held() == 0;
        match &self.state {
            CosmicMissionState::Idle
            | CosmicMissionState::ArmedFromMissionBoard { .. }
            | CosmicMissionState::Completed(_)
            | CosmicMissionState::FallbackSingleCraft { .. } => {
                if is_full_clean {
                    self.start_active_mission(record, db, now_ms);
                } else if armed && is_unstarted_chain_final {
                    // Player just accepted a 2-recipe chain mission and `WKSRecipeNotebook`
                    // briefly highlighted the `Final` recipe (0 craftable, 0 held) before the
                    // player clicks `Intermediate`. Preserve `ArmedFromMissionBoard`!
                } else if armed {
                    // Armed from mission board, but notebook shows non-full / already held items -> fallback.
                    self.enter_fallback(
                        Some(record.mission_id),
                        record.name_cn.clone(),
                        CosmicFallbackReason::IncompleteStartInventory,
                        now_ms,
                    );
                } else if matches!(self.state, CosmicMissionState::Idle) {
                    // First observation in Idle is a partially consumed mission -> fallback cleanly.
                    self.enter_fallback(
                        Some(record.mission_id),
                        record.name_cn.clone(),
                        CosmicFallbackReason::IncompleteStartInventory,
                        now_ms,
                    );
                }
                return;
            }
            CosmicMissionState::Active(_) => {}
        }

        // 2. Currently Active: calibrate against local ledger (or detect mission switch / clean restart).
        let is_same_mission = matches!(
            &self.state,
            CosmicMissionState::Active(m) if m.mission_id == obs.mission_id
        );
        if !is_same_mission {
            if is_full_clean {
                self.archive_active(now_ms, false);
                self.start_active_mission(record, db, now_ms);
            } else {
                self.enter_fallback(
                    Some(record.mission_id),
                    record.name_cn.clone(),
                    CosmicFallbackReason::IncompleteStartInventory,
                    now_ms,
                );
            }
            return;
        }

        // Same mission_id while Active:
        // If we already executed >=1 craft and notebook suddenly shows full crates & 0 held,
        // that's a 100% authoritative abandon-and-reaccept clean restart!
        let already_crafted = matches!(
            &self.state,
            CosmicMissionState::Active(m) if !m.crafts.is_empty()
        );
        if already_crafted && is_full_clean {
            self.archive_active(now_ms, false);
            self.start_active_mission(record, db, now_ms);
            return;
        }

        // Otherwise calibrate crates / intermediates / NQ-vs-HQ held counts and verify ledger consistency.
        let mut ledger_contradiction: Option<(u16, String, CosmicFallbackReason)> = None;
        let mut should_finish = false;

        if let CosmicMissionState::Active(ref mut m) = self.state {
            m.last_activity_ms = now_ms;
            let has_chain = m.has_intermediate_recipe();
            let role = m
                .recipe_progress(obs.recipe_id)
                .map(|r| r.role)
                .unwrap_or(CosmicRecipeRole::Repeatable);

            // Duty charge check when visible on notebook frame:
            if let Some(obs_x) = obs.observed_duty_charges
                && m.duty_action_kind.is_some()
            {
                if obs_x > m.duty_charges_left && !m.just_refilled {
                    ledger_contradiction = Some((
                        m.mission_id,
                        m.mission_name.clone(),
                        CosmicFallbackReason::DutyChargeMismatch,
                    ));
                } else {
                    if obs_x < m.duty_charges_left {
                        // Missing local use or unexpected drop -> fallback instead of guessing.
                        ledger_contradiction = Some((
                            m.mission_id,
                            m.mission_name.clone(),
                            CosmicFallbackReason::DutyChargeMismatch,
                        ));
                    }
                    m.just_refilled = false;
                }
            }

            if ledger_contradiction.is_none() {
                // Reconcile crates vs intermediates according to recipe role:
                if has_chain && role == CosmicRecipeRole::Final {
                    // For a chain's Final recipe, `N34` (`craftable_count`) is how many Finals can
                    // be crafted from currently held intermediates (`N43 N12/N15`).
                    if let (Some(mat_nq), Some(mat_hq)) =
                        (obs.material_owned_nq, obs.material_owned_hq)
                    {
                        let observed_inter = mat_nq.saturating_add(mat_hq);
                        let local_inter = m.total_intermediates_held();
                        if observed_inter.abs_diff(local_inter) > 1 {
                            ledger_contradiction = Some((
                                m.mission_id,
                                m.mission_name.clone(),
                                CosmicFallbackReason::InventoryLedgerMismatch,
                            ));
                        } else {
                            m.intermediates_held_nq = mat_nq;
                            m.intermediates_held_hq = mat_hq;
                        }
                    } else {
                        let req = obs.material_req_per_craft.unwrap_or(1).max(1);
                        let expected_craftable = m.total_intermediates_held() / req;
                        if obs.craftable_count.abs_diff(expected_craftable) > 1 {
                            ledger_contradiction = Some((
                                m.mission_id,
                                m.mission_name.clone(),
                                CosmicFallbackReason::InventoryLedgerMismatch,
                            ));
                        }
                    }
                } else {
                    // Single / 3-parallel / Chain-Intermediate: `N34` is remaining supply crates.
                    if m.archetype != CosmicMissionArchetype::Mastery3Stage
                        && obs.craftable_count.abs_diff(m.crates_left) > 1
                    {
                        ledger_contradiction = Some((
                            m.mission_id,
                            m.mission_name.clone(),
                            CosmicFallbackReason::InventoryLedgerMismatch,
                        ));
                    } else {
                        m.crates_left = obs.craftable_count;
                    }
                    if has_chain && role == CosmicRecipeRole::Intermediate {
                        m.intermediates_held_nq = obs.held_nq;
                        m.intermediates_held_hq = obs.held_hq_or_collectable;
                    }
                }
            }

            if ledger_contradiction.is_none() {
                // Reconcile Normal HQ NQ-vs-HQ held counts (resolving non-100% HQ uncertainty!).
                reconcile_notebook_held_hq(m, &obs);
                if m.should_complete_naturally() {
                    should_finish = true;
                }
            }
        }

        if let Some((mid, mname, reason)) = ledger_contradiction {
            self.enter_fallback(Some(mid), mname, reason, now_ms);
        } else if should_finish
            && let CosmicMissionState::Active(m) =
                std::mem::replace(&mut self.state, CosmicMissionState::Idle)
        {
            let done = m.into_completed(now_ms, false);
            self.push_history(done.clone());
            self.state = CosmicMissionState::Completed(done);
        }
    }

    fn handle_craft_opened(
        &mut self,
        recipe_id: u32,
        max_quality: u32,
        is_opening_step1: bool,
        observed_duty_charges: Option<u8>,
        now_ms: u64,
        db: &RecipeDatabase,
    ) {
        let Some((record, entry)) = db.cosmic_recipe_entry(recipe_id) else {
            self.enter_fallback(
                None,
                "未知宇宙任务",
                CosmicFallbackReason::UnknownMission,
                now_ms,
            );
            return;
        };

        let armed = self.is_armed();
        let has_chain = record
            .recipes
            .iter()
            .any(|r| r.role == CosmicRecipeRole::Intermediate);

        // Determine whether we are starting a brand-new mission or continuing the active one.
        let need_new_mission = match &self.state {
            CosmicMissionState::Active(m) => {
                if m.mission_id != record.mission_id {
                    true
                } else {
                    // Chain order reversal: after already finishing a Final craft in a zero-spare
                    // chain (or with 0 crates left), opening Intermediate again means a new mission.
                    let completed_any_final = m
                        .recipe_progress
                        .iter()
                        .any(|r| r.role == CosmicRecipeRole::Final && r.completed_count > 0);
                    has_chain
                        && entry.role == CosmicRecipeRole::Intermediate
                        && completed_any_final
                        && m.crates_left == 0
                }
            }
            CosmicMissionState::ArmedFromMissionBoard { .. }
            | CosmicMissionState::Idle
            | CosmicMissionState::Completed(_)
            | CosmicMissionState::FallbackSingleCraft { .. } => true,
        };

        if need_new_mission {
            // Clean start certification for a craft opening without prior full-stock notebook:
            // Requires BOTH:
            // 1. `ArmedFromMissionBoard` (strong proof player just closed the mission board)
            //    AND fresh step 1 opening (`is_opening_step1`), AND
            // 2. Not skipping straight into a chain's Final recipe, AND
            // 3. If mission has a duty action and `_ActionContents` is observed, `x == initial_charges`.
            if !is_opening_step1 {
                self.enter_fallback(
                    Some(record.mission_id),
                    record.name_cn.clone(),
                    CosmicFallbackReason::MidCraftJoin,
                    now_ms,
                );
                return;
            }
            if !armed {
                self.enter_fallback(
                    Some(record.mission_id),
                    record.name_cn.clone(),
                    CosmicFallbackReason::MidCraftJoin,
                    now_ms,
                );
                return;
            }
            if has_chain && entry.role == CosmicRecipeRole::Final {
                self.enter_fallback(
                    Some(record.mission_id),
                    record.name_cn.clone(),
                    CosmicFallbackReason::IncompleteStartInventory,
                    now_ms,
                );
                return;
            }
            if record.duty_action_charges > 0
                && let Some(obs_x) = observed_duty_charges
                && obs_x != record.duty_action_charges
            {
                self.enter_fallback(
                    Some(record.mission_id),
                    record.name_cn.clone(),
                    CosmicFallbackReason::DutyChargeMismatch,
                    now_ms,
                );
                return;
            }

            self.archive_active(now_ms, false);
            self.start_active_mission(record, db, now_ms);
        }

        // Now state is Active(m): verify duty charge consistency & attach active_craft stub.
        let mut mismatch: Option<(u16, String, CosmicFallbackReason)> = None;
        if let CosmicMissionState::Active(ref mut m) = self.state {
            m.last_activity_ms = now_ms;
            if let Some(obs_x) = observed_duty_charges
                && m.duty_action_kind.is_some()
            {
                if obs_x == m.duty_charges_left {
                    m.just_refilled = false;
                } else if m.just_refilled && obs_x <= m.duty_charges_max_known {
                    m.duty_charges_left = obs_x;
                    m.just_refilled = false;
                } else {
                    mismatch = Some((
                        m.mission_id,
                        m.mission_name.clone(),
                        CosmicFallbackReason::DutyChargeMismatch,
                    ));
                }
            }

            if mismatch.is_none() {
                let recipe_name = db
                    .item_name(entry.item_id)
                    .unwrap_or("宇宙配方")
                    .to_string();
                let seq = (m.crafts.len() + 1) as u16;
                m.active_craft = Some(CosmicActiveCraftStub {
                    seq,
                    recipe_id,
                    recipe_name,
                    role: entry.role,
                    max_quality,
                    started_at_ms: now_ms,
                    duty_uses_in_craft: 0,
                    charges_at_craft_start: m.duty_charges_left,
                });
            }
        }

        if let Some((mid, mname, reason)) = mismatch {
            self.enter_fallback(Some(mid), mname, reason, now_ms);
        }
    }

    fn handle_craft_duty_used(
        &mut self,
        kind: CosmicDutyActionKind,
        uses_this_craft: u8,
        observed_pool_remaining: Option<u8>,
        now_ms: u64,
    ) {
        if let CosmicMissionState::Active(ref mut m) = self.state {
            if m.duty_action_kind != Some(kind) {
                return;
            }
            m.last_activity_ms = now_ms;
            if let Some(ref mut stub) = m.active_craft {
                stub.duty_uses_in_craft = uses_this_craft;
                let expected_left = stub.charges_at_craft_start.saturating_sub(uses_this_craft);
                m.duty_charges_left = match observed_pool_remaining {
                    Some(obs) => obs.min(expected_left),
                    None => expected_left,
                };
            } else if let Some(obs) = observed_pool_remaining {
                m.duty_charges_left = obs.min(m.duty_charges_left);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_craft_finished(
        &mut self,
        recipe_id: u32,
        outcome: CosmicCraftOutcome,
        final_quality: u32,
        max_quality: u32,
        duty_uses: u8,
        steps: u16,
        duration_ms: u64,
        observed_pool_remaining: Option<u8>,
        session_id: Option<String>,
        now_ms: u64,
    ) {
        let mut should_complete = false;

        if let CosmicMissionState::Active(ref mut m) = self.state {
            m.last_activity_ms = now_ms;
            let stub = m.active_craft.take();
            let charges_before = stub
                .as_ref()
                .map_or(m.duty_charges_left, |s| s.charges_at_craft_start);
            let effective_uses = stub
                .as_ref()
                .map_or(duty_uses, |s| duty_uses.max(s.duty_uses_in_craft));
            let expected_left = charges_before.saturating_sub(effective_uses);
            m.duty_charges_left = match observed_pool_remaining {
                Some(obs) => obs.min(expected_left),
                None => expected_left,
            };

            let has_chain = m.has_intermediate_recipe();
            let multiplier_pct = m.stage_multiplier_pct;

            let (recipe_name, role, entry_opt) = m
                .recipe_progress(recipe_id)
                .map(|rp| (rp.recipe_name.clone(), rp.role, Some(rp.to_recipe_entry())))
                .unwrap_or_else(|| {
                    let name = stub
                        .as_ref()
                        .map_or_else(|| "宇宙配方".to_string(), |s| s.recipe_name.clone());
                    let role = stub
                        .as_ref()
                        .map_or(CosmicRecipeRole::Repeatable, |s| s.role);
                    (name, role, None)
                });

            // 1. Deduct consumed material (crates or chain intermediates).
            //    Note: Aborting a craft in FFXIV before finishing still consumes materials once
            //    an action has been executed (which is when CraftSessionMachine opens a session).
            if has_chain && role == CosmicRecipeRole::Final {
                if m.intermediates_held_hq > 0 {
                    m.intermediates_held_hq = m.intermediates_held_hq.saturating_sub(1);
                } else {
                    m.intermediates_held_nq = m.intermediates_held_nq.saturating_sub(1);
                }
            } else {
                m.crates_left = m.crates_left.saturating_sub(1);
            }

            // 2. Score this craft & update per-recipe progress.
            let mut is_hq_opt: Option<bool> = None;
            let mut provisional_hq_uncertain = false;
            let mut score_delta = 0u32;

            if let Some(ref entry) = entry_opt
                && outcome == CosmicCraftOutcome::Completed
            {
                if entry.can_be_hq && !entry.is_collectable && entry.required_quality == 0 {
                    // Normal HQ recipe:
                    // - 100% quality -> guaranteed HQ (`Some(true)`).
                    // - 0% quality -> practically NQ (`Some(false)`).
                    // - Partial quality (0 < q < max) -> conservatively count NQ provisionally
                    //   and mark `provisional_hq_uncertain = true` so the next `WKSRecipeNotebook`
                    //   `N36` reading upgrades it to HQ (+600 / +170) if HQ actually rolled!
                    if max_quality > 0 && final_quality >= max_quality {
                        is_hq_opt = Some(true);
                        score_delta = score_single_craft_with_multiplier(
                            entry,
                            max_quality,
                            final_quality,
                            true,
                            true,
                            multiplier_pct,
                        );
                    } else {
                        is_hq_opt = Some(false);
                        provisional_hq_uncertain = final_quality > 0;
                        score_delta = score_single_craft_with_multiplier(
                            entry,
                            max_quality,
                            final_quality,
                            true,
                            false,
                            multiplier_pct,
                        );
                    }
                } else {
                    score_delta = score_single_craft_with_multiplier(
                        entry,
                        max_quality,
                        final_quality,
                        true,
                        false,
                        multiplier_pct,
                    );
                }
            }

            if let Some(rp) = m.recipe_progress_mut(recipe_id) {
                match outcome {
                    CosmicCraftOutcome::Completed => {
                        let req_q_failed =
                            rp.required_quality > 0 && final_quality < rp.required_quality;
                        if req_q_failed {
                            rp.failed_count = rp.failed_count.saturating_add(1);
                        } else {
                            rp.completed_count = rp.completed_count.saturating_add(1);
                            if rp.is_collectable || is_hq_opt == Some(true) {
                                rp.held_hq_or_collectable =
                                    rp.held_hq_or_collectable.saturating_add(1);
                            } else {
                                rp.held_nq = rp.held_nq.saturating_add(1);
                            }
                            if provisional_hq_uncertain {
                                rp.pending_hq_confirm = rp.pending_hq_confirm.saturating_add(1);
                            }
                        }
                    }
                    CosmicCraftOutcome::Failed => {
                        rp.failed_count = rp.failed_count.saturating_add(1);
                    }
                    CosmicCraftOutcome::Aborted => {
                        rp.aborted_count = rp.aborted_count.saturating_add(1);
                    }
                }
            }

            // If this was a completed Intermediate in a 2-recipe chain, increment held intermediates.
            if has_chain
                && role == CosmicRecipeRole::Intermediate
                && outcome == CosmicCraftOutcome::Completed
            {
                let req_q_ok = entry_opt
                    .as_ref()
                    .is_none_or(|e| e.required_quality == 0 || final_quality >= e.required_quality);
                if req_q_ok {
                    if is_hq_opt == Some(true) {
                        m.intermediates_held_hq = m.intermediates_held_hq.saturating_add(1);
                    } else {
                        m.intermediates_held_nq = m.intermediates_held_nq.saturating_add(1);
                    }
                }
            }

            m.estimated_score = m.estimated_score.saturating_add(score_delta);

            // 3. `【超难】` 3-stage threshold crossing & recovery refunds!
            if m.archetype == CosmicMissionArchetype::Mastery3Stage {
                while usize::from(m.stage_idx) + 1 < m.stages.len() {
                    let cur_stage = m.stages[usize::from(m.stage_idx)];
                    if cur_stage.target_score > 0 && m.estimated_score >= cur_stage.target_score {
                        m.total_recovered_time_secs = m
                            .total_recovered_time_secs
                            .saturating_add(cur_stage.recover_time_secs);
                        m.total_recovered_charges = m
                            .total_recovered_charges
                            .saturating_add(cur_stage.recover_charges);
                        if cur_stage.recover_charges > 0 {
                            m.duty_charges_left = m
                                .duty_charges_left
                                .saturating_add(cur_stage.recover_charges);
                            m.duty_charges_max_known =
                                m.duty_charges_max_known.max(m.duty_charges_left);
                            m.just_refilled = true;
                        }
                        m.stage_idx = m.stage_idx.saturating_add(1);
                        m.stage_multiplier_pct = m.stages[usize::from(m.stage_idx)]
                            .score_multiplier_pct
                            .max(100);
                    } else {
                        break;
                    }
                }
            }

            let seq = (m.crafts.len() + 1) as u16;
            m.crafts.push(CosmicMissionCraftRecord {
                seq,
                recipe_id,
                recipe_name,
                role,
                outcome,
                final_quality,
                max_quality,
                is_hq: is_hq_opt,
                provisional_hq_uncertain,
                score_delta,
                duty_uses: effective_uses,
                steps,
                duration_ms,
                session_id,
            });

            if m.should_complete_naturally() {
                should_complete = true;
            }
        }

        if should_complete
            && let CosmicMissionState::Active(m) =
                std::mem::replace(&mut self.state, CosmicMissionState::Idle)
        {
            let done = m.into_completed(now_ms, false);
            self.push_history(done.clone());
            self.state = CosmicMissionState::Completed(done);
        }
    }

    fn handle_action_contents_observed(
        &mut self,
        remaining_charges: u8,
        max_charges: u8,
        dimmed_exhausted: bool,
        now_ms: u64,
    ) {
        let mut mismatch: Option<(u16, String, CosmicFallbackReason)> = None;
        if let CosmicMissionState::Active(ref mut m) = self.state {
            if m.duty_action_kind.is_none() {
                return;
            }
            m.last_activity_ms = now_ms;
            if max_charges > m.duty_charges_max_known {
                m.duty_charges_max_known = max_charges;
            }
            let effective_obs = if dimmed_exhausted {
                0
            } else {
                remaining_charges
            };

            if effective_obs == m.duty_charges_left {
                m.just_refilled = false;
            } else if effective_obs > m.duty_charges_left {
                if m.just_refilled {
                    m.duty_charges_left = effective_obs;
                    m.just_refilled = false;
                } else {
                    // Unexpected upward jump without stage refill -> mismatch/reaccept -> fallback
                    mismatch = Some((
                        m.mission_id,
                        m.mission_name.clone(),
                        CosmicFallbackReason::DutyChargeMismatch,
                    ));
                }
            } else {
                // `effective_obs < m.duty_charges_left`:
                // If inside an active craft, sync downward (handles in-craft use before step commits);
                // if outside craft with no local record explaining the drop, fallback cleanly!
                if let Some(ref mut stub) = m.active_craft {
                    let delta = stub.charges_at_craft_start.saturating_sub(effective_obs);
                    stub.duty_uses_in_craft = stub.duty_uses_in_craft.max(delta);
                    m.duty_charges_left = effective_obs;
                } else {
                    mismatch = Some((
                        m.mission_id,
                        m.mission_name.clone(),
                        CosmicFallbackReason::DutyChargeMismatch,
                    ));
                }
            }
        }
        if let Some((mid, mname, reason)) = mismatch {
            self.enter_fallback(Some(mid), mname, reason, now_ms);
        }
    }

    /// Compute the automatic timeless DualBox per-craft solver directive for `(recipe_id, max_quality)`.
    ///
    /// Strictly returns [`CosmicCraftDirective::inactive`] whenever `self.state` is not `Active`.
    /// Completely independent of wall-clock countdowns or rough remaining time estimates.
    pub fn craft_directive(&self, recipe_id: u32, max_quality: u32) -> CosmicCraftDirective {
        let CosmicMissionState::Active(ref m) = self.state else {
            return CosmicCraftDirective::inactive();
        };

        let entry_opt = m
            .recipe_progress(recipe_id)
            .map(CosmicRecipeProgress::to_recipe_entry);
        let cur_role = entry_opt
            .as_ref()
            .map_or(CosmicRecipeRole::Repeatable, |e| e.role);
        let duty_action = m.duty_action_kind;
        let has_duty = duty_action.is_some();
        let pool_at_start = m
            .active_craft
            .as_ref()
            .map_or(m.duty_charges_left, |s| s.charges_at_craft_start);
        let rem = if has_duty { pool_at_start } else { 0 };
        let future_crafts = m.future_crafts_after_current(recipe_id);

        // 1. Per-craft quality objective (`CosmicQualityGoal`, exact CN 7.55 multi-tier deficit
        //    / Silver-protecting Craft #1 / Normal HQ / hard reqQ — never raw cliff hard_threshold).
        let mut quality_goal: Option<CosmicQualityGoal> = None;
        if let Some(ref entry) = entry_opt
            && max_quality > 0
        {
            let refin = entry.refin_thresholds.unwrap_or([50, 60, 85]);
            let low_q = min_quality_for_collectable_score(100, max_quality, refin).unwrap_or(0);
            let high_q =
                min_quality_for_collectable_score(700, max_quality, refin).unwrap_or(max_quality);

            match m.archetype {
                CosmicMissionArchetype::DualBoxGold1000 => {
                    if entry.is_collectable {
                        if future_crafts == 0 {
                            quality_goal = Some(build_collectable_deficit_goal(
                                max_quality,
                                refin,
                                m.estimated_score,
                                m.bronze_score,
                                m.silver_score,
                                m.gold_score,
                            ));
                        } else {
                            // Craft #1: chase 1000 (1-shot Gold) with strong 85% (700pt) safety anchor
                            // so Craft #2 only needs 60% (300pt) to clinch Gold.
                            quality_goal = Some(CosmicQualityGoal::from_weights(
                                Some(max_quality),
                                [low_q, high_q, max_quality],
                                UtilityWeights::multi_tier(0.10, 0.30, 0.60),
                                None,
                            ));
                        }
                    }
                }
                CosmicMissionArchetype::FixedZeroSpareMulti => {
                    if entry.is_collectable {
                        if future_crafts == 0 {
                            quality_goal = Some(build_collectable_deficit_goal(
                                max_quality,
                                refin,
                                m.estimated_score,
                                m.bronze_score,
                                m.silver_score,
                                m.gold_score,
                            ));
                        } else {
                            // Craft #1 (e.g. U1392): push for 1000 (keeps Gold 2000 alive) while
                            // protecting 900 (95% quality, preserves Silver 1800) with 0.15 weight.
                            let q900 = min_quality_for_collectable_score(900, max_quality, refin)
                                .unwrap_or(high_q);
                            quality_goal = Some(CosmicQualityGoal::from_weights(
                                Some(max_quality),
                                [q900, q900, max_quality],
                                UtilityWeights::multi_tier(0.15, 0.0, 0.85),
                                None,
                            ));
                        }
                    }
                }
                CosmicMissionArchetype::ZeroRetryChain
                | CosmicMissionArchetype::SpareRetryChain => {
                    if cur_role == CosmicRecipeRole::Final {
                        if entry.is_collectable {
                            if m.crates_left == 0 {
                                // Terminal Final craft (Round 2 of U1065): exact Bronze/Silver/Gold deficit.
                                quality_goal = Some(build_collectable_deficit_goal(
                                    max_quality,
                                    refin,
                                    m.estimated_score,
                                    m.bronze_score,
                                    m.silver_score,
                                    m.gold_score,
                                ));
                            } else {
                                // Round 1 Final of U1065: push for 1000 (1-round Gold 1080), value 85% highly.
                                quality_goal = Some(CosmicQualityGoal::from_weights(
                                    Some(max_quality),
                                    [low_q, high_q, max_quality],
                                    UtilityWeights::multi_tier(0.10, 0.30, 0.60),
                                    None,
                                ));
                            }
                        } else if entry.required_quality == 0 && entry.can_be_hq {
                            // Normal HQ Final (`U31` 36206): +800 HQ / +200 NQ.
                            quality_goal = Some(CosmicQualityGoal::from_weights(
                                None,
                                [max_quality; 3],
                                UtilityWeights::hq_with_full_bonus(0.25),
                                None,
                            ));
                        } else if entry.required_quality > 0 {
                            let qt = entry.required_quality.min(max_quality);
                            quality_goal = Some(CosmicQualityGoal::from_weights(
                                Some(qt),
                                [qt; 3],
                                UtilityWeights::hard_threshold(),
                                None,
                            ));
                        }
                    } else if entry.required_quality > 0 {
                        let qt = entry.required_quality.min(max_quality);
                        quality_goal = Some(CosmicQualityGoal::from_weights(
                            Some(qt),
                            [qt; 3],
                            UtilityWeights::hard_threshold(),
                            None,
                        ));
                    }
                }
                CosmicMissionArchetype::Mastery3Stage => {
                    if entry.is_collectable {
                        quality_goal = Some(CosmicQualityGoal::from_weights(
                            Some(max_quality),
                            [low_q, high_q, max_quality],
                            UtilityWeights::multi_tier(0.10, 0.40, 0.50),
                            None,
                        ));
                    }
                }
                CosmicMissionArchetype::SpareSingleOrMulti => {
                    if entry.is_collectable
                        && future_crafts == 0
                        && m.gold_score > 0
                        && m.estimated_score > 0
                    {
                        quality_goal = Some(build_collectable_deficit_goal(
                            max_quality,
                            refin,
                            m.estimated_score,
                            m.bronze_score,
                            m.silver_score,
                            m.gold_score,
                        ));
                    }
                }
                CosmicMissionArchetype::StandardSingle
                | CosmicMissionArchetype::DualClass
                | CosmicMissionArchetype::Emergency => {}
            }
        }

        // 2. Timeless DualBox charge bracket `(b_low, b_high, dualbox_tau)` & chain Bellman metadata.
        let mut use_chain_bellman = false;
        let mut chain_final_recipe_id: Option<u32> = None;
        let mut chain_final_is_normal_hq = false;
        let mastery_stage_idx =
            (m.archetype == CosmicMissionArchetype::Mastery3Stage).then_some(m.stage_idx);

        let (b_low, b_high, dualbox_tau) = if rem == 0 {
            (0u8, 0u8, COSMIC_DUALBOX_DEFAULT_TAU)
        } else {
            match m.archetype {
                CosmicMissionArchetype::StandardSingle => (rem, rem, COSMIC_DUALBOX_DEFAULT_TAU),
                CosmicMissionArchetype::DualBoxGold1000 => {
                    if future_crafts == 0 {
                        (rem, rem, COSMIC_DUALBOX_DEFAULT_TAU)
                    } else {
                        (0, rem.min(1), 0.14)
                    }
                }
                CosmicMissionArchetype::FixedZeroSpareMulti => {
                    if future_crafts == 0 {
                        (rem, rem, COSMIC_DUALBOX_DEFAULT_TAU)
                    } else {
                        // Never allow Craft #1 to steal 2 charges; when every craft already has >= 1
                        // charge (e.g. U1392: rem=2, future=1), use lower tau=0.06 so Craft #1 keeps
                        // Gold 2000 alive while handing Craft #2 a bonus charge on lucky openings.
                        let tau = if rem > future_crafts { 0.06 } else { 0.12 };
                        (0, rem.min(1), tau)
                    }
                }
                CosmicMissionArchetype::ZeroRetryChain
                | CosmicMissionArchetype::SpareRetryChain => {
                    if cur_role == CosmicRecipeRole::Final {
                        if m.crates_left == 0 {
                            (rem, rem, COSMIC_DUALBOX_DEFAULT_TAU)
                        } else {
                            (0, rem.min(1), COSMIC_DUALBOX_DEFAULT_TAU)
                        }
                    } else {
                        // Intermediate craft: multiplicative Bellman against paired Final recipe.
                        let spare_boxes_after = m.crates_left.saturating_sub(1);
                        if spare_boxes_after == 0 && m.estimated_score >= 700 {
                            // Round 2 intermediate of U1065 after Round 1 scored 700+:
                            // Final only needs 60% quality, so Intermediate is the bottleneck.
                            (0, rem.min(1), 0.05)
                        } else {
                            if let Some(fin) = m
                                .recipe_progress
                                .iter()
                                .find(|r| r.role == CosmicRecipeRole::Final)
                            {
                                use_chain_bellman = true;
                                chain_final_recipe_id = Some(fin.recipe_id);
                                chain_final_is_normal_hq = fin.can_be_hq
                                    && !fin.is_collectable
                                    && fin.required_quality == 0;
                            }
                            let tau = if spare_boxes_after == 0 { 0.20 } else { 0.24 };
                            (0, rem.min(1), tau)
                        }
                    }
                }
                CosmicMissionArchetype::Mastery3Stage => {
                    // Base timeless bracket (refined at craft start via zero-shot NN calibration
                    // in `DualBoxSolverPool::refine_mastery3_bracket` when RL weights are loaded).
                    // Never hoards down to 0 when `rem >= 1`.
                    if rem == 1 {
                        (1, 1, COSMIC_DUALBOX_DEFAULT_TAU)
                    } else if m.stage_idx < 2 && rem >= 3 {
                        (1, 2, 0.08)
                    } else {
                        (1, 1, COSMIC_DUALBOX_DEFAULT_TAU)
                    }
                }
                CosmicMissionArchetype::SpareSingleOrMulti => {
                    if future_crafts == 0 {
                        (rem, rem, COSMIC_DUALBOX_DEFAULT_TAU)
                    } else {
                        let hi = (u32::from(rem) / (1 + u32::from(future_crafts)))
                            .max(1)
                            .min(u32::from(rem)) as u8;
                        (hi.saturating_sub(1), hi, COSMIC_DUALBOX_DEFAULT_TAU)
                    }
                }
                CosmicMissionArchetype::DualClass | CosmicMissionArchetype::Emergency => {
                    if future_crafts == 0 {
                        (rem, rem, COSMIC_DUALBOX_DEFAULT_TAU)
                    } else {
                        let hi = (u32::from(rem) / (1 + u32::from(future_crafts)))
                            .max(1)
                            .min(u32::from(rem)) as u8;
                        (hi.saturating_sub(1), hi, COSMIC_DUALBOX_DEFAULT_TAU)
                    }
                }
            }
        };

        // 3. Plain, stable UI badge & tooltip copy (no countdown estimates, no jargon).
        let disp_tq = quality_goal.and_then(|g| g.display_target_quality);
        let (decision_badge_cn, detail_cn) = if m.archetype == CosmicMissionArchetype::Mastery3Stage
        {
            if m.stage_idx < 2 {
                if !has_duty || m.duty_charges_left == 0 {
                    (
                        format!("阶段{} · 无余量", m.stage_idx + 1),
                        format!(
                            "当前处于超难第 {} 阶段（{:.1}×），任务技能次数已用尽",
                            m.stage_idx + 1,
                            f32::from(m.stage_multiplier_pct) / 100.0
                        ),
                    )
                } else {
                    (
                        format!("阶段{} · 自动权衡", m.stage_idx + 1),
                        format!(
                            "当前处于超难第 {} 阶段（{:.1}×，池余 {} 次），每步对比留/用收益按需过段，避免高配空耗工次",
                            m.stage_idx + 1,
                            f32::from(m.stage_multiplier_pct) / 100.0,
                            m.duty_charges_left
                        ),
                    )
                }
            } else if !has_duty || m.duty_charges_left == 0 {
                (
                    "2.0× · 无余量".to_string(),
                    "任务技能次数已用尽，按常规最优继续刷分".to_string(),
                )
            } else {
                (
                    "2.0× · 自动权衡".to_string(),
                    format!(
                        "当前处于 2.0× 刷分阶段（池余 {} 次），每步实时对比留/用收益自动分配",
                        m.duty_charges_left
                    ),
                )
            }
        } else if let Some(tq) = disp_tq {
            if tq == 0 {
                (
                    "补分 · 完工达标".to_string(),
                    "当前得分已满足本炉目标档位，安全完工即可".to_string(),
                )
            } else {
                let pct = if max_quality > 0 {
                    ((u64::from(tq) * 100) / u64::from(max_quality)).min(99)
                } else {
                    0
                };
                (
                    format!("补分目标 {pct}%"),
                    format!(
                        "已按当前得分反算本炉分层补分目标（主目标 {tq}/{max_quality}），并保留低档保底权重"
                    ),
                )
            }
        } else if m.archetype == CosmicMissionArchetype::DualBoxGold1000 && future_crafts > 0 {
            if m.duty_charges_left > 0 {
                (
                    "首炉冲金 · 比价".to_string(),
                    "双箱冲 1000 分任务：第 1 炉最多用 1 次技能，顺手可省则留给第 2 炉".to_string(),
                )
            } else {
                (
                    "首炉冲金".to_string(),
                    "双箱冲 1000 分任务：第 1 炉满品即可一发金星省掉第 2 炉".to_string(),
                )
            }
        } else if !has_duty {
            (
                if future_crafts == 0 {
                    "最后一炉".to_string()
                } else {
                    "自动追踪中".to_string()
                },
                "当前任务无宇宙任务技能，按整场任务自动追踪评分与补给".to_string(),
            )
        } else if m.duty_charges_left == 0 {
            (
                "技能已耗尽".to_string(),
                "整场任务技能池余量为 0".to_string(),
            )
        } else if use_chain_bellman {
            (
                "半成品 · 留备比价".to_string(),
                "每步结合后续成品预估达标率对比留/用收益，半成品顺手时优先留给成品".to_string(),
            )
        } else if b_low == b_high {
            (
                "末炉 · 全放开".to_string(),
                format!(
                    "本炉为最后关键炉，放开使用剩余 {} 次任务技能",
                    m.duty_charges_left
                ),
            )
        } else {
            (
                format!("双路比价 {b_low}/{b_high}"),
                format!(
                    "每步实时对比本炉用 {b_low} 次与 {b_high} 次任务技能的收益，按需决定是否交出"
                ),
            )
        };

        CosmicCraftDirective {
            active: true,
            duty_action,
            b_low,
            b_high,
            dualbox_tau,
            use_chain_bellman,
            chain_final_recipe_id,
            chain_final_is_normal_hq,
            mastery_stage_idx,
            pool_charges_at_craft_start: pool_at_start,
            quality_goal,
            decision_badge_cn,
            detail_cn,
        }
    }
}

/// Reconcile `WKSRecipeNotebook` `N36` (`held_nq`, `held_hq_or_collectable`) against provisional
/// Normal HQ crafts that finished with `< 100%` quality (`provisional_hq_uncertain == true`).
///
/// Whenever `N36` confirms more HQ items are held than our local ledger assumed, upgrade the
/// oldest uncertain craft record(s) from NQ -> HQ and add the exact score difference (`+600` for
/// final, `+170` for intermediate, multiplied by stage multiplier).
fn reconcile_notebook_held_hq(m: &mut ActiveCosmicMission, obs: &CosmicNotebookObservation) {
    let Some(rp) = m.recipe_progress_mut(obs.recipe_id) else {
        return;
    };
    if !rp.can_be_hq || rp.is_collectable || rp.required_quality > 0 {
        rp.held_nq = obs.held_nq;
        rp.held_hq_or_collectable = obs.held_hq_or_collectable;
        return;
    }

    let prev_hq = rp.held_hq_or_collectable;
    let obs_hq = obs.held_hq_or_collectable;
    let eval_cat = rp.eval_category;
    let pending = rp.pending_hq_confirm;

    rp.held_nq = obs.held_nq;
    rp.held_hq_or_collectable = obs_hq;
    rp.pending_hq_confirm = 0;

    if pending > 0 && obs_hq > prev_hq {
        let mut newly_confirmed_hq = (obs_hq - prev_hq).min(u16::from(pending));
        let nq_pts =
            apply_stage_multiplier(score_normal_hq(eval_cat, false), m.stage_multiplier_pct);
        let hq_pts =
            apply_stage_multiplier(score_normal_hq(eval_cat, true), m.stage_multiplier_pct);
        let diff = hq_pts.saturating_sub(nq_pts);

        for rec in &mut m.crafts {
            if newly_confirmed_hq == 0 {
                break;
            }
            if rec.recipe_id == obs.recipe_id
                && rec.outcome == CosmicCraftOutcome::Completed
                && rec.provisional_hq_uncertain
            {
                rec.is_hq = Some(true);
                rec.provisional_hq_uncertain = false;
                rec.score_delta = rec.score_delta.saturating_add(diff);
                m.estimated_score = m.estimated_score.saturating_add(diff);
                newly_confirmed_hq -= 1;
            }
        }
    } else if pending > 0 {
        // Confirmed NQ (HQ count did not increase)
        for rec in &mut m.crafts {
            if rec.recipe_id == obs.recipe_id && rec.provisional_hq_uncertain {
                rec.is_hq = Some(false);
                rec.provisional_hq_uncertain = false;
            }
        }
    }
}
