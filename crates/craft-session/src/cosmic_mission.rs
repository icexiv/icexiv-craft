//! Pure, zero-UI Cosmic Exploration mission-level state machine and automatic strategy adapter.
//!
//! Tracks multi-craft Cosmic Exploration missions end-to-end across all 9 CN 7.55 archetypes
//! (`1,240` crafting missions), certifies clean starts from `WKSMission` board closure and/or
//! full-stock `WKSRecipeNotebook` snapshots, falls back cleanly to single-craft defaults on
//! incomplete/mid-craft joins or inventory mismatches, and emits per-craft solver directives
//! (`duty_reserve_penalty`, `allow_duty_action`, `target_quality_override`).

use serde::{Deserialize, Serialize};

use crate::cosmic::{
    CosmicDutyActionKind, CosmicMissionArchetype, CosmicMissionRecipeEntry, CosmicMissionRecord,
    CosmicMissionStage, CosmicRecipeRole, apply_stage_multiplier, max_single_craft_score,
    min_quality_for_target_score, score_normal_hq, score_single_craft_with_multiplier,
};
use crate::recipe_db::RecipeDatabase;

/// Armed window duration after observing `WKSMission` (mission board) open -> closed (45 seconds,
/// comfortably covering accepting a mission, refreshing food/syrup, and opening the crafting log).
pub const COSMIC_MISSION_BOARD_ARM_TTL_MS: u64 = 45_000;

/// Inactivity timeout after which an open/completed Cosmic mission resets to `Idle` (25 minutes).
pub const COSMIC_MISSION_IDLE_TIMEOUT_MS: u64 = 25 * 60 * 1_000;

/// Conservative safety margin (percentage points of `max_quality`) added on top of
/// `min_quality_for_target_score` for collectables in makeup crafts, guarding against any minor
/// server-side segment curve variance before all collectable Tooltip tables are captured in-game.
pub const COSMIC_COLLECTABLE_TARGET_SAFETY_MARGIN_PCT: u32 = 3;

/// Maximum number of completed missions retained in memory per session for the sidebar tree view.
pub const COSMIC_MISSION_HISTORY_LIMIT: usize = 24;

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

    /// Rough local elapsed seconds since mission start (low-priority auxiliary timer).
    pub fn rough_elapsed_secs(&self, now_ms: u64) -> u32 {
        (now_ms.saturating_sub(self.started_at_ms) / 1_000) as u32
    }

    /// Rough local remaining seconds for timed missions (incorporates `【超难】` stage time refunds).
    pub fn rough_remaining_secs(&self, now_ms: u64) -> Option<u32> {
        if self.time_limit_secs == 0 {
            return None;
        }
        let total = u32::from(self.time_limit_secs) + u32::from(self.total_recovered_time_secs);
        Some(total.saturating_sub(self.rough_elapsed_secs(now_ms)))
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

    /// Count how many *subsequent* crafts after the current `recipe_id` are expected to still
    /// need a Cosmic duty action in order to finish the mission cleanly.
    pub fn future_crafts_needing_charge(&self, current_recipe_id: u32, now_ms: u64) -> u8 {
        let cur_role = self
            .recipe_progress(current_recipe_id)
            .map(|r| r.role)
            .unwrap_or(CosmicRecipeRole::Repeatable);

        match self.archetype {
            CosmicMissionArchetype::StandardSingle => 0,
            CosmicMissionArchetype::ZeroRetryChain => {
                if cur_role == CosmicRecipeRole::Intermediate {
                    1 // Final craft still ahead!
                } else {
                    0 // On Final craft -> last craft!
                }
            }
            CosmicMissionArchetype::SpareRetryChain => {
                if cur_role == CosmicRecipeRole::Intermediate {
                    // At least the Final craft for this round is ahead.
                    1
                } else {
                    // Currently on Final craft: if crates remain AND we already have score > 0
                    // (2nd round makeup) or this is the final crate, 0 future crafts need charges
                    // because a full 100% finish right now wins Gold immediately!
                    // Wait: if crates_left > 0 on round 1, we still prefer winning in 1 round,
                    // but if crates_left == 0 this is strictly the last craft.
                    0
                }
            }
            CosmicMissionArchetype::DualBoxGold1000 => {
                // Craft #1 goes for 1-craft Gold (1000); Craft #2 is the last crate.
                0
            }
            CosmicMissionArchetype::FixedZeroSpareMulti => {
                if self.todo_mode == 3 {
                    self.remaining_deliverables_needed()
                        .saturating_sub(1)
                        .min(u16::from(u8::MAX)) as u8
                } else {
                    self.crates_left.saturating_sub(1).min(u16::from(u8::MAX)) as u8
                }
            }
            CosmicMissionArchetype::SpareSingleOrMulti => {
                if self.todo_mode == 3 {
                    self.remaining_deliverables_needed()
                        .saturating_sub(1)
                        .min(u16::from(u8::MAX)) as u8
                } else {
                    // Need enough remaining crafts to hit Gold; if 1 craft can finish Gold, 0 future.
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
                if self.stage_idx < 2 {
                    // Gate stages (Stage 1 & Stage 2): prioritize clearing the gate immediately
                    // to unlock time/charge refunds and higher score multiplier!
                    0
                } else {
                    let rem_secs = self.rough_remaining_secs(now_ms).unwrap_or(180);
                    let est_total_crafts = (rem_secs / 55).max(1);
                    est_total_crafts.saturating_sub(1).min(u32::from(u8::MAX)) as u8
                }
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
    /// `WKSMission` board is currently open (`board_open: true`, no TTL expiry) or was recently
    /// closed (`board_open: false`, armed for the 45s fresh-start TTL window).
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

    /// Remaining seconds in the post-close `ArmedFromMissionBoard` fresh-start countdown at
    /// `now_ms`, or `None` when not armed or while `WKSMission` is still open (`board_open == true`).
    pub fn armed_remaining_secs(&self, now_ms: u64) -> Option<u64> {
        match self {
            Self::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms,
            } => {
                let elapsed = now_ms.saturating_sub(*armed_at_ms);
                let rem_ms = COSMIC_MISSION_BOARD_ARM_TTL_MS.saturating_sub(elapsed);
                Some(rem_ms.div_ceil(1_000))
            }
            _ => None,
        }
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

/// Automatic per-craft solver directive produced by [`CosmicMissionMachine::craft_directive`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CosmicCraftDirective {
    /// `true` iff experimental mission mode is actively governing this craft (`State::Active`).
    /// When `false`, the caller MUST pass `duty_action_reserve_penalty = 0.0` and
    /// `target_quality_override = None` (100% original single-craft behavior).
    pub active: bool,
    /// Whether the Cosmic duty action may be used on this craft at all.
    pub allow_duty_action: bool,
    /// Non-negative reserve penalty fed to `ExpertSolverConfig::duty_action_reserve_penalty`.
    /// `0.0` = spend freely; `> 0.0` = save for future crafts unless this craft genuinely needs rescue.
    pub duty_reserve_penalty: f32,
    /// Optional reduced quality goal for makeup crafts (e.g. `DualBoxGold1000` Craft #2).
    pub target_quality_override: Option<u32>,
    /// Optional manual speed preference override (used only for `Mastery3Stage` Stage 3 final rush).
    pub speed_pref_override: Option<f32>,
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
            allow_duty_action: true,
            duty_reserve_penalty: 0.0,
            target_quality_override: None,
            speed_pref_override: None,
            decision_badge_cn: String::new(),
            detail_cn: String::new(),
        }
    }
}

/// Input events fed into [`CosmicMissionMachine::handle_input`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CosmicMissionInput {
    /// 2-frame debounced `WKSMission` (mission board) is confirmed open.
    /// Immediately enters `ArmedFromMissionBoard { board_open: true, armed_at_ms: now_ms }`
    /// from `Idle`, `ArmedFromMissionBoard`, `FallbackSingleCraft`, or `Completed` (clearing
    /// any stale banner with no TTL expiry while open), while leaving `Active` untouched.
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
    /// Periodic wall-clock tick to expire armed TTL or long idle sessions.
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

    fn is_armed_valid(&self, now_ms: u64) -> bool {
        match self.state {
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: true, ..
            } => true,
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms,
            } => now_ms.saturating_sub(armed_at_ms) <= COSMIC_MISSION_BOARD_ARM_TTL_MS,
            _ => false,
        }
    }

    fn expire_stale_state(&mut self, now_ms: u64) {
        match &self.state {
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms,
            } if now_ms.saturating_sub(*armed_at_ms) > COSMIC_MISSION_BOARD_ARM_TTL_MS => {
                self.state = CosmicMissionState::Idle;
            }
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
        let armed = self.is_armed_valid(now_ms);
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

        let armed = self.is_armed_valid(now_ms);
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

    /// Compute the automatic per-craft solver directive for `(recipe_id, max_quality)` at `now_ms`.
    ///
    /// Strictly returns [`CosmicCraftDirective::inactive`] whenever `self.state` is not `Active`.
    pub fn craft_directive(
        &self,
        recipe_id: u32,
        max_quality: u32,
        now_ms: u64,
    ) -> CosmicCraftDirective {
        let CosmicMissionState::Active(ref m) = self.state else {
            return CosmicCraftDirective::inactive();
        };

        let entry_opt = m
            .recipe_progress(recipe_id)
            .map(CosmicRecipeProgress::to_recipe_entry);
        let cur_role = entry_opt
            .as_ref()
            .map_or(CosmicRecipeRole::Repeatable, |e| e.role);
        let has_duty = m.duty_action_kind.is_some();
        let charges_left = m.duty_charges_left;
        let future_needing = m.future_crafts_needing_charge(recipe_id, now_ms);

        // 1. Dynamic target quality override for makeup crafts (DualBoxGold1000 Craft #2,
        //    SpareRetryChain 2nd-round Final, SpareSingleOrMulti makeup).
        let mut target_quality_override: Option<u32> = None;
        let mut speed_pref_override: Option<f32> = None;

        if let Some(ref entry) = entry_opt
            && max_quality > 0
            && m.gold_score > 0
            && m.estimated_score > 0
            && m.estimated_score < m.gold_score
            && m.archetype != CosmicMissionArchetype::Mastery3Stage
        {
            let is_makeup_craft = match m.archetype {
                CosmicMissionArchetype::DualBoxGold1000 => true,
                CosmicMissionArchetype::SpareRetryChain => cur_role == CosmicRecipeRole::Final,
                CosmicMissionArchetype::SpareSingleOrMulti => {
                    m.remaining_deliverables_needed() <= 1
                }
                _ => false,
            };
            if is_makeup_craft {
                let gap = m.gold_score.saturating_sub(m.estimated_score);
                if let Some(raw_q) =
                    min_quality_for_target_score(max_quality, entry, m.stage_multiplier_pct, gap)
                {
                    let safe_q = if entry.is_collectable && raw_q > 0 {
                        // Add conservative +3% margin to guard against minor collectable segment
                        // curve uncertainty until all Tooltip breakpoints are sampled in-game.
                        let margin = (u64::from(max_quality)
                            * u64::from(COSMIC_COLLECTABLE_TARGET_SAFETY_MARGIN_PCT))
                        .div_ceil(100) as u32;
                        raw_q.saturating_add(margin).min(max_quality)
                    } else {
                        raw_q.min(max_quality)
                    };
                    if safe_q < max_quality {
                        target_quality_override = Some(safe_q);
                    }
                }
            }
        }

        // 2. Duty action scheduling (`allow_duty_action`, `duty_reserve_penalty`) & badge copy.
        let mut allow_duty_action = has_duty && charges_left > 0;
        let mut duty_reserve_penalty = 0.0f32;
        let decision_badge_cn: String;
        let detail_cn: String;

        if m.archetype == CosmicMissionArchetype::Mastery3Stage {
            if m.stage_idx < 2 {
                // Stage 1 / Stage 2 gate: zero reserve penalty — spend freely to guarantee
                // 100% gate clear and immediately claim time/charge refunds + 1.5x/2.0x multiplier.
                duty_reserve_penalty = 0.0;
                decision_badge_cn = format!("阶段{}门禁 · 冲满品", m.stage_idx + 1);
                detail_cn = format!(
                    "当前处于超难第 {} 阶段（{:.1}×），放开任务技能优先一发过段拿时间与次数返还",
                    m.stage_idx + 1,
                    f32::from(m.stage_multiplier_pct) / 100.0
                );
            } else {
                // Stage 3 (`2.0x` unbounded): allocate charges dynamically by rough remaining time.
                let rem_secs = m.rough_remaining_secs(now_ms).unwrap_or(180);
                if rem_secs <= 50 {
                    duty_reserve_penalty = 0.0;
                    speed_pref_override = Some(0.85);
                    decision_badge_cn = "尾炉提速 · 收尾".to_string();
                    detail_cn =
                        format!("本地估算剩余约 {rem_secs}s，放开技能并切入提速收尾避免超时作废");
                } else if !allow_duty_action {
                    decision_badge_cn = "2.0× · 无余量".to_string();
                    detail_cn = "任务技能次数已用尽，按常规最优继续刷分".to_string();
                } else if charges_left > future_needing {
                    duty_reserve_penalty = 0.0;
                    decision_badge_cn = "2.0× · 放开".to_string();
                    detail_cn = format!(
                        "本地估算剩余约 {rem_secs}s（约 {} 炉），技能余量充裕（余 {charges_left}）",
                        usize::from(future_needing) + 1
                    );
                } else {
                    let scarcity = f32::from(future_needing) / f32::from(charges_left.max(1));
                    duty_reserve_penalty = (0.06 * scarcity).clamp(0.05, 0.18);
                    decision_badge_cn = "2.0× · 留备".to_string();
                    detail_cn = format!(
                        "本地估算剩余约 {rem_secs}s（约 {} 炉），余 {charges_left} 次技能，保留代价 {:.2}（顺手省、危急救）",
                        usize::from(future_needing) + 1,
                        duty_reserve_penalty
                    );
                }
            }
        } else if let Some(tq) = target_quality_override {
            let pct = if max_quality > 0 {
                ((u64::from(tq) * 100) / u64::from(max_quality)) as u32
            } else {
                0
            };
            // On low-bar makeup crafts (`<= 65%` target quality), save or forbid duty action if
            // more crates remain, or apply high reserve penalty so we don't waste it needlessly.
            if allow_duty_action && pct <= 65 && future_needing > 0 {
                allow_duty_action = false;
            } else if allow_duty_action && pct <= 65 {
                // Even on the last crate, a light penalty keeps the solver from clicking SSH on a
                // trivial 55%-60% makeup craft unless durability/CP genuinely needs rescue.
                duty_reserve_penalty = 0.12;
            }
            decision_badge_cn = if tq == 0 {
                "补分 · 完工即金".to_string()
            } else {
                format!("补分目标 {pct}%")
            };
            detail_cn = format!(
                "距金星还差 {} 分，已将本炉目标品质调整为 {tq}/{max_quality}（含保守余量）",
                m.gold_score.saturating_sub(m.estimated_score)
            );
        } else if m.archetype == CosmicMissionArchetype::DualBoxGold1000 && m.estimated_score == 0 {
            duty_reserve_penalty = 0.0;
            decision_badge_cn = if allow_duty_action {
                "首炉冲金 · 放开".to_string()
            } else {
                "首炉冲金".to_string()
            };
            detail_cn =
                "双箱冲 1000 分任务：第 1 炉满品即可一发金星省掉第 2 炉，放开技能".to_string();
        } else if !has_duty {
            decision_badge_cn = if future_needing == 0 {
                "最后一炉".to_string()
            } else {
                "自动追踪中".to_string()
            };
            detail_cn = "当前任务无宇宙任务技能，按整场任务自动追踪评分与补给".to_string();
        } else if !allow_duty_action {
            decision_badge_cn = "技能已耗尽".to_string();
            detail_cn = "整场任务技能池余量为 0".to_string();
        } else if future_needing == 0 {
            duty_reserve_penalty = 0.0;
            decision_badge_cn = "最后一炉 · 放开".to_string();
            detail_cn = format!("本炉为最后关键炉，放开使用剩余 {charges_left} 次技能");
        } else if charges_left > future_needing {
            duty_reserve_penalty = 0.0;
            decision_badge_cn = "余量充裕 · 放开".to_string();
            detail_cn = format!(
                "剩余 {charges_left} 次技能多于后续 {future_needing} 炉需求，本炉不设保留代价"
            );
        } else {
            // Finite shared charges (`charges_left <= future_needing`): apply reserve penalty so
            // the solver automatically conserves on smooth crafts and rescues bad-RNG crafts!
            let scarcity = f32::from(future_needing) / f32::from(charges_left.max(1));
            duty_reserve_penalty = if cur_role == CosmicRecipeRole::Intermediate {
                (0.14 * scarcity.sqrt()).clamp(0.12, 0.22)
            } else {
                (0.08 * scarcity).clamp(0.06, 0.20)
            };
            decision_badge_cn = "自动调度 · 留备".to_string();
            detail_cn = format!(
                "后续尚需约 {future_needing} 炉共享余 {charges_left} 次技能，保留代价 {:.2}（顺手省、危急救）",
                duty_reserve_penalty
            );
        }

        CosmicCraftDirective {
            active: true,
            allow_duty_action,
            duty_reserve_penalty,
            target_quality_override,
            speed_pref_override,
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
