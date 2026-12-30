//! Pure-function Cosmic Exploration (CN 7.55) static mission domain types,
//! deterministic archetype classification, and exact single-craft scoring helpers.
//!
//! All formulas are decoupled from solver policy / UI and verified against CN 7.55
//! EXD tables (`WKSMissionUnit`, `WKSMissionToDo`, `WKSMissionToDoEvalutionItem`,
//! `WKSMissionToDoEvalutionRefin`, `WKSMissionToDoRecover`, `WKSItemInfo`,
//! `WKSMissionSupplyItem`, `WKSMissionRecipe`, `Recipe`, `Item`) and live gameplay
//! samples.

use craft_sim::{DoHJob, ExpertAction, ExpertRecipeSpec, ExpertState, ff14_hq_prob};
use serde::{Deserialize, Serialize};

use crate::recipe_db::{MATERIAL_MIRACLE_ACTION_ID, STELLAR_STEADY_HAND_ACTION_ID};

/// Cosmic Exploration crafting duty action kind (`宇宙稳手` / `奇迹之材`, mutually exclusive per recipe).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CosmicDutyActionKind {
    StellarSteadyHand,
    MaterialMiracle,
}

impl CosmicDutyActionKind {
    /// Official CN FFXIV skill name (`宇宙稳手` / `奇迹之材`).
    #[inline]
    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::StellarSteadyHand => "宇宙稳手",
            Self::MaterialMiracle => "奇迹之材",
        }
    }

    #[inline]
    pub const fn action(self) -> ExpertAction {
        match self {
            Self::StellarSteadyHand => ExpertAction::StellarSteadyHand,
            Self::MaterialMiracle => ExpertAction::MaterialMiracle,
        }
    }

    #[inline]
    pub const fn from_action(action: ExpertAction) -> Option<Self> {
        match action {
            ExpertAction::StellarSteadyHand => Some(Self::StellarSteadyHand),
            ExpertAction::MaterialMiracle => Some(Self::MaterialMiracle),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_action_id(action_id: u32) -> Option<Self> {
        match action_id {
            STELLAR_STEADY_HAND_ACTION_ID => Some(Self::StellarSteadyHand),
            MATERIAL_MIRACLE_ACTION_ID => Some(Self::MaterialMiracle),
            _ => None,
        }
    }

    /// Detect the active Cosmic duty action and its static max charges from an [`ExpertRecipeSpec`].
    #[inline]
    pub const fn from_spec(spec: &ExpertRecipeSpec) -> Option<(Self, u8)> {
        if spec.stellar_steady_hand_charges > 0 {
            Some((Self::StellarSteadyHand, spec.stellar_steady_hand_charges))
        } else if spec.material_miracle_charges > 0 {
            Some((Self::MaterialMiracle, spec.material_miracle_charges))
        } else {
            None
        }
    }
}

/// Remaining per-craft Cosmic duty-action budget (`本炉剩余`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DutyCraftBudget {
    Count(u8),
    Unlimited,
}

impl Default for DutyCraftBudget {
    #[inline]
    fn default() -> Self {
        Self::Count(0)
    }
}

impl DutyCraftBudget {
    #[inline]
    pub const fn allows_use(self) -> bool {
        !matches!(self, Self::Count(0))
    }

    #[inline]
    pub const fn consume_one(self) -> Self {
        self.consume_n(1)
    }

    #[inline]
    pub const fn consume_n(self, used: u8) -> Self {
        match self {
            Self::Count(n) => Self::Count(n.saturating_sub(used)),
            Self::Unlimited => Self::Unlimited,
        }
    }

    /// Clamp a finite `Count(n)` budget against a recipe/mission's static max charges
    /// (keeping `Unlimited` as `Unlimited`).
    #[inline]
    pub const fn clamp_to_recipe_max(self, max_charges: u8) -> Self {
        match self {
            Self::Count(n) => Self::Count(if n > max_charges { max_charges } else { n }),
            Self::Unlimited => Self::Unlimited,
        }
    }

    #[inline]
    pub const fn short_label_cn(self) -> &'static str {
        match self {
            Self::Count(0) => "0",
            Self::Count(1) => "1",
            Self::Count(2) => "2",
            Self::Count(3) => "3",
            Self::Count(4) => "4",
            Self::Count(_) => "4+",
            Self::Unlimited => "不限",
        }
    }

    /// Map budget into the 4-option mid-craft segmented selector (`0` / `1` / `2` / `不限`).
    #[inline]
    pub const fn selector_index(self) -> usize {
        match self {
            Self::Count(0) => 0,
            Self::Count(1) => 1,
            Self::Count(2) => 2,
            Self::Count(_) | Self::Unlimited => 3,
        }
    }

    #[inline]
    pub const fn from_selector_index(idx: usize) -> Self {
        match idx {
            0 => Self::Count(0),
            1 => Self::Count(1),
            2 => Self::Count(2),
            _ => Self::Unlimited,
        }
    }
}

/// Persistent per-craft strategy setting for Cosmic duty actions (`宇宙技能每炉上限`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CosmicDutyActionPerCraftLimit {
    /// Strictly single-craft missions resolve to `Unlimited`; multi-craft, chains,
    /// `todo_mode == 4`, 3-stage mastery, or unknown missions resolve to `Count(1)`.
    #[default]
    Auto,
    /// Do not use Cosmic duty actions in a craft (`0`).
    Zero,
    /// At most 1 use per craft (`1`).
    One,
    /// At most 2 uses per craft (`2`).
    Two,
    /// Unlimited uses per craft (`不限`).
    Unlimited,
}

impl CosmicDutyActionPerCraftLimit {
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::Zero,
        Self::One,
        Self::Two,
        Self::Unlimited,
    ];

    #[inline]
    pub const fn short_label_cn(self) -> &'static str {
        match self {
            Self::Auto => "自动",
            Self::Zero => "0 次",
            Self::One => "1 次",
            Self::Two => "2 次",
            Self::Unlimited => "不限",
        }
    }

    #[inline]
    pub const fn dropdown_label_cn(self) -> &'static str {
        match self {
            Self::Auto => "自动（单炉不限 / 多炉 1 次）",
            Self::Zero => "0 次（本炉不用）",
            Self::One => "1 次（每炉最多 1 次）",
            Self::Two => "2 次（每炉最多 2 次）",
            Self::Unlimited => "不限（不限制每炉次数）",
        }
    }

    #[inline]
    pub fn resolve(self, mission: Option<&CosmicMissionRecord>) -> DutyCraftBudget {
        match self {
            Self::Auto => match mission {
                Some(m) if m.is_strictly_single_craft() => DutyCraftBudget::Unlimited,
                _ => DutyCraftBudget::Count(1),
            },
            Self::Zero => DutyCraftBudget::Count(0),
            Self::One => DutyCraftBudget::Count(1),
            Self::Two => DutyCraftBudget::Count(2),
            Self::Unlimited => DutyCraftBudget::Unlimited,
        }
    }
}

/// Live per-craft Cosmic duty-action budget state (`本炉剩余`) plus binary `0/1` (`LitAs1`)
/// solver-boundary projection.
///
/// Tracks an anchor `(anchor_budget, anchor_uses)` updated on new craft initialization,
/// `Staging` setting changes, or explicit mid-craft manual overrides so real skill uses
/// decrement once and speculative zero-CP rollbacks restore cleanly without double-counting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CosmicDutyCraftState {
    pub action_kind: Option<CosmicDutyActionKind>,
    pub recipe_max_charges: u8,
    anchor_budget: DutyCraftBudget,
    anchor_uses: u8,
    pub current_craft_budget: DutyCraftBudget,
    pub used_this_craft: u8,
    pub manual_override: bool,
    pub manual_override_allows_while_exhausted: bool,
    pub action_contents_exhausted: bool,
}

impl CosmicDutyCraftState {
    /// Initialize per-craft budget cleanly for a newly started/identified recipe.
    pub fn for_spec(
        spec: &ExpertRecipeSpec,
        mission: Option<&CosmicMissionRecord>,
        limit: CosmicDutyActionPerCraftLimit,
    ) -> Self {
        let Some((kind, max_charges)) = CosmicDutyActionKind::from_spec(spec) else {
            return Self::default();
        };
        let budget = limit.resolve(mission).clamp_to_recipe_max(max_charges);
        Self {
            action_kind: Some(kind),
            recipe_max_charges: max_charges,
            anchor_budget: budget,
            anchor_uses: 0,
            current_craft_budget: budget,
            used_this_craft: 0,
            manual_override: false,
            manual_override_allows_while_exhausted: false,
            action_contents_exhausted: false,
        }
    }

    /// Re-sync `current_craft_budget` immediately when the user changes `per_craft_limit`
    /// while still in `Staging` (`step <= 1 && used_this_craft == 0 && !manual_override`).
    pub fn sync_per_craft_limit_in_staging(
        &mut self,
        mission: Option<&CosmicMissionRecord>,
        limit: CosmicDutyActionPerCraftLimit,
        current_step: u16,
    ) -> bool {
        if self.action_kind.is_none()
            || current_step > 1
            || self.used_this_craft > 0
            || self.manual_override
        {
            return false;
        }
        let next_budget = limit
            .resolve(mission)
            .clamp_to_recipe_max(self.recipe_max_charges);
        if self.current_craft_budget == next_budget && self.anchor_budget == next_budget {
            return false;
        }
        self.anchor_budget = next_budget;
        self.anchor_uses = 0;
        self.current_craft_budget = next_budget;
        true
    }

    /// Sync confirmed real in-craft uses from [`crate::ExpertStateTracker`].
    ///
    /// Monotonic uses decrement `current_craft_budget` once per real execution, while a
    /// speculative zero-CP rollback (`uses < self.used_this_craft`) cleanly restores the
    /// rolled-back decrement.
    pub fn sync_uses_this_craft(&mut self, uses: u8) -> bool {
        if self.action_kind.is_none() || self.used_this_craft == uses {
            return false;
        }
        self.used_this_craft = uses;
        if uses < self.anchor_uses {
            self.anchor_uses = uses;
        }
        let delta = uses.saturating_sub(self.anchor_uses);
        self.current_craft_budget = self.anchor_budget.consume_n(delta);
        true
    }

    /// Apply a user's manual mid-craft adjustment to `本炉剩余` for THIS craft only.
    ///
    /// Clamps finite `Count(n)` budgets to the physical remaining charges in this craft
    /// (`recipe_max_charges - used_this_craft`). If the user explicitly chooses a usable
    /// budget (`>= 1` or `Unlimited`) while `_ActionContents` is dimmed/exhausted and at
    /// least 1 physical charge remains, sets `manual_override_allows_while_exhausted = true`
    /// so a falsely occluded icon never fights the user during this craft.
    pub fn apply_manual_override(&mut self, budget: DutyCraftBudget) -> bool {
        if self.action_kind.is_none() {
            return false;
        }
        let physical_rem = self.physical_remaining_charges();
        let clamped_budget = budget.clamp_to_recipe_max(physical_rem);
        let allows_while_exhausted =
            self.action_contents_exhausted && clamped_budget.allows_use() && physical_rem > 0;
        let changed = self.current_craft_budget != clamped_budget
            || !self.manual_override
            || self.manual_override_allows_while_exhausted != allows_while_exhausted;
        self.anchor_budget = clamped_budget;
        self.anchor_uses = self.used_this_craft;
        self.current_craft_budget = clamped_budget;
        self.manual_override = true;
        self.manual_override_allows_while_exhausted = allows_while_exhausted;
        changed
    }

    /// Commit a 2-frame debounced `_ActionContents` `0.50×` dimming/bright state update.
    pub fn set_action_contents_exhausted(&mut self, exhausted: bool) -> bool {
        if self.action_kind.is_none() {
            return false;
        }
        if exhausted {
            if !self.action_contents_exhausted {
                self.action_contents_exhausted = true;
                return true;
            }
            false
        } else if self.action_contents_exhausted || self.manual_override_allows_while_exhausted {
            self.action_contents_exhausted = false;
            self.manual_override_allows_while_exhausted = false;
            true
        } else {
            false
        }
    }

    /// Physical upper bound on remaining duty-action charges in this craft
    /// (`recipe_max_charges.saturating_sub(used_this_craft)`).
    #[inline]
    pub const fn physical_remaining_charges(self) -> u8 {
        if self.action_kind.is_none() {
            return 0;
        }
        self.recipe_max_charges.saturating_sub(self.used_this_craft)
    }

    /// Binary `0/1` (`LitAs1`) effective usability fed to `ExpertOnlineSolver`.
    ///
    /// Hard-enforces the physical single-craft ceiling `used_this_craft < recipe_max_charges`
    /// (stage charge recovery only occurs after craft settlement, never mid-craft), preventing
    /// phantom usability under `Unlimited` or manual override when `_ActionContents` is occluded.
    #[inline]
    pub const fn effective_usable(self) -> bool {
        if self.action_kind.is_none()
            || self.recipe_max_charges == 0
            || self.used_this_craft >= self.recipe_max_charges
        {
            return false;
        }
        let budget_allows = self.current_craft_budget.allows_use();
        let game_allows =
            !self.action_contents_exhausted || self.manual_override_allows_while_exhausted;
        budget_allows && game_allows
    }

    /// Unified effective remaining usable charges for this craft (for Overlay / UI display):
    /// - Returns `0` whenever `!self.effective_usable()`;
    /// - For `DutyCraftBudget::Unlimited`, returns physical remaining `recipe_max_charges - used_this_craft`;
    /// - For `DutyCraftBudget::Count(n)`, returns `n.min(recipe_max_charges - used_this_craft)`.
    #[inline]
    pub const fn effective_remaining_budget(self) -> u8 {
        if !self.effective_usable() {
            return 0;
        }
        let physical_rem = self.physical_remaining_charges();
        match self.current_craft_budget {
            DutyCraftBudget::Unlimited => physical_rem,
            DutyCraftBudget::Count(n) => {
                if n < physical_rem {
                    n
                } else {
                    physical_rem
                }
            }
        }
    }

    /// Apply binary `0/1` (`LitAs1`) Cosmic duty-action charges at the solver-input boundary
    /// without mutating `ExpertStateTracker`'s internal legal-action tracking state.
    pub fn apply_lit_as_1_to_solver_state(self, mut state: ExpertState) -> ExpertState {
        let usable = u8::from(self.effective_usable());
        match self.action_kind {
            Some(CosmicDutyActionKind::StellarSteadyHand) => {
                state.steady_hand_charges = usable;
                state.material_miracle_charges = 0;
            }
            Some(CosmicDutyActionKind::MaterialMiracle) => {
                state.material_miracle_charges = usable;
                state.steady_hand_charges = 0;
            }
            None => {
                state.steady_hand_charges = 0;
                state.material_miracle_charges = 0;
            }
        }
        state
    }
}

/// Role of a crafting recipe inside a Cosmic Exploration mission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CosmicRecipeRole {
    /// Intermediate component consumed by a final recipe in the same mission (`eval_category == 3`).
    Intermediate = 0,
    /// Deliverable final product in a fixed-deliverable (`todo_mode == 3`) mission (`eval_category == 4`).
    Final = 1,
    /// Repeatable score-based product (`todo_mode == 4` or `todo_mode == 5` emergency).
    Repeatable = 2,
}

impl CosmicRecipeRole {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Intermediate),
            1 => Some(Self::Final),
            2 => Some(Self::Repeatable),
            _ => None,
        }
    }
}

/// One required deliverable item entry for fixed-deliverable (`todo_mode == 3`) missions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CosmicDeliverable {
    pub item_id: u32,
    pub required_qty: u8,
}

/// One stage definition for 3-stage mastery (`【超难】`) Cosmic missions (`ToDo[0..3]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CosmicMissionStage {
    /// Cumulative score target to clear this stage (`0` on the unbounded final Stage 3).
    pub target_score: u32,
    /// Stage score multiplier in percent (`100`, `150`, `200`).
    pub score_multiplier_pct: u16,
    /// Bonus seconds refunded upon clearing this stage (`WKSMissionToDoRecover.col[0]`).
    pub recover_time_secs: u16,
    /// Bonus duty-action charges refunded upon clearing this stage (`WKSMissionToDoRecover.col[1]`).
    pub recover_charges: u8,
}

/// Static metadata for one crafting recipe belonging to a Cosmic Exploration mission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CosmicMissionRecipeEntry {
    pub recipe_id: u32,
    pub role: CosmicRecipeRole,
    pub item_id: u32,
    pub amount_result: u8,
    pub can_be_hq: bool,
    pub is_collectable: bool,
    pub material_quality_factor: u8,
    pub required_quality: u32,
    /// `WKSItemInfo.col[2]` (`WKSItemSubCategory`): `3` = intermediate, `4` = final, `0` = none.
    pub eval_category: u8,
    /// `WKSMissionToDoEvalutionRefin` `[low, mid, high]` integer percent thresholds for collectables.
    pub refin_thresholds: Option<[u16; 3]>,
}

/// Static CN 7.55 Cosmic Exploration crafting mission metadata decoded from `WKSMissionUnit` and linked tables.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CosmicMissionRecord {
    pub mission_id: u16,
    pub name_cn: String,
    /// Official FFXIV `ClassJob` ID (`9..=16` = CRP..CUL; `17..=19` = MIN/BTN/FSH on dual-class missions).
    pub primary_job: u8,
    /// Official FFXIV `ClassJob` ID for dual-class missions (`9..=16`), or `0` if single-job.
    pub secondary_job: u8,
    /// Mission rank/tier (`1`=D, `2`=C, `3`=B, `4`=A-1, `5`=A-2【高难】, `6`=A-3【高难+/超难】).
    pub rank: u8,
    /// Time limit in seconds (`0` = no time limit).
    pub time_limit_secs: u16,
    pub is_emergency: bool,
    pub is_mastery_3stage: bool,
    pub is_level_synced: bool,
    /// Mission objective mode: `3` = fixed deliverables, `4` = score-based, `5` = emergency.
    pub todo_mode: u8,
    pub bronze_score: u32,
    pub silver_score: u32,
    pub gold_score: u32,
    pub supply_count: u16,
    /// Duty action ID (`0` = none, `46843` = Stellar Steady Hand, `41269` = Material Miracle).
    pub duty_action_id: u32,
    pub duty_action_charges: u8,
    /// Required deliverable items and counts (populated for `todo_mode == 3`).
    pub deliverables: Vec<CosmicDeliverable>,
    /// Stage definitions for 3-stage mastery missions (`ToDo[0..3]`).
    pub stages: Vec<CosmicMissionStage>,
    /// Crafting recipes linked to this mission.
    pub recipes: Vec<CosmicMissionRecipeEntry>,
}

/// Alias matching design/audit terminology for static Cosmic mission metadata.
pub type CosmicMissionMeta = CosmicMissionRecord;

impl CosmicMissionRecord {
    /// Classify this mission deterministically into its structural [`CosmicMissionArchetype`].
    pub fn archetype(&self) -> CosmicMissionArchetype {
        classify_mission_archetype(self)
    }

    /// Look up one linked [`CosmicMissionRecipeEntry`] by `recipe_id`.
    pub fn recipe_entry(&self, recipe_id: u32) -> Option<&CosmicMissionRecipeEntry> {
        self.recipes.iter().find(|r| r.recipe_id == recipe_id)
    }

    /// Total required deliverable count across all `deliverables` slots (for `todo_mode == 3`).
    pub fn total_deliverable_qty(&self) -> u16 {
        self.deliverables
            .iter()
            .map(|d| u16::from(d.required_qty))
            .sum()
    }

    /// Resolve the crafting [`DoHJob`] for this mission (checks `primary_job` first, then `secondary_job`).
    pub fn doh_job(&self) -> Option<DoHJob> {
        class_job_id_to_doh(self.primary_job).or_else(|| class_job_id_to_doh(self.secondary_job))
    }

    /// Whether this mission is a dual-class (DoL + DoH) mission.
    #[inline]
    pub const fn is_dual_class(&self) -> bool {
        self.secondary_job != 0
    }

    /// Whether this mission is strictly a single-craft mission (non-emergency, non-3-stage
    /// mastery, single-job, fixed-deliverable `todo_mode == 3`, exactly 1 total deliverable,
    /// `supply_count == 1`, single non-intermediate recipe).
    pub fn is_strictly_single_craft(&self) -> bool {
        !self.is_emergency
            && !self.is_mastery_3stage
            && self.stages.is_empty()
            && !self.is_dual_class()
            && self.todo_mode == 3
            && self.total_deliverable_qty() == 1
            && self.supply_count == 1
            && self.recipes.len() == 1
            && self
                .recipes
                .iter()
                .all(|r| r.role != CosmicRecipeRole::Intermediate)
    }
}

/// Convert an official FFXIV `ClassJob` ID (`9..=16`) into a [`DoHJob`].
#[inline]
pub const fn class_job_id_to_doh(class_job_id: u8) -> Option<DoHJob> {
    if class_job_id >= 9 && class_job_id <= 16 {
        DoHJob::from_job_index(class_job_id - 9)
    } else {
        None
    }
}

/// High-level structural archetype of a Cosmic Exploration crafting mission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CosmicMissionArchetype {
    /// 2-recipe sequential chain with zero spare supply (`supply_count == 1`, e.g. `U586`, `U1067`, `U45`).
    ZeroRetryChain,
    /// 2-recipe sequential chain with spare supply box(es) (`supply_count > required`, e.g. `U31`, `U1065`, `U1066`).
    SpareRetryChain,
    /// Score-based (`todo_mode == 4`) 2-box mission whose Gold threshold is `1000` (`U1060`, `U1390`, `U580`, `U582`, `U569`).
    DualBoxGold1000,
    /// Zero-spare multi-craft mission requiring every craft to max out for Gold (`U1392`, `U1523`, `U1527`, `U30`, `U1056`).
    FixedZeroSpareMulti,
    /// 3-stage `【超难】` mastery mission with `1.0x/1.5x/2.0x` multipliers & time/charge recovery (`U1395`, `U1396`, `U1397`).
    Mastery3Stage,
    /// Single- or multi-deliverable non-chain mission with spare supply box(es) (`U24`, `U25`, `U26`, `U28`, `U1061`).
    SpareSingleOrMulti,
    /// Dual-class (DoL + DoH) hybrid scoring mission (`U496..=U511`).
    DualClass,
    /// Emergency critical delivery mission (`todo_mode == 5` / `is_emergency == true`).
    Emergency,
    /// Fallback single-craft zero-spare mission (`deliv == 1 && supply <= 1`).
    StandardSingle,
}

/// Deterministically classify a [`CosmicMissionRecord`] into its [`CosmicMissionArchetype`].
pub fn classify_mission_archetype(mission: &CosmicMissionRecord) -> CosmicMissionArchetype {
    if mission.is_emergency || mission.todo_mode == 5 {
        return CosmicMissionArchetype::Emergency;
    }
    if mission.is_mastery_3stage || mission.stages.len() >= 3 {
        return CosmicMissionArchetype::Mastery3Stage;
    }
    if mission.secondary_job != 0 {
        return CosmicMissionArchetype::DualClass;
    }

    let has_intermediate = mission
        .recipes
        .iter()
        .any(|r| r.role == CosmicRecipeRole::Intermediate);
    let total_deliv = mission.total_deliverable_qty();

    if has_intermediate {
        return if mission.supply_count <= total_deliv.max(1) {
            CosmicMissionArchetype::ZeroRetryChain
        } else {
            CosmicMissionArchetype::SpareRetryChain
        };
    }

    if mission.todo_mode == 4 {
        if mission.supply_count == 2 && mission.gold_score == 1_000 {
            return CosmicMissionArchetype::DualBoxGold1000;
        }
        let max_single = mission
            .recipes
            .first()
            .map(max_single_craft_score)
            .unwrap_or(0);
        if mission.supply_count >= 2
            && max_single > 0
            && u32::from(mission.supply_count).saturating_mul(max_single) <= mission.gold_score
        {
            return CosmicMissionArchetype::FixedZeroSpareMulti;
        }
        if mission.supply_count > 1 {
            return CosmicMissionArchetype::SpareSingleOrMulti;
        }
        return CosmicMissionArchetype::StandardSingle;
    }

    // Fixed-deliverable non-chain (`todo_mode == 3`)
    if total_deliv >= 2 && mission.supply_count <= total_deliv {
        return CosmicMissionArchetype::FixedZeroSpareMulti;
    }
    if mission.supply_count > total_deliv.max(1) {
        return CosmicMissionArchetype::SpareSingleOrMulti;
    }
    CosmicMissionArchetype::StandardSingle
}

/// Apply a Cosmic stage score multiplier percentage (`100` = `1.0x`, `150` = `1.5x`, `200` = `2.0x`).
#[inline]
pub const fn apply_stage_multiplier(base_score: u32, multiplier_pct: u16) -> u32 {
    ((base_score as u64 * multiplier_pct as u64) / 100) as u32
}

/// Exact CN 7.55 single-craft base score for a Cosmic collectable given integer floor percent
/// `pct = (quality * 100) / max_quality` and `WKSMissionToDoEvalutionRefin` `[low, mid, high]`.
///
/// Verified against `ffxiv_dx11.exe` RE and live gameplay samples (`2287/2470 -> 840`, `2185/2470 -> 760`):
/// - `pct < low` => `0`
/// - `low <= pct < mid` => `100`
/// - `mid <= pct < high` => `300`
/// - `high <= pct <= 100` => `700 + (pct - high) * (300 / (100 - high))`
///   (exact integer steps `10`/`20`/`30` per `1%` for `high ∈ {70, 85, 90}`, reaching `1000` at `100%`).
#[inline]
pub const fn score_collectable_pct(pct: u32, refin: [u16; 3]) -> u32 {
    let low = refin[0] as u32;
    let mid = refin[1] as u32;
    let high = refin[2] as u32;
    let p = if pct > 100 { 100 } else { pct };
    if p < low {
        0
    } else if p < mid {
        100
    } else if p < high {
        300
    } else if high >= 100 {
        1_000
    } else {
        let span = 100 - high;
        // For all official CN 7.55 presets (high in {70, 85, 90}), `span` divides 300 exactly
        // (step = 10, 20, 30), so `(p - high) * (300 / span) == (p - high) * 300 / span`.
        700 + ((p - high) * 300) / span
    }
}

/// Exact CN 7.55 single-craft base score for a Cosmic collectable given raw `(quality, max_quality)`
/// and `WKSMissionToDoEvalutionRefin` `[low, mid, high]`.
#[inline]
pub const fn score_collectable(quality: u32, max_quality: u32, refin: [u16; 3]) -> u32 {
    if max_quality == 0 {
        return 0;
    }
    let q = if quality > max_quality {
        max_quality
    } else {
        quality
    };
    let pct = ((q as u64 * 100) / (max_quality as u64)) as u32;
    score_collectable_pct(pct, refin)
}

/// Exact CN 7.55 single-craft base score for a Normal HQ Cosmic recipe (`eval_category` 3 or 4).
///
/// - Final (`eval_category == 4`): `200` (NQ) / `800` (HQ)
/// - Intermediate (`eval_category == 3`): `80` (NQ) / `250` (HQ)
#[inline]
pub const fn score_normal_hq(eval_category: u8, is_hq: bool) -> u32 {
    match (eval_category, is_hq) {
        (4, true) => 800,
        (4, false) => 200,
        (3, true) => 250,
        (3, false) => 80,
        _ => 0,
    }
}

/// Exact CN 7.55 single-craft base score for a hard-gated `required_quality > 0` Cosmic recipe.
///
/// - Intermediate (`eval_category == 3`): `80` if `completed && quality >= required_quality` else `0`
/// - Final (`eval_category == 4`): `1000` if `completed && quality >= required_quality` else `0`
#[inline]
pub const fn score_required_quality(
    eval_category: u8,
    quality: u32,
    required_quality: u32,
    completed: bool,
) -> u32 {
    if !completed || required_quality == 0 || quality < required_quality {
        return 0;
    }
    match eval_category {
        3 => 80,
        4 => 1_000,
        _ => 0,
    }
}

/// Maximum achievable single-craft base score (at `100%` multiplier) for a [`CosmicMissionRecipeEntry`].
#[inline]
pub const fn max_single_craft_score(entry: &CosmicMissionRecipeEntry) -> u32 {
    if entry.eval_category == 0 {
        return 0;
    }
    if entry.is_collectable {
        if entry.refin_thresholds.is_some() {
            return 1_000;
        }
        return 0;
    }
    if entry.required_quality > 0 {
        return match entry.eval_category {
            3 => 80,
            4 => 1_000,
            _ => 0,
        };
    }
    if entry.can_be_hq {
        return score_normal_hq(entry.eval_category, true);
    }
    0
}

/// Exact realized single-craft base score (before stage multiplier) for any Cosmic recipe entry.
///
/// - `completed`: whether progress reached `max_progress` without failing.
/// - `is_hq`: realized HQ outcome (only consulted when `entry.can_be_hq && !entry.is_collectable && entry.required_quality == 0`).
pub const fn score_single_craft(
    entry: &CosmicMissionRecipeEntry,
    max_quality: u32,
    quality: u32,
    completed: bool,
    is_hq: bool,
) -> u32 {
    if !completed || entry.eval_category == 0 {
        return 0;
    }
    if entry.required_quality > 0 && quality < entry.required_quality {
        return 0;
    }
    if entry.is_collectable {
        return match entry.refin_thresholds {
            Some(refin) => score_collectable(quality, max_quality, refin),
            None => 0,
        };
    }
    if entry.required_quality > 0 {
        return score_required_quality(entry.eval_category, quality, entry.required_quality, true);
    }
    if entry.can_be_hq {
        return score_normal_hq(entry.eval_category, is_hq);
    }
    0
}

/// Exact realized single-craft score with stage multiplier applied (`score * multiplier_pct / 100`).
#[inline]
pub const fn score_single_craft_with_multiplier(
    entry: &CosmicMissionRecipeEntry,
    max_quality: u32,
    quality: u32,
    completed: bool,
    is_hq: bool,
    multiplier_pct: u16,
) -> u32 {
    let base = score_single_craft(entry, max_quality, quality, completed, is_hq);
    apply_stage_multiplier(base, multiplier_pct)
}

/// Expected single-craft score (before stage multiplier) given raw `(quality, max_quality)`:
/// - Deterministic for collectables and `required_quality > 0` recipes;
/// - Uses the exact FFXIV `ff14_hq_prob(quality, max_quality)` lookup for Normal HQ recipes.
pub fn expected_single_craft_score(
    entry: &CosmicMissionRecipeEntry,
    max_quality: u32,
    quality: u32,
    completed: bool,
) -> f64 {
    if !completed || entry.eval_category == 0 {
        return 0.0;
    }
    if entry.is_collectable || entry.required_quality > 0 {
        return f64::from(score_single_craft(entry, max_quality, quality, true, false));
    }
    if entry.can_be_hq {
        let p_hq = f64::from(ff14_hq_prob(quality, max_quality));
        let nq = f64::from(score_normal_hq(entry.eval_category, false));
        let hq = f64::from(score_normal_hq(entry.eval_category, true));
        return nq + p_hq * (hq - nq);
    }
    0.0
}

/// Compute the exact minimum raw quality `q ∈ [0, max_quality]` needed to deterministically achieve
/// `apply_stage_multiplier(base_score(q), multiplier_pct) >= target_score`.
///
/// Semantics by recipe kind:
/// - `target_score == 0`: returns `Some(0)`.
/// - Collectable (`is_collectable` + `refin_thresholds`): finds the minimum integer floor percent
///   `pct ∈ [0, 100]` meeting `target_score`, then returns `ceil(pct * max_quality / 100)` so that
///   `score(q) >= target_score` and (when `q > 0`) `score(q - 1) < target_score`.
/// - Hard-gate `required_quality > 0`: returns `Some(entry.required_quality)` if the fixed clear score
///   meets `target_score` and `required_quality <= max_quality`, else `None`.
/// - Normal HQ (`can_be_hq`): returns `Some(0)` if NQ already meets `target_score`, `Some(max_quality)`
///   if guaranteed HQ (`100%`) meets `target_score`, else `None`.
pub fn min_quality_for_target_score(
    max_quality: u32,
    entry: &CosmicMissionRecipeEntry,
    multiplier_pct: u16,
    target_score: u32,
) -> Option<u32> {
    if target_score == 0 {
        return Some(0);
    }
    if multiplier_pct == 0 || entry.eval_category == 0 {
        return None;
    }

    if entry.is_collectable {
        let refin = entry.refin_thresholds?;
        if max_quality == 0 {
            return None;
        }
        // Scan all candidate threshold/step percentages in ascending order for exact consistency
        // with `score_collectable_pct` + `apply_stage_multiplier`.
        let low = u32::from(refin[0]).min(100);
        let mid = u32::from(refin[1]).min(100);
        let high = u32::from(refin[2]).min(100);

        let mut min_pct: Option<u32> = None;
        for cand_pct in [low, mid] {
            if apply_stage_multiplier(score_collectable_pct(cand_pct, refin), multiplier_pct)
                >= target_score
            {
                min_pct = Some(cand_pct);
                break;
            }
        }
        if min_pct.is_none() {
            for cand_pct in high..=100 {
                if apply_stage_multiplier(score_collectable_pct(cand_pct, refin), multiplier_pct)
                    >= target_score
                {
                    min_pct = Some(cand_pct);
                    break;
                }
            }
        }
        let pct = min_pct?;
        // Exact minimum integer raw quality `q` with `(q * 100) / max_quality >= pct`:
        // `q = ceil(pct * max_quality / 100)`.
        let q = (u64::from(pct) * u64::from(max_quality)).div_ceil(100) as u32;
        let q = q.max(entry.required_quality);
        return (q <= max_quality).then_some(q);
    }

    if entry.required_quality > 0 {
        let clear_base = score_required_quality(
            entry.eval_category,
            entry.required_quality,
            entry.required_quality,
            true,
        );
        if apply_stage_multiplier(clear_base, multiplier_pct) >= target_score
            && entry.required_quality <= max_quality
        {
            return Some(entry.required_quality);
        }
        return None;
    }

    if entry.can_be_hq {
        let nq =
            apply_stage_multiplier(score_normal_hq(entry.eval_category, false), multiplier_pct);
        if nq >= target_score {
            return Some(0);
        }
        let hq = apply_stage_multiplier(score_normal_hq(entry.eval_category, true), multiplier_pct);
        if hq >= target_score {
            return Some(max_quality);
        }
        return None;
    }

    None
}
