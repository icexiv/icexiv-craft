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

/// Default single-craft Cosmic duty-action usage limit (`1`).
pub const COSMIC_DUTY_LIMIT_DEFAULT: u8 = 1;
/// Upper bound of the user-configurable single-craft Cosmic duty-action limit (`99`).
pub const COSMIC_DUTY_LIMIT_MAX: u8 = 99;

/// Internal snapshot used solely to distinguish a dimming-only exhaustion (`0.50×` icon)
/// from a confirmed `0/y` OCR reading, so recovering from a false dimming glitch never
/// deadlocks while genuine in-craft `x/y` readings remain strictly monotonic non-increasing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DimmedFallbackSnapshot {
    /// Dimmed before any `x/y` OCR anchor was established for this craft.
    Unanchored,
    /// Dimmed after `_ActionContents` `x/y` was already anchored at `prev_pool > 0`.
    FromAnchored(u8),
}

/// Live single-craft Cosmic duty-action limit & usage state plus binary `0/1` (`LitAs1`)
/// solver-boundary projection.
///
/// Semantics:
/// - Primary usage source combines the 2-frame debounced `_ActionContents` `x/y` numerator delta
///   with [`crate::ExpertStateTracker`]: `used_this_craft = start_x.saturating_sub(cur_x).max(tracker_used_this_craft)`
///   (monotonically non-increasing `cur_x`), so a missed `x/y` read after casting never lets a
///   per-craft limit be exceeded, while a 0-CP tracker false positive still rolls back cleanly
///   when `tracker_used_this_craft` reverts to `0`.
/// - Pure fallback when `_ActionContents` is occluded (`start_charges_observed.is_none()`):
///   `used_this_craft = tracker_used_this_craft` driven by [`crate::ExpertStateTracker`].
/// - `pool_remaining()` reflects live observed pool charges clamped to `start_x - used_this_craft`
///   when anchored (or fallback `recipe_max - used`), forced to `0` when `action_contents_exhausted` is true.
/// - `budget_remaining()` reflects the per-craft user cap (`per_craft_limit - used` when
///   `limit_enabled`, otherwise `recipe_max_charges - used`).
/// - `effective_remaining()` is strictly `budget_remaining().min(pool_remaining())`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CosmicDutyCraftState {
    pub action_kind: Option<CosmicDutyActionKind>,
    pub recipe_max_charges: u8,
    pub limit_enabled: bool,
    pub per_craft_limit: u8,
    /// First 2-frame confirmed `_ActionContents` numerator (`start_x`) anchored for this craft.
    /// Anchored to `Some(0)` if 2-frame dimming `Disabled` confirms exhaustion before any `x/y` read.
    pub start_charges_observed: Option<u8>,
    /// Latest 2-frame confirmed `_ActionContents` numerator (`cur_x`), strictly non-increasing
    /// within a single craft (`cur_x <= prev_observed`).
    pub observed_pool_remaining: Option<u8>,
    /// Latest 2-frame confirmed `_ActionContents` denominator (`max_y`), when observed.
    pub observed_pool_max: Option<u8>,
    /// In-craft use counter from [`crate::ExpertStateTracker`], used both when occluded
    /// (`start_charges_observed.is_none()`) and as a lower bound against stale `_ActionContents` `x/y` reads.
    pub tracker_used_this_craft: u8,
    /// Exposed read-only in-craft usage count (`max(start_x - cur_x, tracker_used_this_craft)` when anchored, else `tracker_used_this_craft`).
    pub used_this_craft: u8,
    /// True when 2-frame dimmed `Disabled` or 2-frame `observed_pool_remaining == Some(0)` is confirmed.
    pub action_contents_exhausted: bool,
    dimmed_snapshot: Option<DimmedFallbackSnapshot>,
}

impl Default for CosmicDutyCraftState {
    #[inline]
    fn default() -> Self {
        Self {
            action_kind: None,
            recipe_max_charges: 0,
            limit_enabled: true,
            per_craft_limit: COSMIC_DUTY_LIMIT_DEFAULT,
            start_charges_observed: None,
            observed_pool_remaining: None,
            observed_pool_max: None,
            tracker_used_this_craft: 0,
            used_this_craft: 0,
            action_contents_exhausted: false,
            dimmed_snapshot: None,
        }
    }
}

impl CosmicDutyCraftState {
    /// Initialize per-craft duty-action state cleanly for a newly started/identified recipe.
    pub fn for_spec(spec: &ExpertRecipeSpec, limit_enabled: bool, per_craft_limit: u8) -> Self {
        let clamped_limit = if per_craft_limit > COSMIC_DUTY_LIMIT_MAX {
            COSMIC_DUTY_LIMIT_MAX
        } else {
            per_craft_limit
        };
        let Some((kind, max_charges)) = CosmicDutyActionKind::from_spec(spec) else {
            return Self {
                action_kind: None,
                recipe_max_charges: 0,
                limit_enabled,
                per_craft_limit: clamped_limit,
                start_charges_observed: None,
                observed_pool_remaining: None,
                observed_pool_max: None,
                tracker_used_this_craft: 0,
                used_this_craft: 0,
                action_contents_exhausted: false,
                dimmed_snapshot: None,
            };
        };
        Self {
            action_kind: Some(kind),
            recipe_max_charges: max_charges,
            limit_enabled,
            per_craft_limit: clamped_limit,
            start_charges_observed: None,
            observed_pool_remaining: None,
            observed_pool_max: None,
            tracker_used_this_craft: 0,
            used_this_craft: 0,
            action_contents_exhausted: false,
            dimmed_snapshot: None,
        }
    }

    #[inline]
    fn recompute_used_this_craft(&mut self) {
        if self.action_kind.is_none() {
            self.used_this_craft = 0;
            return;
        }
        self.used_this_craft = match (self.start_charges_observed, self.observed_pool_remaining) {
            (Some(start), Some(cur)) => start.saturating_sub(cur).max(self.tracker_used_this_craft),
            _ => self.tracker_used_this_craft,
        };
    }

    /// Immediately apply updated user limit settings (`limit_enabled`, `per_craft_limit`)
    /// to the active craft (works at Step #1 as well as mid-craft).
    ///
    /// Returns `true` if this craft has a Cosmic duty action and either setting changed.
    pub fn sync_limit_config(&mut self, limit_enabled: bool, per_craft_limit: u8) -> bool {
        let clamped = if per_craft_limit > COSMIC_DUTY_LIMIT_MAX {
            COSMIC_DUTY_LIMIT_MAX
        } else {
            per_craft_limit
        };
        let changed = self.limit_enabled != limit_enabled || self.per_craft_limit != clamped;
        self.limit_enabled = limit_enabled;
        self.per_craft_limit = clamped;
        self.action_kind.is_some() && changed
    }

    /// Sync 2-frame confirmed `_ActionContents` `x/y` numerator (`cur_x`) into this craft.
    ///
    /// - On first anchor (`start_charges_observed.is_none()`): anchors `start_x = (cur_x + tracker_used).min(recipe_max_charges)`
    ///   so late anchoring after occlusion never causes `used_this_craft` to regress downward.
    /// - Once anchored: strictly monotonic non-increasing (`cur_x > prev_cur` is ignored).
    /// - `cur_x == 0` sets `action_contents_exhausted = true`.
    /// - Returns `true` if any externally observable state changed.
    pub fn sync_observed_pool_charges(&mut self, observed: u8) -> bool {
        self.sync_observed_pool_inner(observed, None)
    }

    /// Sync 2-frame confirmed `_ActionContents` `x/y` fraction (`cur_x`, `max_y`) into this craft.
    ///
    /// Behaves identically to [`Self::sync_observed_pool_charges`] for usage delta and solver
    /// gating while also recording the observed denominator `max_y` (when `> 0`) for UI display
    /// via [`Self::pool_display`].
    pub fn sync_observed_pool_fraction(&mut self, observed: u8, observed_max: u8) -> bool {
        let obs_max = if observed_max > 0 {
            Some(observed_max)
        } else {
            None
        };
        self.sync_observed_pool_inner(observed, obs_max)
    }

    fn sync_observed_pool_inner(&mut self, observed: u8, observed_max: Option<u8>) -> bool {
        if self.action_kind.is_none() {
            return false;
        }
        let clamp_max = match observed_max {
            Some(m) if m > self.recipe_max_charges => m,
            _ => self.recipe_max_charges,
        };
        let cur = if observed > clamp_max {
            clamp_max
        } else {
            observed
        };
        let prev_state = *self;

        // Recover cleanly if prior `0` came solely from a false dimming glitch (never from `0/y` OCR).
        match self.dimmed_snapshot {
            Some(DimmedFallbackSnapshot::Unanchored) if cur > 0 => {
                self.start_charges_observed = None;
                self.observed_pool_remaining = None;
                self.action_contents_exhausted = false;
                self.dimmed_snapshot = None;
            }
            Some(DimmedFallbackSnapshot::FromAnchored(prev_pool)) => {
                if cur > prev_pool {
                    return false;
                }
                if cur > 0 {
                    self.observed_pool_remaining = Some(prev_pool);
                    self.action_contents_exhausted = false;
                    self.dimmed_snapshot = None;
                } else {
                    // Confirmed `0/y` via OCR permanently replaces the dimming-only snapshot.
                    self.dimmed_snapshot = None;
                }
            }
            _ => {}
        }

        match (self.start_charges_observed, self.observed_pool_remaining) {
            (None, _) => {
                let start = cur
                    .saturating_add(self.tracker_used_this_craft)
                    .min(clamp_max);
                self.start_charges_observed = Some(start);
                self.observed_pool_remaining = Some(cur);
                if cur == 0 {
                    self.action_contents_exhausted = true;
                }
                self.dimmed_snapshot = None;
            }
            (Some(_), Some(prev_cur)) => {
                if cur > prev_cur {
                    return false;
                }
                self.observed_pool_remaining = Some(cur);
                if cur == 0 {
                    self.action_contents_exhausted = true;
                    self.dimmed_snapshot = None;
                }
            }
            (Some(_), None) => {
                self.observed_pool_remaining = Some(cur);
                if cur == 0 {
                    self.action_contents_exhausted = true;
                    self.dimmed_snapshot = None;
                }
            }
        }

        if let Some(m) = observed_max {
            self.observed_pool_max = Some(m);
        }

        self.recompute_used_this_craft();
        *self != prev_state
    }

    /// Sync in-craft uses from [`crate::ExpertStateTracker`].
    ///
    /// Always updates `tracker_used_this_craft` and recomputes `used_this_craft`
    /// (`max(start_x - cur_x, tracker_used_this_craft)` when anchored, else `tracker_used_this_craft`).
    pub fn sync_uses_this_craft(&mut self, uses: u8) -> bool {
        if self.action_kind.is_none() {
            return false;
        }
        let prev_used = self.used_this_craft;
        self.tracker_used_this_craft = uses;
        self.recompute_used_this_craft();
        self.used_this_craft != prev_used
    }

    /// Commit a 2-frame debounced `_ActionContents` `0.50×` dimming/bright state update.
    ///
    /// - When `exhausted == true`: marks `action_contents_exhausted = true`, syncs
    ///   `observed_pool_remaining = Some(0)` (and anchors `start_charges_observed` if unanchored).
    /// - When `exhausted == false`: only clears exhaustion if it originated from dimming alone
    ///   (never drifts upward after a genuine 2-frame `0/y` OCR reading).
    pub fn set_action_contents_exhausted(&mut self, exhausted: bool) -> bool {
        if self.action_kind.is_none() {
            return false;
        }
        let prev_state = *self;
        if exhausted {
            if !self.action_contents_exhausted {
                self.action_contents_exhausted = true;
                match (self.start_charges_observed, self.observed_pool_remaining) {
                    (None, _) => {
                        let start = self.tracker_used_this_craft.min(self.recipe_max_charges);
                        self.start_charges_observed = Some(start);
                        self.observed_pool_remaining = Some(0);
                        self.dimmed_snapshot = Some(DimmedFallbackSnapshot::Unanchored);
                    }
                    (Some(_), Some(0)) => {}
                    (Some(_), Some(prev_cur)) => {
                        self.observed_pool_remaining = Some(0);
                        self.dimmed_snapshot = Some(DimmedFallbackSnapshot::FromAnchored(prev_cur));
                    }
                    (Some(_), None) => {
                        self.observed_pool_remaining = Some(0);
                        self.dimmed_snapshot = Some(DimmedFallbackSnapshot::Unanchored);
                    }
                }
                self.recompute_used_this_craft();
            }
        } else if self.action_contents_exhausted {
            match self.dimmed_snapshot {
                Some(DimmedFallbackSnapshot::Unanchored) => {
                    self.action_contents_exhausted = false;
                    self.start_charges_observed = None;
                    self.observed_pool_remaining = None;
                    self.observed_pool_max = None;
                    self.dimmed_snapshot = None;
                    self.recompute_used_this_craft();
                }
                Some(DimmedFallbackSnapshot::FromAnchored(prev_cur)) => {
                    self.action_contents_exhausted = false;
                    self.observed_pool_remaining = Some(prev_cur);
                    self.dimmed_snapshot = None;
                    self.recompute_used_this_craft();
                }
                None => {}
            }
        }
        *self != prev_state
    }

    /// Real-time remaining charges in the in-game mission pool:
    /// - `0` when `action_kind.is_none()` or `action_contents_exhausted`;
    /// - `cur.min(start_x - used_this_craft).min(recipe_max_charges)` when anchored & observed,
    ///   so stale `x/y` readings never exceed `start_x - used_this_craft`;
    /// - Fallback `recipe_max_charges.saturating_sub(used_this_craft)` when occluded.
    #[inline]
    pub const fn pool_remaining(self) -> u8 {
        if self.action_kind.is_none() || self.action_contents_exhausted {
            return 0;
        }
        let upper_cap = match self.start_charges_observed {
            Some(start) => {
                let by_start = start.saturating_sub(self.used_this_craft);
                if by_start < self.recipe_max_charges {
                    by_start
                } else {
                    self.recipe_max_charges
                }
            }
            None => self.recipe_max_charges.saturating_sub(self.used_this_craft),
        };
        match self.observed_pool_remaining {
            Some(cur) => {
                if cur < upper_cap {
                    cur
                } else {
                    upper_cap
                }
            }
            None => upper_cap,
        }
    }

    /// Remaining single-craft user budget:
    /// - `0` when `action_kind.is_none()`;
    /// - `per_craft_limit.saturating_sub(used_this_craft)` when `limit_enabled`;
    /// - `recipe_max_charges.saturating_sub(used_this_craft)` when `!limit_enabled`.
    #[inline]
    pub const fn budget_remaining(self) -> u8 {
        if self.action_kind.is_none() {
            return 0;
        }
        let cap = if self.limit_enabled {
            self.per_craft_limit
        } else {
            self.recipe_max_charges
        };
        cap.saturating_sub(self.used_this_craft)
    }

    /// Effective per-craft usage cap:
    /// - When `limit_enabled == true`: `per_craft_limit.min(recipe_max_charges)`;
    /// - When `limit_enabled == false`: `recipe_max_charges` (physical hard ceiling).
    #[inline]
    pub const fn effective_limit(self) -> u8 {
        if self.action_kind.is_none() {
            return 0;
        }
        if self.limit_enabled {
            if self.per_craft_limit < self.recipe_max_charges {
                self.per_craft_limit
            } else {
                self.recipe_max_charges
            }
        } else {
            self.recipe_max_charges
        }
    }

    /// Read-only in-game pool charge pair `(observed_remaining, max_charges)` for UI skill pills:
    /// - Returns `(None, 0)` when this recipe has no Cosmic duty action.
    /// - `max` prefers the observed `_ActionContents` denominator (`observed_pool_max`), falling
    ///   back to `recipe_max_charges`.
    /// - `observed_remaining` is `Some(0)` when `action_contents_exhausted`,
    ///   `Some(cur.min(max).min(start_x - used_this_craft))` when `_ActionContents` has been
    ///   observed (never contradicting `used_this_craft`), or `None` when occluded/unread.
    #[inline]
    pub const fn pool_display(self) -> (Option<u8>, u8) {
        if self.action_kind.is_none() {
            return (None, 0);
        }
        let max = match self.observed_pool_max {
            Some(m) if m > 0 => m,
            _ => self.recipe_max_charges,
        };
        if self.action_contents_exhausted {
            return (Some(0), max);
        }
        match self.observed_pool_remaining {
            Some(cur) => {
                let mut clamped = if cur < max { cur } else { max };
                if let Some(start) = self.start_charges_observed {
                    let by_start = start.saturating_sub(self.used_this_craft);
                    if by_start < clamped {
                        clamped = by_start;
                    }
                }
                (Some(clamped), max)
            }
            None => (None, max),
        }
    }

    /// Unified effective remaining usable charges for this craft (`min(budget_remaining, pool_remaining)`).
    /// Used for Solver gating and Overlay slot availability.
    #[inline]
    pub const fn effective_remaining(self) -> u8 {
        let budget = self.budget_remaining();
        let pool = self.pool_remaining();
        if budget < pool { budget } else { pool }
    }

    /// Binary `0/1` (`LitAs1`) effective usability fed to `ExpertOnlineSolver`.
    #[inline]
    pub const fn effective_usable(self) -> bool {
        self.effective_remaining() > 0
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
