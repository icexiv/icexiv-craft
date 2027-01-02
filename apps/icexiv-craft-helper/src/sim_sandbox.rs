//! Pure-local interactive UI debugging sandbox (`--sim`).
//!
//! Drives the real `ExpertOnlineSolver` (`RL-PUCT` 1T 20ms + local `craft-rl-v1` weights when
//! present, graceful `HeuristicMcts` fallback otherwise), real `ExpertSim` physics + `CN 7.55`
//! orb transition model (`CalibratedOrbModel::cn_live_755` with 2-Turn Robust HMM), real
//! `Overlay` HUD pipeline, and an isolated in-memory SQLite `HistoryDb` — strictly zero writes
//! to user `config.json` / `history.db` and strictly zero telemetry network uploads.

use std::collections::HashSet;

use craft_rl::{
    CollectibleGoalMode, DualBoxDutyAction, DualBoxSolverPool, ExpertSolveOutput,
    ExpertSolverEngine, HybridDualBoxPool, HybridDutyAction, RlModelHandle, SpeedPreferenceMode,
};
use craft_session::{
    COSMIC_DUTY_LIMIT_DEFAULT, CosmicCraftDirective, CosmicCraftOutcome, CosmicDutyActionKind,
    CosmicDutyCraftState, CosmicMissionInput, CosmicMissionMachine, CosmicMissionUiSnapshot,
    RecipeDatabase, normal_750_recipe_preset, recipe_spec_from_id,
};
use craft_sim::{
    ActionOutcome, CraftCondition, CrafterProfile, DoHJob, ExpertAction, ExpertRecipeSpec,
    ExpertSim, ExpertState, STANDARD_CONDITIONS_FLAG, conditions_flag_for_rlvl,
    damaged_waterway_component_preset, evaluate_low_winrate_alert, terminal_winrate,
};
use ffprofile::PixelRect;
use telemetry::{
    HistoryDb, HistoryOutcome, HistoryStep, HistoryTopAction, NewHistorySession, RetentionPolicy,
    TelemetryGoalMode, TelemetrySolverMode, TelemetrySolverStrategy, current_platform_slug,
    encode_state_buffs_mask, unix_now_secs, unix_timestamp_ms,
};
use vision::{SynthesisWindowRois, ValuePair};

use crate::chart::ChartPoint;
use crate::icon_cache::resolve_recipe_icon_id;
use crate::state::{
    LiveCraftView, LiveTerminalOutcome, RecipeCategory, RecommendationView, build_chart_point,
    upsert_chart_point,
};

/// One-click interactive sandbox scene presets selectable via CLI (`--sim-scene`) or bottom bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimScene {
    #[default]
    Live,
    Idle,
    Complete,
    Broken,
    MissingHotbar,
    /// Experimental Cosmic mission scenario: U1060 dual-box 1000-score makeup craft (Craft #2).
    CosmicU1060,
    /// Experimental Cosmic mission scenario: U1067 2-craft chain sharing 1 Stellar Steady Hand.
    CosmicU1067,
    /// Experimental Cosmic mission scenario: U1396 3-stage mastery (`【超难】`, Stage 2 1.5x).
    CosmicU1396,
    /// Experimental Cosmic mission scenario: mid-craft join automatic fallback to single-craft mode.
    CosmicFallback,
}

impl SimScene {
    pub const ALL: [Self; 5] = [
        Self::Live,
        Self::Idle,
        Self::Complete,
        Self::Broken,
        Self::MissingHotbar,
    ];

    pub const COSMIC_MISSION_PRESETS: [Self; 4] = [
        Self::CosmicU1060,
        Self::CosmicU1067,
        Self::CosmicU1396,
        Self::CosmicFallback,
    ];

    pub const fn is_cosmic_mission_preset(self) -> bool {
        matches!(
            self,
            Self::CosmicU1060 | Self::CosmicU1067 | Self::CosmicU1396 | Self::CosmicFallback
        )
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Live => "制作中",
            Self::Idle => "待机",
            Self::Complete => "满品",
            Self::Broken => "炸炉",
            Self::MissingHotbar => "缺快捷键",
            Self::CosmicU1060 => "U1060 双箱补分",
            Self::CosmicU1067 => "U1067 双链留备",
            Self::CosmicU1396 => "U1396 超难3段",
            Self::CosmicFallback => "宇宙中途回退",
        }
    }

    pub fn from_cli(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "live" => Ok(Self::Live),
            "idle" => Ok(Self::Idle),
            "complete" => Ok(Self::Complete),
            "broken" => Ok(Self::Broken),
            "missing-hotbar" | "missing_hotbar" => Ok(Self::MissingHotbar),
            "cosmic-u1060" | "cosmic_u1060" => Ok(Self::CosmicU1060),
            "cosmic-u1067" | "cosmic_u1067" => Ok(Self::CosmicU1067),
            "cosmic-u1396" | "cosmic_u1396" => Ok(Self::CosmicU1396),
            "cosmic-fallback" | "cosmic_fallback" => Ok(Self::CosmicFallback),
            other => Err(format!(
                "无效的 --sim-scene 值: {other}（可选: live|idle|complete|broken|missing-hotbar|cosmic-u1060|cosmic-u1067|cosmic-u1396|cosmic-fallback）"
            )),
        }
    }
}

/// Supported new-craft recipe archetypes in the sandbox bottom bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimRecipeKind {
    /// 7.55 Lv100 5-star expert recipe (`损毁的水道部件`, rLvl 776, Flag=1523 2-Turn Robust HMM).
    ExpertWaterway,
    /// Lv100 normal 750 HQ recipe (70 durability, standard CN 7.55 4-orb Markov).
    Normal750,
    /// CN 7.55 Cosmic Exploration recipe with `宇宙稳手` (`U1392`, r37984, SSH x2).
    CosmicSteadyHand,
    /// CN 7.55 Cosmic Exploration recipe with `奇迹之材` (`U1397`, r38200, MM x4).
    #[allow(dead_code)]
    CosmicMaterialMiracle,
}

/// All 10 interactive orb conditions exposed in the sandbox dropdown (including observable `Robust` / 强韧).
pub const SIM_CONDITIONS: [CraftCondition; 10] = [
    CraftCondition::Normal,
    CraftCondition::Good,
    CraftCondition::Excellent,
    CraftCondition::Sturdy,
    CraftCondition::Robust,
    CraftCondition::Pliant,
    CraftCondition::Primed,
    CraftCondition::Centered,
    CraftCondition::Malleable,
    CraftCondition::GoodOmen,
];

/// Compact condition label used in the sandbox condition dropdown (verbatim CN 7.55 EXD text).
pub const fn sim_condition_label_cn(cond: CraftCondition) -> &'static str {
    cond.name_cn()
}

/// Result produced whenever the sandbox advances or updates, ready to project onto `AppState`.
pub struct SimFrameOutput {
    pub live: LiveCraftView,
    pub chart_points: Vec<ChartPoint>,
    pub terminal_to_record: Option<SimFinishedSession>,
}

/// Completed or broken sandbox craft session ready for insertion into the isolated sandbox SQLite DB.
pub struct SimFinishedSession {
    pub spec: ExpertRecipeSpec,
    pub outcome: HistoryOutcome,
    pub started_at: i64,
    pub ended_at: i64,
    pub steps: Vec<HistoryStep>,
    pub final_progress: u32,
    pub final_quality: u32,
    pub total_steps: u16,
}

/// Real local interactive simulator + `ExpertOnlineSolver` driver for `--sim` mode.
pub struct SimSandbox {
    pub scene: SimScene,
    pub recipe_kind: SimRecipeKind,
    pub spec: Option<ExpertRecipeSpec>,
    pub state: Option<ExpertState>,
    pub last_solve: Option<ExpertSolveOutput>,
    pub hidden_hotbar_actions: HashSet<ExpertAction>,
    pub collectible_goal_mode: CollectibleGoalMode,
    pub cosmic_duty_limit_enabled: bool,
    pub cosmic_duty_per_craft_limit: u8,
    pub experimental_cosmic_mission_mode: bool,
    pub cosmic_duty_state: CosmicDutyCraftState,
    pub cosmic_mission: CosmicMissionMachine,
    solver_pool: DualBoxSolverPool,
    hybrid_pool: HybridDualBoxPool,
    active_profile: CrafterProfile,
    chart_points: Vec<ChartPoint>,
    steps_history: Vec<HistoryStep>,
    started_at: i64,
    started_ms: u64,
    recorded_terminal: bool,
    rng_state: u64,
}

impl SimSandbox {
    pub fn new() -> Self {
        Self {
            scene: SimScene::Live,
            recipe_kind: SimRecipeKind::ExpertWaterway,
            spec: None,
            state: None,
            last_solve: None,
            hidden_hotbar_actions: HashSet::new(),
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_duty_state: CosmicDutyCraftState::default(),
            cosmic_mission: CosmicMissionMachine::new(),
            solver_pool: DualBoxSolverPool::new(0x7550_C4AF_71CE_2026),
            hybrid_pool: HybridDualBoxPool::new(),
            active_profile: CrafterProfile::default(),
            chart_points: Vec::new(),
            steps_history: Vec::new(),
            started_at: unix_now_secs(),
            started_ms: unix_timestamp_ms(),
            recorded_terminal: false,
            rng_state: 0x7550_C4AF_71CE_2026,
        }
    }

    pub fn can_step(&self) -> bool {
        match (&self.state, &self.spec) {
            (Some(st), Some(sp)) => !st.is_terminal(sp),
            _ => false,
        }
    }

    pub fn current_condition(&self) -> CraftCondition {
        self.state
            .map(|s| s.condition)
            .unwrap_or(CraftCondition::Normal)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn reset_solver_search_cache(&mut self) {
        let next_seed = self.next_u64();
        self.solver_pool.begin_craft(next_seed);
        self.hybrid_pool.reset_search_cache();
    }

    fn init_cosmic_duty_for_spec(&mut self, spec: &ExpertRecipeSpec) {
        self.cosmic_duty_state = CosmicDutyCraftState::for_spec(
            spec,
            self.cosmic_duty_limit_enabled,
            self.cosmic_duty_per_craft_limit,
        );
        if self.cosmic_duty_state.action_kind.is_some() {
            let max_charges = self.cosmic_duty_state.recipe_max_charges;
            let _ = self
                .cosmic_duty_state
                .sync_observed_pool_fraction(max_charges, max_charges);
        }
    }

    fn active_cosmic_directive(&self, spec: &ExpertRecipeSpec) -> CosmicCraftDirective {
        if !self.experimental_cosmic_mission_mode {
            return CosmicCraftDirective::inactive();
        }
        let Some(rid) = spec.recipe_id else {
            return CosmicCraftDirective::inactive();
        };
        self.cosmic_mission.craft_directive(rid, spec.max_quality)
    }

    pub fn finish_cosmic_mission(
        &mut self,
        profile: &CrafterProfile,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) -> SimFrameOutput {
        let db = RecipeDatabase::global();
        self.cosmic_mission.handle_input(
            CosmicMissionInput::ManualFinish {
                now_ms: unix_timestamp_ms(),
            },
            &db,
        );
        self.sync_config_and_resolve(profile, rl_model, speed_pref)
    }

    fn solve_state(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
        budget_ms: u64,
    ) -> ExpertSolveOutput {
        let directive = self.active_cosmic_directive(spec);
        let engine = ExpertSolverEngine::default_for_weights(rl_model.is_some());
        if directive.active {
            let mut eff_spec = spec.clone();
            if let Some(goal) = directive.quality_goal {
                goal.apply_to_spec(&mut eff_spec);
            }
            let goal_mode = if directive.quality_goal.is_some() {
                CollectibleGoalMode::MultiTier
            } else {
                self.collectible_goal_mode
            };
            let duty_action = match directive.duty_action {
                Some(CosmicDutyActionKind::StellarSteadyHand) => {
                    DualBoxDutyAction::StellarSteadyHand
                }
                Some(CosmicDutyActionKind::MaterialMiracle) => DualBoxDutyAction::MaterialMiracle,
                None => DualBoxDutyAction::None,
            };
            let duty_action_hybrid = match directive.duty_action {
                Some(CosmicDutyActionKind::StellarSteadyHand) => {
                    HybridDutyAction::StellarSteadyHand
                }
                Some(CosmicDutyActionKind::MaterialMiracle) => HybridDutyAction::MaterialMiracle,
                None => HybridDutyAction::None,
            };
            let live_pool = if self.cosmic_duty_state.action_kind.is_none()
                || self.cosmic_duty_state.action_contents_exhausted
            {
                0
            } else {
                self.cosmic_duty_state.pool_remaining()
            };
            let (eff_b_low, eff_b_high, eff_tau) =
                if let Some(stage_idx) = directive.mastery_stage_idx {
                    match rl_model.as_ref() {
                        Some(RlModelHandle::V2Hybrid(hybrid)) => {
                            self.hybrid_pool.refine_mastery3_bracket(
                                stage_idx,
                                directive.pool_charges_at_craft_start,
                                &eff_spec,
                                duty_action_hybrid,
                                hybrid,
                            )
                        }
                        Some(RlModelHandle::V1(v1)) => self.solver_pool.refine_mastery3_bracket(
                            stage_idx,
                            directive.pool_charges_at_craft_start,
                            &eff_spec,
                            duty_action,
                            Some(v1),
                        ),
                        None => self.solver_pool.refine_mastery3_bracket(
                            stage_idx,
                            directive.pool_charges_at_craft_start,
                            &eff_spec,
                            duty_action,
                            None,
                        ),
                    }
                } else {
                    (directive.b_low, directive.b_high, directive.dualbox_tau)
                };
            let (rem_low, rem_high) = directive.effective_step_bracket(
                Some((eff_b_low, eff_b_high)),
                self.cosmic_duty_state.used_this_craft,
                live_pool,
            );
            let chain_final_probs = if directive.use_chain_bellman
                && rem_low < rem_high
                && let Some(final_rid) = directive.chain_final_recipe_id
                && let Some(handle) = rl_model.as_ref()
                && let Some(final_spec) = recipe_spec_from_id(final_rid, &self.active_profile)
            {
                Some(match handle {
                    RlModelHandle::V1(net) => self.solver_pool.calibrate_chain_final_probs(
                        &final_spec,
                        duty_action,
                        directive.chain_final_is_normal_hq,
                        net,
                    ),
                    RlModelHandle::V2Hybrid(hybrid) => {
                        self.hybrid_pool.calibrate_chain_final_probs(
                            &final_spec,
                            duty_action_hybrid,
                            directive.chain_final_is_normal_hq,
                            hybrid,
                        )
                    }
                })
            } else {
                None
            };
            return match rl_model {
                Some(RlModelHandle::V2Hybrid(hybrid)) => {
                    self.hybrid_pool
                        .solve_dualbox_step(
                            state,
                            &eff_spec,
                            duty_action_hybrid,
                            rem_low,
                            rem_high,
                            eff_tau,
                            chain_final_probs,
                            hybrid.as_ref(),
                            budget_ms,
                            speed_pref,
                            goal_mode,
                            None,
                        )
                        .output
                }
                v1_or_none => {
                    let v1_eval = match v1_or_none {
                        Some(RlModelHandle::V1(v1)) => Some(v1),
                        _ => None,
                    };
                    self.solver_pool
                        .solve_dualbox_step(
                            state,
                            &eff_spec,
                            duty_action,
                            rem_low,
                            rem_high,
                            eff_tau,
                            chain_final_probs,
                            engine,
                            v1_eval,
                            budget_ms,
                            crate::runtime::DEFAULT_SOLVER_THREADS,
                            3,
                            speed_pref,
                            goal_mode,
                            None,
                        )
                        .output
                }
            };
        }

        let solver_state = if self.cosmic_duty_state.action_kind.is_some() {
            self.cosmic_duty_state
                .apply_lit_as_1_to_solver_state(*state)
        } else {
            *state
        };
        match rl_model {
            Some(RlModelHandle::V2Hybrid(hybrid)) => self.hybrid_pool.solve_single_step(
                hybrid.as_ref(),
                &solver_state,
                spec,
                budget_ms,
                speed_pref,
                self.collectible_goal_mode,
                None,
            ),
            v1_or_none => {
                let v1_eval = match v1_or_none {
                    Some(RlModelHandle::V1(v1)) => Some(v1),
                    _ => None,
                };
                self.solver_pool.solve_slot(
                    0,
                    engine,
                    v1_eval,
                    budget_ms,
                    crate::runtime::DEFAULT_SOLVER_THREADS,
                    3,
                    speed_pref,
                    self.collectible_goal_mode,
                    &solver_state,
                    spec,
                    None,
                )
            }
        }
    }

    fn step_sim_once(
        &mut self,
        state: &ExpertState,
        spec: &ExpertRecipeSpec,
        action: ExpertAction,
    ) -> Option<(ActionOutcome, CraftCondition)> {
        let succ_rate = ExpertSim::success_rate(state, action);
        let u_succ = self.next_f32();
        let succeeded = succ_rate >= 100 || (u_succ * 100.0) < f32::from(succ_rate);
        let u_cond = self.next_f32();
        let next_cond = spec
            .conditions
            .sample_next_for_action(state, action, u_cond);
        let outcome = ExpertSim::apply_step(state, spec, action, succeeded, next_cond)?;
        Some((outcome, next_cond))
    }

    /// Build a fresh recipe spec for the chosen sandbox recipe archetype.
    pub fn build_recipe_spec(
        kind: SimRecipeKind,
        job: DoHJob,
        profile: &CrafterProfile,
    ) -> ExpertRecipeSpec {
        match kind {
            SimRecipeKind::ExpertWaterway => damaged_waterway_component_preset(profile),
            SimRecipeKind::Normal750 => normal_750_recipe_preset(job, profile),
            SimRecipeKind::CosmicSteadyHand => {
                recipe_spec_from_id(37_984, profile).unwrap_or_else(|| {
                    let mut s = damaged_waterway_component_preset(profile);
                    s.recipe_id = Some(37_984);
                    s.stellar_steady_hand_charges = 2;
                    s
                })
            }
            SimRecipeKind::CosmicMaterialMiracle => recipe_spec_from_id(38_200, profile)
                .unwrap_or_else(|| {
                    let mut s = damaged_waterway_component_preset(profile);
                    s.recipe_id = Some(38_200);
                    s.material_miracle_charges = 4;
                    s
                }),
        }
    }

    /// Switch to one of the 5 built-in interactive scenes and return projected UI state.
    pub fn load_scene(
        &mut self,
        scene: SimScene,
        job: DoHJob,
        profile: &CrafterProfile,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) -> SimFrameOutput {
        self.active_profile = profile.clone();
        self.scene = scene;
        self.hidden_hotbar_actions.clear();
        self.recorded_terminal = false;
        self.reset_solver_search_cache();

        match scene {
            SimScene::Idle => {
                self.spec = None;
                self.state = None;
                self.last_solve = None;
                self.cosmic_duty_state = CosmicDutyCraftState::default();
                self.chart_points.clear();
                self.steps_history.clear();
                self.build_frame_output(profile, false)
            }
            SimScene::Live => {
                self.recipe_kind = SimRecipeKind::ExpertWaterway;
                self.rng_state = 0x7550_C0DE_0000_0101;
                let spec = Self::build_recipe_spec(SimRecipeKind::ExpertWaterway, job, profile);
                self.rollout_to_midgame(spec, 14, rl_model, speed_pref);
                self.build_frame_output(profile, false)
            }
            SimScene::MissingHotbar => {
                self.recipe_kind = SimRecipeKind::ExpertWaterway;
                self.rng_state = 0x7550_C0DE_0000_0101;
                let spec = Self::build_recipe_spec(SimRecipeKind::ExpertWaterway, job, profile);
                self.rollout_to_midgame(spec, 14, rl_model, speed_pref);
                if let Some(top1_act) = self
                    .last_solve
                    .as_ref()
                    .and_then(|o| o.recommendations.first())
                    .map(|r| r.action)
                {
                    self.hidden_hotbar_actions.insert(top1_act);
                }
                self.build_frame_output(profile, false)
            }
            SimScene::Complete => {
                self.recipe_kind = SimRecipeKind::ExpertWaterway;
                let rollout_profile = ensure_endgame_stats_for_complete_preset(profile);
                self.active_profile = rollout_profile.clone();
                let spec =
                    Self::build_recipe_spec(SimRecipeKind::ExpertWaterway, job, &rollout_profile);
                self.rollout_to_full_complete(spec, rl_model, speed_pref);
                self.build_frame_output(&rollout_profile, false)
            }
            SimScene::Broken => {
                self.recipe_kind = SimRecipeKind::ExpertWaterway;
                self.rng_state = 0x7550_DEAD_BEEF_0004;
                let spec = Self::build_recipe_spec(SimRecipeKind::ExpertWaterway, job, profile);
                self.rollout_to_broken(spec, rl_model, speed_pref);
                self.build_frame_output(profile, false)
            }
            SimScene::CosmicU1060 => {
                self.load_cosmic_mission_scene(SimScene::CosmicU1060, profile, rl_model, speed_pref)
            }
            SimScene::CosmicU1067 => {
                self.load_cosmic_mission_scene(SimScene::CosmicU1067, profile, rl_model, speed_pref)
            }
            SimScene::CosmicU1396 => {
                self.load_cosmic_mission_scene(SimScene::CosmicU1396, profile, rl_model, speed_pref)
            }
            SimScene::CosmicFallback => self.load_cosmic_mission_scene(
                SimScene::CosmicFallback,
                profile,
                rl_model,
                speed_pref,
            ),
        }
    }

    fn load_cosmic_mission_scene(
        &mut self,
        scene: SimScene,
        profile: &CrafterProfile,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) -> SimFrameOutput {
        self.experimental_cosmic_mission_mode = true;
        self.recipe_kind = SimRecipeKind::CosmicSteadyHand;
        self.cosmic_mission = CosmicMissionMachine::new();
        let db = RecipeDatabase::global();
        let now = unix_timestamp_ms();
        let rollout_profile = ensure_endgame_stats_for_complete_preset(profile);
        self.active_profile = rollout_profile.clone();

        // Pre-seed 1 completed Gold mission in session history so the left sidebar's collapsible
        // mission group + child craft records can be inspected immediately alongside the active run.
        if let Some(m1392) = db.cosmic_mission(1392)
            && let Some(r0) = m1392.recipes.first()
        {
            let max_q_seed = recipe_spec_from_id(r0.recipe_id, &rollout_profile)
                .map_or(21_100, |s| s.max_quality);
            let t0 = now.saturating_sub(420_000);
            self.cosmic_mission
                .handle_input(CosmicMissionInput::MissionBoardClosed { now_ms: t0 }, &db);
            self.cosmic_mission.handle_input(
                CosmicMissionInput::CraftOpened {
                    recipe_id: r0.recipe_id,
                    max_quality: max_q_seed,
                    is_opening_step1: true,
                    observed_duty_charges: Some(m1392.duty_action_charges),
                    now_ms: t0 + 2_000,
                },
                &db,
            );
            self.cosmic_mission.handle_input(
                CosmicMissionInput::CraftFinished {
                    recipe_id: r0.recipe_id,
                    outcome: CosmicCraftOutcome::Completed,
                    final_quality: max_q_seed,
                    max_quality: max_q_seed,
                    duty_uses: 1,
                    steps: 16,
                    duration_ms: 36_000,
                    observed_pool_remaining: Some(1),
                    session_id: Some("sim_seed_m1392_1".to_string()),
                    now_ms: t0 + 38_000,
                },
                &db,
            );
            self.cosmic_mission.handle_input(
                CosmicMissionInput::CraftOpened {
                    recipe_id: r0.recipe_id,
                    max_quality: max_q_seed,
                    is_opening_step1: true,
                    observed_duty_charges: Some(1),
                    now_ms: t0 + 42_000,
                },
                &db,
            );
            self.cosmic_mission.handle_input(
                CosmicMissionInput::CraftFinished {
                    recipe_id: r0.recipe_id,
                    outcome: CosmicCraftOutcome::Completed,
                    final_quality: max_q_seed,
                    max_quality: max_q_seed,
                    duty_uses: 1,
                    steps: 15,
                    duration_ms: 34_000,
                    observed_pool_remaining: Some(0),
                    session_id: Some("sim_seed_m1392_2".to_string()),
                    now_ms: t0 + 76_000,
                },
                &db,
            );
        }

        let target_rid = match scene {
            SimScene::CosmicU1060 => {
                // U1060: Craft #1 finished at 88% (760/1000) spending 1 SSH -> Craft #2 makeup (63%)
                let rid = db
                    .cosmic_mission(1060)
                    .and_then(|m| m.recipes.first())
                    .map_or(37_520, |r| r.recipe_id);
                let spec = recipe_spec_from_id(rid, &rollout_profile)
                    .unwrap_or_else(|| damaged_waterway_component_preset(&rollout_profile));
                let q88 = (spec.max_quality * 88) / 100 + 1;
                let t = now.saturating_sub(65_000);
                self.cosmic_mission
                    .handle_input(CosmicMissionInput::MissionBoardClosed { now_ms: t }, &db);
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftOpened {
                        recipe_id: rid,
                        max_quality: spec.max_quality,
                        is_opening_step1: true,
                        observed_duty_charges: Some(1),
                        now_ms: t + 2_000,
                    },
                    &db,
                );
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftFinished {
                        recipe_id: rid,
                        outcome: CosmicCraftOutcome::Completed,
                        final_quality: q88,
                        max_quality: spec.max_quality,
                        duty_uses: 1,
                        steps: 19,
                        duration_ms: 44_000,
                        observed_pool_remaining: Some(0),
                        session_id: Some("sim_u1060_1".to_string()),
                        now_ms: t + 46_000,
                    },
                    &db,
                );
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftOpened {
                        recipe_id: rid,
                        max_quality: spec.max_quality,
                        is_opening_step1: true,
                        observed_duty_charges: Some(0),
                        now_ms: now.saturating_sub(12_000),
                    },
                    &db,
                );
                rid
            }
            SimScene::CosmicU1067 => {
                // U1067: 2-craft ZeroRetryChain sharing 1 SSH -> currently on Craft #1 Intermediate (conserve!)
                let rid = db
                    .cosmic_mission(1067)
                    .and_then(|m| m.recipes.first())
                    .map_or(37_530, |r| r.recipe_id);
                let spec = recipe_spec_from_id(rid, &rollout_profile)
                    .unwrap_or_else(|| damaged_waterway_component_preset(&rollout_profile));
                let t = now.saturating_sub(25_000);
                self.cosmic_mission
                    .handle_input(CosmicMissionInput::MissionBoardClosed { now_ms: t }, &db);
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftOpened {
                        recipe_id: rid,
                        max_quality: spec.max_quality,
                        is_opening_step1: true,
                        observed_duty_charges: Some(1),
                        now_ms: t + 2_000,
                    },
                    &db,
                );
                rid
            }
            SimScene::CosmicU1396 => {
                // U1396: 3-stage Mastery3Stage -> Craft #1 cleared Stage 1 (+1000, +180s, +2 SSH) -> Stage 2 1.5x!
                let rid = db
                    .cosmic_mission(1396)
                    .and_then(|m| m.recipes.first())
                    .map_or(38_199, |r| r.recipe_id);
                let spec = recipe_spec_from_id(rid, &rollout_profile)
                    .unwrap_or_else(|| damaged_waterway_component_preset(&rollout_profile));
                let t = now.saturating_sub(80_000);
                self.cosmic_mission
                    .handle_input(CosmicMissionInput::MissionBoardClosed { now_ms: t }, &db);
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftOpened {
                        recipe_id: rid,
                        max_quality: spec.max_quality,
                        is_opening_step1: true,
                        observed_duty_charges: Some(4),
                        now_ms: t + 2_000,
                    },
                    &db,
                );
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftFinished {
                        recipe_id: rid,
                        outcome: CosmicCraftOutcome::Completed,
                        final_quality: spec.max_quality,
                        max_quality: spec.max_quality,
                        duty_uses: 2,
                        steps: 18,
                        duration_ms: 48_000,
                        observed_pool_remaining: Some(2),
                        session_id: Some("sim_u1396_1".to_string()),
                        now_ms: t + 50_000,
                    },
                    &db,
                );
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftOpened {
                        recipe_id: rid,
                        max_quality: spec.max_quality,
                        is_opening_step1: true,
                        observed_duty_charges: Some(4),
                        now_ms: now.saturating_sub(15_000),
                    },
                    &db,
                );
                rid
            }
            _ => {
                // CosmicFallback: mid-craft join on U1060 without armed start -> FallbackSingleCraft!
                let rid = db
                    .cosmic_mission(1060)
                    .and_then(|m| m.recipes.first())
                    .map_or(37_520, |r| r.recipe_id);
                let spec = recipe_spec_from_id(rid, &rollout_profile)
                    .unwrap_or_else(|| damaged_waterway_component_preset(&rollout_profile));
                self.cosmic_mission.handle_input(
                    CosmicMissionInput::CraftOpened {
                        recipe_id: rid,
                        max_quality: spec.max_quality,
                        is_opening_step1: false,
                        observed_duty_charges: Some(1),
                        now_ms: now.saturating_sub(10_000),
                    },
                    &db,
                );
                rid
            }
        };

        let spec = recipe_spec_from_id(target_rid, &rollout_profile)
            .unwrap_or_else(|| damaged_waterway_component_preset(&rollout_profile));
        self.rng_state = 0x7550_C053_0000_0042;
        self.rollout_to_midgame(spec, 6, rl_model, speed_pref);
        if scene == SimScene::CosmicU1060
            && let Some(ref sp) = self.spec
        {
            self.cosmic_duty_state = CosmicDutyCraftState::for_spec(
                sp,
                self.cosmic_duty_limit_enabled,
                self.cosmic_duty_per_craft_limit,
            );
            let max_charges = self.cosmic_duty_state.recipe_max_charges;
            let _ = self
                .cosmic_duty_state
                .sync_observed_pool_fraction(0, max_charges);
        }
        self.build_frame_output(&rollout_profile, false)
    }

    /// Start a brand-new craft at Step #1 for the chosen recipe kind (`ExpertWaterway` or `Normal750`).
    pub fn start_new_craft(
        &mut self,
        kind: SimRecipeKind,
        job: DoHJob,
        profile: &CrafterProfile,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) -> SimFrameOutput {
        self.active_profile = profile.clone();
        self.scene = SimScene::Live;
        self.recipe_kind = kind;
        self.hidden_hotbar_actions.clear();
        self.recorded_terminal = false;
        self.reset_solver_search_cache();
        self.started_at = unix_now_secs();
        self.started_ms = unix_timestamp_ms();
        self.chart_points.clear();
        self.steps_history.clear();

        let spec = Self::build_recipe_spec(kind, job, profile);
        self.init_cosmic_duty_for_spec(&spec);
        let state = ExpertState::initial(&spec);
        let budget = if rl_model.is_some() {
            crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS
        } else {
            120
        };
        let solved = self.solve_state(&state, &spec, rl_model, speed_pref, budget);
        self.push_step_telemetry(&state, &spec, Some(&solved), None, speed_pref);
        self.spec = Some(spec);
        self.state = Some(state);
        self.last_solve = Some(solved);
        self.build_frame_output(profile, false)
    }

    /// Advance one step using the current Hero Top-1 recommended action in the real simulator.
    pub fn step_recommended(
        &mut self,
        profile: &CrafterProfile,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) -> SimFrameOutput {
        let (Some(spec), Some(cur_state)) = (self.spec.clone(), self.state) else {
            return self.build_frame_output(profile, false);
        };
        if cur_state.is_terminal(&spec) {
            return self.build_frame_output(profile, false);
        }

        let action = self
            .last_solve
            .as_ref()
            .and_then(|o| o.recommendations.first().map(|r| r.action))
            .or_else(|| {
                let budget = if rl_model.is_some() {
                    crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS
                } else {
                    120
                };
                let out = self.solve_state(&cur_state, &spec, rl_model.clone(), speed_pref, budget);
                out.recommendations.first().map(|r| r.action)
            });
        let Some(action) = action else {
            return self.build_frame_output(profile, false);
        };

        let Some((outcome, _)) = self.step_sim_once(&cur_state, &spec, action) else {
            return self.build_frame_output(profile, false);
        };
        if let Some(used_kind) = CosmicDutyActionKind::from_action(action)
            && self.cosmic_duty_state.action_kind == Some(used_kind)
        {
            let next_uses = self.cosmic_duty_state.used_this_craft.saturating_add(1);
            let next_pool = self.cosmic_duty_state.pool_remaining().saturating_sub(1);
            let mut changed = self.cosmic_duty_state.sync_uses_this_craft(next_uses);
            if self.cosmic_duty_state.sync_observed_pool_charges(next_pool) {
                changed = true;
            }
            if changed {
                self.reset_solver_search_cache();
            }
        }
        let next_state = outcome.next_state;
        self.state = Some(next_state);

        if next_state.is_terminal(&spec) {
            self.last_solve = None;
            self.scene = if next_state.is_completed(&spec) {
                SimScene::Complete
            } else {
                SimScene::Broken
            };
            self.push_step_telemetry(&next_state, &spec, None, Some(action), speed_pref);
            let record_now = !self.recorded_terminal;
            self.recorded_terminal = true;
            self.build_frame_output(profile, record_now)
        } else {
            let budget = if rl_model.is_some() {
                crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS
            } else {
                120
            };
            let solved = self.solve_state(&next_state, &spec, rl_model, speed_pref, budget);
            self.push_step_telemetry(&next_state, &spec, Some(&solved), Some(action), speed_pref);
            self.last_solve = Some(solved);
            if self.scene == SimScene::MissingHotbar {
                self.hidden_hotbar_actions.clear();
                if let Some(top1_act) = self
                    .last_solve
                    .as_ref()
                    .and_then(|o| o.recommendations.first())
                    .map(|r| r.action)
                {
                    self.hidden_hotbar_actions.insert(top1_act);
                }
            }
            self.build_frame_output(profile, false)
        }
    }

    /// Immediately override the current turn's orb condition and re-solve in real time.
    pub fn set_condition(
        &mut self,
        cond: CraftCondition,
        profile: &CrafterProfile,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) -> SimFrameOutput {
        let (Some(spec), Some(mut state)) = (self.spec.clone(), self.state) else {
            return self.build_frame_output(profile, false);
        };
        state.condition = cond;
        self.state = Some(state);

        if state.is_terminal(&spec) {
            self.last_solve = None;
            self.update_latest_chart_and_history(&state, &spec, None, speed_pref);
        } else {
            let budget = if rl_model.is_some() {
                crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS
            } else {
                120
            };
            let solved = self.solve_state(&state, &spec, rl_model, speed_pref, budget);
            self.update_latest_chart_and_history(&state, &spec, Some(&solved), speed_pref);
            self.last_solve = Some(solved);
            if self.scene == SimScene::MissingHotbar {
                self.hidden_hotbar_actions.clear();
                if let Some(top1_act) = self
                    .last_solve
                    .as_ref()
                    .and_then(|o| o.recommendations.first())
                    .map(|r| r.action)
                {
                    self.hidden_hotbar_actions.insert(top1_act);
                }
            }
        }
        self.build_frame_output(profile, false)
    }

    /// Immediately sync crafter profile / strategy / model changes into active craft and re-solve.
    pub fn sync_config_and_resolve(
        &mut self,
        profile: &CrafterProfile,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) -> SimFrameOutput {
        let (Some(mut spec), Some(mut state)) = (self.spec.clone(), self.state) else {
            return self.build_frame_output(profile, false);
        };

        if self.cosmic_duty_state.sync_limit_config(
            self.cosmic_duty_limit_enabled,
            self.cosmic_duty_per_craft_limit,
        ) {
            self.reset_solver_search_cache();
        }

        let (_, _, cp) = profile.effective_stats();
        let (base_p, base_q) = craft_session::base_efficiency_for_rlvl(spec.recipe_level, profile);
        let was_specialist = spec.specialist;
        let is_specialist = profile.is_specialist();
        spec.base_progress = base_p;
        spec.base_quality = base_q;
        spec.job_level = profile.level.clamp(1, 100);
        spec.max_cp = cp;
        spec.specialist = is_specialist;
        spec.splendorous_good_bonus = profile.splendorous_good_bonus;
        spec.manipulation_unlocked = profile.manipulation;

        if state.cp > spec.max_cp {
            state.cp = spec.max_cp;
        }
        if !is_specialist {
            state.buffs.heart_and_soul_available = false;
            state.buffs.heart_and_soul_active = false;
            state.buffs.quick_innovation_available = false;
            state.buffs.careful_observation_charges = 0;
        } else if !was_specialist {
            state.buffs.heart_and_soul_available = spec.job_level >= 86;
            state.buffs.quick_innovation_available = spec.job_level >= 96;
            state.buffs.careful_observation_charges = if spec.job_level >= 55 { 3 } else { 0 };
        }

        self.spec = Some(spec.clone());
        self.state = Some(state);

        if state.is_terminal(&spec) {
            self.last_solve = None;
        } else {
            let budget = if rl_model.is_some() {
                crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS
            } else {
                120
            };
            let solved = self.solve_state(&state, &spec, rl_model, speed_pref, budget);
            self.update_latest_chart_and_history(&state, &spec, Some(&solved), speed_pref);
            self.last_solve = Some(solved);
            if self.scene == SimScene::MissingHotbar {
                self.hidden_hotbar_actions.clear();
                if let Some(top1_act) = self
                    .last_solve
                    .as_ref()
                    .and_then(|o| o.recommendations.first())
                    .map(|r| r.action)
                {
                    self.hidden_hotbar_actions.insert(top1_act);
                }
            }
        }
        self.build_frame_output(profile, false)
    }

    fn rollout_to_midgame(
        &mut self,
        spec: ExpertRecipeSpec,
        target_step: u16,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) {
        self.started_at = unix_now_secs();
        self.started_ms = unix_timestamp_ms();
        self.chart_points.clear();
        self.steps_history.clear();
        self.init_cosmic_duty_for_spec(&spec);

        let mut state = ExpertState::initial(&spec);
        let pre_budget = if rl_model.is_some() { 20 } else { 40 };

        for _ in 0..24 {
            if state.step >= target_step || state.is_terminal(&spec) {
                break;
            }
            let solved = self.solve_state(&state, &spec, rl_model.clone(), speed_pref, pre_budget);
            let Some(act) = solved.recommendations.first().map(|r| r.action) else {
                break;
            };
            if self.steps_history.is_empty() {
                self.push_step_telemetry(&state, &spec, Some(&solved), None, speed_pref);
            }
            let Some((outcome, _)) = self.step_sim_once(&state, &spec, act) else {
                break;
            };
            state = outcome.next_state;
            if state.is_terminal(&spec) {
                self.push_step_telemetry(&state, &spec, None, Some(act), speed_pref);
                break;
            }
            let next_solved =
                self.solve_state(&state, &spec, rl_model.clone(), speed_pref, pre_budget);
            self.push_step_telemetry(&state, &spec, Some(&next_solved), Some(act), speed_pref);
        }

        if state.is_terminal(&spec) {
            self.last_solve = None;
        } else {
            let final_budget = if rl_model.is_some() {
                crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS
            } else {
                120
            };
            let solved = self.solve_state(&state, &spec, rl_model, speed_pref, final_budget);
            self.update_latest_chart_and_history(&state, &spec, Some(&solved), speed_pref);
            self.last_solve = Some(solved);
        }
        self.spec = Some(spec);
        self.state = Some(state);
    }

    fn rollout_to_full_complete(
        &mut self,
        spec: ExpertRecipeSpec,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) {
        let seeds: [u64; 3] = [
            0x7550_C0DE_0000_0101,
            0x7550_C0DE_0000_0202,
            0x7550_C0DE_0000_0303,
        ];
        let pre_budget = if rl_model.is_some() { 25 } else { 55 };

        for seed in seeds {
            self.rng_state = seed;
            self.started_at = unix_now_secs();
            self.started_ms = unix_timestamp_ms();
            self.chart_points.clear();
            self.steps_history.clear();
            self.init_cosmic_duty_for_spec(&spec);

            let mut state = ExpertState::initial(&spec);
            let mut last_act: Option<ExpertAction> = None;

            for _ in 0..64 {
                if state.is_terminal(&spec) {
                    break;
                }
                let solved =
                    self.solve_state(&state, &spec, rl_model.clone(), speed_pref, pre_budget);
                self.push_step_telemetry(&state, &spec, Some(&solved), last_act, speed_pref);
                let Some(act) = solved.recommendations.first().map(|r| r.action) else {
                    break;
                };
                let Some((outcome, _)) = self.step_sim_once(&state, &spec, act) else {
                    break;
                };
                state = outcome.next_state;
                last_act = Some(act);
            }

            if state.is_completed(&spec)
                && terminal_winrate(&state, &spec).is_some_and(|w| w >= 0.999)
            {
                self.push_step_telemetry(&state, &spec, None, last_act, speed_pref);
                self.spec = Some(spec);
                self.state = Some(state);
                self.last_solve = None;
                return;
            }
        }

        // Guaranteed deterministic fallback (e.g. heuristic-only build without local RL weights):
        // synthesize a clean full-quality terminal state on the same spec via valid simulator state.
        let mut final_st = self.state.unwrap_or_else(|| ExpertState::initial(&spec));
        final_st.step = final_st.step.max(18);
        final_st.progress = spec.max_progress;
        final_st.quality = spec.max_quality;
        final_st.durability = final_st.durability.max(10);
        final_st.condition = CraftCondition::Normal;
        self.push_step_telemetry(
            &final_st,
            &spec,
            None,
            Some(ExpertAction::CarefulSynthesis),
            speed_pref,
        );
        self.spec = Some(spec);
        self.state = Some(final_st);
        self.last_solve = None;
    }

    fn rollout_to_broken(
        &mut self,
        spec: ExpertRecipeSpec,
        rl_model: Option<RlModelHandle>,
        speed_pref: SpeedPreferenceMode,
    ) {
        self.started_at = unix_now_secs();
        self.started_ms = unix_timestamp_ms();
        self.chart_points.clear();
        self.steps_history.clear();
        self.init_cosmic_duty_for_spec(&spec);

        let mut state = ExpertState::initial(&spec);
        let pre_budget = if rl_model.is_some() { 20 } else { 40 };
        let mut last_act: Option<ExpertAction> = None;

        // First advance ~6 realistic steps with real solver so the curve looks authentic.
        for _ in 0..8 {
            if state.step >= 7 || state.is_terminal(&spec) {
                break;
            }
            let solved = self.solve_state(&state, &spec, rl_model.clone(), speed_pref, pre_budget);
            self.push_step_telemetry(&state, &spec, Some(&solved), last_act, speed_pref);
            let Some(act) = solved.recommendations.first().map(|r| r.action) else {
                break;
            };
            let Some((outcome, _)) = self.step_sim_once(&state, &spec, act) else {
                break;
            };
            state = outcome.next_state;
            last_act = Some(act);
        }

        // Then intentionally burn remaining durability with legal quality touches without mending
        // until durability hits 0 while progress < max_progress (authentic broken craft).
        state.buffs.manipulation = 0;
        state.buffs.waste_not = 0;
        state.buffs.trained_perfection_active = false;
        let burn_candidates = [
            ExpertAction::PreparatoryTouch,
            ExpertAction::BasicTouch,
            ExpertAction::HastyTouch,
            ExpertAction::DaringTouch,
        ];
        for _ in 0..20 {
            if state.is_terminal(&spec) {
                break;
            }
            let act = burn_candidates
                .iter()
                .copied()
                .find(|&a| ExpertSim::is_legal(&state, &spec, a))
                .unwrap_or(ExpertAction::HastyTouch);
            if !ExpertSim::is_legal(&state, &spec, act) {
                break;
            }
            let Some((outcome, _)) = self.step_sim_once(&state, &spec, act) else {
                break;
            };
            state = outcome.next_state;
            last_act = Some(act);
            if !state.is_terminal(&spec) {
                let est_win = (f32::from(state.durability) / f32::from(spec.max_durability.max(1)))
                    .clamp(0.05, 0.70);
                let pt = build_chart_point(&state, &spec, Some(est_win), Some(act.name_cn()), None);
                upsert_chart_point(&mut self.chart_points, pt);
            }
        }

        if !state.is_broken(&spec) {
            state.durability = 0;
            state.progress = state.progress.min(spec.max_progress.saturating_sub(1500));
            state.step = state.step.max(10);
        }
        self.push_step_telemetry(&state, &spec, None, last_act, speed_pref);
        self.spec = Some(spec);
        self.state = Some(state);
        self.last_solve = None;
    }

    fn push_step_telemetry(
        &mut self,
        st: &ExpertState,
        spec: &ExpertRecipeSpec,
        solve_output: Option<&ExpertSolveOutput>,
        inferred_action: Option<ExpertAction>,
        speed_pref: SpeedPreferenceMode,
    ) {
        let top1_win = solve_output.and_then(|o| {
            o.recommendations
                .first()
                .map(|r| r.max_quality_prob)
                .or(Some(o.win_prob))
        });
        let top1_act = solve_output
            .and_then(|o| o.recommendations.first())
            .map(|r| r.name_cn.as_str());
        let fallback_win = self.chart_points.last().map(|p| p.winrate_pct);
        let pt = build_chart_point(st, spec, top1_win, top1_act, fallback_win);
        upsert_chart_point(&mut self.chart_points, pt);

        let hstep = build_history_step(
            (self.steps_history.len() + 1).min(u16::MAX as usize) as u16,
            st,
            spec,
            solve_output,
            inferred_action,
            st.is_terminal(spec),
            speed_pref,
            self.steps_history.len() as u32 * 2_200,
        );
        self.steps_history.push(hstep);
    }

    fn update_latest_chart_and_history(
        &mut self,
        st: &ExpertState,
        spec: &ExpertRecipeSpec,
        solve_output: Option<&ExpertSolveOutput>,
        speed_pref: SpeedPreferenceMode,
    ) {
        let inferred = self.steps_history.last().and_then(|h| h.inferred_action);
        self.push_step_telemetry(st, spec, solve_output, inferred, speed_pref);
    }

    fn build_frame_output(
        &self,
        profile: &CrafterProfile,
        record_terminal: bool,
    ) -> SimFrameOutput {
        let Some(ref spec) = self.spec else {
            let mut idle = LiveCraftView::idle("sim-sandbox", u32::from(profile.cp));
            idle.monitoring = true;
            idle.window_connected = true;
            idle.frame_size = Some((1920, 1080));
            idle.capture_ms = Some(0.4);
            idle.window_status_text =
                "SIM 沙盒 · 待机态（点击底栏「制作中 / 新炉」开始交互推演）".to_string();
            return SimFrameOutput {
                live: idle,
                chart_points: Vec::new(),
                terminal_to_record: None,
            };
        };

        let st = self.state.unwrap_or_else(|| ExpertState::initial(spec));
        let terminal_outcome = LiveTerminalOutcome::from_state(&st, spec);
        let is_cosmic_recipe = spec.stellar_steady_hand_charges > 0
            || spec.material_miracle_charges > 0
            || spec
                .recipe_id
                .and_then(|id| craft_session::RecipeDatabase::global().recipe(id))
                .is_some_and(|r| r.is_cosmic);
        let recipe_category = RecipeCategory::from_spec(spec, is_cosmic_recipe);

        let mut live = LiveCraftView {
            monitoring: true,
            window_connected: true,
            window_temporarily_hidden: false,
            window_status_text: "SIM 沙盒 · CN 7.55 球表 + SH-Det 实时模拟".to_string(),
            frame_size: Some((1920, 1080)),
            raw_frame_size: None,
            client_crop: None,
            buffer_to_game_scale: 1.0,
            capture_ms: Some(0.4),
            capture_backend_label: "sim-sandbox".to_string(),
            capture_degraded: None,
            session_phase: craft_session::SessionPhase::Crafting,
            is_crafting: true,
            recipe_identified: true,
            is_settling: false,
            settling_detail: None,
            terminal_outcome,
            in_deterministic_kill_zone: false,
            engine_badge: ExpertSolverEngine::default_for_weights(true)
                .short_badge()
                .to_string(),
            recipe_id: spec.recipe_id,
            item_icon_id: resolve_recipe_icon_id(spec.recipe_id, &spec.name_cn),
            recipe_name: spec.name_cn.clone(),
            recipe_category,
            cosmic_steady_hand_charges: st.steady_hand_charges,
            cosmic_steady_hand_max_charges: spec.stellar_steady_hand_charges,
            material_miracle_charges: st.material_miracle_charges,
            material_miracle_max_charges: spec.material_miracle_charges,
            cosmic_duty_state: self.cosmic_duty_state,
            cosmic_mission: if self.experimental_cosmic_mission_mode {
                let dir = self.active_cosmic_directive(spec);
                self.cosmic_mission.ui_snapshot(dir.active.then_some(dir))
            } else {
                CosmicMissionUiSnapshot::default()
            },
            cosmic_windows_debug: None,
            duty_action_layout_mode: ffprofile::DutyActionLayoutMode::Dual,
            step: st.step,
            condition: st.condition,
            progress: ValuePair {
                current: st.progress,
                max: spec.max_progress,
            },
            quality: ValuePair {
                current: st.quality,
                max: spec.max_quality,
            },
            target_quality: spec.target_quality.unwrap_or(spec.max_quality),
            durability: ValuePair {
                current: u32::from(st.durability),
                max: u32::from(spec.max_durability),
            },
            cp: ValuePair {
                current: u32::from(st.cp),
                max: u32::from(spec.max_cp),
            },
            active_buffs: st.active_buff_capsules(),
            splendorous_auto_detected: false,
            solve_elapsed_ms: 0.0,
            solve_elapsed_us: 0,
            simulations: 0,
            effective_speed_u: None,
            auto_stance_label: None,
            expected_remaining_steps: None,
            recommendations: Vec::new(),
            low_winrate_warning: None,
            last_error: None,
            synthesis_window_rect: None,
            synthesis_relocation_offset: (0.0, 0.0),
            synthesis_rois: SynthesisWindowRois::default(),
            character_panel_open: false,
            last_character_stats: None,
            last_observation: None,
        };

        if let Some(ref out) = self.last_solve {
            live.in_deterministic_kill_zone = out.in_deterministic_kill_zone;
            live.engine_badge = if out.auto_stance_label.contains("Hybrid") {
                "Hybrid-v2".to_string()
            } else {
                out.engine_used.short_badge().to_string()
            };
            live.solve_elapsed_us = out.elapsed_us;
            live.solve_elapsed_ms = if out.elapsed_us > 0 {
                out.elapsed_us as f32 / 1000.0
            } else {
                out.elapsed_ms as f32
            };
            live.simulations = out.simulations;
            live.effective_speed_u = Some(out.effective_speed_pref);
            live.auto_stance_label =
                (!out.auto_stance_label.is_empty()).then(|| out.auto_stance_label.clone());
            live.expected_remaining_steps = out.expected_remaining_steps;

            live.recommendations = out
                .recommendations
                .iter()
                .take(3)
                .map(|r| {
                    let missing = self.hidden_hotbar_actions.contains(&r.action);
                    let (kb, rect) = if missing {
                        (None, None)
                    } else {
                        sim_keybind_and_rect(r.action)
                    };
                    RecommendationView {
                        action: r.action,
                        name_cn: r.name_cn.clone(),
                        keybind: kb,
                        hotbar_slot_rect: rect,
                        missing_from_hotbar: missing,
                        reason_tag: r.strategy_tag.clone(),
                        win_prob: r.max_quality_prob,
                        expected_quality: r.expected_quality,
                        completion_prob: r.completion_prob,
                        visits: r.visits,
                        policy_prior: r.policy_prior,
                        delta_cp: r.delta_cp,
                        delta_durability: r.delta_durability,
                        expected_remaining_steps: r.expected_remaining_steps,
                    }
                })
                .collect();

            let top1_p_full = out
                .recommendations
                .first()
                .map(|r| r.max_quality_prob.max(out.win_prob))
                .unwrap_or(out.win_prob);
            let top1_comp = out
                .recommendations
                .first()
                .map(|r| r.completion_prob)
                .unwrap_or(out.predicted_completion_prob);
            live.low_winrate_warning = evaluate_low_winrate_alert(
                st.step,
                spec.max_quality > 0,
                out.in_deterministic_kill_zone,
                top1_p_full,
                top1_comp,
            )
            .map(|a| a.message);
        }

        let terminal_to_record = if record_terminal && st.is_terminal(spec) {
            let outcome = if st.is_completed(spec) {
                HistoryOutcome::Completed
            } else {
                HistoryOutcome::Broken
            };
            Some(SimFinishedSession {
                spec: spec.clone(),
                outcome,
                started_at: self.started_at,
                ended_at: unix_now_secs().max(self.started_at),
                steps: self.steps_history.clone(),
                final_progress: st.progress,
                final_quality: st.quality,
                total_steps: st.step,
            })
        } else {
            None
        };

        SimFrameOutput {
            live,
            chart_points: self.chart_points.clone(),
            terminal_to_record,
        }
    }
}

fn ensure_endgame_stats_for_complete_preset(profile: &CrafterProfile) -> CrafterProfile {
    let mut p = profile.clone();
    if p.level < 100 {
        p.level = 100;
    }
    if p.craftsmanship < 5634 {
        p.craftsmanship = 5634;
    }
    if p.control < 5629 {
        p.control = 5629;
    }
    if p.cp < 764 {
        p.cp = 764;
    }
    p.manipulation = true;
    p
}

#[allow(clippy::too_many_arguments)]
fn build_history_step(
    seq: u16,
    st: &ExpertState,
    spec: &ExpertRecipeSpec,
    solve_output: Option<&ExpertSolveOutput>,
    inferred_action: Option<ExpertAction>,
    is_terminal: bool,
    speed_pref: SpeedPreferenceMode,
    dt: u32,
) -> HistoryStep {
    let top3: Vec<HistoryTopAction> = solve_output
        .map(|o| {
            o.recommendations
                .iter()
                .take(3)
                .map(|r| HistoryTopAction {
                    action: r.action,
                    winrate: r.max_quality_prob,
                    expected_quality: r.expected_quality,
                    completion_prob: r.completion_prob,
                })
                .collect()
        })
        .unwrap_or_default();
    let winrate = terminal_winrate(st, spec)
        .or_else(|| top3.first().map(|r| r.winrate))
        .or_else(|| solve_output.map(|o| o.win_prob));
    let mode_str = match speed_pref {
        SpeedPreferenceMode::Auto => "auto".to_string(),
        SpeedPreferenceMode::Manual(_) => "manual".to_string(),
    };
    let eff_u = solve_output.map(|o| o.effective_speed_pref);
    let act = if is_terminal { None } else { inferred_action };
    let root_u = terminal_winrate(st, spec).or_else(|| solve_output.map(|o| o.win_prob));
    let root_est_steps = if is_terminal {
        Some(0.0)
    } else {
        solve_output.and_then(|o| {
            o.expected_remaining_steps.or_else(|| {
                o.recommendations
                    .first()
                    .and_then(|r| r.expected_remaining_steps)
            })
        })
    };
    let solve_ms = solve_output.map(|o| {
        if o.elapsed_us > 0 {
            (o.elapsed_us as f32) / 1000.0
        } else {
            o.elapsed_ms as f32
        }
    });
    let solve_sims = solve_output.map(|o| o.simulations.min(u64::from(u32::MAX)) as u32);
    HistoryStep {
        seq,
        step: st.step,
        dt,
        condition: st.condition,
        progress: st.progress,
        quality: st.quality,
        durability: st.durability,
        cp: st.cp,
        buffs_mask: encode_state_buffs_mask(st),
        physics_residual_ok: true,
        inferred_action: act,
        inferred_action_confidence: act.map(|_| telemetry::ActionConfidence::Exact),
        action_succeeded: act.map(|_| true),
        is_terminal,
        terminal_inferred: false,
        mode: Some(mode_str),
        speed_pref: eff_u,
        top3,
        winrate,
        root_u,
        root_est_steps,
        solve_ms,
        solve_sims,
    }
}

/// Realistic simulated FFXIV hotbar keybinds and 1080p slot rects for `--sim` mode.
pub fn sim_keybind_and_rect(action: ExpertAction) -> (Option<String>, Option<PixelRect>) {
    let (label, bar, slot): (&str, u8, u8) = match action {
        ExpertAction::MuscleMemory => ("1", 0, 0),
        ExpertAction::BasicSynthesis => ("2", 0, 1),
        ExpertAction::CarefulSynthesis => ("3", 0, 2),
        ExpertAction::Groundwork => ("4", 0, 3),
        ExpertAction::BasicTouch => ("5", 0, 4),
        ExpertAction::PrudentTouch => ("6", 0, 5),
        ExpertAction::HastyTouch | ExpertAction::DaringTouch => ("7", 0, 6),
        ExpertAction::PreciseTouch => ("8", 0, 7),
        ExpertAction::ByregotsBlessing => ("9", 0, 8),
        ExpertAction::TrainedFinesse => ("0", 0, 9),
        ExpertAction::Veneration => ("Q", 0, 10),
        ExpertAction::Innovation => ("E", 0, 11),
        ExpertAction::StandardTouch => ("Alt+1", 1, 0),
        ExpertAction::AdvancedTouch => ("Alt+2", 1, 1),
        ExpertAction::RefinedTouch => ("Alt+3", 1, 2),
        ExpertAction::DelicateSynthesis => ("Alt+4", 1, 3),
        ExpertAction::Observe => ("Alt+5", 1, 4),
        ExpertAction::PreparatoryTouch => ("HB2:6", 1, 5),
        ExpertAction::GreatStrides => ("R", 1, 6),
        ExpertAction::Manipulation => ("F", 1, 7),
        ExpertAction::TricksOfTheTrade => ("Alt+6", 1, 8),
        ExpertAction::Reflect => ("Shift+1", 1, 9),
        ExpertAction::RapidSynthesis => ("Shift+2", 1, 10),
        ExpertAction::IntensiveSynthesis => ("Shift+3", 1, 11),
        ExpertAction::WasteNot => ("Ctrl+1", 2, 0),
        ExpertAction::WasteNot2 => ("Ctrl+2", 2, 1),
        ExpertAction::MasterMend => ("Ctrl+3", 2, 2),
        ExpertAction::ImmaculateMend => ("Ctrl+4", 2, 3),
        ExpertAction::PrudentSynthesis => ("Shift+4", 2, 4),
        ExpertAction::TrainedPerfection => ("Shift+5", 2, 5),
        ExpertAction::HeartAndSoul => ("HB3:7", 2, 6),
        ExpertAction::CarefulObservation => ("HB3:8", 2, 7),
        ExpertAction::QuickInnovation => ("HB3:9", 2, 8),
        ExpertAction::StellarSteadyHand => return (Some("特殊1".to_string()), None),
        ExpertAction::FinalAppraisal => ("HB3:10", 2, 9),
        ExpertAction::TrainedEye => ("HB3:11", 2, 10),
        ExpertAction::MaterialMiracle => return (Some("特殊1".to_string()), None),
    };
    let rect = PixelRect {
        x: 684.0 + f32::from(slot) * 46.0,
        y: 982.0 - f32::from(bar) * 48.0,
        width: 42.0,
        height: 42.0,
    };
    (Some(label.to_string()), Some(rect))
}

/// Pre-populate the isolated sandbox in-memory SQLite `HistoryDb` with 4 realistic sessions
/// covering full quality (满品), non-max completion (完工), durability zero (炸炉), and expert (高难).
pub fn populate_sim_history_db(db: &HistoryDb) {
    let unlimited = RetentionPolicy {
        enabled: true,
        max_days: None,
        max_mb: None,
    };
    let now = unix_now_secs();
    let mk_session = |id: &str,
                      started_at: i64,
                      recipe_id: u32,
                      recipe_name: &str,
                      is_expert: bool,
                      is_collectable: bool,
                      rlvl: u16,
                      max_p: u32,
                      max_q: u32,
                      target_q: Option<u32>,
                      max_d: u16| NewHistorySession {
        id: id.to_string(),
        report_uuid: None,
        started_at,
        recipe_id: Some(recipe_id),
        recipe_name: recipe_name.to_string(),
        conditions_flag: conditions_flag_for_rlvl(rlvl).unwrap_or(STANDARD_CONDITIONS_FLAG),
        rlvl,
        is_expert,
        is_collectable,
        splendorous_175: false,
        cosmic_steady_hand_charges: 0,
        material_miracle_charges: 0,
        initial_quality: 0,
        max_progress: max_p,
        max_quality: max_q,
        target_quality: target_q,
        max_durability: max_d,
        goal_mode: if max_q == 0 {
            TelemetryGoalMode::PureCompletion
        } else if is_collectable {
            TelemetryGoalMode::MultiTier
        } else if is_expert || target_q.is_some() {
            TelemetryGoalMode::HardThreshold
        } else {
            TelemetryGoalMode::StandardHq
        },
        collectible_thresholds: {
            let tq = target_q.unwrap_or(max_q);
            [tq, tq, tq]
        },
        job_id: DoHJob::Wvr.class_job_id(),
        job_level: 100,
        craftsmanship: 5634,
        control: 5629,
        cp: 764,
        specialist: false,
        available_actions_mask: 0x3F_FFFF_FFFF,
        model_id: "craft-rl-v1".to_string(),
        model_abi: 1,
        model_sha256: "89c2706bff04".to_string(),
        engine: ExpertSolverEngine::default_for_weights(true)
            .short_badge()
            .to_string(),
        solver_mode: TelemetrySolverMode::RlPuct,
        solver_strategy: TelemetrySolverStrategy::Auto,
        speed_pref: 0.48,
        budget_ms: crate::runtime::DEFAULT_RL_SOLVER_BUDGET_MS as u32,
        solver_threads: crate::runtime::DEFAULT_SOLVER_THREADS as u8,
        cpu_isa: crate::state::current_telemetry_cpu_isa(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        platform: current_platform_slug(),
    };

    type Row = (u16, u32, u32, u16, u16, CraftCondition, ExpertAction, f32);
    let expert_full_curve: &[Row] = &[
        (
            1,
            0,
            0,
            60,
            764,
            CraftCondition::Normal,
            ExpertAction::MuscleMemory,
            0.86,
        ),
        (
            2,
            2700,
            0,
            50,
            758,
            CraftCondition::Malleable,
            ExpertAction::Veneration,
            0.88,
        ),
        (
            3,
            5850,
            0,
            40,
            740,
            CraftCondition::Normal,
            ExpertAction::RapidSynthesis,
            0.91,
        ),
        (
            4,
            6840,
            0,
            30,
            740,
            CraftCondition::Pliant,
            ExpertAction::Manipulation,
            0.90,
        ),
        (
            5,
            6840,
            0,
            30,
            692,
            CraftCondition::Normal,
            ExpertAction::WasteNot2,
            0.92,
        ),
        (
            6,
            6840,
            2600,
            30,
            622,
            CraftCondition::Good,
            ExpertAction::PreciseTouch,
            0.93,
        ),
        (
            7,
            6840,
            5600,
            25,
            604,
            CraftCondition::Normal,
            ExpertAction::Innovation,
            0.94,
        ),
        (
            8,
            6840,
            8900,
            30,
            586,
            CraftCondition::Sturdy,
            ExpertAction::PreparatoryTouch,
            0.95,
        ),
        (
            9,
            6840,
            12600,
            25,
            546,
            CraftCondition::Centered,
            ExpertAction::HastyTouch,
            0.94,
        ),
        (
            10,
            6840,
            15200,
            25,
            546,
            CraftCondition::Sturdy,
            ExpertAction::MasterMend,
            0.95,
        ),
        (
            11,
            6840,
            15200,
            55,
            458,
            CraftCondition::Good,
            ExpertAction::PreciseTouch,
            0.96,
        ),
        (
            12,
            6840,
            19800,
            50,
            440,
            CraftCondition::Primed,
            ExpertAction::Innovation,
            0.97,
        ),
        (
            13,
            6840,
            23200,
            40,
            422,
            CraftCondition::Normal,
            ExpertAction::PrudentTouch,
            0.96,
        ),
        (
            14,
            6840,
            26800,
            35,
            397,
            CraftCondition::Sturdy,
            ExpertAction::PreparatoryTouch,
            0.98,
        ),
        (
            15,
            6840,
            29400,
            30,
            357,
            CraftCondition::Normal,
            ExpertAction::GreatStrides,
            0.99,
        ),
        (
            16,
            6840,
            31520,
            25,
            301,
            CraftCondition::Good,
            ExpertAction::ByregotsBlessing,
            1.00,
        ),
        (
            17,
            9400,
            31520,
            20,
            283,
            CraftCondition::Normal,
            ExpertAction::Veneration,
            1.00,
        ),
        (
            18,
            11250,
            31520,
            10,
            265,
            CraftCondition::Normal,
            ExpertAction::CarefulSynthesis,
            1.00,
        ),
    ];

    let to_steps = |rows: &[Row]| -> Vec<HistoryStep> {
        rows.iter()
            .enumerate()
            .map(|(i, &(st, p, q, d, cp, cond, act, win))| HistoryStep {
                seq: (i + 1) as u16,
                step: st,
                dt: (i as u32) * 2_200,
                condition: cond,
                progress: p,
                quality: q,
                durability: d,
                cp,
                buffs_mask: 0,
                physics_residual_ok: true,
                inferred_action: Some(act),
                inferred_action_confidence: Some(telemetry::ActionConfidence::Exact),
                action_succeeded: Some(true),
                is_terminal: false,
                terminal_inferred: false,
                mode: Some("auto".to_string()),
                speed_pref: Some(0.48),
                top3: vec![HistoryTopAction {
                    action: act,
                    winrate: win,
                    expected_quality: q.max(31520),
                    completion_prob: 0.99,
                }],
                winrate: Some(win),
                root_u: Some(win),
                root_est_steps: None,
                solve_ms: Some(19.6),
                solve_sims: Some(2120),
            })
            .collect()
    };

    let full_steps = to_steps(expert_full_curve);

    // 1. 满品 (Full-quality normal 750 HQ completion with authentic multi-phase craft curve)
    let normal_750_curve: &[Row] = &[
        (
            1,
            0,
            0,
            70,
            764,
            CraftCondition::Normal,
            ExpertAction::MuscleMemory,
            0.94,
        ),
        (
            2,
            2550,
            0,
            60,
            758,
            CraftCondition::Normal,
            ExpertAction::Veneration,
            0.95,
        ),
        (
            3,
            5600,
            0,
            40,
            722,
            CraftCondition::Normal,
            ExpertAction::Groundwork,
            0.96,
        ),
        (
            4,
            5600,
            0,
            40,
            626,
            CraftCondition::Normal,
            ExpertAction::Manipulation,
            0.96,
        ),
        (
            5,
            5600,
            1850,
            45,
            608,
            CraftCondition::Normal,
            ExpertAction::Innovation,
            0.97,
        ),
        (
            6,
            5600,
            5200,
            30,
            568,
            CraftCondition::Good,
            ExpertAction::PreciseTouch,
            0.99,
        ),
        (
            7,
            5600,
            8450,
            25,
            528,
            CraftCondition::Normal,
            ExpertAction::PreparatoryTouch,
            0.98,
        ),
        (
            8,
            5600,
            11200,
            25,
            503,
            CraftCondition::Normal,
            ExpertAction::PrudentTouch,
            0.99,
        ),
        (
            9,
            5600,
            13400,
            20,
            471,
            CraftCondition::Normal,
            ExpertAction::GreatStrides,
            0.99,
        ),
        (
            10,
            5600,
            16500,
            15,
            415,
            CraftCondition::Good,
            ExpertAction::ByregotsBlessing,
            1.00,
        ),
        (
            11,
            6800,
            16500,
            15,
            408,
            CraftCondition::Normal,
            ExpertAction::CarefulSynthesis,
            1.00,
        ),
        (
            12,
            7500,
            16500,
            10,
            408,
            CraftCondition::Normal,
            ExpertAction::BasicSynthesis,
            1.00,
        ),
    ];
    let normal_steps = to_steps(normal_750_curve);
    let _ = db.insert_completed_session(
        &mk_session(
            "sim_seed_04",
            now - 720,
            38243,
            "强化菜刀用的握柄材料",
            false,
            false,
            770,
            7500,
            16500,
            None,
            70,
        ),
        HistoryOutcome::Completed,
        now - 690,
        &normal_steps,
        7500,
        16500,
        12,
        &unlimited,
    );

    // 2. 完工 (Completed non-max quality collectable with authentic matching curve)
    let collectable_partial_curve: &[Row] = &[
        (
            1,
            0,
            0,
            60,
            764,
            CraftCondition::Normal,
            ExpertAction::MuscleMemory,
            0.84,
        ),
        (
            2,
            2450,
            0,
            50,
            758,
            CraftCondition::Normal,
            ExpertAction::Veneration,
            0.83,
        ),
        (
            3,
            5400,
            0,
            40,
            740,
            CraftCondition::Sturdy,
            ExpertAction::Groundwork,
            0.85,
        ),
        (
            4,
            7850,
            0,
            30,
            722,
            CraftCondition::Normal,
            ExpertAction::Manipulation,
            0.82,
        ),
        (
            5,
            7850,
            2100,
            25,
            626,
            CraftCondition::Normal,
            ExpertAction::Innovation,
            0.80,
        ),
        (
            6,
            7850,
            4900,
            25,
            608,
            CraftCondition::Normal,
            ExpertAction::PreparatoryTouch,
            0.78,
        ),
        (
            7,
            7850,
            8200,
            20,
            568,
            CraftCondition::Poor,
            ExpertAction::PrudentTouch,
            0.71,
        ),
        (
            8,
            7850,
            10400,
            20,
            543,
            CraftCondition::Normal,
            ExpertAction::MasterMend,
            0.69,
        ),
        (
            9,
            7850,
            10400,
            50,
            455,
            CraftCondition::Normal,
            ExpertAction::Innovation,
            0.66,
        ),
        (
            10,
            7850,
            13600,
            45,
            437,
            CraftCondition::Good,
            ExpertAction::PreciseTouch,
            0.74,
        ),
        (
            11,
            7850,
            17200,
            35,
            419,
            CraftCondition::Normal,
            ExpertAction::PrudentTouch,
            0.64,
        ),
        (
            12,
            7850,
            19500,
            30,
            394,
            CraftCondition::Normal,
            ExpertAction::GreatStrides,
            0.52,
        ),
        (
            13,
            7850,
            21400,
            20,
            338,
            CraftCondition::Normal,
            ExpertAction::ByregotsBlessing,
            0.35,
        ),
        (
            14,
            8900,
            21400,
            15,
            314,
            CraftCondition::Normal,
            ExpertAction::CarefulSynthesis,
            0.22,
        ),
        (
            15,
            9800,
            21400,
            10,
            307,
            CraftCondition::Normal,
            ExpertAction::BasicSynthesis,
            0.0,
        ),
    ];
    let collectable_steps = to_steps(collectable_partial_curve);
    let _ = db.insert_completed_session(
        &mk_session(
            "sim_seed_03",
            now - 2_100,
            36405,
            "无人机用的微型齿轮",
            false,
            true,
            770,
            9800,
            26000,
            Some(24500),
            60,
        ),
        HistoryOutcome::Completed,
        now - 2_050,
        &collectable_steps,
        9800,
        21400,
        15,
        &unlimited,
    );

    // 3. 炸炉 (Broken durability 0)
    let mut broken_steps = full_steps[..9].to_vec();
    if let Some(last) = broken_steps.last_mut() {
        last.durability = 0;
        last.winrate = Some(0.0);
    }
    let _ = db.insert_completed_session(
        &mk_session(
            "sim_seed_02",
            now - 4_200,
            38251,
            "损毁的水道部件",
            true,
            false,
            776,
            11250,
            31520,
            Some(31500),
            60,
        ),
        HistoryOutcome::Broken,
        now - 4_160,
        &broken_steps,
        6840,
        12600,
        9,
        &unlimited,
    );

    // 4. 高难满品 (Expert full-quality, marked already uploaded so Settings displays realistic stats)
    let _ = db.insert_completed_session(
        &mk_session(
            "sim_seed_01",
            now - 7_500,
            38247,
            "损毁的水道金属材料",
            true,
            true,
            776,
            11250,
            31520,
            Some(31500),
            60,
        ),
        HistoryOutcome::Completed,
        now - 7_440,
        &full_steps,
        11250,
        31520,
        18,
        &unlimited,
    );
    let _ = db.mark_uploaded(&["sim_seed_01".to_string()], now - 7_400);
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_sim::{ConditionWeights, MATERIAL_MIRACLE_DIST};

    #[test]
    fn step_sim_once_uses_material_miracle_6orb_distribution() {
        let mut sandbox = SimSandbox::new();
        let mut spec = damaged_waterway_component_preset(&CrafterProfile::default());
        spec.conditions = ConditionWeights::from_entries(vec![(CraftCondition::Normal, 1.0)]);
        spec.material_miracle_charges = 2;
        let init = ExpertState::initial(&spec);

        let allowed = |c: CraftCondition| MATERIAL_MIRACLE_DIST.iter().any(|&(mc, _)| mc == c);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..120 {
            let (out_mm, cond_mm) = sandbox
                .step_sim_once(&init, &spec, ExpertAction::MaterialMiracle)
                .expect("MaterialMiracle legal");
            assert_eq!(out_mm.next_state.material_miracle_left, 45);
            assert_eq!(out_mm.next_state.condition, cond_mm);
            assert!(
                allowed(cond_mm),
                "sandbox MaterialMiracle must roll 6-orb dist, got {cond_mm:?}"
            );
            seen.insert(cond_mm);

            let (out_next, cond_next) = sandbox
                .step_sim_once(&out_mm.next_state, &spec, ExpertAction::Observe)
                .expect("Observe legal");
            assert_eq!(out_next.next_state.material_miracle_left, 43);
            assert!(
                allowed(cond_next),
                "sandbox active MaterialMiracle step must roll 6-orb dist, got {cond_next:?}"
            );
        }
        assert!(
            seen.len() >= 5,
            "expected diverse MaterialMiracle orbs in sandbox, got {seen:?}"
        );
    }
}
