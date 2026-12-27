use craft_rl::{ExpertSolveOutput, ExpertSolverEngine, RlModelMetadata};
use craft_sim::{
    CraftSessionOutcome, CrafterProfile, DoHJob, ExpertAction, ExpertRecipeSpec, ExpertState,
};
use ffprofile::{FfxivProfileSnapshot, GeometryCalibration};
use local_api::{
    ActionBindingDto, BindingsSnapshot, BuffsDto, CraftEndedPayload, CraftStateDto, CraftStatus,
    CrafterStatsDto, ModelInfo, PROTOCOL_SCHEMA_VERSION, RecipeSummaryDto, RecommendationPayload,
    RecommendedActionDto, ScreenRectDto, StateSnapshot, SystemKeybindsDto,
};
use vision::{ActionDispatch, SkillDispatchTable};

pub fn build_model_info(
    engine: ExpertSolverEngine,
    meta: Option<&RlModelMetadata>,
) -> Option<ModelInfo> {
    meta.map(|m| ModelInfo {
        engine: engine.short_badge().to_string(),
        format_version: m.format_version,
        feature_dim: m.feature_dim,
        num_actions: m.num_actions,
        hidden_dim: m.hidden_dim,
        num_res_blocks: m.num_res_blocks,
        file_name: m.file_name.clone(),
    })
}

#[allow(dead_code)]
pub fn build_bindings_snapshot(
    job: DoHJob,
    snapshot: Option<&FfxivProfileSnapshot>,
    frame_size: (u32, u32),
    calibration: GeometryCalibration,
) -> BindingsSnapshot {
    build_bindings_snapshot_with_scale(job, snapshot, frame_size, calibration, 1.0)
}

pub fn build_bindings_snapshot_with_scale(
    job: DoHJob,
    snapshot: Option<&FfxivProfileSnapshot>,
    frame_size: (u32, u32),
    calibration: GeometryCalibration,
    buffer_to_game_scale: f32,
) -> BindingsSnapshot {
    let dispatch_table = snapshot.map(|snap| {
        SkillDispatchTable::build_with_scale(
            job,
            snap,
            frame_size,
            calibration,
            buffer_to_game_scale,
        )
    });

    let mut actions = Vec::with_capacity(ExpertAction::ALL.len());
    for (idx, &action) in ExpertAction::ALL.iter().enumerate() {
        let disp: &ActionDispatch = dispatch_table
            .as_ref()
            .map(|table| table.get(action))
            .unwrap_or(&ActionDispatch::Missing);

        let (keybind, is_keyboard, is_mouse, hotbar, slot, rect) = match disp {
            ActionDispatch::Keybind {
                shortcut,
                bar,
                slot,
                projected_rect,
            } => (
                Some(shortcut.to_string()),
                shortcut.key.is_keyboard_key(),
                shortcut.key.is_mouse_button(),
                (*bar < 10).then(|| bar + 1),
                Some(slot + 1),
                projected_rect.map(|r| ScreenRectDto {
                    x: r.x,
                    y: r.y,
                    width: r.width,
                    height: r.height,
                }),
            ),
            ActionDispatch::HotbarClick {
                bar,
                slot,
                projected_rect,
            } => (
                None,
                false,
                false,
                (*bar < 10).then(|| bar + 1),
                Some(slot + 1),
                Some(ScreenRectDto {
                    x: projected_rect.x,
                    y: projected_rect.y,
                    width: projected_rect.width,
                    height: projected_rect.height,
                }),
            ),
            ActionDispatch::Missing => (None, false, false, None, None, None),
        };

        actions.push(ActionBindingDto {
            action_id: idx,
            canonical_name: format!("{action:?}"),
            cn_name: action.name_cn().to_string(),
            keybind,
            is_keyboard_keybind: is_keyboard,
            is_mouse_keybind: is_mouse,
            hotbar,
            slot,
            screen_rect: rect,
        });
    }

    let system = snapshot
        .map(|snap| SystemKeybindsDto {
            confirm: snap.keybind.confirm_shortcut().map(|s| s.to_string()),
            cancel: snap.keybind.cancel_shortcut().map(|s| s.to_string()),
            escape: snap.keybind.escape_shortcut().map(|s| s.to_string()),
            recipe_note: snap.keybind.recipe_note_shortcut().map(|s| s.to_string()),
            duty_action_1: vision::duty_action_1_shortcut(&snap.keybind).map(|s| s.to_string()),
            duty_action_2: snap.keybind.duty_action_2_shortcut().map(|s| s.to_string()),
        })
        .unwrap_or_default();

    BindingsSnapshot {
        schema_version: PROTOCOL_SCHEMA_VERSION,
        job: format!("{job:?}"),
        job_cn: job.name_cn().to_string(),
        actions,
        system,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_state_snapshot(
    monitoring: bool,
    window_open: bool,
    job: DoHJob,
    profile: &CrafterProfile,
    spec: &ExpertRecipeSpec,
    state: &ExpertState,
    solve_output: Option<&ExpertSolveOutput>,
    is_casting_transition: bool,
    is_pending_solve: bool,
    finished: Option<(CraftSessionOutcome, ExpertState)>,
    bindings: &BindingsSnapshot,
) -> (StateSnapshot, Option<CraftEndedPayload>) {
    let (craftsmanship, control, eff_cp) = profile.effective_stats();
    let stats = CrafterStatsDto {
        craftsmanship,
        control,
        max_cp: spec.max_cp.max(eff_cp),
        specialist: profile.heart_and_soul || profile.quick_innovation,
        manipulation: profile.manipulation,
        splendorous_good_bonus: spec.splendorous_good_bonus,
    };

    let craft_status = if let Some((outcome, _)) = finished {
        outcome_to_status(outcome)
    } else if window_open {
        if state.is_completed(spec) {
            CraftStatus::Completed
        } else if state.is_broken(spec) {
            CraftStatus::Broken
        } else {
            CraftStatus::Crafting
        }
    } else {
        CraftStatus::Idle
    };

    let is_settled = window_open
        && craft_status == CraftStatus::Crafting
        && !is_casting_transition
        && !is_pending_solve
        && solve_output.is_some();

    let recipe_dto = if window_open || finished.is_some() {
        Some(RecipeSummaryDto {
            name_cn: spec.name_cn.clone(),
            recipe_id: spec.recipe_id,
            recipe_level: spec.recipe_level,
            max_progress: spec.max_progress,
            max_quality: spec.max_quality,
            target_quality: spec.target_quality,
            max_durability: spec.max_durability,
            base_progress: spec.base_progress,
            base_quality: spec.base_quality,
            is_expert: spec.is_expert,
            utility_mode: spec.utility_mode_label_cn().to_string(),
            stellar_steady_hand_charges: spec.stellar_steady_hand_charges,
        })
    } else {
        None
    };

    let active_state_ref = finished.as_ref().map(|(_, s)| s).unwrap_or(state);
    let craft_state_dto = if window_open || finished.is_some() {
        Some(CraftStateDto {
            step: active_state_ref.step,
            durability: active_state_ref.durability,
            max_durability: spec.max_durability,
            progress: active_state_ref.progress,
            max_progress: spec.max_progress,
            quality: active_state_ref.quality,
            max_quality: spec.max_quality,
            cp: active_state_ref.cp,
            max_cp: spec.max_cp,
            condition: format!("{:?}", active_state_ref.condition),
            condition_cn: active_state_ref.condition.name_cn().to_string(),
            steady_hand_left: active_state_ref.steady_hand_left,
            steady_hand_charges: active_state_ref.steady_hand_charges,
            buffs: BuffsDto {
                inner_quiet: active_state_ref.buffs.inner_quiet,
                waste_not: active_state_ref.buffs.waste_not,
                innovation: active_state_ref.buffs.innovation,
                veneration: active_state_ref.buffs.veneration,
                great_strides: active_state_ref.buffs.great_strides,
                muscle_memory: active_state_ref.buffs.muscle_memory,
                manipulation: active_state_ref.buffs.manipulation,
                expedience: active_state_ref.buffs.expedience,
                trained_perfection_available: active_state_ref.buffs.trained_perfection_available,
                trained_perfection_active: active_state_ref.buffs.trained_perfection_active,
                heart_and_soul_available: active_state_ref.buffs.heart_and_soul_available,
                heart_and_soul_active: active_state_ref.buffs.heart_and_soul_active,
                quick_innovation_available: active_state_ref.buffs.quick_innovation_available,
                careful_observation_charges: active_state_ref.buffs.careful_observation_charges,
            },
        })
    } else {
        None
    };

    let recommendation = if is_settled {
        solve_output.map(|out| {
            let source = if out.in_deterministic_kill_zone {
                "DetKillZone".to_string()
            } else {
                out.engine_used.short_badge().to_string()
            };
            let top3 = out
                .recommendations
                .iter()
                .take(3)
                .map(|r| {
                    let action_id = ExpertAction::ALL
                        .iter()
                        .position(|&a| a == r.action)
                        .unwrap_or(0);
                    let binding = bindings.actions.get(action_id);
                    RecommendedActionDto {
                        action_id,
                        canonical_name: format!("{:?}", r.action),
                        cn_name: r.name_cn.clone(),
                        keybind: binding.and_then(|b| b.keybind.clone()),
                        is_mouse_keybind: binding.is_some_and(|b| b.is_mouse_keybind),
                        hotbar: binding.and_then(|b| b.hotbar),
                        slot: binding.and_then(|b| b.slot),
                        score: r.max_quality_prob,
                        expected_quality: r.expected_quality,
                        completion_rate: r.completion_prob,
                        max_quality_prob: r.max_quality_prob,
                        expected_steps: r.expected_remaining_steps,
                        delta_cp: r.delta_cp.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                        delta_durability: r
                            .delta_durability
                            .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                            as i16,
                        tag: r.strategy_tag.clone(),
                    }
                })
                .collect();

            RecommendationPayload {
                state_seq: 0,
                step: state.step,
                source,
                in_kill_zone: out.in_deterministic_kill_zone,
                win_prob: out.win_prob,
                predicted_completion_prob: out.predicted_completion_prob,
                expected_steps: out.expected_remaining_steps,
                effective_speed_pref: out.effective_speed_pref,
                auto_stance_label: out.auto_stance_label.clone(),
                elapsed_us: out.elapsed_us,
                simulations: out.simulations,
                top3,
            }
        })
    } else {
        None
    };

    let ended = finished.map(|(outcome, final_st)| {
        let hit_target = match spec.target_quality {
            Some(tq) if tq > 0 => {
                outcome == CraftSessionOutcome::Completed && final_st.quality >= tq
            }
            _ if spec.max_quality > 0 => {
                outcome == CraftSessionOutcome::Completed && final_st.quality >= spec.max_quality
            }
            _ => outcome == CraftSessionOutcome::Completed,
        };
        CraftEndedPayload {
            state_seq: 0,
            outcome: outcome_to_status(outcome),
            steps: final_st.step,
            final_progress: final_st.progress,
            max_progress: spec.max_progress,
            final_quality: final_st.quality,
            max_quality: spec.max_quality,
            target_quality: spec.target_quality,
            hit_target,
        }
    });

    let snapshot = StateSnapshot {
        schema_version: PROTOCOL_SCHEMA_VERSION,
        state_seq: 0,
        monitoring,
        window_open,
        craft_status,
        job: format!("{job:?}"),
        job_cn: job.name_cn().to_string(),
        level: profile.level,
        stats,
        recipe: recipe_dto,
        craft_state: craft_state_dto,
        is_casting_transition,
        is_settled,
        recommendation,
    };

    (snapshot, ended)
}

const fn outcome_to_status(outcome: CraftSessionOutcome) -> CraftStatus {
    match outcome {
        CraftSessionOutcome::Completed => CraftStatus::Completed,
        CraftSessionOutcome::Failed => CraftStatus::Broken,
        CraftSessionOutcome::AbortedOrUnknown => CraftStatus::Aborted,
    }
}
