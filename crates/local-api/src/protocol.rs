use serde::{Deserialize, Serialize};

/// Local read-only HTTP/WS API schema version.
pub const PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Default loopback TCP port for `icexiv-app` local read-only API.
pub const DEFAULT_LOCAL_API_PORT: u16 = 17410;

/// Public application identifier advertised by the read-only local API.
pub const LOCAL_API_APP_NAME: &str = "icexiv-craft-helper";

/// Metadata for the active RL neural evaluator loaded inside `icexiv-app`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub engine: String,
    pub format_version: u32,
    pub feature_dim: usize,
    pub num_actions: usize,
    pub hidden_dim: usize,
    pub num_res_blocks: usize,
    pub file_name: String,
}

/// Response body for `GET /v1/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub ok: bool,
    pub schema_version: u32,
    pub monitoring: bool,
    pub model_info: Option<ModelInfo>,
    pub connected_clients: usize,
}

/// High-level crafting session lifecycle status.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CraftStatus {
    #[default]
    Idle,
    Crafting,
    Completed,
    Broken,
    Aborted,
}

/// Crafter effective stats snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrafterStatsDto {
    pub craftsmanship: u16,
    pub control: u16,
    pub max_cp: u16,
    pub specialist: bool,
    pub manipulation: bool,
    pub splendorous_good_bonus: bool,
}

/// Active recipe summary snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeSummaryDto {
    pub name_cn: String,
    pub recipe_id: Option<u32>,
    pub recipe_level: u16,
    pub max_progress: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub max_durability: u16,
    pub base_progress: u32,
    pub base_quality: u32,
    pub is_expert: bool,
    pub utility_mode: String,
    pub stellar_steady_hand_charges: u8,
}

/// Active crafting buffs snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuffsDto {
    pub inner_quiet: u8,
    pub waste_not: u8,
    pub innovation: u8,
    pub veneration: u8,
    pub great_strides: u8,
    pub muscle_memory: u8,
    pub manipulation: u8,
    pub expedience: bool,
    pub trained_perfection_available: bool,
    pub trained_perfection_active: bool,
    pub heart_and_soul_available: bool,
    pub heart_and_soul_active: bool,
    pub quick_innovation_available: bool,
    pub careful_observation_charges: u8,
}

/// Active craft state snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftStateDto {
    pub step: u16,
    pub durability: u16,
    pub max_durability: u16,
    pub progress: u32,
    pub max_progress: u32,
    pub quality: u32,
    pub max_quality: u32,
    pub cp: u16,
    pub max_cp: u16,
    pub condition: String,
    pub condition_cn: String,
    pub steady_hand_left: u8,
    pub steady_hand_charges: u8,
    pub buffs: BuffsDto,
}

/// Single recommended action item inside Top-3 recommendations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecommendedActionDto {
    pub action_id: usize,
    pub canonical_name: String,
    pub cn_name: String,
    pub keybind: Option<String>,
    pub is_mouse_keybind: bool,
    pub hotbar: Option<u8>,
    pub slot: Option<u8>,
    pub score: f32,
    pub expected_quality: u32,
    pub completion_rate: f32,
    pub max_quality_prob: f32,
    pub expected_steps: Option<f32>,
    pub delta_cp: i16,
    pub delta_durability: i16,
    pub tag: String,
}

/// Solver recommendation payload bound strictly to `(step, state_seq)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecommendationPayload {
    pub state_seq: u64,
    pub step: u16,
    pub source: String,
    pub in_kill_zone: bool,
    pub win_prob: f32,
    pub predicted_completion_prob: f32,
    pub expected_steps: Option<f32>,
    pub effective_speed_pref: f32,
    pub auto_stance_label: String,
    pub elapsed_us: u64,
    pub simulations: u64,
    pub top3: Vec<RecommendedActionDto>,
}

/// Full live state snapshot returned by `GET /v1/state` and embedded in WS `hello`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateSnapshot {
    pub schema_version: u32,
    pub state_seq: u64,
    pub monitoring: bool,
    pub window_open: bool,
    pub craft_status: CraftStatus,
    pub job: String,
    pub job_cn: String,
    pub level: u8,
    pub stats: CrafterStatsDto,
    pub recipe: Option<RecipeSummaryDto>,
    pub craft_state: Option<CraftStateDto>,
    pub is_casting_transition: bool,
    pub is_settled: bool,
    pub recommendation: Option<RecommendationPayload>,
}

impl Default for StateSnapshot {
    fn default() -> Self {
        Self {
            schema_version: PROTOCOL_SCHEMA_VERSION,
            state_seq: 0,
            monitoring: false,
            window_open: false,
            craft_status: CraftStatus::Idle,
            job: "Crp".to_string(),
            job_cn: "刻木".to_string(),
            level: 100,
            stats: CrafterStatsDto::default(),
            recipe: None,
            craft_state: None,
            is_casting_transition: false,
            is_settled: false,
            recommendation: None,
        }
    }
}

/// Screen pixel rectangle for optional hotbar slot projection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenRectDto {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Binding entry for one of the 35 `ExpertAction`s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionBindingDto {
    pub action_id: usize,
    pub canonical_name: String,
    pub cn_name: String,
    pub keybind: Option<String>,
    pub is_keyboard_keybind: bool,
    pub is_mouse_keybind: bool,
    pub hotbar: Option<u8>,
    pub slot: Option<u8>,
    pub screen_rect: Option<ScreenRectDto>,
}

/// System/menu keybindings parsed from `KEYBIND.DAT`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemKeybindsDto {
    pub confirm: Option<String>,
    pub cancel: Option<String>,
    pub escape: Option<String>,
    pub recipe_note: Option<String>,
    #[serde(default)]
    pub duty_action_1: Option<String>,
    pub duty_action_2: Option<String>,
}

/// Full bindings snapshot returned by `GET /v1/bindings` and WS `hello` / `bindings_updated`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BindingsSnapshot {
    pub schema_version: u32,
    pub job: String,
    pub job_cn: String,
    pub actions: Vec<ActionBindingDto>,
    pub system: SystemKeybindsDto,
}

impl Default for BindingsSnapshot {
    fn default() -> Self {
        Self {
            schema_version: PROTOCOL_SCHEMA_VERSION,
            job: "Crp".to_string(),
            job_cn: "刻木".to_string(),
            actions: Vec::new(),
            system: SystemKeybindsDto::default(),
        }
    }
}

/// Terminal craft session summary broadcast via WS `craft_ended`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftEndedPayload {
    pub state_seq: u64,
    pub outcome: CraftStatus,
    pub steps: u16,
    pub final_progress: u32,
    pub max_progress: u32,
    pub final_quality: u32,
    pub max_quality: u32,
    pub target_quality: Option<u32>,
    pub hit_target: bool,
}

/// Server-to-client WebSocket event union (`WS /v1/events`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ServerEvent {
    Hello {
        schema_version: u32,
        monitoring: bool,
        model_info: Option<ModelInfo>,
        state: Box<StateSnapshot>,
        bindings: Box<BindingsSnapshot>,
    },
    BindingsUpdated {
        bindings: Box<BindingsSnapshot>,
    },
    CraftStarted {
        state_seq: u64,
        recipe: Box<RecipeSummaryDto>,
        craft_state: Box<CraftStateDto>,
    },
    CraftState {
        state_seq: u64,
        monitoring: bool,
        window_open: bool,
        craft_status: CraftStatus,
        is_casting_transition: bool,
        is_settled: bool,
        craft_state: Option<Box<CraftStateDto>>,
    },
    Recommendation {
        recommendation: Box<RecommendationPayload>,
    },
    CraftEnded {
        ended: CraftEndedPayload,
    },
}

/// Check whether an HTTP `Origin` header is permitted for the local loopback API.
///
/// Allows absent `Origin` (native CLI / Rust / Python / OBS clients) as well as
/// `localhost`, `127.0.0.1`, `[::1]`, `tauri://`, and `file://` origins.
/// Rejects arbitrary public web origins to protect against cross-site WebSocket hijacking.
pub fn is_allowed_origin(origin: Option<&str>) -> bool {
    let Some(raw) = origin.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let lower = raw.to_ascii_lowercase();
    if lower == "null" || lower.starts_with("file://") || lower.starts_with("tauri://") {
        return true;
    }
    let rest = if let Some(r) = lower.strip_prefix("http://") {
        r
    } else if let Some(r) = lower.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    let host = if let Some(after_bracket) = host_port.strip_prefix('[') {
        after_bracket.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_policy_allows_local_and_blocks_public_domains() {
        assert!(is_allowed_origin(None));
        assert!(is_allowed_origin(Some("")));
        assert!(is_allowed_origin(Some("http://localhost")));
        assert!(is_allowed_origin(Some("http://localhost:3000")));
        assert!(is_allowed_origin(Some("https://127.0.0.1:17410")));
        assert!(is_allowed_origin(Some("http://[::1]:8080")));
        assert!(is_allowed_origin(Some("tauri://localhost")));
        assert!(is_allowed_origin(Some("file://")));
        assert!(is_allowed_origin(Some("null")));

        assert!(!is_allowed_origin(Some("https://evil.example.com")));
        assert!(!is_allowed_origin(Some("http://localhost.evil.com")));
        assert!(!is_allowed_origin(Some("http://127.0.0.1.attacker.io")));
        assert!(!is_allowed_origin(Some("https://github.com")));
    }

    #[test]
    fn server_event_json_roundtrip() {
        let ev = ServerEvent::CraftEnded {
            ended: CraftEndedPayload {
                state_seq: 42,
                outcome: CraftStatus::Completed,
                steps: 14,
                final_progress: 5130,
                max_progress: 5130,
                final_quality: 12716,
                max_quality: 12716,
                target_quality: Some(12716),
                hit_target: true,
            },
        };
        let json = serde_json::to_string(&ev).expect("serialize");
        assert!(json.contains("\"event\":\"craft_ended\""));
        let back: ServerEvent = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, ev);
    }
}
