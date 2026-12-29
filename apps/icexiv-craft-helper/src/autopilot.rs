//! Automatic top-1 recommendation execution ("自动挡" / Autopilot) controller and
//! strict foreground-gated OS input executor.
//!
//! Safety & gameplay invariants:
//! - Defaults to **disabled (`false`)** on every startup.
//! - Strictly **single-craft scope**: only executes skills while the FF14 Synthesis window
//!   is open, recipe limits are identified, the turn gate is `Settled` (`!is_casting_transition`),
//!   and the craft state is non-terminal (`!state.is_terminal(spec)`). Never presses Confirm outside
//!   active crafting.
//! - Strictly **FF14 foreground-gated**: verifies at dispatch time that `GetForegroundWindow()`
//!   is the exact connected FF14 `HWND` (never sends keystrokes when `icexiv-craft-helper` or
//!   any other window holds focus).
//! - **0-step action & FF14 0.5s action-queue safe**: keys each turn by full `(step, P/Q/D/CP,
//!   condition, cosmic charges, 64-bit buffs mask, recommended action)` and uses `GcdDriven` vs
//!   `StepOnly` retry windows (`1150ms` vs `3300ms`) capped at 3 attempts so skills are neither
//!   skipped on 0-step buffs (`设计变动` / `专心致志` / `快捷改革` / `宇宙稳手` / `奇迹之材`) nor
//!   double-queued during 2.5s animations.

use craft_sim::{CraftCondition, ExpertAction, ExpertRecipeSpec, ExpertState};
use ffprofile::{PixelRect, Shortcut};
use icexiv_data::dat::KeyModifiers;
use telemetry::{TelemetryBuffsExtras, encode_buffs_mask_full};
use vision::{ActionDispatch, SkillDispatchTable};

use crate::runtime::TrackingDriveMode;

/// Initial settle delay (ms) on Step #1 opening of a fresh craft so FF14's kneeling
/// Synthesis opening animation is ready to accept or queue the first skill.
pub const OPENING_SETTLE_DELAY_MS: u64 = 320;

/// Retry interval (ms) in `GcdDriven` mode when NO hotbar GCD dimming was observed after
/// pressing the skill (e.g. Step #1 opening animation had not finished yet).
pub const GCD_DRIVEN_NO_CAST_RETRY_MS: u64 = 1_150;

/// Conservative retry interval (ms) in `StepOnly` mode (or after GCD dimming was observed)
/// exceeding FF14's 2.5s crafting animation + 2-frame OCR debounce so we never double-queue
/// into FF14's 0.5s pre-GCD action queue window.
pub const SAFE_FULL_ANIMATION_RETRY_MS: u64 = 3_300;

/// Maximum dispatch attempts on the exact same [`DecisionTurnKey`] before pausing auto-input
/// for that turn (protects against typing into an open in-game chat box).
pub const MAX_ATTEMPTS_PER_TURN: u8 = 3;

/// Auto-step interval (ms) when `自动挡` is enabled in `--sim` local sandbox mode.
pub const SIM_AUTOPILOT_INTERVAL_MS: u64 = 420;

/// Semantic badge tone for UI rendering of [`AutopilotUiStatus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutopilotBadgeTone {
    Accent,
    Progress,
    Warning,
    Danger,
}

/// Real-time Autopilot status projected onto `LiveCraftView` for UI feedback.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AutopilotUiStatus {
    /// 自动挡未开启
    #[default]
    Disabled,
    /// 自动挡已开启，等待进入制作或等待当前帧识别/结算完成
    Standby,
    /// 已算出一选，等待玩家切回 FF14 前台窗口后自动执行
    WaitingForeground { action: ExpertAction },
    /// 玩家正按住鼠标左右键（如转动视角），暂缓热键栏点击以防触发自动奔跑
    WaitingMouseRelease { action: ExpertAction },
    /// 已向 FF14 发送当前工次一选指令
    Dispatched {
        step: u16,
        action: ExpertAction,
        via_click: bool,
        attempt: u8,
    },
    /// 本炉已进入完工 / 炸炉终态
    CraftFinished,
    /// 当前工次无法自动执行（缺快捷栏、手柄模式、UIPI 权限拦截或连续无响应）
    Blocked {
        short_badge: String,
        reason: String,
        is_error: bool,
    },
}

impl AutopilotUiStatus {
    /// Return `(short_badge_label, tone, hover_tooltip)` when a header pill should be displayed.
    pub fn header_badge(&self) -> Option<(&str, AutopilotBadgeTone, String)> {
        match self {
            Self::Disabled => None,
            Self::Standby => Some((
                "自动待命",
                AutopilotBadgeTone::Accent,
                "游戏前台制作时自动执行推荐一选（需以管理员身份运行）".to_string(),
            )),
            Self::WaitingForeground { action } => Some((
                "等待游戏前台",
                AutopilotBadgeTone::Warning,
                format!(
                    "待执行「{}」：切回游戏前台后自动触发（需以管理员身份运行）",
                    action.name_cn()
                ),
            )),
            Self::WaitingMouseRelease { action } => Some((
                "等待松开鼠标",
                AutopilotBadgeTone::Warning,
                format!("待点击「{}」：松开鼠标按键后自动触发", action.name_cn()),
            )),
            Self::Dispatched {
                step,
                action,
                via_click,
                attempt,
            } => {
                let channel = if *via_click {
                    "点击热键栏"
                } else {
                    "发送快捷键"
                };
                let retry_note = if *attempt > 1 {
                    format!("（第 {attempt} 次尝试）")
                } else {
                    String::new()
                };
                Some((
                    "自动执行",
                    AutopilotBadgeTone::Progress,
                    format!(
                        "工次 #{step} 已自动{channel}：「{}」{retry_note}",
                        action.name_cn()
                    ),
                ))
            }
            Self::CraftFinished => Some((
                "本炉已结束",
                AutopilotBadgeTone::Progress,
                "本炉已结束，开启下一炉后继续自动执行".to_string(),
            )),
            Self::Blocked {
                short_badge,
                reason,
                is_error,
            } => Some((
                short_badge.as_str(),
                if *is_error {
                    AutopilotBadgeTone::Danger
                } else {
                    AutopilotBadgeTone::Warning
                },
                reason.clone(),
            )),
        }
    }
}

/// Supported mouse buttons for shortcut bindings (`Mouse3` / `Mouse4` / `Mouse5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseShortcutButton {
    Middle,
    X1,
    X2,
}

/// Platform-neutral translated representation of an FFXIV [`Shortcut`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranslatedShortcut {
    Keyboard {
        vk: u16,
        extended: bool,
        modifiers: KeyModifiers,
    },
    Mouse {
        button: MouseShortcutButton,
        modifiers: KeyModifiers,
    },
}

/// Concrete execution plan resolved from [`SkillDispatchTable`] for a Top-1 [`ExpertAction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResolvedDispatchPlan {
    Shortcut(TranslatedShortcut),
    HotbarClick { rect: PixelRect },
}

impl ResolvedDispatchPlan {
    pub const fn is_click(&self) -> bool {
        matches!(self, Self::HotbarClick { .. })
    }
}

/// Translate an FFXIV `KEYBIND.DAT` [`XivKeyCode`] into a Win32 Virtual-Key code `(vk, extended)`
/// or supported mouse button.
///
/// Covers all standard keys, F1–F12, Numpad keys, navigation/extended keys, `NumLock`/`ScrollLock`
/// (`0x80`/`0x81` -> `0x90`/`0x91`), internal FFXIV OEM punctuation codes (`0x82..=0x8C`), and
/// middle/side mouse buttons (`0xA1`, `0xA3`, `0xA4`).
pub const fn translate_xiv_shortcut(shortcut: Shortcut) -> Option<TranslatedShortcut> {
    let modifiers = shortcut.modifiers;
    let (vk, extended) = match shortcut.key.0 {
        0x08 => (0x08, false), // VK_BACK
        0x09 => (0x09, false), // VK_TAB
        0x0D => (0x0D, false), // VK_RETURN
        0x13 => (0x13, false), // VK_PAUSE
        0x14 => (0x14, false), // VK_CAPITAL (CapsLock)
        0x1B => (0x1B, false), // VK_ESCAPE
        0x20 => (0x20, false), // VK_SPACE
        0x21 => (0x21, true),  // VK_PRIOR (PageUp)
        0x22 => (0x22, true),  // VK_NEXT (PageDown)
        0x23 => (0x23, true),  // VK_END
        0x24 => (0x24, true),  // VK_HOME
        0x25 => (0x25, true),  // VK_LEFT
        0x26 => (0x26, true),  // VK_UP
        0x27 => (0x27, true),  // VK_RIGHT
        0x28 => (0x28, true),  // VK_DOWN
        0x2C => (0x2C, true),  // VK_SNAPSHOT (PrintScreen)
        0x2D => (0x2D, true),  // VK_INSERT
        0x2E => (0x2E, true),  // VK_DELETE
        code @ (b'0'..=b'9' | b'A'..=b'Z') => (code as u16, false),
        code @ 0x60..=0x69 => (code as u16, false), // VK_NUMPAD0..=VK_NUMPAD9
        0x6A => (0x6A, false),                      // VK_MULTIPLY (Num*)
        0x6B => (0x6B, false),                      // VK_ADD (Num+)
        0x6D => (0x6D, false),                      // VK_SUBTRACT (Num-)
        0x6E => (0x6E, false),                      // VK_DECIMAL (Num.)
        0x6F => (0x6F, true),                       // VK_DIVIDE (Num/)
        code @ 0x70..=0x7B => (code as u16, false), // VK_F1..=VK_F12
        0x80 => (0x90, true),                       // NumLock -> VK_NUMLOCK
        0x81 => (0x91, false),                      // ScrollLock -> VK_SCROLL
        // Internal FFXIV OEM key codes -> Win32 VK_OEM_*
        0x82 => (0xBB, false), // '=' -> VK_OEM_PLUS
        0x83 => (0xBC, false), // ',' -> VK_OEM_COMMA
        0x84 => (0xBD, false), // '-' -> VK_OEM_MINUS
        0x85 => (0xBE, false), // '.' -> VK_OEM_PERIOD
        0x86 => (0xBF, false), // '/' -> VK_OEM_2
        0x87 => (0xBA, false), // ';' -> VK_OEM_1
        0x88 => (0xC0, false), // '`' -> VK_OEM_3
        0x89 => (0xDB, false), // '[' -> VK_OEM_4
        0x8A => (0xDC, false), // '\' -> VK_OEM_5
        0x8B => (0xDD, false), // ']' -> VK_OEM_6
        0x8C => (0xDE, false), // '\'' -> VK_OEM_7
        // Mouse buttons (Mouse3 = Middle, Mouse4 = XButton1, Mouse5 = XButton2)
        0xA1 => {
            return Some(TranslatedShortcut::Mouse {
                button: MouseShortcutButton::Middle,
                modifiers,
            });
        }
        0xA3 => {
            return Some(TranslatedShortcut::Mouse {
                button: MouseShortcutButton::X1,
                modifiers,
            });
        }
        0xA4 => {
            return Some(TranslatedShortcut::Mouse {
                button: MouseShortcutButton::X2,
                modifiers,
            });
        }
        _ => return None,
    };
    Some(TranslatedShortcut::Keyboard {
        vk,
        extended,
        modifiers,
    })
}

/// Resolve an [`ExpertAction`] against [`SkillDispatchTable`] into a concrete [`ResolvedDispatchPlan`].
pub fn resolve_dispatch_plan(
    action: ExpertAction,
    table: &SkillDispatchTable,
) -> Result<ResolvedDispatchPlan, (String, String)> {
    match table.get(action) {
        ActionDispatch::Missing => Err((
            "一选缺快捷栏".to_string(),
            format!(
                "一选「{}」未在当前职业快捷栏找到，拖入快捷栏或手动施放后继续",
                action.name_cn()
            ),
        )),
        ActionDispatch::Keybind {
            shortcut,
            bar,
            projected_rect,
            ..
        } => {
            if let Some(translated) = translate_xiv_shortcut(*shortcut) {
                return Ok(ResolvedDispatchPlan::Shortcut(translated));
            }
            // Fallback to visible hotbar slot click if bound to an unsupported key/mouse code
            let bar_visible = *bar == 255 || table.is_hotbar_hud_visible(*bar);
            if bar_visible
                && let Some(rect) = projected_rect
                && rect.width >= 4.0
                && rect.height >= 4.0
            {
                return Ok(ResolvedDispatchPlan::HotbarClick { rect: *rect });
            }
            Err((
                "键位暂不支持".to_string(),
                format!(
                    "一选「{}」绑定的按键 ({shortcut}) 暂不支持自动发送，且对应热键栏不可点击",
                    action.name_cn()
                ),
            ))
        }
        ActionDispatch::HotbarClick {
            bar,
            projected_rect,
            ..
        } => {
            let bar_visible = *bar == 255 || table.is_hotbar_hud_visible(*bar);
            if bar_visible && projected_rect.width >= 4.0 && projected_rect.height >= 4.0 {
                Ok(ResolvedDispatchPlan::HotbarClick {
                    rect: *projected_rect,
                })
            } else {
                Err((
                    "槽位不可见".to_string(),
                    format!(
                        "一选「{}」未绑定快捷键且所在热键栏当前隐藏，无法自动点击",
                        action.name_cn()
                    ),
                ))
            }
        }
    }
}

/// Unique signature for a single settled crafting decision turn (distinguishes both normal
/// step increments AND 0-step skills such as `设计变动` / `专心致志` / `快捷改革` / `宇宙稳手` / `奇迹之材`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionTurnKey {
    pub step: u16,
    pub progress: u32,
    pub quality: u32,
    pub durability: u16,
    pub cp: u16,
    pub condition: CraftCondition,
    pub steady_hand_charges: u8,
    pub material_miracle_charges: u8,
    pub buffs_mask: u64,
    pub action: ExpertAction,
}

impl DecisionTurnKey {
    pub fn from_state_and_action(state: &ExpertState, action: ExpertAction) -> Self {
        let buffs_mask = encode_buffs_mask_full(
            &state.buffs,
            TelemetryBuffsExtras {
                steady_hand_left: state.steady_hand_left,
                material_miracle_left: state.material_miracle_left,
                material_miracle_charges: state.material_miracle_charges,
                steady_hand_charges: state.steady_hand_charges,
            },
        );
        Self {
            step: state.step,
            progress: state.progress,
            quality: state.quality,
            durability: state.durability,
            cp: state.cp,
            condition: state.condition,
            steady_hand_charges: state.steady_hand_charges,
            material_miracle_charges: state.material_miracle_charges,
            buffs_mask,
            action,
        }
    }
}

/// Outcome of a single OS-level input dispatch call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchOutcome {
    /// Input was sent to the foreground FF14 window.
    Sent,
    /// FF14 is not currently the strict OS foreground window; deferred safely.
    NotForeground,
    /// User is actively holding a mouse button (e.g. rotating camera); click deferred safely.
    MouseButtonsHeld,
}

/// Abstract OS input executor (mockable in headless unit tests, Win32 `SendInput` on Windows).
pub trait InputExecutor: Send {
    fn is_supported(&self) -> bool;
    fn unsupported_reason(&self) -> &'static str {
        "当前系统暂不支持自动挡键鼠模拟（仅 Windows 支持）"
    }
    fn execute(
        &mut self,
        target_native_id: &str,
        frame_size: (u32, u32),
        plan: &ResolvedDispatchPlan,
    ) -> Result<DispatchOutcome, String>;
}

/// Per-frame input into [`AutopilotController::tick`].
pub struct AutopilotTickInput<'a> {
    pub enabled: bool,
    pub target_native_id: Option<&'a str>,
    pub window_open: bool,
    pub recipe_identified: bool,
    pub is_casting_transition: bool,
    pub drive_mode: TrackingDriveMode,
    pub is_gamepad_mode: bool,
    pub frame_size: (u32, u32),
    pub spec: &'a ExpertRecipeSpec,
    pub state: &'a ExpertState,
    pub top1_action: Option<ExpertAction>,
    pub solve_step: Option<u16>,
    pub dispatch_table: Option<&'a SkillDispatchTable>,
    pub now_ms: u64,
}

#[derive(Debug, Clone, Copy)]
struct ActiveTurnTracker {
    key: DecisionTurnKey,
    first_seen_ms: u64,
    last_dispatch_ms: Option<u64>,
    attempts: u8,
    via_click: bool,
    saw_casting_since_dispatch: bool,
    paused_unresponsive: bool,
}

/// Stateful per-worker Autopilot turn deduplicator, opening delay timer, and retry guard.
#[derive(Debug, Default)]
pub struct AutopilotController {
    was_enabled: bool,
    has_dispatched_in_craft: bool,
    active_turn: Option<ActiveTurnTracker>,
}

impl AutopilotController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_all(&mut self) {
        self.has_dispatched_in_craft = false;
        self.active_turn = None;
    }

    /// Evaluate a single sampled frame and dispatch Top-1 when ready.
    pub fn tick(
        &mut self,
        input: AutopilotTickInput<'_>,
        executor: &mut dyn InputExecutor,
    ) -> AutopilotUiStatus {
        if !input.enabled {
            self.was_enabled = false;
            self.active_turn = None;
            return AutopilotUiStatus::Disabled;
        }
        if !self.was_enabled {
            // Toggling OFF -> ON clears any prior retry-cap pause so the current turn immediately retries.
            self.was_enabled = true;
            self.active_turn = None;
        }

        if !executor.is_supported() {
            return AutopilotUiStatus::Blocked {
                short_badge: "平台不支持".to_string(),
                reason: executor.unsupported_reason().to_string(),
                is_error: false,
            };
        }

        if !input.window_open {
            self.reset_all();
            return AutopilotUiStatus::Standby;
        }

        if input.is_gamepad_mode {
            return AutopilotUiStatus::Blocked {
                short_badge: "手柄不支持".to_string(),
                reason: "检测到当前角色为手柄模式，自动挡目前仅支持键鼠模式".to_string(),
                is_error: false,
            };
        }

        if !input.recipe_identified {
            self.active_turn = None;
            return AutopilotUiStatus::Standby;
        }

        if input.state.is_terminal(input.spec) {
            self.active_turn = None;
            return AutopilotUiStatus::CraftFinished;
        }

        // During GCD dimming / PostGcdSettle transition, record that the game accepted our cast and wait.
        if input.is_casting_transition {
            if let Some(ref mut turn) = self.active_turn {
                if turn.last_dispatch_ms.is_some() {
                    turn.saw_casting_since_dispatch = true;
                }
                return AutopilotUiStatus::Dispatched {
                    step: turn.key.step,
                    action: turn.key.action,
                    via_click: turn.via_click,
                    attempt: turn.attempts.max(1),
                };
            }
            return AutopilotUiStatus::Standby;
        }

        // Require a fresh Top-1 recommendation matching the current tracked step.
        let (Some(action), Some(solve_step)) = (input.top1_action, input.solve_step) else {
            return AutopilotUiStatus::Standby;
        };
        if solve_step != input.state.step {
            return AutopilotUiStatus::Standby;
        }

        let Some(table) = input.dispatch_table else {
            return AutopilotUiStatus::Blocked {
                short_badge: "未加载配置".to_string(),
                reason: "尚未加载 FF14 角色配置目录（.DAT），无法解析技能快捷键".to_string(),
                is_error: false,
            };
        };
        let Some(native_id) = input.target_native_id.filter(|s| !s.trim().is_empty()) else {
            return AutopilotUiStatus::Standby;
        };

        let plan = match resolve_dispatch_plan(action, table) {
            Ok(p) => p,
            Err((short_badge, reason)) => {
                return AutopilotUiStatus::Blocked {
                    short_badge,
                    reason,
                    is_error: false,
                };
            }
        };

        let turn_key = DecisionTurnKey::from_state_and_action(input.state, action);
        let tracker = match self.active_turn {
            Some(ref mut existing) if existing.key == turn_key => existing,
            _ => {
                self.active_turn = Some(ActiveTurnTracker {
                    key: turn_key,
                    first_seen_ms: input.now_ms,
                    last_dispatch_ms: None,
                    attempts: 0,
                    via_click: plan.is_click(),
                    saw_casting_since_dispatch: false,
                    paused_unresponsive: false,
                });
                self.active_turn.as_mut().expect("active_turn initialized")
            }
        };

        if tracker.paused_unresponsive {
            return AutopilotUiStatus::Blocked {
                short_badge: "按键无响应".to_string(),
                reason: format!(
                    "一选「{}」连续 {MAX_ATTEMPTS_PER_TURN} 次自动发送未生效，已暂停本步重试（请检查游戏聊天框是否处于输入状态，手动推进或重开自动挡即可恢复）",
                    action.name_cn()
                ),
                is_error: true,
            };
        }

        // Check whether we should dispatch on this tick (initial press or bounded retry).
        if let Some(last_ms) = tracker.last_dispatch_ms {
            let retry_window_ms = if !tracker.saw_casting_since_dispatch
                && input.drive_mode == TrackingDriveMode::GcdDriven
            {
                GCD_DRIVEN_NO_CAST_RETRY_MS
            } else {
                SAFE_FULL_ANIMATION_RETRY_MS
            };

            if input.now_ms.saturating_sub(last_ms) < retry_window_ms {
                return AutopilotUiStatus::Dispatched {
                    step: turn_key.step,
                    action,
                    via_click: tracker.via_click,
                    attempt: tracker.attempts,
                };
            }

            if tracker.attempts >= MAX_ATTEMPTS_PER_TURN {
                tracker.paused_unresponsive = true;
                return AutopilotUiStatus::Blocked {
                    short_badge: "按键无响应".to_string(),
                    reason: format!(
                        "一选「{}」连续 {MAX_ATTEMPTS_PER_TURN} 次自动发送未生效，已暂停本步重试（请检查游戏聊天框是否处于输入状态，手动推进或重开自动挡即可恢复）",
                        action.name_cn()
                    ),
                    is_error: true,
                };
            }
        } else {
            // First press of a fresh craft at Step #1: wait briefly for Synthesis opening animation.
            let is_fresh_opening = !self.has_dispatched_in_craft
                && input.state.step == 1
                && input.state.progress == 0
                && input.state.quality == 0;
            if is_fresh_opening
                && input.now_ms.saturating_sub(tracker.first_seen_ms) < OPENING_SETTLE_DELAY_MS
            {
                return AutopilotUiStatus::Standby;
            }
        }

        match executor.execute(native_id, input.frame_size, &plan) {
            Ok(DispatchOutcome::Sent) => {
                self.has_dispatched_in_craft = true;
                tracker.last_dispatch_ms = Some(input.now_ms);
                tracker.attempts = tracker.attempts.saturating_add(1);
                tracker.via_click = plan.is_click();
                tracker.saw_casting_since_dispatch = false;
                tracing::info!(
                    step = turn_key.step,
                    action = action.name_cn(),
                    via_click = tracker.via_click,
                    attempt = tracker.attempts,
                    "autopilot dispatched top-1 action"
                );
                AutopilotUiStatus::Dispatched {
                    step: turn_key.step,
                    action,
                    via_click: tracker.via_click,
                    attempt: tracker.attempts,
                }
            }
            Ok(DispatchOutcome::NotForeground) => AutopilotUiStatus::WaitingForeground { action },
            Ok(DispatchOutcome::MouseButtonsHeld) => {
                AutopilotUiStatus::WaitingMouseRelease { action }
            }
            Err(err) => AutopilotUiStatus::Blocked {
                short_badge: "输入受阻".to_string(),
                reason: err,
                is_error: true,
            },
        }
    }
}

/// Map a point `(px, py)` inside `frame_size = (frame_w, frame_h)` into physical screen
/// coordinates given the target window's live client-area screen rectangle.
pub fn map_frame_point_to_screen(
    px: f32,
    py: f32,
    frame_size: (u32, u32),
    client_origin: (i32, i32),
    client_size: (u32, u32),
) -> Option<(i32, i32)> {
    let (fw, fh) = frame_size;
    let (cw, ch) = client_size;
    if fw == 0 || fh == 0 || cw == 0 || ch == 0 {
        return None;
    }
    if !px.is_finite()
        || !py.is_finite()
        || px < 0.0
        || py < 0.0
        || px > fw as f32
        || py > fh as f32
    {
        return None;
    }
    let sx = client_origin.0 + ((px / fw as f32) * cw as f32).round() as i32;
    let sy = client_origin.1 + ((py / fh as f32) * ch as f32).round() as i32;
    Some((sx, sy))
}

/// Construct the default OS input executor (strictly no-op during `cargo test`).
pub fn default_input_executor() -> Box<dyn InputExecutor> {
    if crate::config::is_cargo_test_process() {
        return Box::new(NoopInputExecutor);
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(win32_exec::WindowsInputExecutor)
    }
    #[cfg(not(target_os = "windows"))]
    {
        Box::new(NoopInputExecutor)
    }
}

/// Headless / non-Windows no-op executor.
#[derive(Debug, Default)]
pub struct NoopInputExecutor;

impl InputExecutor for NoopInputExecutor {
    fn is_supported(&self) -> bool {
        false
    }

    fn execute(
        &mut self,
        _target_native_id: &str,
        _frame_size: (u32, u32),
        _plan: &ResolvedDispatchPlan,
    ) -> Result<DispatchOutcome, String> {
        Err(self.unsupported_reason().to_string())
    }
}

#[cfg(target_os = "windows")]
mod win32_exec {
    use std::mem::size_of;
    use std::thread;
    use std::time::Duration;

    use icexiv_data::dat::KeyModifiers;
    use windows::Win32::Foundation::{HWND, POINT, RECT};
    use windows::Win32::Graphics::Gdi::ClientToScreen;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBD_EVENT_FLAGS,
        KEYBDINPUT, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, MAPVK_VK_TO_VSC, MOUSE_EVENT_FLAGS,
        MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP,
        MOUSEEVENTF_XDOWN, MOUSEEVENTF_XUP, MOUSEINPUT, MapVirtualKeyW, SendInput, VIRTUAL_KEY,
        VK_CONTROL, VK_LBUTTON, VK_MENU, VK_RBUTTON, VK_SHIFT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetClientRect, GetCursorPos, GetForegroundWindow, IsIconic, IsWindow, IsWindowVisible,
        SetCursorPos, XBUTTON1, XBUTTON2,
    };

    use super::{
        DispatchOutcome, InputExecutor, MouseShortcutButton, ResolvedDispatchPlan,
        TranslatedShortcut, map_frame_point_to_screen,
    };

    #[derive(Debug, Default)]
    pub struct WindowsInputExecutor;

    fn parse_hwnd(native_id: &str) -> Result<HWND, String> {
        let trimmed = native_id.trim();
        let hex = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        let raw = usize::from_str_radix(hex, 16)
            .map_err(|_| format!("无效的目标窗口句柄: {native_id}"))?;
        if raw == 0 {
            return Err("目标窗口句柄为空".to_string());
        }
        Ok(HWND(raw as *mut core::ffi::c_void))
    }

    /// Strict check: ONLY returns `true` when `target_hwnd` itself is visible, non-minimized,
    /// and currently the OS foreground window (never matches `icexiv-craft-helper` or other apps).
    fn is_strict_target_foreground(target_hwnd: HWND) -> bool {
        unsafe {
            if target_hwnd.0.is_null()
                || !IsWindow(Some(target_hwnd)).as_bool()
                || !IsWindowVisible(target_hwnd).as_bool()
                || IsIconic(target_hwnd).as_bool()
            {
                return false;
            }
            GetForegroundWindow() == target_hwnd
        }
    }

    fn any_primary_mouse_button_held() -> bool {
        unsafe {
            (GetAsyncKeyState(i32::from(VK_LBUTTON.0)) as u16 & 0x8000) != 0
                || (GetAsyncKeyState(i32::from(VK_RBUTTON.0)) as u16 & 0x8000) != 0
        }
    }

    struct ClientScreenBounds {
        origin: (i32, i32),
        size: (u32, u32),
    }

    fn query_client_screen_bounds(hwnd: HWND) -> Result<ClientScreenBounds, String> {
        unsafe {
            let mut rect = RECT::default();
            GetClientRect(hwnd, &mut rect)
                .map_err(|e| format!("读取游戏窗口客户区尺寸失败: {e}"))?;
            let mut origin = POINT {
                x: rect.left,
                y: rect.top,
            };
            let mut bottom_right = POINT {
                x: rect.right,
                y: rect.bottom,
            };
            if !ClientToScreen(hwnd, &mut origin).as_bool()
                || !ClientToScreen(hwnd, &mut bottom_right).as_bool()
            {
                return Err("转换游戏窗口屏幕坐标失败".to_string());
            }
            let w = (bottom_right.x - origin.x).max(0) as u32;
            let h = (bottom_right.y - origin.y).max(0) as u32;
            if w == 0 || h == 0 {
                return Err("游戏窗口客户区尺寸为 0".to_string());
            }
            Ok(ClientScreenBounds {
                origin: (origin.x, origin.y),
                size: (w, h),
            })
        }
    }

    fn make_key_input(vk: u16, extended: bool, key_up: bool) -> INPUT {
        let scan = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) as u16 };
        let mut flags = KEYBD_EVENT_FLAGS(0);
        if extended {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        if key_up {
            flags |= KEYEVENTF_KEYUP;
        }
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn make_mouse_button_input(flags: MOUSE_EVENT_FLAGS, mouse_data: u32) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: 0,
                    dy: 0,
                    mouseData: mouse_data,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn send_inputs_checked(inputs: &[INPUT]) -> Result<(), String> {
        if inputs.is_empty() {
            return Ok(());
        }
        let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
        if sent != inputs.len() as u32 {
            return Err(
                "系统拦截了模拟按键（若 FF14 或 WeGame 以管理员身份运行，请以管理员身份启动本助手）"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// RAII guard ensuring any pressed modifier keys (`Ctrl`/`Alt`/`Shift`) are unconditionally
    /// released even if focus changes mid-sequence or an error occurs.
    struct PressedModifiersGuard {
        pressed: Vec<u16>,
    }

    impl PressedModifiersGuard {
        fn press(mods: KeyModifiers) -> Result<Self, String> {
            let mut guard = Self {
                pressed: Vec::with_capacity(3),
            };
            for (enabled, vk) in [
                (mods.ctrl, VK_CONTROL.0),
                (mods.alt, VK_MENU.0),
                (mods.shift, VK_SHIFT.0),
            ] {
                if enabled {
                    send_inputs_checked(&[make_key_input(vk, false, false)])?;
                    guard.pressed.push(vk);
                }
            }
            Ok(guard)
        }

        fn has_any(&self) -> bool {
            !self.pressed.is_empty()
        }

        fn release_now(&mut self) {
            while let Some(vk) = self.pressed.pop() {
                let _ = send_inputs_checked(&[make_key_input(vk, false, true)]);
            }
        }
    }

    impl Drop for PressedModifiersGuard {
        fn drop(&mut self) {
            self.release_now();
        }
    }

    impl InputExecutor for WindowsInputExecutor {
        fn is_supported(&self) -> bool {
            true
        }

        fn execute(
            &mut self,
            target_native_id: &str,
            frame_size: (u32, u32),
            plan: &ResolvedDispatchPlan,
        ) -> Result<DispatchOutcome, String> {
            let hwnd = parse_hwnd(target_native_id)?;
            if !is_strict_target_foreground(hwnd) {
                return Ok(DispatchOutcome::NotForeground);
            }

            match *plan {
                ResolvedDispatchPlan::Shortcut(shortcut) => {
                    let modifiers = match shortcut {
                        TranslatedShortcut::Keyboard { modifiers, .. }
                        | TranslatedShortcut::Mouse { modifiers, .. } => modifiers,
                    };
                    let mut mod_guard = PressedModifiersGuard::press(modifiers)?;
                    if mod_guard.has_any() {
                        thread::sleep(Duration::from_millis(18));
                        if !is_strict_target_foreground(hwnd) {
                            mod_guard.release_now();
                            return Ok(DispatchOutcome::NotForeground);
                        }
                    }

                    match shortcut {
                        TranslatedShortcut::Keyboard { vk, extended, .. } => {
                            send_inputs_checked(&[make_key_input(vk, extended, false)])?;
                            thread::sleep(Duration::from_millis(28));
                            let _ = send_inputs_checked(&[make_key_input(vk, extended, true)]);
                        }
                        TranslatedShortcut::Mouse { button, .. } => {
                            let (down_flag, up_flag, data) = match button {
                                MouseShortcutButton::Middle => {
                                    (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, 0)
                                }
                                MouseShortcutButton::X1 => {
                                    (MOUSEEVENTF_XDOWN, MOUSEEVENTF_XUP, u32::from(XBUTTON1))
                                }
                                MouseShortcutButton::X2 => {
                                    (MOUSEEVENTF_XDOWN, MOUSEEVENTF_XUP, u32::from(XBUTTON2))
                                }
                            };
                            send_inputs_checked(&[make_mouse_button_input(down_flag, data)])?;
                            thread::sleep(Duration::from_millis(28));
                            let _ = send_inputs_checked(&[make_mouse_button_input(up_flag, data)]);
                        }
                    }

                    if mod_guard.has_any() {
                        thread::sleep(Duration::from_millis(12));
                    }
                    mod_guard.release_now();
                    Ok(DispatchOutcome::Sent)
                }
                ResolvedDispatchPlan::HotbarClick { rect } => {
                    if any_primary_mouse_button_held() {
                        return Ok(DispatchOutcome::MouseButtonsHeld);
                    }
                    let bounds = query_client_screen_bounds(hwnd)?;
                    let (cx, cy) = rect.center();
                    let (screen_x, screen_y) =
                        map_frame_point_to_screen(cx, cy, frame_size, bounds.origin, bounds.size)
                            .ok_or_else(|| "热键栏槽位坐标超出游戏窗口范围".to_string())?;

                    let mut saved_cursor = POINT::default();
                    let has_saved = unsafe { GetCursorPos(&mut saved_cursor).is_ok() };

                    unsafe {
                        SetCursorPos(screen_x, screen_y)
                            .map_err(|e| format!("移动光标至热键栏槽位失败: {e}"))?;
                    }
                    thread::sleep(Duration::from_millis(20));

                    if !is_strict_target_foreground(hwnd) || any_primary_mouse_button_held() {
                        if has_saved {
                            unsafe {
                                let _ = SetCursorPos(saved_cursor.x, saved_cursor.y);
                            }
                        }
                        return Ok(if !is_strict_target_foreground(hwnd) {
                            DispatchOutcome::NotForeground
                        } else {
                            DispatchOutcome::MouseButtonsHeld
                        });
                    }

                    let click_res =
                        send_inputs_checked(&[make_mouse_button_input(MOUSEEVENTF_LEFTDOWN, 0)]);
                    if let Err(err) = click_res {
                        if has_saved {
                            unsafe {
                                let _ = SetCursorPos(saved_cursor.x, saved_cursor.y);
                            }
                        }
                        return Err(err);
                    }
                    thread::sleep(Duration::from_millis(26));
                    let _ = send_inputs_checked(&[make_mouse_button_input(MOUSEEVENTF_LEFTUP, 0)]);
                    thread::sleep(Duration::from_millis(12));

                    if has_saved {
                        unsafe {
                            let _ = SetCursorPos(saved_cursor.x, saved_cursor.y);
                        }
                    }
                    Ok(DispatchOutcome::Sent)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_sim::{CrafterProfile, DoHJob, damaged_waterway_component_preset};
    use icexiv_data::dat::XivKeyCode;

    #[derive(Default)]
    struct MockExecutor {
        supported: bool,
        next_outcome: Option<Result<DispatchOutcome, String>>,
        calls: Vec<(String, (u32, u32), ResolvedDispatchPlan)>,
    }

    impl MockExecutor {
        fn ready() -> Self {
            Self {
                supported: true,
                next_outcome: Some(Ok(DispatchOutcome::Sent)),
                calls: Vec::new(),
            }
        }
    }

    impl InputExecutor for MockExecutor {
        fn is_supported(&self) -> bool {
            self.supported
        }

        fn execute(
            &mut self,
            target_native_id: &str,
            frame_size: (u32, u32),
            plan: &ResolvedDispatchPlan,
        ) -> Result<DispatchOutcome, String> {
            self.calls
                .push((target_native_id.to_string(), frame_size, *plan));
            self.next_outcome
                .clone()
                .unwrap_or(Ok(DispatchOutcome::Sent))
        }
    }

    fn sample_dispatch_table() -> SkillDispatchTable {
        let sc_1 = Shortcut {
            key: XivKeyCode(b'1'),
            modifiers: KeyModifiers::default(),
        };
        let sc_ctrl_2 = Shortcut {
            key: XivKeyCode(b'2'),
            modifiers: KeyModifiers {
                shift: false,
                ctrl: true,
                alt: false,
            },
        };
        let sc_3 = Shortcut {
            key: XivKeyCode(b'3'),
            modifiers: KeyModifiers::default(),
        };
        SkillDispatchTable::from_entries(
            DoHJob::Wvr,
            (1920, 1080),
            vec![
                (
                    ExpertAction::MuscleMemory,
                    ActionDispatch::Keybind {
                        shortcut: sc_1,
                        bar: 0,
                        slot: 0,
                        projected_rect: Some(PixelRect::new(400.0, 960.0, 44.0, 44.0)),
                    },
                ),
                (
                    ExpertAction::HeartAndSoul,
                    ActionDispatch::Keybind {
                        shortcut: sc_ctrl_2,
                        bar: 0,
                        slot: 1,
                        projected_rect: Some(PixelRect::new(450.0, 960.0, 44.0, 44.0)),
                    },
                ),
                (
                    ExpertAction::PreciseTouch,
                    ActionDispatch::Keybind {
                        shortcut: sc_3,
                        bar: 0,
                        slot: 2,
                        projected_rect: Some(PixelRect::new(500.0, 960.0, 44.0, 44.0)),
                    },
                ),
                (
                    ExpertAction::StellarSteadyHand,
                    ActionDispatch::HotbarClick {
                        bar: 255,
                        slot: 0,
                        projected_rect: PixelRect::new(900.0, 820.0, 48.0, 48.0),
                    },
                ),
            ],
        )
    }

    #[test]
    fn translate_xiv_shortcut_covers_standard_oem_numpad_extended_and_mouse_codes() {
        let mk = |code: u8, ctrl: bool, alt: bool, shift: bool| Shortcut {
            key: XivKeyCode(code),
            modifiers: KeyModifiers { shift, ctrl, alt },
        };

        assert_eq!(
            translate_xiv_shortcut(mk(b'1', true, false, true)),
            Some(TranslatedShortcut::Keyboard {
                vk: 0x31,
                extended: false,
                modifiers: KeyModifiers {
                    shift: true,
                    ctrl: true,
                    alt: false,
                },
            })
        );
        // Numpad 0 & Numpad / (extended)
        assert_eq!(
            translate_xiv_shortcut(mk(0x60, false, false, false)),
            Some(TranslatedShortcut::Keyboard {
                vk: 0x60,
                extended: false,
                modifiers: KeyModifiers::default(),
            })
        );
        assert_eq!(
            translate_xiv_shortcut(mk(0x6F, false, false, false)),
            Some(TranslatedShortcut::Keyboard {
                vk: 0x6F,
                extended: true,
                modifiers: KeyModifiers::default(),
            })
        );
        // NumLock (0x80 -> VK_NUMLOCK 0x90) & ScrollLock (0x81 -> VK_SCROLL 0x91)
        assert_eq!(
            translate_xiv_shortcut(mk(0x80, false, false, false)),
            Some(TranslatedShortcut::Keyboard {
                vk: 0x90,
                extended: true,
                modifiers: KeyModifiers::default(),
            })
        );
        assert_eq!(
            translate_xiv_shortcut(mk(0x81, false, false, false)),
            Some(TranslatedShortcut::Keyboard {
                vk: 0x91,
                extended: false,
                modifiers: KeyModifiers::default(),
            })
        );
        // Internal FFXIV OEM keys 0x82..=0x8C
        let oem_pairs = [
            (0x82, 0xBB), // '='
            (0x83, 0xBC), // ','
            (0x84, 0xBD), // '-'
            (0x85, 0xBE), // '.'
            (0x86, 0xBF), // '/'
            (0x87, 0xBA), // ';'
            (0x88, 0xC0), // '`'
            (0x89, 0xDB), // '['
            (0x8A, 0xDC), // '\'
            (0x8B, 0xDD), // ']'
            (0x8C, 0xDE), // '\''
        ];
        for (xiv, win_vk) in oem_pairs {
            assert_eq!(
                translate_xiv_shortcut(mk(xiv, false, false, false)),
                Some(TranslatedShortcut::Keyboard {
                    vk: win_vk,
                    extended: false,
                    modifiers: KeyModifiers::default(),
                }),
                "OEM mapping mismatch for 0x{xiv:02X}"
            );
        }
        // Mouse4 / Mouse5 side buttons
        assert_eq!(
            translate_xiv_shortcut(mk(0xA3, false, true, false)),
            Some(TranslatedShortcut::Mouse {
                button: MouseShortcutButton::X1,
                modifiers: KeyModifiers {
                    shift: false,
                    ctrl: false,
                    alt: true,
                },
            })
        );
        // Empty / Mouse1 / Gamepad rejected
        assert_eq!(translate_xiv_shortcut(mk(0x00, false, false, false)), None);
        assert_eq!(translate_xiv_shortcut(mk(0xA0, false, false, false)), None);
        assert_eq!(translate_xiv_shortcut(mk(0xA8, false, false, false)), None);
    }

    #[test]
    fn resolve_dispatch_plan_and_screen_mapping_handle_fallbacks_and_scaling() {
        let mut table = sample_dispatch_table().with_hotbar_hud_visibility(3, false);
        assert!(matches!(
            resolve_dispatch_plan(ExpertAction::MuscleMemory, &table),
            Ok(ResolvedDispatchPlan::Shortcut(_))
        ));
        assert!(matches!(
            resolve_dispatch_plan(ExpertAction::StellarSteadyHand, &table),
            Ok(ResolvedDispatchPlan::HotbarClick { .. })
        ));
        assert!(resolve_dispatch_plan(ExpertAction::ByregotsBlessing, &table).is_err());

        // Hidden hotbar without keybind cannot be clicked
        table = SkillDispatchTable::from_entries(
            DoHJob::Wvr,
            (1920, 1080),
            vec![(
                ExpertAction::Veneration,
                ActionDispatch::HotbarClick {
                    bar: 3,
                    slot: 0,
                    projected_rect: PixelRect::new(100.0, 200.0, 44.0, 44.0),
                },
            )],
        )
        .with_hotbar_hud_visibility(3, false);
        assert!(resolve_dispatch_plan(ExpertAction::Veneration, &table).is_err());

        // 1:1 and 1.5x scaled client rect mapping
        assert_eq!(
            map_frame_point_to_screen(960.0, 540.0, (1920, 1080), (100, 50), (1920, 1080)),
            Some((1060, 590))
        );
        assert_eq!(
            map_frame_point_to_screen(640.0, 360.0, (1280, 720), (0, 0), (1920, 1080)),
            Some((960, 540))
        );
        assert_eq!(
            map_frame_point_to_screen(-5.0, 100.0, (1920, 1080), (0, 0), (1920, 1080)),
            None
        );
    }

    #[test]
    fn autopilot_controller_opening_delay_foreground_gate_zero_step_and_retry_guards() {
        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            splendorous_good_bonus: true,
            ..CrafterProfile::default()
        };
        let spec = damaged_waterway_component_preset(&profile);
        let mut st = ExpertState::initial(&spec);
        let table = sample_dispatch_table();
        let mut ctrl = AutopilotController::new();
        let mut exec = MockExecutor::ready();

        // 1. Disabled -> zero dispatches
        let s0 = ctrl.tick(
            AutopilotTickInput {
                enabled: false,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::MuscleMemory),
                solve_step: Some(1),
                dispatch_table: Some(&table),
                now_ms: 1_000,
            },
            &mut exec,
        );
        assert_eq!(s0, AutopilotUiStatus::Disabled);
        assert!(exec.calls.is_empty());

        // 2. Step 1 opening settle delay (320ms): waits at t=1000..1200, fires once at t=1330
        let s_wait = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::MuscleMemory),
                solve_step: Some(1),
                dispatch_table: Some(&table),
                now_ms: 1_000,
            },
            &mut exec,
        );
        assert_eq!(s_wait, AutopilotUiStatus::Standby);
        assert!(exec.calls.is_empty());

        // At t=1350, FF14 is NOT foreground yet -> WaitingForeground without consuming attempt
        exec.next_outcome = Some(Ok(DispatchOutcome::NotForeground));
        let s_nofg = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::MuscleMemory),
                solve_step: Some(1),
                dispatch_table: Some(&table),
                now_ms: 1_350,
            },
            &mut exec,
        );
        assert_eq!(
            s_nofg,
            AutopilotUiStatus::WaitingForeground {
                action: ExpertAction::MuscleMemory
            }
        );

        // User switches to FF14 at t=1500 -> dispatches immediately (attempt #1)
        exec.calls.clear();
        exec.next_outcome = Some(Ok(DispatchOutcome::Sent));
        let s_sent = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::MuscleMemory),
                solve_step: Some(1),
                dispatch_table: Some(&table),
                now_ms: 1_500,
            },
            &mut exec,
        );
        assert_eq!(exec.calls.len(), 1);
        assert_eq!(
            s_sent,
            AutopilotUiStatus::Dispatched {
                step: 1,
                action: ExpertAction::MuscleMemory,
                via_click: false,
                attempt: 1,
            }
        );

        // 3. GCD dimming observed at t=1700 -> marks saw_casting_since_dispatch, zero extra presses,
        //    and blocks premature retry at t=2700 (inside 3300ms animation window!)
        let _ = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: true,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::MuscleMemory),
                solve_step: Some(1),
                dispatch_table: Some(&table),
                now_ms: 1_700,
            },
            &mut exec,
        );
        let _ = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::MuscleMemory),
                solve_step: Some(1),
                dispatch_table: Some(&table),
                now_ms: 2_700,
            },
            &mut exec,
        );
        assert_eq!(
            exec.calls.len(),
            1,
            "must never double-press during 2.5s animation after GCD dimming was observed"
        );

        // 4. Advance to Step 2 and execute a 0-step skill (`专心致志 HeartAndSoul`) followed on the
        //    SAME step #2 by `集中加工 PreciseTouch` -> both execute immediately without delay!
        st.step = 2;
        st.progress = 2_400;
        st.durability = 50;
        let _ = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::HeartAndSoul),
                solve_step: Some(2),
                dispatch_table: Some(&table),
                now_ms: 4_100,
            },
            &mut exec,
        );
        assert_eq!(exec.calls.len(), 2);

        // Same step #2, HeartAndSoul buff activates -> Top-1 changes to PreciseTouch
        st.buffs.heart_and_soul_available = false;
        st.buffs.heart_and_soul_active = true;
        let s_same_step = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::PreciseTouch),
                solve_step: Some(2),
                dispatch_table: Some(&table),
                now_ms: 5_600,
            },
            &mut exec,
        );
        assert_eq!(exec.calls.len(), 3);
        assert!(matches!(
            s_same_step,
            AutopilotUiStatus::Dispatched {
                step: 2,
                action: ExpertAction::PreciseTouch,
                ..
            }
        ));

        // 5. Unresponsive chat-box guard: in GcdDriven mode without GCD dimming, retries at +1150ms
        //    up to MAX_ATTEMPTS_PER_TURN (3), then pauses cleanly!
        let _ = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::PreciseTouch),
                solve_step: Some(2),
                dispatch_table: Some(&table),
                now_ms: 6_800, // attempt #2
            },
            &mut exec,
        );
        assert_eq!(exec.calls.len(), 4);
        let _ = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::PreciseTouch),
                solve_step: Some(2),
                dispatch_table: Some(&table),
                now_ms: 8_000, // attempt #3
            },
            &mut exec,
        );
        assert_eq!(exec.calls.len(), 5);
        let s_paused = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: Some(ExpertAction::PreciseTouch),
                solve_step: Some(2),
                dispatch_table: Some(&table),
                now_ms: 9_200, // capped -> Blocked!
            },
            &mut exec,
        );
        assert_eq!(exec.calls.len(), 5, "must stop spamming after 3 attempts");
        assert!(matches!(
            s_paused,
            AutopilotUiStatus::Blocked { is_error: true, .. }
        ));

        // 6. Terminal craft state -> CraftFinished with zero inputs
        st.progress = spec.max_progress;
        let s_term = ctrl.tick(
            AutopilotTickInput {
                enabled: true,
                target_native_id: Some("0x1234"),
                window_open: true,
                recipe_identified: true,
                is_casting_transition: false,
                drive_mode: TrackingDriveMode::GcdDriven,
                is_gamepad_mode: false,
                frame_size: (1920, 1080),
                spec: &spec,
                state: &st,
                top1_action: None,
                solve_step: None,
                dispatch_table: Some(&table),
                now_ms: 10_000,
            },
            &mut exec,
        );
        assert_eq!(s_term, AutopilotUiStatus::CraftFinished);
        assert_eq!(exec.calls.len(), 5);
    }

    #[test]
    fn autopilot_ui_header_toggle_preserves_zero_vertical_shift_and_sim_stepping() {
        use crate::render_audit::{
            collect_rect_shapes, collect_text_shapes, render_state_to_image,
        };
        use crate::sim_sandbox::SimScene;
        use crate::state::{AppState, Message};

        // 1. Default off on startup
        let live = AppState::audit_live_state(false, false);
        assert!(!live.autopilot_enabled);
        assert_eq!(live.live.autopilot_status, AutopilotUiStatus::Disabled);

        let p = live.palette();
        let card_radius = eframe::egui::CornerRadius::same(crate::theme::RADIUS_CARD);
        for (w, h) in [(1180u32, 820u32), (800u32, 640u32)] {
            let mut s_off = AppState::audit_live_state(false, false);
            let (_, out_off) = render_state_to_image(&mut s_off, w, h);

            let mut s_on = AppState::audit_live_state(false, false);
            s_on.update(Message::SetAutopilotEnabled(true));
            s_on.live.autopilot_status = AutopilotUiStatus::WaitingForeground {
                action: ExpertAction::PreparatoryTouch,
            };
            let (_, out_on) = render_state_to_image(&mut s_on, w, h);

            let texts_on = collect_text_shapes(&out_on);
            let t_mon = texts_on
                .iter()
                .find(|t| t.text == "实时监控")
                .expect("实时监控");
            let t_auto = texts_on
                .iter()
                .find(|t| t.text == "自动挡位")
                .unwrap_or_else(|| panic!("{w}x{h}: Topbar must render '自动挡位' label"));
            let t_wait = texts_on
                .iter()
                .find(|t| {
                    if w >= 1000 {
                        t.text == "等待游戏前台"
                    } else {
                        t.text == "等待游戏前台"
                            || (t.text.starts_with("等待") && t.text.ends_with('…'))
                    }
                })
                .unwrap_or_else(|| {
                    panic!("{w}x{h}: Topbar must render '等待游戏前台' status pill")
                });
            let t_dec = texts_on
                .iter()
                .find(|t| t.text == "决策推荐")
                .expect("决策推荐");
            assert!(
                t_auto.rect.min.y > t_mon.rect.max.y && t_auto.rect.max.y < t_dec.rect.min.y,
                "{w}x{h}: '自动挡位' must live inside topbar_card Row 2 (above decision_card)"
            );
            assert!(
                (t_auto.rect.center().y - t_wait.rect.center().y).abs() <= 4.0,
                "{w}x{h}: '自动挡位' and its status pill must align on topbar Row 2"
            );

            // Check zero text overlap across the entire topbar
            let topbar_texts: Vec<_> = texts_on
                .iter()
                .filter(|t| t.rect.max.y < t_dec.rect.min.y)
                .collect();
            for (i, a) in topbar_texts.iter().enumerate() {
                for b in &topbar_texts[(i + 1)..] {
                    assert!(
                        !a.rect.shrink(1.0).intersects(b.rect.shrink(1.0)),
                        "{w}x{h}: topbar overlap between {:?} ({:?}) and {:?} ({:?})",
                        a.text,
                        a.rect,
                        b.text,
                        b.rect
                    );
                }
            }

            // Both Topbar and Decision card heights must be invariant (<= 0.1px delta) between OFF and ON!
            let min_full_w = (w as f32 - crate::ui::SIDEBAR_WIDTH) * 0.85;
            let pane_card_heights = |out: &eframe::egui::FullOutput| -> (f32, f32) {
                let mut cards: Vec<_> = collect_rect_shapes(out)
                    .into_iter()
                    .filter(|r| {
                        r.fill == p.surface
                            && r.stroke_color == p.border
                            && r.corner_radius == card_radius
                            && r.rect.min.x >= crate::ui::SIDEBAR_WIDTH
                            && r.rect.height() >= 60.0
                            && r.rect.width() >= min_full_w
                    })
                    .map(|r| r.rect)
                    .collect();
                cards.sort_by(|a, b| a.min.y.total_cmp(&b.min.y));
                (cards[0].height(), cards[1].height())
            };
            let (top_off, dec_off) = pane_card_heights(&out_off);
            let (top_on, dec_on) = pane_card_heights(&out_on);
            assert!(
                (top_off - top_on).abs() <= 0.1 && (dec_off - dec_on).abs() <= 0.1,
                "{w}x{h}: toggling 自动挡 must cause 0px vertical shift (top: {top_off:.2} vs {top_on:.2}, dec: {dec_off:.2} vs {dec_on:.2})"
            );
        }

        // 2. `--sim` sandbox mode: enabling 自动挡 steps Top-1 automatically and halts on MissingHotbar
        let mut sim = AppState::new_for_sim(SimScene::MissingHotbar);
        sim.update(Message::SetAutopilotEnabled(true));
        assert!(matches!(
            sim.live.autopilot_status,
            AutopilotUiStatus::Blocked { .. }
        ));
    }
}
