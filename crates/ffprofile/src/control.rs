use crate::profile::{ProfileLoadError, ProfileResult};

const CONTROL_FORMAT: &str = "CONTROL.DAT";
const COMMON_FORMAT: &str = "COMMON.DAT";
const MAX_TEXT_CONFIG_BYTES: usize = 2 * 1024 * 1024;

/// FF14 factory default `HotbarDisp` bitmask for keyboard/mouse mode (`CONTROL0.DAT`).
/// Verified in `ffxiv_dx11.exe` (`0x1400abe7f`): `0x0003` (standard hotbars 1 and 2 visible).
pub const DEFAULT_HOTBAR_DISP_KEYBOARD: u16 = 0x0003;

/// FF14 factory default `HotbarDisp` bitmask for gamepad mode (`CONTROL1.DAT`).
/// Standard hotbars 1..=10 are hidden by default when gamepad Cross Hotbar is active.
pub const DEFAULT_HOTBAR_DISP_GAMEPAD: u16 = 0x0000;

/// FF14 factory default `CharaParamDisp` (`_ParameterWidget`, `0x1400b0944`): visible (`1`).
pub const DEFAULT_CHARA_PARAM_DISP: bool = true;

/// FF14 factory default `ExpDisp` (`_Exp`, `0x1400b0982`): visible (`1`).
pub const DEFAULT_EXP_DISP: bool = true;

/// Bitmask covering the 10 standard hotbars (`_ActionBar` .. `_ActionBar09`).
pub const HOTBAR_DISP_MASK: u16 = 0x03FF;

/// Control mode from `COMMON.DAT` (`PadMode`: `0` = keyboard/mouse, `1` = gamepad).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ControlMode {
    #[default]
    KeyboardMouse = 0,
    Gamepad = 1,
}

impl ControlMode {
    pub const fn is_gamepad(self) -> bool {
        matches!(self, Self::Gamepad)
    }

    pub const fn default_hotbar_disp(self) -> u16 {
        match self {
            Self::KeyboardMouse => DEFAULT_HOTBAR_DISP_KEYBOARD,
            Self::Gamepad => DEFAULT_HOTBAR_DISP_GAMEPAD,
        }
    }
}

/// HUD elements whose visibility is governed by `CONTROL0.DAT` / `CONTROL1.DAT`
/// (verified against `ffxiv_dx11.exe` table `0x14212b2a0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HudElement {
    /// Standard hotbar `0..=9` (`_ActionBar`, `_ActionBar01` .. `_ActionBar09`) -> `HotbarDisp` bit `bar`.
    Hotbar(u8),
    /// Parameter bar (`_ParameterWidget`) -> `CharaParamDisp` (`1` = visible, `0` = hidden).
    ParameterWidget,
    /// Experience bar (`_Exp`) -> `ExpDisp` (`1` = visible, `0` = hidden).
    ExpBar,
    /// Duty Action bar (`_ActionContents`).
    /// Has no visibility toggle key in `CONTROL0/1.DAT`; shown dynamically in duties/cosmic zones.
    ActionContents,
}

impl HudElement {
    /// Maps an `ADDON.DAT` window name to the corresponding [`HudElement`], if tracked.
    pub fn from_addon_name(name: &str) -> Option<Self> {
        match name {
            "_ActionBar" => Some(Self::Hotbar(0)),
            "_ActionBar01" => Some(Self::Hotbar(1)),
            "_ActionBar02" => Some(Self::Hotbar(2)),
            "_ActionBar03" => Some(Self::Hotbar(3)),
            "_ActionBar04" => Some(Self::Hotbar(4)),
            "_ActionBar05" => Some(Self::Hotbar(5)),
            "_ActionBar06" => Some(Self::Hotbar(6)),
            "_ActionBar07" => Some(Self::Hotbar(7)),
            "_ActionBar08" => Some(Self::Hotbar(8)),
            "_ActionBar09" => Some(Self::Hotbar(9)),
            "_ParameterWidget" => Some(Self::ParameterWidget),
            "_Exp" => Some(Self::ExpBar),
            "_ActionContents" => Some(Self::ActionContents),
            _ => None,
        }
    }
}

/// Parsed HUD visibility switches from `CONTROL0.DAT` (keyboard/mouse) or `CONTROL1.DAT` (gamepad).
///
/// Fields are `Option<...>` so callers can distinguish an explicitly configured key from a missing
/// key (which falls back to FF14's factory default for the active [`ControlMode`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ControlDat {
    /// `HotbarDisp`: 10-bit visibility mask for standard hotbars 1..=10 (bit `i` = bar `i + 1`).
    pub hotbar_disp: Option<u16>,
    /// `CharaParamDisp`: `_ParameterWidget` visibility (`1` = visible, `0` = hidden).
    pub chara_param_disp: Option<bool>,
    /// `ExpDisp`: `_Exp` visibility (`1` = visible, `0` = hidden).
    pub exp_disp: Option<bool>,
}

impl ControlDat {
    /// Convenience constructor with an explicit `HotbarDisp` bitmask (masked to 10 bits).
    pub const fn with_hotbar_disp(mask: u16) -> Self {
        Self {
            hotbar_disp: Some(mask & HOTBAR_DISP_MASK),
            chara_param_disp: None,
            exp_disp: None,
        }
    }

    /// Parses plain-text tab/whitespace-separated `CONTROL0.DAT` or `CONTROL1.DAT` content.
    pub fn parse(text: &str) -> ProfileResult<Self> {
        if text.len() > MAX_TEXT_CONFIG_BYTES {
            return Err(ProfileLoadError::InvalidFormat {
                file: CONTROL_FORMAT,
                reason: "input budget exceeded".to_string(),
            });
        }

        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut parsed = Self::default();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('<') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next() else { continue };

            match key {
                "HotbarDisp" => {
                    if let Ok(raw) = val.parse::<u32>() {
                        parsed.hotbar_disp = Some((raw as u16) & HOTBAR_DISP_MASK);
                    }
                }
                "CharaParamDisp" => {
                    if let Ok(raw) = val.parse::<u32>() {
                        parsed.chara_param_disp = Some(raw != 0);
                    }
                }
                "ExpDisp" => {
                    if let Ok(raw) = val.parse::<u32>() {
                        parsed.exp_disp = Some(raw != 0);
                    }
                }
                _ => {}
            }
        }
        Ok(parsed)
    }

    /// Parses UTF-8 bytes of `CONTROL0.DAT` or `CONTROL1.DAT`.
    pub fn parse_bytes(bytes: &[u8]) -> ProfileResult<Self> {
        if bytes.len() > MAX_TEXT_CONFIG_BYTES {
            return Err(ProfileLoadError::InvalidFormat {
                file: CONTROL_FORMAT,
                reason: "input budget exceeded".to_string(),
            });
        }
        let text = std::str::from_utf8(bytes).map_err(|_| ProfileLoadError::InvalidFormat {
            file: CONTROL_FORMAT,
            reason: "invalid UTF-8".to_string(),
        })?;
        Self::parse(text)
    }

    /// Effective 10-bit `HotbarDisp` bitmask, falling back to the FF14 factory default for `mode`.
    pub const fn effective_hotbar_disp(&self, mode: ControlMode) -> u16 {
        match self.hotbar_disp {
            Some(mask) => mask & HOTBAR_DISP_MASK,
            None => mode.default_hotbar_disp(),
        }
    }

    /// Returns whether zero-based standard hotbar `bar_0_based` (`0..=9`) is visible under `mode`.
    pub const fn is_hotbar_visible(&self, bar_0_based: u8, mode: ControlMode) -> bool {
        if bar_0_based >= 10 {
            return false;
        }
        let mask = self.effective_hotbar_disp(mode);
        ((mask >> bar_0_based) & 1) != 0
    }

    /// Returns whether `_ParameterWidget` is visible (`CharaParamDisp`, default `true`).
    pub const fn is_chara_param_visible(&self) -> bool {
        match self.chara_param_disp {
            Some(v) => v,
            None => DEFAULT_CHARA_PARAM_DISP,
        }
    }

    /// Returns whether `_Exp` is visible (`ExpDisp`, default `true`).
    pub const fn is_exp_visible(&self) -> bool {
        match self.exp_disp {
            Some(v) => v,
            None => DEFAULT_EXP_DISP,
        }
    }
}

/// Parses `PadMode` (`0` = keyboard/mouse, `1` = gamepad; defaults to `0` if absent)
/// from plain-text `COMMON.DAT`.
pub fn parse_pad_mode_from_common_str(text: &str) -> ProfileResult<ControlMode> {
    if text.len() > MAX_TEXT_CONFIG_BYTES {
        return Err(ProfileLoadError::InvalidFormat {
            file: COMMON_FORMAT,
            reason: "input budget exceeded".to_string(),
        });
    }

    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('<') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val) = parts.next() else { continue };
        if key == "PadMode" {
            return Ok(if val.parse::<u32>().unwrap_or(0) != 0 {
                ControlMode::Gamepad
            } else {
                ControlMode::KeyboardMouse
            });
        }
    }
    Ok(ControlMode::KeyboardMouse)
}

/// Parses `PadMode` from UTF-8 `COMMON.DAT` bytes.
pub fn parse_pad_mode_from_common_bytes(bytes: &[u8]) -> ProfileResult<ControlMode> {
    if bytes.len() > MAX_TEXT_CONFIG_BYTES {
        return Err(ProfileLoadError::InvalidFormat {
            file: COMMON_FORMAT,
            reason: "input budget exceeded".to_string(),
        });
    }
    let text = std::str::from_utf8(bytes).map_err(|_| ProfileLoadError::InvalidFormat {
        file: COMMON_FORMAT,
        reason: "invalid UTF-8".to_string(),
    })?;
    parse_pad_mode_from_common_str(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_control_dat_tab_separated_keys() {
        let sample =
            "\u{feff}\n<Target Settings>\nHotbarDisp\t895\nCharaParamDisp\t1\nExpDisp\t0\n";
        let ctrl = ControlDat::parse(sample).expect("parse control");
        assert_eq!(ctrl.hotbar_disp, Some(895)); // 0b11_0111_1111 -> bar 8 (idx 7) hidden
        assert_eq!(ctrl.chara_param_disp, Some(true));
        assert_eq!(ctrl.exp_disp, Some(false));
        assert!(ctrl.is_hotbar_visible(0, ControlMode::KeyboardMouse));
        assert!(ctrl.is_hotbar_visible(6, ControlMode::KeyboardMouse));
        assert!(!ctrl.is_hotbar_visible(7, ControlMode::KeyboardMouse));
        assert!(ctrl.is_hotbar_visible(8, ControlMode::KeyboardMouse));
        assert!(ctrl.is_hotbar_visible(9, ControlMode::KeyboardMouse));
        assert!(!ctrl.is_hotbar_visible(10, ControlMode::KeyboardMouse));
        assert!(ctrl.is_chara_param_visible());
        assert!(!ctrl.is_exp_visible());
    }

    #[test]
    fn parse_control_dat_missing_keys_uses_factory_defaults() {
        let ctrl = ControlDat::parse("<Charcter Settings>\nMoveMode\t1\n").expect("parse");
        assert_eq!(ctrl.hotbar_disp, None);
        assert_eq!(ctrl.chara_param_disp, None);
        assert_eq!(ctrl.exp_disp, None);

        // Keyboard/mouse factory default: hotbars 1 & 2 (0, 1) visible, 3..10 hidden
        assert!(ctrl.is_hotbar_visible(0, ControlMode::KeyboardMouse));
        assert!(ctrl.is_hotbar_visible(1, ControlMode::KeyboardMouse));
        for bar in 2..10u8 {
            assert!(!ctrl.is_hotbar_visible(bar, ControlMode::KeyboardMouse));
        }

        // Gamepad factory default: standard hotbars 1..10 hidden
        for bar in 0..10u8 {
            assert!(!ctrl.is_hotbar_visible(bar, ControlMode::Gamepad));
        }

        assert!(ctrl.is_chara_param_visible());
        assert!(ctrl.is_exp_visible());
    }

    #[test]
    fn parse_pad_mode_from_common_dat() {
        assert_eq!(
            parse_pad_mode_from_common_str("<GamePad Settings>\nPadMode\t0\n").unwrap(),
            ControlMode::KeyboardMouse
        );
        assert_eq!(
            parse_pad_mode_from_common_str("<GamePad Settings>\nPadMode\t1\n").unwrap(),
            ControlMode::Gamepad
        );
        assert_eq!(
            parse_pad_mode_from_common_str("HotbarCommon01\t0\n").unwrap(),
            ControlMode::KeyboardMouse
        );
    }
}
