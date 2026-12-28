#![cfg_attr(not(target_os = "windows"), forbid(unsafe_code))]

//! Cross-platform FFXIV profile utilities:
//! - Installation and `FFXIV_CHR*` character directory locator ([`FfxivDataLocator`])
//! - Read-only `.DAT` / `FFXIV.cfg` snapshot loader ([`FfxivProfileSnapshot`])
//! - `ADDON.DAT` + `FFXIV.cfg` UI geometry projector ([`AddonGeometryProjector`])

pub mod control;
pub mod geometry;
pub mod locator;
pub mod profile;
pub mod watcher;

pub use control::{
    ControlDat, ControlMode, DEFAULT_CHARA_PARAM_DISP, DEFAULT_EXP_DISP,
    DEFAULT_HOTBAR_DISP_GAMEPAD, DEFAULT_HOTBAR_DISP_KEYBOARD, HOTBAR_DISP_MASK, HudElement,
    parse_pad_mode_from_common_bytes, parse_pad_mode_from_common_str,
};
pub use geometry::{AddonGeometryProjector, DutyActionLayoutMode, GeometryCalibration, PixelRect};
pub use icexiv_data::dat::{HotbarCommandType, Shortcut};
#[cfg(target_os = "linux")]
pub use locator::LinuxDataLocator;
#[cfg(target_os = "macos")]
pub use locator::MacosDataLocator;
#[cfg(target_os = "windows")]
pub use locator::WindowsDataLocator;
pub use locator::{
    CharacterDir, ConfigDirResolveError, EorzeaConfigSnippet, FfxivDataLocator, LocatedPath,
    LocationSource, ResolvedConfigDir, config_dir_from_process_path, config_dirs_from_game_dir,
    default_data_locator, discover_characters, find_ffxiv_config_in_wine_prefix,
    game_dir_from_config_dir, game_dir_from_process_path, is_valid_config_dir,
    locate_windows_config_dirs_from_roots, parse_eorzea_config, parse_steam_libraryfolders_vdf,
    parse_xivlauncher_game_path, parse_xlcore_launcher_ini_game_path, resolve_config_dir_input,
    sanitize_path_input,
};
pub use profile::{
    DEFAULT_RELOAD_MAX_RETRIES, DEFAULT_RELOAD_RETRY_BACKOFF, DatFile, FfxivProfileSnapshot,
    FileStamp, FileTimestamps, ProfileLoadError, ProfileResult,
};
pub use watcher::{
    DEFAULT_DEBOUNCE_DURATION, DEFAULT_MAX_WAIT_DURATION, DatFileWatcher, FALLBACK_POLL_INTERVAL,
    WATCHED_CHARACTER_FILES, WATCHED_CONFIG_FILES,
};
