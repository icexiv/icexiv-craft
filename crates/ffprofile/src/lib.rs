#![cfg_attr(not(target_os = "windows"), forbid(unsafe_code))]

//! Cross-platform FFXIV profile and game-asset utilities:
//! - Installation and `FFXIV_CHR*` character directory locator (`profile` feature)
//! - Read-only `.DAT` / `FFXIV.cfg` snapshot loader (`profile` feature)
//! - `ADDON.DAT` + `FFXIV.cfg` UI geometry projector (`profile` feature)
//! - Unified synchronous SqPack reader & lazy `.fdt` font atlas (`sqpack` feature)
//! - Unified [`FfxivGameFiles`] entrypoint (`profile` + `sqpack` features)

#[cfg(feature = "profile")]
pub mod control;
#[cfg(all(feature = "profile", feature = "sqpack"))]
pub mod game;
#[cfg(feature = "profile")]
pub mod gearset;
#[cfg(feature = "profile")]
pub mod geometry;
#[cfg(feature = "profile")]
pub mod locator;
#[cfg(feature = "profile")]
pub mod profile;
#[cfg(feature = "sqpack")]
pub mod sqpack;
#[cfg(feature = "profile")]
pub mod watcher;

#[cfg(feature = "profile")]
pub use control::{
    ControlDat, ControlMode, DEFAULT_CHARA_PARAM_DISP, DEFAULT_EXP_DISP,
    DEFAULT_HOTBAR_DISP_GAMEPAD, DEFAULT_HOTBAR_DISP_KEYBOARD, HOTBAR_DISP_MASK, HudElement,
    parse_pad_mode_from_common_bytes, parse_pad_mode_from_common_str,
};
#[cfg(all(feature = "profile", feature = "sqpack"))]
pub use game::{CharacterProfileStore, FfxivGameFiles, GameFilesError, SqPackResources};
#[cfg(feature = "profile")]
pub use gearset::{
    DOH_CLASS_JOB_ID_MAX, DOH_CLASS_JOB_ID_MIN, DOH_SOUL_CRYSTAL_ITEM_ID_BASE,
    GEARSET_CURRENT_VERSION, GEARSET_ENTRY_SIZE_LEGACY, GEARSET_ENTRY_SIZE_V6D, GEARSET_FILE_ID,
    GEARSET_FLAG_DISPLAY_FACEWEAR, GEARSET_FLAG_DISPLAY_HEADGEAR, GEARSET_FLAG_DISPLAY_WEAPON,
    GEARSET_FLAG_EXISTS, GEARSET_FLAG_HAS_EQUIP_MISMATCH, GEARSET_FLAG_VISOR_TOGGLED,
    GEARSET_INDEX_NONE, GEARSET_ITEM_COUNT, GEARSET_ITEM_SIZE, GEARSET_SLOT_COUNT,
    GEARSET_USER_SLOT_LIMIT, GEARSET_VERSION_GLAMOUR_PLATE, GEARSET_VERSION_GLASSES,
    GEARSET_XOR_KEY, GEARSET_XOR_MARKER, GearsetData, GearsetEntry, GearsetEntryExt,
    GearsetEquipSlot, GearsetItem, doh_soul_crystal_item_id, gearset_has_soul_crystal,
    gearset_is_doh_specialist, gearset_soul_crystal_base_item_id,
};
#[cfg(feature = "profile")]
pub use geometry::{AddonGeometryProjector, DutyActionLayoutMode, GeometryCalibration, PixelRect};
#[cfg(feature = "profile")]
pub use icexiv_data::dat::{HotbarCommandType, Shortcut};
#[cfg(all(feature = "profile", target_os = "linux"))]
pub use locator::LinuxDataLocator;
#[cfg(all(feature = "profile", target_os = "macos"))]
pub use locator::MacosDataLocator;
#[cfg(all(feature = "profile", target_os = "windows"))]
pub use locator::WindowsDataLocator;
#[cfg(feature = "profile")]
pub use locator::{
    CharacterDir, ConfigDirResolveError, EorzeaConfigSnippet, FfxivDataLocator, LocatedPath,
    LocationSource, ResolvedConfigDir, config_dir_from_process_path, config_dirs_from_game_dir,
    default_data_locator, discover_characters, find_ffxiv_config_in_wine_prefix,
    game_dir_from_config_dir, game_dir_from_process_path, is_valid_config_dir,
    locate_windows_config_dirs_from_roots, parse_eorzea_config, parse_steam_libraryfolders_vdf,
    parse_xivlauncher_game_path, parse_xlcore_launcher_ini_game_path, resolve_config_dir_input,
    sanitize_path_input,
};
#[cfg(feature = "profile")]
pub use profile::{
    DEFAULT_RELOAD_MAX_RETRIES, DEFAULT_RELOAD_RETRY_BACKOFF, DatFile, FfxivProfileSnapshot,
    FileStamp, FileTimestamps, ProfileLoadError, ProfileResult, color_theme_type_from_cfg,
    ui_asset_type_from_cfg,
};
#[cfg(feature = "sqpack")]
pub use sqpack::{
    DEFAULT_INDEX_CACHE_BYTES, DEFAULT_MAX_READ_BYTES, DEFAULT_MAX_TEX_DECODE_BYTES,
    DecodedTexture, FontAtlasLayout, GlyphBitmap, LazyFontAtlas, SqPackError, SqPackReader,
    SyncLocalFile, SyncLocalPackSource, block_on_ready, icon_tex_path, read_game_version,
    resolve_sqpack_dir, resolve_themed_uld_tex_path, uld_tex_path,
};
#[cfg(feature = "profile")]
pub use watcher::{
    DEFAULT_DEBOUNCE_DURATION, DEFAULT_MAX_WAIT_DURATION, DatFileWatcher, FALLBACK_POLL_INTERVAL,
    WATCHED_CHARACTER_FILES, WATCHED_CONFIG_FILES,
};
