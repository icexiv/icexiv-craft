use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use icexiv_data::dat::{AddonData, CommonDat, FfxivCfg, GearsetData, HotbarData, KeybindData};

use crate::control::{
    ControlDat, ControlMode, DEFAULT_CHARA_PARAM_DISP, DEFAULT_EXP_DISP, HudElement,
    parse_pad_mode_from_common_bytes,
};

/// Single-file change fingerprint: `(modified_time, byte_len)`.
/// Combining `mtime` with file byte length avoids missing same-second overwrites
/// on coarse-granularity filesystems.
pub type FileStamp = (Option<SystemTime>, Option<u64>);

/// Default retry count for transient mid-write `.DAT` / `FFXIV.cfg` reload failures.
pub const DEFAULT_RELOAD_MAX_RETRIES: usize = 3;

/// Default backoff between transient `.DAT` / `FFXIV.cfg` reload retries.
pub const DEFAULT_RELOAD_RETRY_BACKOFF: Duration = Duration::from_millis(30);

/// Read FFXIV UI color theme (`ColorThemeType`, `0..=7`) from `FFXIV.cfg`.
/// Defaults to `0` (Dark) when absent or out of range.
pub fn color_theme_type_from_cfg(cfg: &FfxivCfg) -> u8 {
    cfg.get("ColorThemeType")
        .and_then(|v| v.parse::<u8>().ok())
        .filter(|&t| t <= 7)
        .unwrap_or(0)
}

/// Read FFXIV UI asset resolution setting (`UiAssetType`, `0` = SD, `1` = HD) from `FFXIV.cfg`.
pub const fn ui_asset_type_from_cfg(cfg: &FfxivCfg) -> u32 {
    cfg.ui_asset_type
}

const FILE_BIT_FFXIV_CFG: u16 = 1 << 0;
const FILE_BIT_COMMON_DAT: u16 = 1 << 1;
const FILE_BIT_HOTBAR_DAT: u16 = 1 << 2;
const FILE_BIT_KEYBIND_DAT: u16 = 1 << 3;
const FILE_BIT_ADDON_DAT: u16 = 1 << 4;
const FILE_BIT_CONTROL0_DAT: u16 = 1 << 5;
const FILE_BIT_CONTROL1_DAT: u16 = 1 << 6;
const FILE_BIT_GEARSET_DAT: u16 = 1 << 7;

#[derive(Debug, thiserror::Error)]
pub enum ProfileLoadError {
    #[error("IO 错误 ({path}): {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("文件格式无效 ({file}): {reason}")]
    InvalidFormat { file: &'static str, reason: String },
}

impl From<icexiv_data::dat::Error> for ProfileLoadError {
    fn from(err: icexiv_data::dat::Error) -> Self {
        match err {
            icexiv_data::dat::Error::InvalidData { format, reason } => Self::InvalidFormat {
                file: format,
                reason: reason.to_string(),
            },
            icexiv_data::dat::Error::BudgetExceeded { format, what } => Self::InvalidFormat {
                file: format,
                reason: format!("{what} budget exceeded"),
            },
        }
    }
}

pub type ProfileResult<T> = std::result::Result<T, ProfileLoadError>;

/// 为 `icexiv_data::dat` 的纯格式解析类型提供只读文件加载入口
pub trait DatFile: Sized {
    fn from_file(path: &Path) -> ProfileResult<Self>;
}

fn file_label(path: &Path) -> &'static str {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return "DAT";
    };
    if name.eq_ignore_ascii_case("FFXIV.cfg") {
        "FFXIV.cfg"
    } else if name.eq_ignore_ascii_case("COMMON.DAT") {
        "COMMON.DAT"
    } else if name.eq_ignore_ascii_case("HOTBAR.DAT") {
        "HOTBAR.DAT"
    } else if name.eq_ignore_ascii_case("KEYBIND.DAT") {
        "KEYBIND.DAT"
    } else if name.eq_ignore_ascii_case("ADDON.DAT") {
        "ADDON.DAT"
    } else if name.eq_ignore_ascii_case("CONTROL0.DAT") {
        "CONTROL0.DAT"
    } else if name.eq_ignore_ascii_case("CONTROL1.DAT") {
        "CONTROL1.DAT"
    } else if name.eq_ignore_ascii_case("GEARSET.DAT") {
        "GEARSET.DAT"
    } else {
        "DAT"
    }
}

fn read_file_bytes(path: &Path) -> ProfileResult<Vec<u8>> {
    std::fs::read(path).map_err(|source| ProfileLoadError::Io {
        path: path.display().to_string(),
        source,
    })
}

fn read_non_empty_file_bytes(path: &Path) -> ProfileResult<Vec<u8>> {
    let bytes = read_file_bytes(path)?;
    if bytes.is_empty() {
        return Err(ProfileLoadError::InvalidFormat {
            file: file_label(path),
            reason: "file is empty (0 bytes; likely mid-write truncation)".to_string(),
        });
    }
    Ok(bytes)
}

fn file_stamp(path: &Path) -> FileStamp {
    match std::fs::metadata(path) {
        Ok(meta) => (meta.modified().ok(), Some(meta.len())),
        Err(_) => (None, None),
    }
}

fn read_required_stamp_non_empty(path: &Path) -> ProfileResult<FileStamp> {
    let meta = std::fs::metadata(path).map_err(|source| ProfileLoadError::Io {
        path: path.display().to_string(),
        source,
    })?;
    if meta.len() == 0 {
        return Err(ProfileLoadError::InvalidFormat {
            file: file_label(path),
            reason: "file is empty (0 bytes; likely mid-write truncation)".to_string(),
        });
    }
    Ok((meta.modified().ok(), Some(meta.len())))
}

impl DatFile for FfxivCfg {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_non_empty_file_bytes(path)?;
        Ok(Self::parse_bytes(&bytes)?)
    }
}

impl DatFile for CommonDat {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_non_empty_file_bytes(path)?;
        Ok(Self::parse_bytes(&bytes)?)
    }
}

impl DatFile for HotbarData {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_non_empty_file_bytes(path)?;
        Ok(Self::parse(&bytes)?)
    }
}

impl DatFile for KeybindData {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_non_empty_file_bytes(path)?;
        Ok(Self::parse(&bytes)?)
    }
}

impl DatFile for AddonData {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_non_empty_file_bytes(path)?;
        Ok(Self::parse(&bytes)?)
    }
}

impl DatFile for ControlDat {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_non_empty_file_bytes(path)?;
        Self::parse_bytes(&bytes)
    }
}

impl DatFile for GearsetData {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_non_empty_file_bytes(path)?;
        Ok(Self::parse(&bytes)?)
    }
}

/// 8 个核心配置文件的 `(mtime, byte_len)` 变更指纹（用于检测 FF14 落盘与同秒覆写）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileTimestamps {
    pub ffxiv_cfg: FileStamp,
    pub common_dat: FileStamp,
    pub hotbar_dat: FileStamp,
    pub keybind_dat: FileStamp,
    pub addon_dat: FileStamp,
    pub control0_dat: FileStamp,
    pub control1_dat: FileStamp,
    pub gearset_dat: FileStamp,
    /// Bitmask of files that failed with a transient load/truncation error on an earlier
    /// reload attempt and must be force-reloaded on the next check even if the rewritten
    /// file lands on the same coarse `(mtime, byte_len)` as the pre-truncation snapshot.
    pending_reload_mask: u16,
}

impl FileTimestamps {
    /// Returns `true` if any file failed transiently on a previous reload and still requires
    /// an unconditional retry regardless of `(mtime, byte_len)`.
    pub const fn has_pending_retries(&self) -> bool {
        self.pending_reload_mask != 0
    }

    const fn is_pending(&self, bit: u16) -> bool {
        (self.pending_reload_mask & bit) != 0
    }

    fn mark_pending(&mut self, bit: u16) {
        self.pending_reload_mask |= bit;
    }

    fn clear_pending(&mut self, bit: u16) {
        self.pending_reload_mask &= !bit;
    }

    fn needs_reload(&self, bit: u16, current: FileStamp, recorded: FileStamp) -> bool {
        self.is_pending(bit) || current != recorded
    }
}

/// 单个 FF14 角色的完整只读配置快照（底层二进制/文本解析来自 `icexiv-data::dat` 与本 crate 的 `control` 解析器）
#[derive(Debug, Clone)]
pub struct FfxivProfileSnapshot {
    pub config_dir: PathBuf,
    pub character_id: String,
    pub character_dir: PathBuf,
    pub cfg: FfxivCfg,
    pub common: CommonDat,
    pub hotbar: HotbarData,
    pub keybind: KeybindData,
    pub addon: AddonData,
    /// `COMMON.DAT` 中的 `PadMode`（`0` = 键鼠，`1` = 手柄；缺失默认键鼠）
    pub control_mode: ControlMode,
    /// `CONTROL0.DAT`（键鼠模式 HUD 显隐开关；文件缺失时为 `None`）
    pub control0: Option<ControlDat>,
    /// `CONTROL1.DAT`（手柄模式 HUD 显隐开关；文件缺失时为 `None`）
    pub control1: Option<ControlDat>,
    /// `GEARSET.DAT`（角色套装与当前激活装备快照；文件缺失时为 `None`）
    pub gearset: Option<GearsetData>,
    pub file_timestamps: FileTimestamps,
    pub loaded_at: SystemTime,
}

fn load_with_mtime<T: DatFile>(path: &Path) -> ProfileResult<(T, FileStamp)> {
    let stamp = read_required_stamp_non_empty(path)?;
    let value = T::from_file(path)?;
    Ok((value, stamp))
}

fn load_common_and_mode_with_mtime(
    path: &Path,
) -> ProfileResult<(CommonDat, ControlMode, FileStamp)> {
    let stamp = read_required_stamp_non_empty(path)?;
    let bytes = read_non_empty_file_bytes(path)?;
    let common = CommonDat::parse_bytes(&bytes)?;
    let control_mode = parse_pad_mode_from_common_bytes(&bytes)?;
    Ok((common, control_mode, stamp))
}

fn load_optional_with_mtime<T: DatFile>(path: &Path) -> ProfileResult<(Option<T>, FileStamp)> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            if meta.len() == 0 {
                return Err(ProfileLoadError::InvalidFormat {
                    file: file_label(path),
                    reason: "file is empty (0 bytes; likely mid-write truncation)".to_string(),
                });
            }
            let stamp = (meta.modified().ok(), Some(meta.len()));
            let value = T::from_file(path)?;
            Ok((Some(value), stamp))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok((None, (None, None))),
        Err(source) => Err(ProfileLoadError::Io {
            path: path.display().to_string(),
            source,
        }),
    }
}

fn retry_load<T, F, H>(
    file: &'static str,
    max_retries: usize,
    backoff: Duration,
    mut load_fn: F,
    on_retry: &mut H,
) -> ProfileResult<T>
where
    F: FnMut() -> ProfileResult<T>,
    H: FnMut(&'static str, usize),
{
    let mut attempt = 0usize;
    loop {
        match load_fn() {
            Ok(val) => return Ok(val),
            Err(err) => {
                if attempt >= max_retries {
                    return Err(err);
                }
                attempt += 1;
                if !backoff.is_zero() {
                    std::thread::sleep(backoff);
                }
                on_retry(file, attempt);
            }
        }
    }
}

impl FfxivProfileSnapshot {
    /// 只读加载指定配置根目录与角色 ID 下的全部核心配置
    pub fn load(config_dir: &Path, character_id: &str) -> ProfileResult<Self> {
        let character_dir = config_dir.join(character_id);
        let (cfg, ffxiv_cfg) = load_with_mtime::<FfxivCfg>(&config_dir.join("FFXIV.cfg"))?;
        let (common, control_mode, common_dat) =
            load_common_and_mode_with_mtime(&character_dir.join("COMMON.DAT"))?;
        let (hotbar, hotbar_dat) =
            load_with_mtime::<HotbarData>(&character_dir.join("HOTBAR.DAT"))?;
        let (keybind, keybind_dat) =
            load_with_mtime::<KeybindData>(&character_dir.join("KEYBIND.DAT"))?;
        let (addon, addon_dat) = load_with_mtime::<AddonData>(&character_dir.join("ADDON.DAT"))?;
        let (control0, control0_dat) =
            load_optional_with_mtime::<ControlDat>(&character_dir.join("CONTROL0.DAT"))?;
        let (control1, control1_dat) =
            load_optional_with_mtime::<ControlDat>(&character_dir.join("CONTROL1.DAT"))?;
        let (gearset, gearset_dat) =
            load_optional_with_mtime::<GearsetData>(&character_dir.join("GEARSET.DAT"))?;

        Ok(Self {
            config_dir: config_dir.to_path_buf(),
            character_id: character_id.to_string(),
            character_dir,
            cfg,
            common,
            hotbar,
            keybind,
            addon,
            control_mode,
            control0,
            control1,
            gearset,
            file_timestamps: FileTimestamps {
                ffxiv_cfg,
                common_dat,
                hotbar_dat,
                keybind_dat,
                addon_dat,
                control0_dat,
                control1_dat,
                gearset_dat,
                pending_reload_mask: 0,
            },
            loaded_at: SystemTime::now(),
        })
    }

    pub fn timestamps(&self) -> FileTimestamps {
        self.file_timestamps.clone()
    }

    /// 当前角色是否处于手柄模式（`COMMON.DAT` `PadMode == 1`）
    pub const fn is_gamepad_mode(&self) -> bool {
        self.control_mode.is_gamepad()
    }

    /// 返回当前生效控制模式对应的 `CONTROL0.DAT`（键鼠）或 `CONTROL1.DAT`（手柄）
    pub fn active_control_dat(&self) -> Option<&ControlDat> {
        match self.control_mode {
            ControlMode::KeyboardMouse => self.control0.as_ref(),
            ControlMode::Gamepad => self.control1.as_ref(),
        }
    }

    /// 查询零基标准热键栏 `bar_0_based`（`0..=9`）当前是否可见。
    ///
    /// 权威数据源严格为 `COMMON.DAT` (`PadMode`) 选中的 `CONTROL0.DAT` / `CONTROL1.DAT` 中的
    /// `HotbarDisp` 10-bit 位掩码；不再信任 `ADDON.DAT` `default_entries` 中的 `visibility`（`+0x19`）。
    /// 若 `CONTROL*.DAT` 文件或 `HotbarDisp` 键缺失，则回退 FF14 出厂默认值（键鼠 `0x0003`，手柄 `0x0000`）。
    pub fn is_hotbar_visible(&self, bar_0_based: u8) -> bool {
        if bar_0_based >= 10 {
            return false;
        }
        let mask = self
            .active_control_dat()
            .and_then(|c| c.hotbar_disp)
            .unwrap_or_else(|| self.control_mode.default_hotbar_disp());
        ((mask >> bar_0_based) & 1) != 0
    }

    /// 查询受 `CONTROL0/1.DAT` 管理的 HUD 控件当前是否可见。
    ///
    /// - `Hotbar(0..=9)` -> `HotbarDisp` 对应位（缺失回退 FF14 出厂默认）
    /// - `ParameterWidget` (`_ParameterWidget`) -> `CharaParamDisp`（缺失默认 `true`）
    /// - `ExpBar` (`_Exp`) -> `ExpDisp`（缺失默认 `true`）
    /// - `ActionContents` (`_ActionContents`) -> 无 `CONTROL*.DAT` 显隐开关，静态返回 `true`（由副本运行时态控制）
    pub fn is_hud_element_visible(&self, element: HudElement) -> bool {
        match element {
            HudElement::Hotbar(bar) => self.is_hotbar_visible(bar),
            HudElement::ParameterWidget => self
                .active_control_dat()
                .and_then(|c| c.chara_param_disp)
                .unwrap_or(DEFAULT_CHARA_PARAM_DISP),
            HudElement::ExpBar => self
                .active_control_dat()
                .and_then(|c| c.exp_disp)
                .unwrap_or(DEFAULT_EXP_DISP),
            HudElement::ActionContents => true,
        }
    }

    /// 按 `ADDON.DAT` 窗口名查询对应的权威 HUD 可见性。
    /// 对非 `CONTROL*.DAT` 管理的弹窗（如 `Synthesis`、`Character`）返回 `true`。
    pub fn is_addon_hud_visible(&self, addon_name: &str) -> bool {
        match HudElement::from_addon_name(addon_name) {
            Some(element) => self.is_hud_element_visible(element),
            None => true,
        }
    }

    /// 快速检查核心配置文件的 `(mtime, byte_len)` 是否有任意变化，或存在待重试的瞬时失败文件
    pub fn has_any_file_changed(&self) -> bool {
        self.file_timestamps.has_pending_retries()
            || file_stamp(&self.config_dir.join("FFXIV.cfg")) != self.file_timestamps.ffxiv_cfg
            || file_stamp(&self.character_dir.join("COMMON.DAT")) != self.file_timestamps.common_dat
            || file_stamp(&self.character_dir.join("HOTBAR.DAT")) != self.file_timestamps.hotbar_dat
            || file_stamp(&self.character_dir.join("KEYBIND.DAT"))
                != self.file_timestamps.keybind_dat
            || file_stamp(&self.character_dir.join("ADDON.DAT")) != self.file_timestamps.addon_dat
            || file_stamp(&self.character_dir.join("CONTROL0.DAT"))
                != self.file_timestamps.control0_dat
            || file_stamp(&self.character_dir.join("CONTROL1.DAT"))
                != self.file_timestamps.control1_dat
            || file_stamp(&self.character_dir.join("GEARSET.DAT"))
                != self.file_timestamps.gearset_dat
    }

    /// 仅在任一底层文件 `(mtime, byte_len)` 发生变化（或前次瞬时失败待重试）时按需重载对应文件，返回是否有更新。
    ///
    /// 内置 0 字节空文件防护与瞬时截断/共享锁重试（默认最多重试 3 次，每次间隔 30ms）；
    /// 若重试耗尽仍失败，严格保留对应字段原有有效快照与时间戳，并记录待重试标记，避免后续落盘
    /// 命中同粗粒度 `(mtime, byte_len)` 时被跳过。
    pub fn reload_if_changed(&mut self) -> ProfileResult<bool> {
        self.reload_if_changed_with_retry(DEFAULT_RELOAD_MAX_RETRIES, DEFAULT_RELOAD_RETRY_BACKOFF)
    }

    /// 可配置重试次数与退避间隔的增量安全重载入口。
    ///
    /// 每个发生变化或前次瞬时失败的文件独立尝试最多 `1 + max_retries` 次；单文件失败时保持其既有快照与
    /// `FileTimestamps` 戳记不变并标记待重试，其余已成功更新的文件仍会生效，并在最后返回首个失败错误。
    pub fn reload_if_changed_with_retry(
        &mut self,
        max_retries: usize,
        backoff: Duration,
    ) -> ProfileResult<bool> {
        self.reload_if_changed_with_retry_inner(max_retries, backoff, |_, _| {})
    }

    fn reload_if_changed_with_retry_inner<H>(
        &mut self,
        max_retries: usize,
        backoff: Duration,
        mut on_retry: H,
    ) -> ProfileResult<bool>
    where
        H: FnMut(&'static str, usize),
    {
        let mut changed = false;
        let mut first_err: Option<ProfileLoadError> = None;

        let cfg_path = self.config_dir.join("FFXIV.cfg");
        if self.file_timestamps.needs_reload(
            FILE_BIT_FFXIV_CFG,
            file_stamp(&cfg_path),
            self.file_timestamps.ffxiv_cfg,
        ) {
            match retry_load(
                "FFXIV.cfg",
                max_retries,
                backoff,
                || load_with_mtime::<FfxivCfg>(&cfg_path),
                &mut on_retry,
            ) {
                Ok((cfg, stamp)) => {
                    self.cfg = cfg;
                    self.file_timestamps.ffxiv_cfg = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_FFXIV_CFG);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_FFXIV_CFG);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let common_path = self.character_dir.join("COMMON.DAT");
        if self.file_timestamps.needs_reload(
            FILE_BIT_COMMON_DAT,
            file_stamp(&common_path),
            self.file_timestamps.common_dat,
        ) {
            match retry_load(
                "COMMON.DAT",
                max_retries,
                backoff,
                || load_common_and_mode_with_mtime(&common_path),
                &mut on_retry,
            ) {
                Ok((common, control_mode, stamp)) => {
                    self.common = common;
                    self.control_mode = control_mode;
                    self.file_timestamps.common_dat = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_COMMON_DAT);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_COMMON_DAT);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let hotbar_path = self.character_dir.join("HOTBAR.DAT");
        if self.file_timestamps.needs_reload(
            FILE_BIT_HOTBAR_DAT,
            file_stamp(&hotbar_path),
            self.file_timestamps.hotbar_dat,
        ) {
            match retry_load(
                "HOTBAR.DAT",
                max_retries,
                backoff,
                || load_with_mtime::<HotbarData>(&hotbar_path),
                &mut on_retry,
            ) {
                Ok((hotbar, stamp)) => {
                    self.hotbar = hotbar;
                    self.file_timestamps.hotbar_dat = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_HOTBAR_DAT);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_HOTBAR_DAT);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let keybind_path = self.character_dir.join("KEYBIND.DAT");
        if self.file_timestamps.needs_reload(
            FILE_BIT_KEYBIND_DAT,
            file_stamp(&keybind_path),
            self.file_timestamps.keybind_dat,
        ) {
            match retry_load(
                "KEYBIND.DAT",
                max_retries,
                backoff,
                || load_with_mtime::<KeybindData>(&keybind_path),
                &mut on_retry,
            ) {
                Ok((keybind, stamp)) => {
                    self.keybind = keybind;
                    self.file_timestamps.keybind_dat = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_KEYBIND_DAT);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_KEYBIND_DAT);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let addon_path = self.character_dir.join("ADDON.DAT");
        if self.file_timestamps.needs_reload(
            FILE_BIT_ADDON_DAT,
            file_stamp(&addon_path),
            self.file_timestamps.addon_dat,
        ) {
            match retry_load(
                "ADDON.DAT",
                max_retries,
                backoff,
                || load_with_mtime::<AddonData>(&addon_path),
                &mut on_retry,
            ) {
                Ok((addon, stamp)) => {
                    self.addon = addon;
                    self.file_timestamps.addon_dat = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_ADDON_DAT);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_ADDON_DAT);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let control0_path = self.character_dir.join("CONTROL0.DAT");
        if self.file_timestamps.needs_reload(
            FILE_BIT_CONTROL0_DAT,
            file_stamp(&control0_path),
            self.file_timestamps.control0_dat,
        ) {
            match retry_load(
                "CONTROL0.DAT",
                max_retries,
                backoff,
                || load_optional_with_mtime::<ControlDat>(&control0_path),
                &mut on_retry,
            ) {
                Ok((control0, stamp)) => {
                    self.control0 = control0;
                    self.file_timestamps.control0_dat = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_CONTROL0_DAT);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_CONTROL0_DAT);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let control1_path = self.character_dir.join("CONTROL1.DAT");
        if self.file_timestamps.needs_reload(
            FILE_BIT_CONTROL1_DAT,
            file_stamp(&control1_path),
            self.file_timestamps.control1_dat,
        ) {
            match retry_load(
                "CONTROL1.DAT",
                max_retries,
                backoff,
                || load_optional_with_mtime::<ControlDat>(&control1_path),
                &mut on_retry,
            ) {
                Ok((control1, stamp)) => {
                    self.control1 = control1;
                    self.file_timestamps.control1_dat = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_CONTROL1_DAT);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_CONTROL1_DAT);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let gearset_path = self.character_dir.join("GEARSET.DAT");
        if self.file_timestamps.needs_reload(
            FILE_BIT_GEARSET_DAT,
            file_stamp(&gearset_path),
            self.file_timestamps.gearset_dat,
        ) {
            match retry_load(
                "GEARSET.DAT",
                max_retries,
                backoff,
                || load_optional_with_mtime::<GearsetData>(&gearset_path),
                &mut on_retry,
            ) {
                Ok((gearset, stamp)) => {
                    self.gearset = gearset;
                    self.file_timestamps.gearset_dat = stamp;
                    self.file_timestamps.clear_pending(FILE_BIT_GEARSET_DAT);
                    changed = true;
                }
                Err(err) => {
                    self.file_timestamps.mark_pending(FILE_BIT_GEARSET_DAT);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        if changed {
            self.loaded_at = SystemTime::now();
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn bump_mtime(path: &Path, offset_secs: u64) {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open for set_modified");
        let target = SystemTime::now() + Duration::from_secs(offset_secs);
        f.set_modified(target).expect("set_modified");
    }

    fn minimal_addon_with_zero_vis_bars() -> Vec<u8> {
        let mk_entry = |name: &str, vis: u8| {
            let mut b = [0u8; 32];
            let crc = icexiv_data::dat::addon::addon_name_crc(name);
            b[0..4].copy_from_slice(&crc.to_le_bytes());
            b[4..8].copy_from_slice(&50.0f32.to_le_bytes());
            b[8..12].copy_from_slice(&90.0f32.to_le_bytes());
            b[12..16].copy_from_slice(&1.0f32.to_le_bytes());
            b[16..20].copy_from_slice(&0x0100u32.to_le_bytes());
            b[20..22].copy_from_slice(&624u16.to_le_bytes());
            b[22..24].copy_from_slice(&72u16.to_le_bytes());
            b[24] = 7; // BottomCenter
            b[25] = vis;
            b[27] = 255;
            b
        };
        let entries = [
            mk_entry("_ActionBar", 0),
            mk_entry("_ActionBar01", 0),
            mk_entry("_ActionBar02", 0),
            mk_entry("_ActionBar07", 1), // stale vis=1 in ADDON.DAT
            mk_entry("_ParameterWidget", 0),
            mk_entry("_Exp", 0),
        ];
        let mut raw = vec![0u8; 0x70];
        raw[16..20].copy_from_slice(b"ADDN");
        raw[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for e in &entries {
            raw.extend_from_slice(e);
        }
        raw
    }

    fn minimal_hotbar_bytes() -> Vec<u8> {
        let mut raw = vec![0u8; 0x10];
        raw[0x00..0x02].copy_from_slice(&0x0002u16.to_le_bytes());
        raw[0x02..0x04].copy_from_slice(&0x0003u16.to_le_bytes());
        raw[0x04..0x08].copy_from_slice(&0u32.to_le_bytes());
        raw[0x08..0x0C].copy_from_slice(&0u32.to_le_bytes());
        raw
    }

    fn minimal_keybind_bytes() -> Vec<u8> {
        let mut raw = vec![0u8; 0x10];
        raw[0x00..0x02].copy_from_slice(&0x0004u16.to_le_bytes());
        raw[0x02..0x04].copy_from_slice(&0x0001u16.to_le_bytes());
        raw
    }

    fn write_base_profile(root: &Path, char_id: &str, common_text: &str) -> PathBuf {
        let char_dir = root.join(char_id);
        std::fs::create_dir_all(&char_dir).expect("create char dir");
        std::fs::write(
            root.join("FFXIV.cfg"),
            "UiBaseScale\t2\nUiHighScale\t0\nScreenWidth\t1920\nScreenHeight\t1080\n",
        )
        .expect("write cfg");
        std::fs::write(char_dir.join("COMMON.DAT"), common_text).expect("write common");
        std::fs::write(char_dir.join("HOTBAR.DAT"), minimal_hotbar_bytes()).expect("write hb");
        std::fs::write(char_dir.join("KEYBIND.DAT"), minimal_keybind_bytes()).expect("write kb");
        std::fs::write(
            char_dir.join("ADDON.DAT"),
            minimal_addon_with_zero_vis_bars(),
        )
        .expect("write addon");
        char_dir
    }

    #[test]
    fn snapshot_loads_control0_control1_pad_mode_and_hot_reloads() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let char_id = "FFXIV_CHR0040000000000001";
        let char_dir = write_base_profile(tmp.path(), char_id, "<GamePad Settings>\nPadMode\t0\n");

        let control0_path = char_dir.join("CONTROL0.DAT");
        let control1_path = char_dir.join("CONTROL1.DAT");
        std::fs::write(
            &control0_path,
            "<Target Settings>\nHotbarDisp\t3\nCharaParamDisp\t1\nExpDisp\t0\n",
        )
        .expect("write control0");
        std::fs::write(
            &control1_path,
            "<Target Settings>\nHotbarDisp\t4\nCharaParamDisp\t0\nExpDisp\t1\n",
        )
        .expect("write control1");

        let mut snap = FfxivProfileSnapshot::load(tmp.path(), char_id).expect("load snapshot");
        assert!(!snap.is_gamepad_mode());
        assert!(snap.is_hotbar_visible(0));
        assert!(snap.is_hotbar_visible(1));
        assert!(!snap.is_hotbar_visible(2));
        // Even though ADDON.DAT had stale vis=1 on _ActionBar07, CONTROL0.DAT HotbarDisp=3 wins!
        assert!(!snap.is_hotbar_visible(7));
        assert!(snap.is_hud_element_visible(HudElement::ParameterWidget));
        assert!(!snap.is_hud_element_visible(HudElement::ExpBar));
        assert!(snap.is_hud_element_visible(HudElement::ActionContents));
        assert!(!snap.has_any_file_changed());

        // 1. Modify CONTROL0.DAT HotbarDisp -> 895 (0b11_0111_1111, hides bar 8 / idx 7)
        std::fs::write(
            &control0_path,
            "<Target Settings>\nHotbarDisp\t895\nCharaParamDisp\t1\nExpDisp\t1\n",
        )
        .expect("rewrite control0");
        bump_mtime(&control0_path, 10);
        assert!(snap.has_any_file_changed());
        assert!(snap.reload_if_changed().expect("reload control0"));
        assert!(!snap.has_any_file_changed());
        assert!(snap.is_hotbar_visible(2));
        assert!(snap.is_hotbar_visible(6));
        assert!(!snap.is_hotbar_visible(7));
        assert!(snap.is_hotbar_visible(8));
        assert!(snap.is_hud_element_visible(HudElement::ExpBar));

        // 2. Switch COMMON.DAT PadMode -> 1 (Gamepad) -> now queries CONTROL1.DAT (HotbarDisp=4)
        let common_path = char_dir.join("COMMON.DAT");
        std::fs::write(&common_path, "<GamePad Settings>\nPadMode\t1\n").expect("write padmode 1");
        bump_mtime(&common_path, 20);
        assert!(snap.has_any_file_changed());
        assert!(snap.reload_if_changed().expect("reload common"));
        assert!(snap.is_gamepad_mode());
        assert!(!snap.is_hotbar_visible(0));
        assert!(!snap.is_hotbar_visible(1));
        assert!(snap.is_hotbar_visible(2));
        assert!(!snap.is_hud_element_visible(HudElement::ParameterWidget));
        assert!(snap.is_hud_element_visible(HudElement::ExpBar));

        // 3. Modify CONTROL1.DAT HotbarDisp -> 0
        std::fs::write(
            &control1_path,
            "<Target Settings>\nHotbarDisp\t0\nCharaParamDisp\t1\nExpDisp\t1\n",
        )
        .expect("rewrite control1");
        bump_mtime(&control1_path, 30);
        assert!(snap.has_any_file_changed());
        assert!(snap.reload_if_changed().expect("reload control1"));
        assert!(!snap.is_hotbar_visible(2));
        assert!(snap.is_hud_element_visible(HudElement::ParameterWidget));
    }

    #[test]
    fn snapshot_missing_control_files_fallback_and_detect_creation_deletion() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let char_id = "FFXIV_CHR0040000000000002";
        let char_dir = write_base_profile(tmp.path(), char_id, "HotbarCommon01\t0\n");

        // Neither CONTROL0.DAT nor CONTROL1.DAT exists: keyboard/mouse factory default 0x0003
        let mut snap = FfxivProfileSnapshot::load(tmp.path(), char_id).expect("load snapshot");
        assert!(!snap.is_gamepad_mode());
        assert!(snap.control0.is_none());
        assert!(snap.control1.is_none());
        assert!(snap.is_hotbar_visible(0));
        assert!(snap.is_hotbar_visible(1));
        assert!(!snap.is_hotbar_visible(2));
        assert!(!snap.is_hotbar_visible(7));
        assert!(snap.is_hud_element_visible(HudElement::ParameterWidget));
        assert!(snap.is_hud_element_visible(HudElement::ExpBar));
        assert!(!snap.has_any_file_changed());

        // Creating CONTROL0.DAT later triggers hot-reload
        let control0_path = char_dir.join("CONTROL0.DAT");
        std::fs::write(&control0_path, "HotbarDisp\t21\n").expect("create control0"); // 0b10101 -> bars 0, 2, 4
        assert!(snap.has_any_file_changed());
        assert!(snap.reload_if_changed().expect("reload created control0"));
        assert!(snap.is_hotbar_visible(0));
        assert!(!snap.is_hotbar_visible(1));
        assert!(snap.is_hotbar_visible(2));
        assert!(snap.is_hotbar_visible(4));

        // Deleting CONTROL0.DAT reverts cleanly to factory defaults
        std::fs::remove_file(&control0_path).expect("remove control0");
        assert!(snap.has_any_file_changed());
        assert!(snap.reload_if_changed().expect("reload removed control0"));
        assert!(snap.control0.is_none());
        assert!(snap.is_hotbar_visible(0));
        assert!(snap.is_hotbar_visible(1));
        assert!(!snap.is_hotbar_visible(2));
    }

    #[test]
    fn empty_files_rejected_without_clobbering_and_retry_recovers_when_valid_bytes_appear() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let char_id = "FFXIV_CHR0040000000000003";
        let char_dir = write_base_profile(tmp.path(), char_id, "<GamePad Settings>\nPadMode\t1\n");
        let control0_path = char_dir.join("CONTROL0.DAT");
        std::fs::write(&control0_path, "HotbarDisp\t21\n").expect("write control0");

        let mut snap = FfxivProfileSnapshot::load(tmp.path(), char_id).expect("load snapshot");
        assert!(snap.is_gamepad_mode());
        assert_eq!(snap.cfg.screen_width, 1920);
        assert_eq!(snap.control0.as_ref().and_then(|c| c.hotbar_disp), Some(21));

        let orig_common_stamp = snap.file_timestamps.common_dat;
        let orig_cfg_stamp = snap.file_timestamps.ffxiv_cfg;
        let orig_ctrl0_stamp = snap.file_timestamps.control0_dat;

        // 1. Truncate COMMON.DAT, FFXIV.cfg, and CONTROL0.DAT to 0 bytes (simulating CREATE_ALWAYS).
        let common_path = char_dir.join("COMMON.DAT");
        let cfg_path = tmp.path().join("FFXIV.cfg");
        std::fs::write(&common_path, b"").expect("truncate common");
        std::fs::write(&cfg_path, b"").expect("truncate cfg");
        std::fs::write(&control0_path, b"").expect("truncate control0");

        // Zero-retry check fails immediately and preserves ALL previous valid fields & stamps.
        let err = snap
            .reload_if_changed_with_retry(0, Duration::ZERO)
            .expect_err("0-byte files must be rejected");
        assert!(
            matches!(err, ProfileLoadError::InvalidFormat { .. }),
            "expected InvalidFormat for 0-byte file, got {err:?}"
        );
        assert!(
            snap.is_gamepad_mode(),
            "COMMON.DAT empty truncation must not clobber PadMode"
        );
        assert_eq!(
            snap.cfg.screen_width, 1920,
            "FFXIV.cfg empty truncation must not clobber ScreenWidth"
        );
        assert_eq!(
            snap.control0.as_ref().and_then(|c| c.hotbar_disp),
            Some(21),
            "CONTROL0.DAT empty truncation must not clobber HotbarDisp"
        );
        assert_eq!(snap.file_timestamps.common_dat, orig_common_stamp);
        assert_eq!(snap.file_timestamps.ffxiv_cfg, orig_cfg_stamp);
        assert_eq!(snap.file_timestamps.control0_dat, orig_ctrl0_stamp);
        assert!(snap.file_timestamps.has_pending_retries());
        assert!(snap.has_any_file_changed());

        // 2. Restore FFXIV.cfg (same byte length as 1920x1080, explicitly pinned to orig_mtime
        //    to reproduce Linux coarse mtime ticks) and CONTROL0.DAT, while keeping COMMON.DAT
        //    truncated until the retry hook triggers a synchronized background writer thread.
        std::fs::write(
            &cfg_path,
            "UiBaseScale\t2\nUiHighScale\t0\nScreenWidth\t2560\nScreenHeight\t1440\n",
        )
        .expect("rewrite cfg");
        if let Some(orig_cfg_mtime) = orig_cfg_stamp.0 {
            let f = std::fs::OpenOptions::new()
                .write(true)
                .open(&cfg_path)
                .expect("open cfg for set_modified");
            f.set_modified(orig_cfg_mtime)
                .expect("pin cfg mtime to pre-truncation tick");
        }
        std::fs::write(&control0_path, "HotbarDisp\t7\n").expect("rewrite control0");

        let (trigger_tx, trigger_rx) = std::sync::mpsc::channel::<()>();
        let (written_tx, written_rx) = std::sync::mpsc::channel::<()>();
        let common_path_writer = common_path.clone();
        let writer = std::thread::spawn(move || {
            trigger_rx
                .recv()
                .expect("retry hook must signal writer thread");
            std::fs::write(&common_path_writer, "<GamePad Settings>\nPadMode\t0\n")
                .expect("write valid common after transient truncation");
            written_tx.send(()).expect("ack common write");
        });

        let mut retry_events = Vec::new();
        let reloaded = snap
            .reload_if_changed_with_retry_inner(
                DEFAULT_RELOAD_MAX_RETRIES,
                Duration::ZERO,
                |file, attempt| {
                    retry_events.push((file, attempt));
                    if file == "COMMON.DAT" && attempt == 1 {
                        trigger_tx.send(()).expect("signal writer");
                        written_rx.recv().expect("wait for writer ack");
                    }
                },
            )
            .expect("retry should succeed once valid bytes appear");
        writer.join().expect("writer thread");

        assert_eq!(retry_events, vec![("COMMON.DAT", 1)]);
        assert!(reloaded);
        assert!(!snap.is_gamepad_mode());
        assert_eq!(snap.cfg.screen_width, 2560);
        assert_eq!(snap.control0.as_ref().and_then(|c| c.hotbar_disp), Some(7));
        assert!(!snap.file_timestamps.has_pending_retries());
        assert!(!snap.has_any_file_changed());
    }

    #[test]
    fn same_mtime_and_same_length_overwrite_after_truncation_is_never_skipped() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let char_id = "FFXIV_CHR0040000000000005";
        let char_dir = write_base_profile(tmp.path(), char_id, "<GamePad Settings>\nPadMode\t1\n");
        let cfg_path = tmp.path().join("FFXIV.cfg");
        let common_path = char_dir.join("COMMON.DAT");
        let control0_path = char_dir.join("CONTROL0.DAT");
        std::fs::write(&control0_path, "HotbarDisp\t21\n").expect("write initial control0");

        let mut snap = FfxivProfileSnapshot::load(tmp.path(), char_id).expect("load snapshot");
        let orig_cfg_stamp = snap.file_timestamps.ffxiv_cfg;
        let orig_common_stamp = snap.file_timestamps.common_dat;
        let orig_ctrl0_stamp = snap.file_timestamps.control0_dat;

        // Simulate transient 0-byte truncation observed by a reload attempt that exhausts retries.
        std::fs::write(&cfg_path, b"").expect("truncate cfg");
        std::fs::write(&common_path, b"").expect("truncate common");
        std::fs::write(&control0_path, b"").expect("truncate control0");

        let err = snap
            .reload_if_changed_with_retry(0, Duration::ZERO)
            .expect_err("0-byte truncation must fail");
        assert!(matches!(err, ProfileLoadError::InvalidFormat { .. }));
        assert!(snap.file_timestamps.has_pending_retries());

        // Rewrite all three files with DIFFERENT valid values of the EXACT SAME byte length,
        // and explicitly pin each file's mtime back to its pre-truncation mtime.
        let new_cfg = "UiBaseScale\t2\nUiHighScale\t0\nScreenWidth\t2560\nScreenHeight\t1440\n";
        let new_common = "<GamePad Settings>\nPadMode\t0\n";
        let new_ctrl0 = "HotbarDisp\t42\n";
        assert_eq!(Some(new_cfg.len() as u64), orig_cfg_stamp.1);
        assert_eq!(Some(new_common.len() as u64), orig_common_stamp.1);
        assert_eq!(Some(new_ctrl0.len() as u64), orig_ctrl0_stamp.1);

        for (path, content, orig_stamp) in [
            (&cfg_path, new_cfg, orig_cfg_stamp),
            (&common_path, new_common, orig_common_stamp),
            (&control0_path, new_ctrl0, orig_ctrl0_stamp),
        ] {
            std::fs::write(path, content).expect("rewrite same-len content");
            let f = std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .expect("open for set_modified");
            f.set_modified(orig_stamp.0.expect("orig mtime"))
                .expect("pin exact original mtime");
            drop(f);
            assert_eq!(
                file_stamp(path),
                orig_stamp,
                "raw (mtime, len) stamp must match pre-truncation stamp for {}",
                path.display()
            );
        }

        // Pending retry bitmask ensures neither has_any_file_changed() nor reload_if_changed()
        // skips these files despite identical (mtime, byte_len).
        assert!(snap.has_any_file_changed());
        assert!(
            snap.reload_if_changed()
                .expect("public reload_if_changed must force-reload pending files")
        );
        assert_eq!(snap.cfg.screen_width, 2560);
        assert!(!snap.is_gamepad_mode());
        assert_eq!(snap.control0.as_ref().and_then(|c| c.hotbar_disp), Some(42));
        assert!(!snap.file_timestamps.has_pending_retries());
        assert!(!snap.has_any_file_changed());
        assert!(
            !snap
                .reload_if_changed()
                .expect("subsequent reload is no-op")
        );
    }

    #[test]
    fn gearset_dat_loads_hot_reloads_and_preserves_state_on_zero_byte_truncation() {
        use crate::gearset::{GEARSET_FLAG_EXISTS, GearsetData};

        let tmp = tempfile::tempdir().expect("tempdir");
        let char_id = "FFXIV_CHR0040000000000006";
        let char_dir = write_base_profile(tmp.path(), char_id, "<GamePad Settings>\nPadMode\t0\n");

        // Initially absent -> gearset is None
        let mut snap = FfxivProfileSnapshot::load(tmp.path(), char_id).expect("load snapshot");
        assert!(snap.gearset.is_none());
        assert!(!snap.has_any_file_changed());

        // Write valid synced GEARSET.DAT with WVR (cj=13) + 1.75x MainHand (49153)
        let gearset_path = char_dir.join("GEARSET.DAT");
        let mut gs1 = GearsetData {
            current_gearset_index: 4,
            has_unsaved_changes: false,
            ..Default::default()
        };
        gs1.entries[4].id = 4;
        gs1.entries[4].name = "裁衣".to_string();
        gs1.entries[4].class_job_id = 13;
        gs1.entries[4].flags = GEARSET_FLAG_EXISTS;
        gs1.entries[4].items[0].item_id = 49153;
        std::fs::write(&gearset_path, gs1.to_bytes()).expect("write gearset 1");

        assert!(snap.has_any_file_changed());
        assert!(snap.reload_if_changed().expect("reload created gearset"));
        let active1 = snap
            .gearset
            .as_ref()
            .and_then(GearsetData::synced_active_gearset)
            .expect("synced gearset 1");
        assert_eq!(active1.class_job_id, 13);
        assert_eq!(active1.main_hand().base_item_id(), 49153);
        let orig_gs_stamp = snap.file_timestamps.gearset_dat;

        // Simulate 0-byte mid-write truncation -> fails without clearing valid gearset, marks pending retry
        std::fs::write(&gearset_path, b"").expect("truncate gearset");
        let err = snap
            .reload_if_changed_with_retry(0, Duration::ZERO)
            .expect_err("0-byte GEARSET.DAT must fail");
        assert!(matches!(
            err,
            ProfileLoadError::InvalidFormat {
                file: "GEARSET.DAT",
                ..
            }
        ));
        assert!(snap.file_timestamps.has_pending_retries());
        assert_eq!(
            snap.gearset
                .as_ref()
                .and_then(GearsetData::synced_active_gearset)
                .map(|e| e.main_hand().base_item_id()),
            Some(49153),
            "0-byte truncation must preserve previous valid gearset"
        );

        // Rewrite GEARSET.DAT with same byte length (45,689) and same pinned mtime, now unsaved/changed weapon
        let mut gs2 = gs1.clone();
        gs2.entries[4].items[0].item_id = 38715; // 1.50x tool
        gs2.has_unsaved_changes = true;
        std::fs::write(&gearset_path, gs2.to_bytes()).expect("write gearset 2");
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&gearset_path)
            .expect("open gearset");
        f.set_modified(orig_gs_stamp.0.expect("orig mtime"))
            .expect("pin original mtime");
        drop(f);
        assert_eq!(file_stamp(&gearset_path), orig_gs_stamp);

        // pending_reload_mask guarantees reload happens despite identical (mtime, byte_len)
        assert!(snap.has_any_file_changed());
        assert!(snap.reload_if_changed().expect("reload pending gearset"));
        let reloaded = snap.gearset.as_ref().expect("gearset present");
        assert!(reloaded.has_unsaved_changes);
        assert!(reloaded.synced_active_gearset().is_none());
        assert_eq!(
            reloaded
                .active_gearset()
                .map(|e| e.main_hand().base_item_id()),
            Some(38715)
        );
        assert!(!snap.file_timestamps.has_pending_retries());
    }

    #[test]
    fn file_stamp_detects_same_mtime_byte_len_change() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let char_id = "FFXIV_CHR0040000000000004";
        let char_dir = write_base_profile(tmp.path(), char_id, "<GamePad Settings>\nPadMode\t0\n");
        let control0_path = char_dir.join("CONTROL0.DAT");
        std::fs::write(&control0_path, "HotbarDisp\t3\n").expect("write initial control0");

        let mut snap = FfxivProfileSnapshot::load(tmp.path(), char_id).expect("load snapshot");
        let (orig_mtime, orig_len) = snap.file_timestamps.control0_dat;
        let orig_mtime = orig_mtime.expect("mtime available");
        assert_eq!(orig_len, Some("HotbarDisp\t3\n".len() as u64));
        assert!(!snap.is_hotbar_visible(2));

        // Overwrite with a different size and explicitly pin mtime back to the exact original timestamp.
        let new_content = "HotbarDisp\t895\n";
        assert_ne!(new_content.len() as u64, orig_len.unwrap());
        std::fs::write(&control0_path, new_content).expect("overwrite control0");
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&control0_path)
            .expect("open for set_modified");
        f.set_modified(orig_mtime).expect("pin exact same mtime");
        drop(f);

        assert!(
            snap.has_any_file_changed(),
            "(mtime, byte_len) must detect same-mtime size change"
        );
        assert!(snap.reload_if_changed().expect("reload same-mtime update"));
        assert!(snap.is_hotbar_visible(2));
        assert_eq!(
            snap.file_timestamps.control0_dat.1,
            Some(new_content.len() as u64)
        );
        assert!(!snap.has_any_file_changed());
    }

    #[test]
    fn color_theme_and_ui_asset_type_parse_from_cfg() {
        let cfg = FfxivCfg::parse("ColorThemeType\t7\nUiAssetType\t1\n").expect("parse cfg");
        assert_eq!(color_theme_type_from_cfg(&cfg), 7);
        assert_eq!(ui_asset_type_from_cfg(&cfg), 1);

        let missing = FfxivCfg::parse("ScreenWidth\t1920\n").expect("parse cfg");
        assert_eq!(color_theme_type_from_cfg(&missing), 0);
        assert_eq!(ui_asset_type_from_cfg(&missing), 0);

        let out_of_range = FfxivCfg::parse("ColorThemeType\t99\n").expect("parse cfg");
        assert_eq!(color_theme_type_from_cfg(&out_of_range), 0);
    }

    #[test]
    fn optional_real_local_characters_control_dat_read_only_check() {
        let Some(config_dir) = std::env::var_os("ICEXIV_TEST_FFXIV_CONFIG_DIR").map(PathBuf::from)
        else {
            return;
        };
        if !config_dir.is_dir() {
            return;
        }
        let mut char_ids: Vec<String> = std::fs::read_dir(&config_dir)
            .expect("read config dir")
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter(|n| n.starts_with("FFXIV_CHR"))
            .collect();
        char_ids.sort();
        assert!(!char_ids.is_empty());

        for char_id in &char_ids {
            let snap = FfxivProfileSnapshot::load(&config_dir, char_id)
                .unwrap_or_else(|e| panic!("failed to load {char_id}: {e}"));
            let visible_bars: Vec<u8> = (0..10u8)
                .filter(|&b| snap.is_hotbar_visible(b))
                .map(|b| b + 1)
                .collect();
            let active_mask = snap
                .active_control_dat()
                .and_then(|c| c.hotbar_disp)
                .unwrap_or_else(|| snap.control_mode.default_hotbar_disp());
            for bar in 0..10u8 {
                assert_eq!(
                    snap.is_hotbar_visible(bar),
                    ((active_mask >> bar) & 1) != 0,
                    "{char_id} bar {} visibility must strictly match active CONTROL*.DAT HotbarDisp={active_mask}",
                    bar + 1
                );
            }
            eprintln!(
                "[real-readonly] {char_id}: pad_mode={:?} control0={:?} control1={:?} visible_bars={visible_bars:?} param={} exp={}",
                snap.control_mode,
                snap.control0,
                snap.control1,
                snap.is_hud_element_visible(HudElement::ParameterWidget),
                snap.is_hud_element_visible(HudElement::ExpBar),
            );
        }
    }
}
