use std::path::{Path, PathBuf};
use std::time::SystemTime;

use icexiv_data::dat::{AddonData, CommonDat, FfxivCfg, HotbarData, KeybindData};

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

fn read_file_bytes(path: &Path) -> ProfileResult<Vec<u8>> {
    std::fs::read(path).map_err(|source| ProfileLoadError::Io {
        path: path.display().to_string(),
        source,
    })
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

impl DatFile for FfxivCfg {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_file_bytes(path)?;
        Ok(Self::parse_bytes(&bytes)?)
    }
}

impl DatFile for CommonDat {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_file_bytes(path)?;
        Ok(Self::parse_bytes(&bytes)?)
    }
}

impl DatFile for HotbarData {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_file_bytes(path)?;
        Ok(Self::parse(&bytes)?)
    }
}

impl DatFile for KeybindData {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_file_bytes(path)?;
        Ok(Self::parse(&bytes)?)
    }
}

impl DatFile for AddonData {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_file_bytes(path)?;
        Ok(Self::parse(&bytes)?)
    }
}

/// 5 个核心配置文件的最后修改时间（用于检测 FF14 周期节流落盘或切图强刷）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileTimestamps {
    pub ffxiv_cfg: Option<SystemTime>,
    pub common_dat: Option<SystemTime>,
    pub hotbar_dat: Option<SystemTime>,
    pub keybind_dat: Option<SystemTime>,
    pub addon_dat: Option<SystemTime>,
}

/// 单个 FF14 角色的完整只读配置快照（底层二进制/文本解析来自 `icexiv-data::dat`）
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
    pub file_timestamps: FileTimestamps,
    pub loaded_at: SystemTime,
}

fn load_with_mtime<T: DatFile>(path: &Path) -> ProfileResult<(T, Option<SystemTime>)> {
    let modified = file_mtime(path);
    let value = T::from_file(path)?;
    Ok((value, modified))
}

impl FfxivProfileSnapshot {
    /// 只读加载指定配置根目录与角色 ID 下的全部核心配置
    pub fn load(config_dir: &Path, character_id: &str) -> ProfileResult<Self> {
        let character_dir = config_dir.join(character_id);
        let (cfg, ffxiv_cfg) = load_with_mtime::<FfxivCfg>(&config_dir.join("FFXIV.cfg"))?;
        let (common, common_dat) = load_with_mtime::<CommonDat>(&character_dir.join("COMMON.DAT"))?;
        let (hotbar, hotbar_dat) =
            load_with_mtime::<HotbarData>(&character_dir.join("HOTBAR.DAT"))?;
        let (keybind, keybind_dat) =
            load_with_mtime::<KeybindData>(&character_dir.join("KEYBIND.DAT"))?;
        let (addon, addon_dat) = load_with_mtime::<AddonData>(&character_dir.join("ADDON.DAT"))?;

        Ok(Self {
            config_dir: config_dir.to_path_buf(),
            character_id: character_id.to_string(),
            character_dir,
            cfg,
            common,
            hotbar,
            keybind,
            addon,
            file_timestamps: FileTimestamps {
                ffxiv_cfg,
                common_dat,
                hotbar_dat,
                keybind_dat,
                addon_dat,
            },
            loaded_at: SystemTime::now(),
        })
    }

    pub fn timestamps(&self) -> FileTimestamps {
        self.file_timestamps.clone()
    }

    /// 快速检查 5 个核心配置文件的 `mtime` 是否有任意变化（仅 5 次轻量 `stat` 系统调用）
    pub fn has_any_file_changed(&self) -> bool {
        file_mtime(&self.config_dir.join("FFXIV.cfg")) != self.file_timestamps.ffxiv_cfg
            || file_mtime(&self.character_dir.join("COMMON.DAT")) != self.file_timestamps.common_dat
            || file_mtime(&self.character_dir.join("HOTBAR.DAT")) != self.file_timestamps.hotbar_dat
            || file_mtime(&self.character_dir.join("KEYBIND.DAT"))
                != self.file_timestamps.keybind_dat
            || file_mtime(&self.character_dir.join("ADDON.DAT")) != self.file_timestamps.addon_dat
    }

    /// 仅在任一底层文件 `mtime` 发生变化时按需重载对应文件，返回是否有更新
    pub fn reload_if_changed(&mut self) -> ProfileResult<bool> {
        let mut changed = false;

        let cfg_path = self.config_dir.join("FFXIV.cfg");
        if file_mtime(&cfg_path) != self.file_timestamps.ffxiv_cfg {
            let (cfg, mtime) = load_with_mtime::<FfxivCfg>(&cfg_path)?;
            self.cfg = cfg;
            self.file_timestamps.ffxiv_cfg = mtime;
            changed = true;
        }

        let common_path = self.character_dir.join("COMMON.DAT");
        if file_mtime(&common_path) != self.file_timestamps.common_dat {
            let (common, mtime) = load_with_mtime::<CommonDat>(&common_path)?;
            self.common = common;
            self.file_timestamps.common_dat = mtime;
            changed = true;
        }

        let hotbar_path = self.character_dir.join("HOTBAR.DAT");
        if file_mtime(&hotbar_path) != self.file_timestamps.hotbar_dat {
            let (hotbar, mtime) = load_with_mtime::<HotbarData>(&hotbar_path)?;
            self.hotbar = hotbar;
            self.file_timestamps.hotbar_dat = mtime;
            changed = true;
        }

        let keybind_path = self.character_dir.join("KEYBIND.DAT");
        if file_mtime(&keybind_path) != self.file_timestamps.keybind_dat {
            let (keybind, mtime) = load_with_mtime::<KeybindData>(&keybind_path)?;
            self.keybind = keybind;
            self.file_timestamps.keybind_dat = mtime;
            changed = true;
        }

        let addon_path = self.character_dir.join("ADDON.DAT");
        if file_mtime(&addon_path) != self.file_timestamps.addon_dat {
            let (addon, mtime) = load_with_mtime::<AddonData>(&addon_path)?;
            self.addon = addon;
            self.file_timestamps.addon_dat = mtime;
            changed = true;
        }

        if changed {
            self.loaded_at = SystemTime::now();
        }
        Ok(changed)
    }
}
