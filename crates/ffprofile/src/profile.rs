use std::path::{Path, PathBuf};
use std::time::SystemTime;

use icexiv_data::dat::{AddonData, CommonDat, FfxivCfg, HotbarData, KeybindData};

use crate::control::{
    ControlDat, ControlMode, DEFAULT_CHARA_PARAM_DISP, DEFAULT_EXP_DISP, HudElement,
    parse_pad_mode_from_common_bytes,
};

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

impl DatFile for ControlDat {
    fn from_file(path: &Path) -> ProfileResult<Self> {
        let bytes = read_file_bytes(path)?;
        Self::parse_bytes(&bytes)
    }
}

/// 7 个核心配置文件的最后修改时间（用于检测 FF14 周期节流落盘或切图强刷）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileTimestamps {
    pub ffxiv_cfg: Option<SystemTime>,
    pub common_dat: Option<SystemTime>,
    pub hotbar_dat: Option<SystemTime>,
    pub keybind_dat: Option<SystemTime>,
    pub addon_dat: Option<SystemTime>,
    pub control0_dat: Option<SystemTime>,
    pub control1_dat: Option<SystemTime>,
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
    pub file_timestamps: FileTimestamps,
    pub loaded_at: SystemTime,
}

fn load_with_mtime<T: DatFile>(path: &Path) -> ProfileResult<(T, Option<SystemTime>)> {
    let modified = file_mtime(path);
    let value = T::from_file(path)?;
    Ok((value, modified))
}

fn load_common_and_mode_with_mtime(
    path: &Path,
) -> ProfileResult<(CommonDat, ControlMode, Option<SystemTime>)> {
    let modified = file_mtime(path);
    let bytes = read_file_bytes(path)?;
    let common = CommonDat::parse_bytes(&bytes)?;
    let control_mode = parse_pad_mode_from_common_bytes(&bytes)?;
    Ok((common, control_mode, modified))
}

fn load_optional_with_mtime<T: DatFile>(
    path: &Path,
) -> ProfileResult<(Option<T>, Option<SystemTime>)> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            let modified = meta.modified().ok();
            let value = T::from_file(path)?;
            Ok((Some(value), modified))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok((None, None)),
        Err(source) => Err(ProfileLoadError::Io {
            path: path.display().to_string(),
            source,
        }),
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
            file_timestamps: FileTimestamps {
                ffxiv_cfg,
                common_dat,
                hotbar_dat,
                keybind_dat,
                addon_dat,
                control0_dat,
                control1_dat,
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

    /// 快速检查核心配置文件的 `mtime` 是否有任意变化（仅轻量 `stat` 系统调用）
    pub fn has_any_file_changed(&self) -> bool {
        file_mtime(&self.config_dir.join("FFXIV.cfg")) != self.file_timestamps.ffxiv_cfg
            || file_mtime(&self.character_dir.join("COMMON.DAT")) != self.file_timestamps.common_dat
            || file_mtime(&self.character_dir.join("HOTBAR.DAT")) != self.file_timestamps.hotbar_dat
            || file_mtime(&self.character_dir.join("KEYBIND.DAT"))
                != self.file_timestamps.keybind_dat
            || file_mtime(&self.character_dir.join("ADDON.DAT")) != self.file_timestamps.addon_dat
            || file_mtime(&self.character_dir.join("CONTROL0.DAT"))
                != self.file_timestamps.control0_dat
            || file_mtime(&self.character_dir.join("CONTROL1.DAT"))
                != self.file_timestamps.control1_dat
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
            let (common, control_mode, mtime) = load_common_and_mode_with_mtime(&common_path)?;
            self.common = common;
            self.control_mode = control_mode;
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

        let control0_path = self.character_dir.join("CONTROL0.DAT");
        if file_mtime(&control0_path) != self.file_timestamps.control0_dat {
            let (control0, mtime) = load_optional_with_mtime::<ControlDat>(&control0_path)?;
            self.control0 = control0;
            self.file_timestamps.control0_dat = mtime;
            changed = true;
        }

        let control1_path = self.character_dir.join("CONTROL1.DAT");
        if file_mtime(&control1_path) != self.file_timestamps.control1_dat {
            let (control1, mtime) = load_optional_with_mtime::<ControlDat>(&control1_path)?;
            self.control1 = control1;
            self.file_timestamps.control1_dat = mtime;
            changed = true;
        }

        if changed {
            self.loaded_at = SystemTime::now();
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
