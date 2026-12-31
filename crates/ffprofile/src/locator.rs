use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use crate::profile::{ProfileLoadError, ProfileResult};

/// Provenance of a located FFXIV directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LocationSource {
    ExplicitOverride,
    RunningProcess,
    EorzeaConfig,
    StandardPath,
    WinePrefix,
    XivLauncher,
    XivOnMac,
    Steam,
    WeGame,
}

impl LocationSource {
    /// Human-readable Chinese provenance label for UI display.
    pub fn label_cn(self) -> &'static str {
        match self {
            Self::ExplicitOverride => "手动指定",
            Self::RunningProcess => "从运行中的游戏定位",
            Self::EorzeaConfig
            | Self::StandardPath
            | Self::WinePrefix
            | Self::XivLauncher
            | Self::XivOnMac
            | Self::Steam
            | Self::WeGame => "自动检测",
        }
    }
}

/// Normalized result of resolving a user-supplied FFXIV config/game directory path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedConfigDir {
    pub config_dir: PathBuf,
    pub preferred_character_id: Option<String>,
}

/// Explicit, user-facing failure reason when normalizing a manually supplied FFXIV path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigDirResolveError {
    NotFound(PathBuf),
    NotADirectory(PathBuf),
    InvalidConfigDir(PathBuf),
}

impl std::fmt::Display for ConfigDirResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(p) => write!(f, "目录不存在：{}", p.display()),
            Self::NotADirectory(p) => write!(f, "指定路径不是文件夹：{}", p.display()),
            Self::InvalidConfigDir(p) => write!(
                f,
                "未在该目录下找到 FFXIV.cfg 或 FFXIV_CHR* 角色配置目录：{}",
                p.display()
            ),
        }
    }
}

impl std::error::Error for ConfigDirResolveError {}

/// Clean a user-pasted path string by stripping surrounding whitespace and outer quotes
/// (such as Windows Explorer's "Copy as path" double quotes `"D:\最终幻想XIV"`).
pub fn sanitize_path_input(raw: &str) -> Option<PathBuf> {
    let mut s = raw.trim();
    loop {
        let stripped = s
            .strip_prefix('"')
            .and_then(|inner| inner.strip_suffix('"'))
            .or_else(|| {
                s.strip_prefix('\'')
                    .and_then(|inner| inner.strip_suffix('\''))
            })
            .map(str::trim);
        match stripped {
            Some(next) if next != s => s = next,
            _ => break,
        }
    }
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

fn sanitize_path_ref(input: &Path) -> PathBuf {
    input
        .to_str()
        .and_then(sanitize_path_input)
        .unwrap_or_else(|| input.to_path_buf())
}

/// Smartly normalize any user-supplied FFXIV directory level into the actual configuration root
/// (`...\FINAL FANTASY XIV - A Realm Reborn`) and optional selected character (`FFXIV_CHR*`):
///
/// Supported input levels:
/// 1. Specific character folder (`...\FINAL FANTASY XIV - A Realm Reborn\FFXIV_CHR...`)
///    -> resolves to parent folder and selects that character ID.
/// 2. Configuration root (`...\FINAL FANTASY XIV - A Realm Reborn`)
///    -> resolves directly.
/// 3. `...\My Games` -> resolves to `...\My Games\FINAL FANTASY XIV - A Realm Reborn`.
/// 4. `...\game` (or `...\Documents`) -> resolves to `...\My Games\FINAL FANTASY XIV - A Realm Reborn`.
/// 5. Game install root (`D:\最终幻想XIV`) -> resolves to `...\game\My Games\FINAL FANTASY XIV - A Realm Reborn`
///    (or `...\My Games\FINAL FANTASY XIV - A Realm Reborn`).
pub fn resolve_config_dir_input(input: &Path) -> Result<ResolvedConfigDir, ConfigDirResolveError> {
    let cleaned = sanitize_path_ref(input);
    if !cleaned.exists() {
        return Err(ConfigDirResolveError::NotFound(cleaned));
    }
    if !cleaned.is_dir() {
        return Err(ConfigDirResolveError::NotADirectory(cleaned));
    }

    // 1. Specific FFXIV_CHR* character directory -> climb to parent config root and remember char ID.
    if let Some(name) = cleaned.file_name().and_then(|n| n.to_str())
        && name.starts_with("FFXIV_CHR")
        && let Some(parent) = cleaned.parent()
        && is_valid_config_dir(parent)
    {
        return Ok(ResolvedConfigDir {
            config_dir: parent.to_path_buf(),
            preferred_character_id: Some(name.to_string()),
        });
    }

    // 2. Direct valid config root (contains FFXIV.cfg or FFXIV_CHR*).
    if is_valid_config_dir(&cleaned) {
        return Ok(ResolvedConfigDir {
            config_dir: cleaned,
            preferred_character_id: None,
        });
    }

    // 3..=5. Descend through My Games / game / game-root / Documents / XIVLauncher layouts.
    let candidates = [
        cleaned.join("FINAL FANTASY XIV - A Realm Reborn"),
        cleaned
            .join("game")
            .join("My Games")
            .join("FINAL FANTASY XIV - A Realm Reborn"),
        cleaned
            .join("My Games")
            .join("FINAL FANTASY XIV - A Realm Reborn"),
        cleaned
            .join("Documents")
            .join("My Games")
            .join("FINAL FANTASY XIV - A Realm Reborn"),
        cleaned.join("ffxivConfig"),
    ];
    for candidate in candidates {
        if is_valid_config_dir(&candidate) {
            return Ok(ResolvedConfigDir {
                config_dir: candidate,
                preferred_character_id: None,
            });
        }
    }

    Err(ConfigDirResolveError::InvalidConfigDir(cleaned))
}

/// Derive valid FFXIV configuration roots under a game installation directory (supports both
/// CN `game/My Games/FINAL FANTASY XIV - A Realm Reborn` and `My Games/FINAL FANTASY XIV - A Realm Reborn`,
/// whether `game_dir` points to the game root or its `game/` subdirectory).
pub fn config_dirs_from_game_dir(game_dir: &Path) -> Vec<PathBuf> {
    let cleaned = sanitize_path_ref(game_dir);
    let mut found = Vec::new();
    let mut push = |p: PathBuf| {
        if is_valid_config_dir(&p) && !found.contains(&p) {
            found.push(p);
        }
    };

    push(
        cleaned
            .join("game")
            .join("My Games")
            .join("FINAL FANTASY XIV - A Realm Reborn"),
    );
    push(
        cleaned
            .join("My Games")
            .join("FINAL FANTASY XIV - A Realm Reborn"),
    );

    if let Some(name) = cleaned.file_name().and_then(|n| n.to_str())
        && (name.eq_ignore_ascii_case("game") || name.eq_ignore_ascii_case("boot"))
        && let Some(parent) = cleaned.parent()
    {
        push(
            parent
                .join("game")
                .join("My Games")
                .join("FINAL FANTASY XIV - A Realm Reborn"),
        );
        push(
            parent
                .join("My Games")
                .join("FINAL FANTASY XIV - A Realm Reborn"),
        );
    }

    found
}

/// Derive the FFXIV configuration directory from a running `ffxiv_dx11.exe` executable path
/// (e.g. `D:\最终幻想XIV\game\ffxiv_dx11.exe` -> `D:\最终幻想XIV\game\My Games\FINAL FANTASY XIV - A Realm Reborn`).
pub fn config_dir_from_process_path(process_path: &Path) -> Option<PathBuf> {
    let exe_dir = process_path.parent()?;
    config_dirs_from_game_dir(exe_dir).into_iter().next()
}

fn resolve_sqpack_dir_compat(dir: &Path) -> Option<PathBuf> {
    #[cfg(feature = "sqpack")]
    {
        crate::sqpack::resolve_sqpack_dir(dir)
    }
    #[cfg(not(feature = "sqpack"))]
    {
        let clean = sanitize_path_ref(dir);
        [
            clean.join("game").join("sqpack"),
            clean.join("sqpack"),
            clean,
        ]
        .into_iter()
        .find(|cand| cand.is_dir() && cand.join("ffxiv").is_dir())
    }
}

/// Derive the FFXIV game root directory from a running `ffxiv_dx11.exe` executable path.
pub fn game_dir_from_process_path(process_path: &Path) -> Option<PathBuf> {
    let exe_dir = process_path.parent()?;
    let sqpack = resolve_sqpack_dir_compat(exe_dir)?;
    let parent = sqpack.parent()?;
    if parent
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("game"))
        && let Some(root) = parent.parent()
    {
        return Some(root.to_path_buf());
    }
    Some(parent.to_path_buf())
}

/// Cross-platform Windows config-dir assembly helper (shared by [`WindowsDataLocator`] and unit tests).
pub fn locate_windows_config_dirs_from_roots(
    explicit_config: Option<&Path>,
    explicit_game: Option<&Path>,
    documents_dirs: &[PathBuf],
    appdata_dirs: &[PathBuf],
    game_installs: &[LocatedPath],
) -> Vec<LocatedPath> {
    let mut results = Vec::new();
    let mut push_if_valid = |path: PathBuf, source: LocationSource| {
        if is_valid_config_dir(&path) && !results.iter().any(|r: &LocatedPath| r.path == path) {
            results.push(LocatedPath { path, source });
        }
    };

    if let Some(dir) = explicit_config {
        if let Ok(resolved) = resolve_config_dir_input(dir) {
            push_if_valid(resolved.config_dir, LocationSource::ExplicitOverride);
        } else {
            push_if_valid(sanitize_path_ref(dir), LocationSource::ExplicitOverride);
        }
    }

    if let Some(game_dir) = explicit_game {
        for cfg in config_dirs_from_game_dir(game_dir) {
            push_if_valid(cfg, LocationSource::ExplicitOverride);
        }
    }

    for docs in documents_dirs {
        push_if_valid(
            docs.join("My Games")
                .join("FINAL FANTASY XIV - A Realm Reborn"),
            LocationSource::StandardPath,
        );
    }

    for appdata in appdata_dirs {
        push_if_valid(
            appdata.join("XIVLauncher").join("ffxivConfig"),
            LocationSource::XivLauncher,
        );
        push_if_valid(
            appdata.join("XIVLauncherCN").join("ffxivConfig"),
            LocationSource::XivLauncher,
        );
    }

    for install in game_installs {
        for cfg in config_dirs_from_game_dir(&install.path) {
            push_if_valid(cfg, install.source);
        }
    }

    results
}

/// Discovered FFXIV directory candidate with provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocatedPath {
    pub path: PathBuf,
    pub source: LocationSource,
}

/// Discovered FFXIV character configuration directory (`FFXIV_CHR*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterDir {
    pub id: String,
    pub path: PathBuf,
    pub modified: Option<SystemTime>,
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

/// Check whether `dir` is a valid FFXIV local configuration root (`FFXIV.cfg` or `FFXIV_CHR*`).
pub fn is_valid_config_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir.join("FFXIV.cfg").is_file() {
        return true;
    }
    std::fs::read_dir(dir)
        .ok()
        .map(|entries| {
            entries.flatten().any(|e| {
                e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                    && e.file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with("FFXIV_CHR"))
            })
        })
        .unwrap_or(false)
}

/// Enumerate all `FFXIV_CHR*` character directories under `config_dir`, ordered by most recently modified.
pub fn discover_characters(config_dir: &Path) -> ProfileResult<Vec<CharacterDir>> {
    let read_dir = std::fs::read_dir(config_dir).map_err(|source| ProfileLoadError::Io {
        path: config_dir.display().to_string(),
        source,
    })?;

    let mut chars = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !name.starts_with("FFXIV_CHR") {
            continue;
        }

        let modified = [
            path.join("ADDON.DAT"),
            path.join("HOTBAR.DAT"),
            path.join("COMMON.DAT"),
            path.join("KEYBIND.DAT"),
            path.join("CONTROL0.DAT"),
            path.join("CONTROL1.DAT"),
        ]
        .iter()
        .filter_map(|p| file_mtime(p))
        .max()
        .or_else(|| file_mtime(&path));

        chars.push(CharacterDir {
            id: name,
            path,
            modified,
        });
    }

    chars.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| a.id.cmp(&b.id)));
    Ok(chars)
}

/// Cross-platform FFXIV configuration (`FFXIV_CHR*`) and `sqpack` locator trait.
pub trait FfxivDataLocator: Send + Sync {
    fn locate_config_dirs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath>;
    fn locate_game_installs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath>;

    /// Locate FFXIV configuration directories while also considering an optional explicit game
    /// installation directory (so CN installs storing `My Games` under `game/` are found even
    /// when only the game root is provided).
    fn locate_config_dirs_with_game_dir(
        &self,
        explicit_config: Option<&Path>,
        explicit_game: Option<&Path>,
    ) -> Vec<LocatedPath> {
        let mut results = Vec::new();
        let mut push_if_valid = |path: PathBuf, source: LocationSource| {
            if is_valid_config_dir(&path) && !results.iter().any(|r: &LocatedPath| r.path == path) {
                results.push(LocatedPath { path, source });
            }
        };

        if let Some(dir) = explicit_config {
            if let Ok(resolved) = resolve_config_dir_input(dir) {
                push_if_valid(resolved.config_dir, LocationSource::ExplicitOverride);
            } else {
                push_if_valid(sanitize_path_ref(dir), LocationSource::ExplicitOverride);
            }
        }
        if let Some(game_dir) = explicit_game {
            for cfg in config_dirs_from_game_dir(game_dir) {
                push_if_valid(cfg, LocationSource::ExplicitOverride);
            }
        }
        for lp in self.locate_config_dirs(explicit_config) {
            push_if_valid(lp.path, lp.source);
        }
        results
    }

    fn locate_sqpack_dir(&self, game_root: &Path) -> Option<PathBuf> {
        resolve_sqpack_dir_compat(game_root)
    }

    fn best_config_dir(&self, explicit_override: Option<&Path>) -> Option<PathBuf> {
        self.locate_config_dirs(explicit_override)
            .into_iter()
            .map(|lp| lp.path)
            .find(|p| is_valid_config_dir(p))
    }

    fn discover_characters_in_best_dir(
        &self,
        explicit_override: Option<&Path>,
    ) -> ProfileResult<Option<(PathBuf, Vec<CharacterDir>)>> {
        let Some(dir) = self.best_config_dir(explicit_override) else {
            return Ok(None);
        };
        let chars = discover_characters(&dir)?;
        Ok(Some((dir, chars)))
    }
}

/// Helper: parse an Eorzea `config.toml` file (shared across Linux and macOS Wine setups).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct EorzeaConfigSnippet {
    pub game_path: Option<PathBuf>,
    pub prefix: Option<PathBuf>,
}

/// Parse `~/.eorzea/config.toml` (or an explicit path) to extract `game_path` and Wine `prefix`.
pub fn parse_eorzea_config(path: &Path) -> Option<EorzeaConfigSnippet> {
    let raw = std::fs::read_to_string(path).ok()?;
    toml::from_str::<EorzeaConfigSnippet>(&raw).ok()
}

fn unescape_vdf_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn extract_quoted_pair(line: &str) -> Option<(String, String)> {
    let mut parts = Vec::with_capacity(2);
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            let mut token = String::new();
            while let Some(c) = chars.next() {
                if c == '\\' {
                    if let Some(next) = chars.next() {
                        token.push('\\');
                        token.push(next);
                    }
                } else if c == '"' {
                    break;
                } else {
                    token.push(c);
                }
            }
            parts.push(unescape_vdf_string(&token));
            if parts.len() == 2 {
                break;
            }
        }
    }
    if parts.len() == 2 {
        Some((parts.remove(0), parts.remove(0)))
    } else {
        None
    }
}

/// Parse Steam's `libraryfolders.vdf` (supporting both modern `"path"` entries and legacy numeric
/// key entries) and return deduplicated Steam library root directories.
pub fn parse_steam_libraryfolders_vdf(raw: &str) -> Vec<PathBuf> {
    let mut libraries = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        let Some((key, val)) = extract_quoted_pair(trimmed) else {
            continue;
        };
        let is_path_entry = key.eq_ignore_ascii_case("path")
            || (!key.is_empty()
                && key.chars().all(|c| c.is_ascii_digit())
                && (val.contains('\\') || val.contains('/')));
        if is_path_entry {
            let trimmed_val = val.trim();
            if !trimmed_val.is_empty() {
                let path = PathBuf::from(trimmed_val);
                if !libraries.contains(&path) {
                    libraries.push(path);
                }
            }
        }
    }
    libraries
}

/// Parse an XIVLauncher Core INI config (`~/.xlcore/launcher.ini` / `~/.xlcore_cn/launcher.ini`)
/// to extract the configured `GamePath=...` directory.
pub fn parse_xlcore_launcher_ini_game_path(raw: &str) -> Option<PathBuf> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        let Some((key, val)) = trimmed.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("GamePath") {
            let cleaned = val.trim().trim_matches('"').trim_matches('\'').trim();
            if !cleaned.is_empty() {
                return Some(PathBuf::from(cleaned));
            }
        }
    }
    None
}

/// Derive an FFXIV game root directory from a CN/co-located character config directory
/// (e.g. `<game_root>/game/My Games/FINAL FANTASY XIV - A Realm Reborn` -> `<game_root>`)
/// by walking ancestors and validating `<sqpack>/ffxiv`.
pub fn game_dir_from_config_dir(config_dir: &Path) -> Option<PathBuf> {
    let clean = sanitize_path_ref(config_dir);
    for ancestor in clean.ancestors().take(6) {
        if let Some(sqpack) = resolve_sqpack_dir_compat(ancestor)
            && let Some(parent) = sqpack.parent()
        {
            if parent
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("game"))
                && let Some(root) = parent.parent()
            {
                return Some(root.to_path_buf());
            }
            return Some(parent.to_path_buf());
        }
    }
    None
}

/// Parse a XIVLauncher / XIVLauncherCN JSON config (`launcherConfigV3.json` / `launcherConfig.json`)
/// to extract the configured `"GamePath"` directory.
pub fn parse_xivlauncher_game_path(raw: &str) -> Option<PathBuf> {
    for line in raw.lines() {
        let Some((key, val)) = extract_quoted_pair(line) else {
            continue;
        };
        if key.eq_ignore_ascii_case("GamePath") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

/// Find `My Games/FINAL FANTASY XIV - A Realm Reborn` inside a Wine prefix directory.
pub fn find_ffxiv_config_in_wine_prefix(prefix: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let users_dir = prefix.join("drive_c").join("users");
    let Ok(entries) = std::fs::read_dir(&users_dir) else {
        return found;
    };
    for entry in entries.flatten() {
        let user_path = entry.path();
        if !user_path.is_dir() {
            continue;
        }
        for rel in [
            "Documents/My Games/FINAL FANTASY XIV - A Realm Reborn",
            "My Documents/My Games/FINAL FANTASY XIV - A Realm Reborn",
        ] {
            let candidate = user_path.join(rel);
            if candidate.is_dir() && !found.contains(&candidate) {
                found.push(candidate);
            }
        }
    }
    found
}

/// Construct the default platform-native FFXIV local data locator.
pub fn default_data_locator() -> Box<dyn FfxivDataLocator> {
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxDataLocator::new())
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(WindowsDataLocator::new())
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(MacosDataLocator::new())
    }
}

#[cfg(target_os = "linux")]
pub struct LinuxDataLocator {
    home_override: Option<PathBuf>,
}

#[cfg(target_os = "linux")]
impl Default for LinuxDataLocator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "linux")]
impl LinuxDataLocator {
    pub fn new() -> Self {
        Self {
            home_override: None,
        }
    }

    /// Construct a locator rooted at a custom HOME directory (for deterministic unit tests).
    pub fn with_home(home: PathBuf) -> Self {
        Self {
            home_override: Some(home),
        }
    }

    fn home_dir(&self) -> Option<PathBuf> {
        self.home_override
            .clone()
            .or_else(dirs::home_dir)
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
    }
}

#[cfg(target_os = "linux")]
impl FfxivDataLocator for LinuxDataLocator {
    fn locate_config_dirs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath> {
        let mut results = Vec::new();
        let mut push_if_valid = |path: PathBuf, source: LocationSource| {
            if is_valid_config_dir(&path) && !results.iter().any(|r: &LocatedPath| r.path == path) {
                results.push(LocatedPath { path, source });
            }
        };

        if let Some(dir) = explicit_override {
            if let Ok(resolved) = resolve_config_dir_input(dir) {
                push_if_valid(resolved.config_dir, LocationSource::ExplicitOverride);
            } else {
                push_if_valid(sanitize_path_ref(dir), LocationSource::ExplicitOverride);
            }
        }

        if let Some(home) = self.home_dir() {
            // 1. Eorzea launcher (~/.eorzea/config.toml & ~/.eorzea/prefix)
            let eorzea_dir = home.join(".eorzea");
            let eorzea_cfg = parse_eorzea_config(&eorzea_dir.join("config.toml"));
            let prefix = eorzea_cfg
                .as_ref()
                .and_then(|c| c.prefix.clone())
                .unwrap_or_else(|| eorzea_dir.join("prefix"));
            for candidate in find_ffxiv_config_in_wine_prefix(&prefix) {
                push_if_valid(candidate, LocationSource::EorzeaConfig);
            }
            if let Some(game_path) = eorzea_cfg.and_then(|c| c.game_path) {
                push_if_valid(
                    game_path.join("game/My Games/FINAL FANTASY XIV - A Realm Reborn"),
                    LocationSource::EorzeaConfig,
                );
                push_if_valid(
                    game_path.join("My Games/FINAL FANTASY XIV - A Realm Reborn"),
                    LocationSource::EorzeaConfig,
                );
            }

            // 2. XIVLauncher Core
            push_if_valid(
                home.join(".xlcore/ffxivConfig"),
                LocationSource::XivLauncher,
            );

            // 3. Common Linux/Wine directories
            for rel in [
                "Games/ffxiv/My Games/FINAL FANTASY XIV - A Realm Reborn",
                "Documents/My Games/FINAL FANTASY XIV - A Realm Reborn",
            ] {
                push_if_valid(home.join(rel), LocationSource::WinePrefix);
            }
        }

        results
    }

    fn locate_game_installs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath> {
        let mut results = Vec::new();
        let mut push_if_game = |path: PathBuf, source: LocationSource| {
            if self.locate_sqpack_dir(&path).is_some()
                && !results.iter().any(|r: &LocatedPath| r.path == path)
            {
                results.push(LocatedPath { path, source });
            }
        };

        if let Some(dir) = explicit_override {
            push_if_game(dir.to_path_buf(), LocationSource::ExplicitOverride);
        }

        if let Some(home) = self.home_dir() {
            if let Some(cfg) = parse_eorzea_config(&home.join(".eorzea/config.toml"))
                && let Some(game_path) = cfg.game_path
            {
                push_if_game(game_path, LocationSource::EorzeaConfig);
            }
            // XIVLauncher Core / XIVLauncherCN INI & JSON configs
            for xl_dir in [".xlcore", ".xlcore_cn"] {
                let base = home.join(xl_dir);
                if let Ok(raw) = std::fs::read_to_string(base.join("launcher.ini"))
                    && let Some(gp) = parse_xlcore_launcher_ini_game_path(&raw)
                {
                    push_if_game(gp, LocationSource::XivLauncher);
                }
                for json_name in ["launcherConfigV3.json", "launcherConfig.json"] {
                    if let Ok(raw) = std::fs::read_to_string(base.join(json_name))
                        && let Some(gp) = parse_xivlauncher_game_path(&raw)
                    {
                        push_if_game(gp, LocationSource::XivLauncher);
                    }
                }
            }
            // Steam library folders (Steam / Proton installs)
            for vdf_rel in [
                ".local/share/Steam/steamapps/libraryfolders.vdf",
                ".steam/steam/steamapps/libraryfolders.vdf",
            ] {
                if let Ok(raw) = std::fs::read_to_string(home.join(vdf_rel)) {
                    for lib in parse_steam_libraryfolders_vdf(&raw) {
                        push_if_game(
                            lib.join("steamapps/common/FINAL FANTASY XIV Online"),
                            LocationSource::Steam,
                        );
                    }
                }
            }
            for rel in [
                ".xlcore/ffxiv",
                ".xlcore_cn/ffxiv",
                "Games/ffxiv",
                ".local/share/Steam/steamapps/common/FINAL FANTASY XIV Online",
            ] {
                push_if_game(home.join(rel), LocationSource::StandardPath);
            }
        }

        results
    }
}

#[cfg(target_os = "macos")]
pub struct MacosDataLocator;

#[cfg(target_os = "macos")]
impl Default for MacosDataLocator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "macos")]
impl MacosDataLocator {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(target_os = "macos")]
impl FfxivDataLocator for MacosDataLocator {
    fn locate_config_dirs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath> {
        let mut results = Vec::new();
        let mut push_if_valid = |path: PathBuf, source: LocationSource| {
            if is_valid_config_dir(&path) && !results.iter().any(|r: &LocatedPath| r.path == path) {
                results.push(LocatedPath { path, source });
            }
        };

        if let Some(dir) = explicit_override {
            if let Ok(resolved) = resolve_config_dir_input(dir) {
                push_if_valid(resolved.config_dir, LocationSource::ExplicitOverride);
            } else {
                push_if_valid(sanitize_path_ref(dir), LocationSource::ExplicitOverride);
            }
        }

        if let Some(home) = dirs::home_dir() {
            let xom_prefix = home.join("Library/Application Support/XIV on Mac/wineprefix");
            for c in find_ffxiv_config_in_wine_prefix(&xom_prefix) {
                push_if_valid(c, LocationSource::XivOnMac);
            }
            push_if_valid(
                home.join("Library/Application Support/FINAL FANTASY XIV ONLINE/Bottles/published_Final_Fantasy/drive_c/users/crossover/My Documents/My Games/FINAL FANTASY XIV - A Realm Reborn"),
                LocationSource::StandardPath,
            );

            let eorzea_dir = home.join(".eorzea");
            let eorzea_cfg = parse_eorzea_config(&eorzea_dir.join("config.toml"));
            let prefix = eorzea_cfg
                .as_ref()
                .and_then(|c| c.prefix.clone())
                .unwrap_or_else(|| eorzea_dir.join("prefix"));
            for c in find_ffxiv_config_in_wine_prefix(&prefix) {
                push_if_valid(c, LocationSource::EorzeaConfig);
            }
        }

        results
    }

    fn locate_game_installs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath> {
        let mut results = Vec::new();
        let mut push_if_game = |path: PathBuf, source: LocationSource| {
            if self.locate_sqpack_dir(&path).is_some()
                && !results.iter().any(|r: &LocatedPath| r.path == path)
            {
                results.push(LocatedPath { path, source });
            }
        };

        if let Some(dir) = explicit_override {
            push_if_game(dir.to_path_buf(), LocationSource::ExplicitOverride);
        }
        if let Some(home) = dirs::home_dir() {
            if let Some(cfg) = parse_eorzea_config(&home.join(".eorzea/config.toml"))
                && let Some(gp) = cfg.game_path
            {
                push_if_game(gp, LocationSource::EorzeaConfig);
            }
            push_if_game(
                home.join("Library/Application Support/XIV on Mac/ffxiv"),
                LocationSource::XivOnMac,
            );
        }
        results
    }
}

#[cfg(target_os = "windows")]
pub struct WindowsDataLocator;

#[cfg(target_os = "windows")]
impl Default for WindowsDataLocator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "windows")]
impl WindowsDataLocator {
    pub fn new() -> Self {
        Self
    }

    fn known_documents_dir() -> Option<PathBuf> {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;
        use windows::Win32::System::Com::CoTaskMemFree;
        use windows::Win32::UI::Shell::{
            FOLDERID_Documents, KF_FLAG_DEFAULT, SHGetKnownFolderPath,
        };

        unsafe {
            let raw = SHGetKnownFolderPath(&FOLDERID_Documents, KF_FLAG_DEFAULT, None).ok()?;
            let mut len = 0usize;
            while *raw.0.add(len) != 0 {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(raw.0, len);
            let path = PathBuf::from(OsString::from_wide(slice));
            CoTaskMemFree(Some(raw.0.cast()));
            Some(path)
        }
    }
}

#[cfg(target_os = "windows")]
impl FfxivDataLocator for WindowsDataLocator {
    fn locate_config_dirs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath> {
        self.locate_config_dirs_with_game_dir(explicit_override, None)
    }

    fn locate_config_dirs_with_game_dir(
        &self,
        explicit_config: Option<&Path>,
        explicit_game: Option<&Path>,
    ) -> Vec<LocatedPath> {
        let mut docs_dirs = Vec::new();
        if let Some(docs) = Self::known_documents_dir() {
            docs_dirs.push(docs);
        }
        if let Some(profile) = std::env::var_os("USERPROFILE").map(PathBuf::from) {
            let docs = profile.join("Documents");
            if !docs_dirs.contains(&docs) {
                docs_dirs.push(docs);
            }
        }
        let mut appdata_dirs = Vec::new();
        if let Some(appdata) = std::env::var_os("APPDATA").map(PathBuf::from) {
            appdata_dirs.push(appdata);
        }
        let game_installs = self.locate_game_installs(explicit_game);
        locate_windows_config_dirs_from_roots(
            explicit_config,
            explicit_game,
            &docs_dirs,
            &appdata_dirs,
            &game_installs,
        )
    }

    fn locate_game_installs(&self, explicit_override: Option<&Path>) -> Vec<LocatedPath> {
        let mut results = Vec::new();
        let mut push_if_game = |path: PathBuf, source: LocationSource| {
            if self.locate_sqpack_dir(&path).is_some()
                && !results.iter().any(|r: &LocatedPath| r.path == path)
            {
                results.push(LocatedPath { path, source });
            }
        };

        if let Some(dir) = explicit_override {
            push_if_game(sanitize_path_ref(dir), LocationSource::ExplicitOverride);
        }

        // 1. XIVLauncher / XIVLauncherCN configured GamePath
        if let Some(appdata) = std::env::var_os("APPDATA").map(PathBuf::from) {
            for cfg_rel in [
                "XIVLauncher\\launcherConfigV3.json",
                "XIVLauncher\\launcherConfig.json",
                "XIVLauncherCN\\launcherConfigV3.json",
                "XIVLauncherCN\\launcherConfig.json",
            ] {
                if let Ok(raw) = std::fs::read_to_string(appdata.join(cfg_rel))
                    && let Some(game_path) = parse_xivlauncher_game_path(&raw)
                {
                    push_if_game(game_path, LocationSource::XivLauncher);
                }
            }
        }
        if let Some(local_appdata) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            for rel in ["XIVLauncher\\ffxiv", "XIVLauncherCN\\ffxiv"] {
                push_if_game(local_appdata.join(rel), LocationSource::XivLauncher);
            }
        }

        // 2. Steam libraryfolders.vdf discovery (across ProgramFiles and C..=H)
        let mut vdf_candidates: Vec<PathBuf> = Vec::new();
        for env_key in ["ProgramFiles(x86)", "ProgramFiles"] {
            if let Some(base) = std::env::var_os(env_key).map(PathBuf::from) {
                vdf_candidates.push(base.join("Steam\\steamapps\\libraryfolders.vdf"));
                vdf_candidates.push(base.join("Steam\\config\\libraryfolders.vdf"));
            }
        }
        for drive in ['C', 'D', 'E', 'F', 'G', 'H'] {
            vdf_candidates.push(PathBuf::from(format!(
                r"{drive}:\Program Files (x86)\Steam\steamapps\libraryfolders.vdf"
            )));
            vdf_candidates.push(PathBuf::from(format!(
                r"{drive}:\Steam\steamapps\libraryfolders.vdf"
            )));
        }
        for vdf_path in vdf_candidates {
            if let Ok(raw) = std::fs::read_to_string(&vdf_path) {
                for lib_root in parse_steam_libraryfolders_vdf(&raw) {
                    push_if_game(
                        lib_root.join(r"steamapps\common\FINAL FANTASY XIV Online"),
                        LocationSource::Steam,
                    );
                    push_if_game(
                        lib_root.join(r"steamapps\common\FINAL FANTASY XIV - A Realm Reborn"),
                        LocationSource::Steam,
                    );
                }
            }
        }

        // 3. Multi-drive common installation directories (C..=H, covering CN Shengqu, WeGame, Steam, XIVLauncher, custom folders)
        for drive in ['C', 'D', 'E', 'F', 'G', 'H'] {
            for (rel, src) in [
                (r"FF14\最终幻想XIV", LocationSource::StandardPath),
                (r"最终幻想XIV", LocationSource::StandardPath),
                (r"Games\FF14\最终幻想XIV", LocationSource::StandardPath),
                (r"Games\最终幻想XIV", LocationSource::StandardPath),
                (
                    r"Program Files (x86)\上海数龙科技有限公司\最终幻想XIV",
                    LocationSource::StandardPath,
                ),
                (
                    r"Program Files\上海数龙科技有限公司\最终幻想XIV",
                    LocationSource::StandardPath,
                ),
                (
                    r"上海数龙科技有限公司\最终幻想XIV",
                    LocationSource::StandardPath,
                ),
                (
                    r"Program Files (x86)\盛趣游戏\最终幻想XIV",
                    LocationSource::StandardPath,
                ),
                (
                    r"Program Files\盛趣游戏\最终幻想XIV",
                    LocationSource::StandardPath,
                ),
                (r"盛趣游戏\最终幻想XIV", LocationSource::StandardPath),
                (
                    r"Program Files (x86)\SquareEnix\FINAL FANTASY XIV - A Realm Reborn",
                    LocationSource::StandardPath,
                ),
                (
                    r"SquareEnix\FINAL FANTASY XIV - A Realm Reborn",
                    LocationSource::StandardPath,
                ),
                (
                    r"Games\FINAL FANTASY XIV - A Realm Reborn",
                    LocationSource::StandardPath,
                ),
                (
                    r"Program Files (x86)\Steam\steamapps\common\FINAL FANTASY XIV Online",
                    LocationSource::Steam,
                ),
                (
                    r"SteamLibrary\steamapps\common\FINAL FANTASY XIV Online",
                    LocationSource::Steam,
                ),
                (r"WeGameApps\rail_apps\最终幻想XIV", LocationSource::WeGame),
                (
                    r"WeGameApps\rail_apps\最终幻想XIV(2000181)",
                    LocationSource::WeGame,
                ),
                (r"XIVLauncher\ffxiv", LocationSource::XivLauncher),
                (r"XIVLauncherCN\ffxiv", LocationSource::XivLauncher),
            ] {
                push_if_game(PathBuf::from(format!(r"{drive}:\{rel}")), src);
            }
        }

        results
    }
}
