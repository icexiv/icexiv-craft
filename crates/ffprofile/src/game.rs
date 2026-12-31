//! Unified FFXIV game file entrypoint combining read-only SqPack game assets
//! ([`SqPackResources`]) and character `.DAT`/`FFXIV.cfg` profiles ([`CharacterProfileStore`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use icexiv_data::fdt::Fdt;
use thiserror::Error;

use crate::locator::{
    CharacterDir, ConfigDirResolveError, LocationSource, config_dirs_from_game_dir,
    discover_characters, resolve_config_dir_input,
};
use crate::profile::{FfxivProfileSnapshot, ProfileLoadError};
use crate::sqpack::{DecodedTexture, LazyFontAtlas, SqPackError, SqPackReader};

/// Errors produced when opening [`FfxivGameFiles`].
#[derive(Debug, Error)]
pub enum GameFilesError {
    #[error("SqPack initialization failed: {0}")]
    SqPack(#[from] SqPackError),
    #[error("invalid character configuration directory override: {0}")]
    InvalidConfigOverride(#[from] ConfigDirResolveError),
}

/// Shared SqPack game-asset handle exposed by [`FfxivGameFiles::sqpack`].
#[derive(Debug, Clone)]
pub struct SqPackResources {
    reader: Arc<SqPackReader>,
}

impl SqPackResources {
    pub fn from_reader(reader: Arc<SqPackReader>) -> Self {
        Self { reader }
    }

    pub fn open(game_dir: &Path) -> Result<Self, SqPackError> {
        Ok(Self {
            reader: Arc::new(SqPackReader::open(game_dir)?),
        })
    }

    pub fn reader(&self) -> &Arc<SqPackReader> {
        &self.reader
    }

    pub fn sqpack_dir(&self) -> &Path {
        self.reader.sqpack_dir()
    }

    pub fn game_version(&self) -> &str {
        self.reader.game_version()
    }

    pub fn read_bytes(&self, resource: &str) -> Result<Vec<u8>, SqPackError> {
        self.reader.read_bytes(resource)
    }

    pub fn read_tex_rgba8(&self, resource: &str) -> Result<DecodedTexture, SqPackError> {
        self.reader.read_tex_rgba8(resource)
    }

    pub fn read_icon_rgba8(&self, icon_id: u32) -> Result<DecodedTexture, SqPackError> {
        self.reader.read_icon_rgba8(icon_id)
    }

    pub fn read_uld_tex_rgba8(
        &self,
        base_path: &str,
        theme_flag: u32,
        theme_id: u8,
        high_res: bool,
    ) -> Result<(DecodedTexture, u32), SqPackError> {
        self.reader
            .read_uld_tex_rgba8(base_path, theme_flag, theme_id, high_res)
    }

    pub fn read_fdt(&self, resource: &str) -> Result<Fdt, SqPackError> {
        self.reader.read_fdt(resource)
    }

    pub fn open_font_atlas(&self, fdt_path: &str) -> Result<LazyFontAtlas, SqPackError> {
        LazyFontAtlas::open(self.reader.clone(), fdt_path)
    }
}

/// Resolved FFXIV character configuration directory and discovered `FFXIV_CHR*` profiles,
/// exposed by [`FfxivGameFiles::profile`].
#[derive(Debug, Clone)]
pub struct CharacterProfileStore {
    config_dir: PathBuf,
    source: LocationSource,
    preferred_character_id: Option<String>,
    characters: Vec<CharacterDir>,
}

impl CharacterProfileStore {
    pub fn open(
        config_dir: PathBuf,
        source: LocationSource,
        preferred_character_id: Option<String>,
    ) -> Result<Self, ProfileLoadError> {
        let characters = discover_characters(&config_dir)?;
        Ok(Self {
            config_dir,
            source,
            preferred_character_id,
            characters,
        })
    }

    pub fn config_dir(&self) -> &Path {
        &self.config_dir
    }

    pub fn source(&self) -> LocationSource {
        self.source
    }

    pub fn preferred_character_id(&self) -> Option<&str> {
        self.preferred_character_id.as_deref()
    }

    pub fn characters(&self) -> &[CharacterDir] {
        &self.characters
    }

    /// Load a specific character snapshot by `FFXIV_CHR*` folder ID.
    pub fn load_character(
        &self,
        character_id: &str,
    ) -> Result<FfxivProfileSnapshot, ProfileLoadError> {
        let ch = self
            .characters
            .iter()
            .find(|c| c.id == character_id)
            .ok_or_else(|| ProfileLoadError::Io {
                path: self.config_dir.join(character_id).display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("character directory {character_id} not found"),
                ),
            })?;
        FfxivProfileSnapshot::load(&self.config_dir, &ch.id)
    }

    /// Load the preferred character (or the most recently modified valid character).
    pub fn load_best_character(
        &self,
        preferred_id: Option<&str>,
    ) -> Result<FfxivProfileSnapshot, ProfileLoadError> {
        let target = preferred_id.or(self.preferred_character_id.as_deref());
        if let Some(id) = target
            && let Some(ch) = self.characters.iter().find(|c| c.id == id)
            && let Ok(snap) = FfxivProfileSnapshot::load(&self.config_dir, &ch.id)
        {
            return Ok(snap);
        }
        let mut last_err = None;
        for ch in &self.characters {
            match FfxivProfileSnapshot::load(&self.config_dir, &ch.id) {
                Ok(snap) => return Ok(snap),
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or_else(|| ProfileLoadError::Io {
            path: self.config_dir.display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "no valid FFXIV_CHR* character profile found",
            ),
        }))
    }
}

/// Top-level unified handle for an FFXIV installation:
/// - [`Self::sqpack`]: read-only game asset archive (`game/sqpack`)
/// - [`Self::profile`]: optional co-located or overridden character profile directory
#[derive(Debug, Clone)]
pub struct FfxivGameFiles {
    game_dir: PathBuf,
    sqpack: SqPackResources,
    profile: Option<CharacterProfileStore>,
}

impl FfxivGameFiles {
    /// Open an FFXIV installation root (or `game/` / `game/sqpack/`), optionally overriding
    /// the character profile directory.
    ///
    /// When `config_dir_override` is `Some`, it is strictly validated via [`resolve_config_dir_input`].
    /// When `config_dir_override` is `None`, co-located profile directories under `game_dir`
    /// (e.g. CN `game/My Games/FINAL FANTASY XIV - A Realm Reborn`) are auto-derived if present.
    pub fn open(
        game_dir: &Path,
        config_dir_override: Option<&Path>,
    ) -> Result<Self, GameFilesError> {
        let sqpack = SqPackResources::open(game_dir)?;
        let normalized_game_dir = sqpack
            .sqpack_dir()
            .parent()
            .and_then(|game_sub| {
                if game_sub
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("game"))
                {
                    game_sub.parent().map(Path::to_path_buf)
                } else {
                    Some(game_sub.to_path_buf())
                }
            })
            .unwrap_or_else(|| game_dir.to_path_buf());

        let profile = if let Some(override_dir) = config_dir_override {
            let resolved = resolve_config_dir_input(override_dir)?;
            CharacterProfileStore::open(
                resolved.config_dir,
                LocationSource::ExplicitOverride,
                resolved.preferred_character_id,
            )
            .ok()
        } else {
            config_dirs_from_game_dir(&normalized_game_dir)
                .into_iter()
                .find_map(|cfg_dir| {
                    CharacterProfileStore::open(cfg_dir, LocationSource::StandardPath, None).ok()
                })
        };

        Ok(Self {
            game_dir: normalized_game_dir,
            sqpack,
            profile,
        })
    }

    pub fn game_dir(&self) -> &Path {
        &self.game_dir
    }

    pub fn sqpack(&self) -> &SqPackResources {
        &self.sqpack
    }

    pub fn profile(&self) -> Option<&CharacterProfileStore> {
        self.profile.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn open_derives_co_located_profile_and_rejects_invalid_override() {
        let dir = tempfile::tempdir().expect("tempdir");
        let game_root = dir.path().join("ffxiv");
        fs::create_dir_all(game_root.join("game/sqpack/ffxiv")).unwrap();
        fs::write(
            game_root.join("game/ffxivgame.ver"),
            "2026.01.01.0000.0000\n",
        )
        .unwrap();
        let cfg_root = game_root.join("game/My Games/FINAL FANTASY XIV - A Realm Reborn");
        let chr = cfg_root.join("FFXIV_CHR0040000000000001");
        fs::create_dir_all(&chr).unwrap();
        fs::write(cfg_root.join("FFXIV.cfg"), b"[Display]\nScreenWidth 1920\n").unwrap();

        let opened = FfxivGameFiles::open(&game_root, None).expect("open game files");
        assert_eq!(opened.game_dir(), game_root.as_path());
        assert_eq!(opened.sqpack().game_version(), "2026.01.01.0000.0000");
        let prof = opened.profile().expect("auto-derived co-located profile");
        assert_eq!(prof.config_dir(), cfg_root.as_path());
        assert_eq!(prof.characters().len(), 1);

        let err = FfxivGameFiles::open(&game_root, Some(&dir.path().join("missing")))
            .expect_err("missing override must fail");
        assert!(matches!(err, GameFilesError::InvalidConfigOverride(_)));
    }
}
