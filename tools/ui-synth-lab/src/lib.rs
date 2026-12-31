//! High-fidelity offline FFXIV 8-theme UI compositor (`ui-synth-lab`) and `crates/vision`
//! regression baseline harness.

pub mod font_sw;
pub mod ground_truth;
pub mod metrics;
pub mod scenes;
pub mod shader_sw;
pub mod uicolor;
pub mod uld;

use std::path::Path;
use std::sync::Arc;

use ffprofile::SqPackReader;

use crate::font_sw::NativeFontEngine;
use crate::scenes::UldTextureCache;
use crate::scenes::character::CharacterRenderer;
use crate::scenes::notebook::NotebookRenderer;
use crate::scenes::synthesis::SynthesisRenderer;
use crate::scenes::wks_mission::WksMissionRenderer;
use crate::uicolor::UiColorTable;

/// Unified offline UI synthesis engine loaded from a read-only local FFXIV `sqpack/`.
pub struct SynthEngine {
    pub reader: Arc<SqPackReader>,
    pub uicolors: Arc<UiColorTable>,
    pub fonts: Arc<NativeFontEngine>,
    pub tex_cache: Arc<UldTextureCache>,
    pub synthesis: SynthesisRenderer,
    pub notebook: NotebookRenderer,
    pub character: CharacterRenderer,
    pub wks_mission: WksMissionRenderer,
}

impl SynthEngine {
    /// Open a local FFXIV installation (`<root>`, `game/`, or `game/sqpack/`) and initialize
    /// all `.uld` trees, `UIColor` 8-theme palettes, and lazy CN High-Res `T4` font atlases.
    pub fn open(game_dir: &Path) -> anyhow::Result<Self> {
        let reader = Arc::new(SqPackReader::open(game_dir)?);
        let uicolors = Arc::new(UiColorTable::load(&reader)?);
        let fonts = Arc::new(NativeFontEngine::open(&reader)?);
        let tex_cache = Arc::new(UldTextureCache::new(reader.clone()));
        let synthesis =
            SynthesisRenderer::load(&reader, uicolors.clone(), fonts.clone(), tex_cache.clone())?;
        let notebook =
            NotebookRenderer::load(&reader, uicolors.clone(), fonts.clone(), tex_cache.clone())?;
        let character =
            CharacterRenderer::load(&reader, uicolors.clone(), fonts.clone(), tex_cache.clone())?;
        let wks_mission =
            WksMissionRenderer::load(&reader, uicolors.clone(), fonts.clone(), tex_cache.clone())?;
        Ok(Self {
            reader,
            uicolors,
            fonts,
            tex_cache,
            synthesis,
            notebook,
            character,
            wks_mission,
        })
    }
}
