pub mod backgrounds;
pub mod character;
pub mod notebook;
pub mod synthesis;
pub mod wks_mission;

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use ffprofile::SqPackReader;

use crate::shader_sw::RgbaSurface;
use crate::uicolor::UiTheme;
use crate::uld::UldFile;

type UldTexKey = (String, u32, u8);
type CachedUldTex = (Arc<RgbaSurface>, u32);

/// Thread-safe decoded ULD texture & icon cache backed by [`ffprofile::SqPackReader`].
pub struct UldTextureCache {
    reader: Arc<SqPackReader>,
    uld_tex: RwLock<HashMap<UldTexKey, CachedUldTex>>,
    icons: RwLock<HashMap<u32, Arc<RgbaSurface>>>,
}

impl UldTextureCache {
    pub fn new(reader: Arc<SqPackReader>) -> Self {
        Self {
            reader,
            uld_tex: RwLock::new(HashMap::new()),
            icons: RwLock::new(HashMap::new()),
        }
    }

    /// Load & cache a ULD texture using exact `ashd0101` 7-bit `theme_flag` redirection (`_hr1` preferred).
    pub fn get_asset_tex(
        &self,
        uld: &UldFile,
        asset_id: u32,
        theme: UiTheme,
    ) -> Option<(Arc<RgbaSurface>, u32)> {
        let asset = uld.asset(asset_id)?;
        let key = (asset.path.clone(), asset.theme_flag, theme.id());
        if let Ok(g) = self.uld_tex.read()
            && let Some(hit) = g.get(&key)
        {
            return Some((hit.0.clone(), hit.1));
        }
        let (decoded, div) = self
            .reader
            .read_uld_tex_rgba8(&asset.path, asset.theme_flag, theme.id(), true)
            .ok()?;
        let surf = Arc::new(RgbaSurface::from_raw(
            decoded.width,
            decoded.height,
            decoded.rgba,
        ));
        if let Ok(mut g) = self.uld_tex.write() {
            g.insert(key, (surf.clone(), div));
        }
        Some((surf, div))
    }

    /// Crop a single sprite part from `tphd0100` at `_hr1` or `1x` resolution.
    pub fn get_part_rgba(
        &self,
        uld: &UldFile,
        parts_list_id: u32,
        part_idx: usize,
        theme: UiTheme,
    ) -> Option<(RgbaSurface, u32)> {
        let part = uld.part(parts_list_id, part_idx)?;
        let (tex, div) = self.get_asset_tex(uld, part.asset_id, theme)?;
        let u = u32::from(part.u) * div;
        let v = u32::from(part.v) * div;
        let w = u32::from(part.w) * div;
        let h = u32::from(part.h) * div;
        Some((tex.crop(u, v, w, h), div))
    }

    /// Load & cache a UI icon (`ui/icon/...`) preferring `_hr1.tex`.
    pub fn get_icon(&self, icon_id: u32) -> Option<Arc<RgbaSurface>> {
        if let Ok(g) = self.icons.read()
            && let Some(hit) = g.get(&icon_id)
        {
            return Some(hit.clone());
        }
        let decoded = self.reader.read_icon_rgba8(icon_id).ok()?;
        let surf = Arc::new(RgbaSurface::from_raw(
            decoded.width,
            decoded.height,
            decoded.rgba,
        ));
        if let Ok(mut g) = self.icons.write() {
            g.insert(icon_id, surf.clone());
        }
        Some(surf)
    }
}
