//! Lazy on-demand FFXIV `.fdt` + atlas texture (`font{1..7}.tex` / `font_chn_{1..20}.tex`)
//! glyph extractor built on `icexiv_data::fdt::Fdt` and [`SqPackReader`].

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use icexiv_data::fdt::{Fdt, Glyph};

use super::{DecodedTexture, SqPackError, SqPackReader};

/// Texture sheet naming layout referenced by an FFXIV `.fdt` font index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FontAtlasLayout {
    /// Standard international/numeric fonts (`AXIS_*`, `TrumpGothic_*`, `Meidinger_*`) ->
    /// `common/font/font{sheet}.tex` (`1..=7`).
    Standard,
    /// Simplified Chinese fonts (`ChnAXIS_*`) ->
    /// `common/font/font_chn_{sheet}.tex` (`1..=20`).
    Chinese,
}

impl FontAtlasLayout {
    /// Infer sheet naming layout from an `.fdt` resource path.
    pub fn infer_from_fdt_path(fdt_path: &str) -> Self {
        let lower = fdt_path.to_ascii_lowercase();
        if lower.contains("chnaxis") || lower.contains("chn_") {
            Self::Chinese
        } else {
            Self::Standard
        }
    }

    /// Format the SqPack texture resource path for 1-based sheet index `sheet`.
    pub fn sheet_resource_path(self, sheet: u16) -> String {
        match self {
            Self::Standard => format!("common/font/font{sheet}.tex"),
            Self::Chinese => format!("common/font/font_chn_{sheet}.tex"),
        }
    }
}

/// Extracted single-channel 8-bit glyph bitmap and typographic metrics from an FFXIV font atlas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlyphBitmap {
    pub codepoint: char,
    pub width: usize,
    pub height: usize,
    pub advance_x: i32,
    pub y_offset: i8,
    /// Row-major coverage/alpha values (`0..=255`), length `width * height`.
    pub alpha: Vec<u8>,
}

/// On-demand FFXIV bitmap font atlas backed by [`SqPackReader`] and [`icexiv_data::fdt::Fdt`].
///
/// Only decodes the specific `font{n}.tex` or `font_chn_{n}.tex` sheets whose glyphs are actually
/// queried, caching decoded RGBA8 sheets in a thread-safe `RwLock` map.
pub struct LazyFontAtlas {
    reader: Arc<SqPackReader>,
    fdt_path: String,
    layout: FontAtlasLayout,
    fdt: Fdt,
    sheets: RwLock<HashMap<u16, Arc<DecodedTexture>>>,
}

impl std::fmt::Debug for LazyFontAtlas {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyFontAtlas")
            .field("fdt_path", &self.fdt_path)
            .field("layout", &self.layout)
            .field("glyph_count", &self.fdt.glyph_count())
            .field("loaded_sheets", &self.loaded_sheet_count())
            .finish()
    }
}

impl LazyFontAtlas {
    /// Open an `.fdt` font index from `reader` and infer its texture sheet layout (`font{n}.tex`
    /// vs `font_chn_{n}.tex`). No texture sheets are decoded until a glyph is extracted.
    pub fn open(reader: Arc<SqPackReader>, fdt_path: &str) -> Result<Self, SqPackError> {
        let layout = FontAtlasLayout::infer_from_fdt_path(fdt_path);
        Self::open_with_layout(reader, fdt_path, layout)
    }

    /// Open an `.fdt` font index with an explicit [`FontAtlasLayout`].
    pub fn open_with_layout(
        reader: Arc<SqPackReader>,
        fdt_path: &str,
        layout: FontAtlasLayout,
    ) -> Result<Self, SqPackError> {
        let fdt = reader.read_fdt(fdt_path)?;
        Ok(Self {
            reader,
            fdt_path: fdt_path.to_string(),
            layout,
            fdt,
            sheets: RwLock::new(HashMap::new()),
        })
    }

    /// Resource path of the underlying `.fdt` file.
    pub fn fdt_path(&self) -> &str {
        &self.fdt_path
    }

    /// Texture sheet naming layout used by this atlas.
    pub fn layout(&self) -> FontAtlasLayout {
        self.layout
    }

    /// Parsed `icexiv_data::fdt::Fdt` table.
    pub fn fdt(&self) -> &Fdt {
        &self.fdt
    }

    /// Look up glyph metrics for `ch` without decoding any texture sheet.
    pub fn glyph(&self, ch: char) -> Option<&Glyph> {
        self.fdt.glyph(ch)
    }

    /// Look up signed kerning offset between `left` and `right` (0 if absent).
    pub fn kerning(&self, left: char, right: char) -> i16 {
        self.fdt.kerning_or_zero(left, right)
    }

    /// Font line height in pixels.
    pub fn line_height(&self) -> u32 {
        self.fdt.line_height()
    }

    /// Font baseline ascent in pixels.
    pub fn ascent(&self) -> u32 {
        self.fdt.ascent()
    }

    /// Nominal font size in points.
    pub fn size_pt(&self) -> f32 {
        self.fdt.size_pt()
    }

    /// Number of atlas texture sheets currently decoded and cached in memory.
    pub fn loaded_sheet_count(&self) -> usize {
        self.sheets.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Lazily decode and cache 1-based texture sheet `sheet`.
    pub fn sheet_rgba8(&self, sheet: u16) -> Result<Arc<DecodedTexture>, SqPackError> {
        if let Ok(guard) = self.sheets.read()
            && let Some(cached) = guard.get(&sheet)
        {
            return Ok(cached.clone());
        }

        let path = self.layout.sheet_resource_path(sheet);
        let decoded = Arc::new(self.reader.read_tex_rgba8(&path)?);
        if let Ok(mut guard) = self.sheets.write() {
            let entry = guard.entry(sheet).or_insert_with(|| decoded.clone());
            return Ok(entry.clone());
        }
        Ok(decoded)
    }

    /// Extract the single-channel 8-bit bitmap for `ch`, lazily decoding its owning texture sheet
    /// on first access. Returns `None` if `ch` is absent, empty (`w == 0 || h == 0`), out of bounds,
    /// or its backing sheet fails to decode.
    pub fn extract_glyph_bitmap(&self, ch: char) -> Option<GlyphBitmap> {
        let g = *self.fdt.glyph(ch)?;
        let w = usize::from(g.w);
        let h = usize::from(g.h);
        if w == 0 || h == 0 {
            return None;
        }
        let sheet_idx = g.sheet();
        let ch_idx = usize::from(g.channel());
        let tex = self.sheet_rgba8(sheet_idx).ok()?;
        let tw = tex.width as usize;
        let th = tex.height as usize;
        let u = usize::from(g.u);
        let v = usize::from(g.v);
        if u + w > tw || v + h > th {
            return None;
        }
        let mut alpha = vec![0u8; w * h];
        for y in 0..h {
            let src_row = (v + y) * tw + u;
            let dst_row = y * w;
            for x in 0..w {
                alpha[dst_row + x] = tex.rgba[(src_row + x) * 4 + ch_idx];
            }
        }
        Some(GlyphBitmap {
            codepoint: ch,
            width: w,
            height: h,
            advance_x: g.advance_x(),
            y_offset: g.y_offset(),
            alpha,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_inference_distinguishes_standard_and_chinese_fdts() {
        assert_eq!(
            FontAtlasLayout::infer_from_fdt_path("common/font/AXIS_18.fdt"),
            FontAtlasLayout::Standard
        );
        assert_eq!(
            FontAtlasLayout::infer_from_fdt_path("common/font/TrumpGothic_34.fdt"),
            FontAtlasLayout::Standard
        );
        assert_eq!(
            FontAtlasLayout::infer_from_fdt_path("common/font/ChnAXIS_180.fdt"),
            FontAtlasLayout::Chinese
        );
        assert_eq!(
            FontAtlasLayout::infer_from_fdt_path("common/font/ChnAXIS_360.fdt"),
            FontAtlasLayout::Chinese
        );
        assert_eq!(
            FontAtlasLayout::Standard.sheet_resource_path(3),
            "common/font/font3.tex"
        );
        assert_eq!(
            FontAtlasLayout::Chinese.sheet_resource_path(12),
            "common/font/font_chn_12.tex"
        );
    }
}
