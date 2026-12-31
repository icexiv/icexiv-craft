//! FFXIV `exd/uicolor.exh` + `exd/uicolor_0.exd` 8-theme RGBA palette loader.
//!
//! Verified via REA (`ffxiv_dx11.exe@0x140785e23`): every `UIColor` row stores 8 big-endian
//! `u32` RGBA columns corresponding directly to `ColorThemeType` (`0..=7`).

use std::collections::HashMap;

use ffprofile::SqPackReader;
use thiserror::Error;

/// Canonical FFXIV UI theme identifier (`ColorThemeType` `0..=7`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[repr(u8)]
pub enum UiTheme {
    Dark = 0,
    Light = 1,
    Classic = 2,
    ClearBlue = 3,
    ClearWhite = 4,
    ClearGreen = 5,
    ClearBlack = 6,
    ClearPink = 7,
}

impl UiTheme {
    pub const ALL: [Self; 8] = [
        Self::Dark,
        Self::Light,
        Self::Classic,
        Self::ClearBlue,
        Self::ClearWhite,
        Self::ClearGreen,
        Self::ClearBlack,
        Self::ClearPink,
    ];

    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Dark),
            1 => Some(Self::Light),
            2 => Some(Self::Classic),
            3 => Some(Self::ClearBlue),
            4 => Some(Self::ClearWhite),
            5 => Some(Self::ClearGreen),
            6 => Some(Self::ClearBlack),
            7 => Some(Self::ClearPink),
            _ => None,
        }
    }

    pub const fn id(self) -> u8 {
        self as u8
    }

    /// Short ASCII code suitable for filenames and ASCII-safe labels.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Dark => "T0_Dark",
            Self::Light => "T1_Light",
            Self::Classic => "T2_Classic",
            Self::ClearBlue => "T3_ClearBlue",
            Self::ClearWhite => "T4_ClearWhite",
            Self::ClearGreen => "T5_ClearGreen",
            Self::ClearBlack => "T6_ClearBlack",
            Self::ClearPink => "T7_ClearPink",
        }
    }

    /// English display name.
    pub const fn name_en(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
            Self::Classic => "Classic",
            Self::ClearBlue => "ClearBlue",
            Self::ClearWhite => "ClearWhite",
            Self::ClearGreen => "ClearGreen",
            Self::ClearBlack => "ClearBlack",
            Self::ClearPink => "ClearPink",
        }
    }

    /// Simplified Chinese display name.
    pub const fn name_cn(self) -> &'static str {
        match self {
            Self::Dark => "暗色",
            Self::Light => "浅色",
            Self::Classic => "经典",
            Self::ClearBlue => "透明蓝",
            Self::ClearWhite => "透明白",
            Self::ClearGreen => "透明绿",
            Self::ClearBlack => "透明黑",
            Self::ClearPink => "透明粉",
        }
    }

    /// Whether this theme uses translucent window textures (`T3..=T7`).
    pub const fn is_translucent(self) -> bool {
        (self as u8) >= 3
    }
}

#[derive(Debug, Error)]
pub enum UiColorError {
    #[error("SqPack read error: {0}")]
    SqPack(#[from] ffprofile::SqPackError),
    #[error("invalid UIColor EXH/EXD data: {0}")]
    InvalidFormat(&'static str),
}

/// Parsed `exd/uicolor_0.exd` 8-column color table.
#[derive(Debug, Clone)]
pub struct UiColorTable {
    rows: HashMap<u32, [[u8; 4]; 8]>,
}

impl UiColorTable {
    /// Load and parse `exd/uicolor.exh` + `exd/uicolor_0.exd` from SqPack.
    pub fn load(reader: &SqPackReader) -> Result<Self, UiColorError> {
        let exh = reader.read_bytes("exd/uicolor.exh")?;
        let exd = reader.read_bytes("exd/uicolor_0.exd")?;
        Self::parse(&exh, &exd)
    }

    /// Parse raw `exd/uicolor.exh` and `exd/uicolor_0.exd` bytes.
    pub fn parse(exh: &[u8], exd: &[u8]) -> Result<Self, UiColorError> {
        if exh.len() < 32 || &exh[0..4] != b"EXHF" {
            return Err(UiColorError::InvalidFormat("bad EXHF header"));
        }
        if exd.len() < 32 || &exd[0..4] != b"EXDF" {
            return Err(UiColorError::InvalidFormat("bad EXDF header"));
        }

        let col_cnt = usize::from(u16::from_be_bytes([exh[8], exh[9]]));
        let col_end = 32usize
            .checked_add(col_cnt * 4)
            .ok_or(UiColorError::InvalidFormat("column count overflow"))?;
        if exh.len() < col_end {
            return Err(UiColorError::InvalidFormat("truncated EXHF columns"));
        }

        let mut u32_col_offsets = Vec::new();
        for i in 0..col_cnt {
            let off = 32 + i * 4;
            let ctype = u16::from_be_bytes([exh[off], exh[off + 1]]);
            let coff = usize::from(u16::from_be_bytes([exh[off + 2], exh[off + 3]]));
            if ctype == 7 {
                u32_col_offsets.push(coff);
            }
        }
        if u32_col_offsets.is_empty() {
            return Err(UiColorError::InvalidFormat(
                "no UInt32 columns in uicolor.exh",
            ));
        }

        let index_size = u32::from_be_bytes([exd[8], exd[9], exd[10], exd[11]]) as usize;
        let index_end = 32usize
            .checked_add(index_size)
            .ok_or(UiColorError::InvalidFormat("EXDF index overflow"))?;
        if exd.len() < index_end {
            return Err(UiColorError::InvalidFormat("truncated EXDF index"));
        }

        let row_count = index_size / 8;
        let mut rows = HashMap::with_capacity(row_count);
        for i in 0..row_count {
            let eoff = 32 + i * 8;
            let rid = u32::from_be_bytes([exd[eoff], exd[eoff + 1], exd[eoff + 2], exd[eoff + 3]]);
            let roff =
                u32::from_be_bytes([exd[eoff + 4], exd[eoff + 5], exd[eoff + 6], exd[eoff + 7]])
                    as usize;
            let payload_start = roff
                .checked_add(6)
                .ok_or(UiColorError::InvalidFormat("row offset overflow"))?;

            let mut cols = [[255u8, 255, 255, 255]; 8];
            for (theme_idx, &coff) in u32_col_offsets.iter().take(8).enumerate() {
                let p = payload_start
                    .checked_add(coff)
                    .ok_or(UiColorError::InvalidFormat("column offset overflow"))?;
                if p + 4 > exd.len() {
                    return Err(UiColorError::InvalidFormat("truncated EXDF row data"));
                }
                let v = u32::from_be_bytes([exd[p], exd[p + 1], exd[p + 2], exd[p + 3]]);
                cols[theme_idx] = [
                    ((v >> 24) & 0xFF) as u8,
                    ((v >> 16) & 0xFF) as u8,
                    ((v >> 8) & 0xFF) as u8,
                    (v & 0xFF) as u8,
                ];
            }
            // If fewer than 8 columns exist, repeat column 0 for remaining slots.
            if u32_col_offsets.len() < 8 {
                for slot in u32_col_offsets.len()..8 {
                    cols[slot] = cols[0];
                }
            }
            rows.insert(rid, cols);
        }

        Ok(Self { rows })
    }

    /// Build a table from explicit entries (for deterministic offline unit tests).
    pub fn from_rows(rows: HashMap<u32, [[u8; 4]; 8]>) -> Self {
        Self { rows }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Look up `[R, G, B, A]` for `(row_id, theme_id)`, returning `None` if absent.
    pub fn get(&self, row_id: u32, theme: UiTheme) -> Option<[u8; 4]> {
        self.rows.get(&row_id).map(|cols| cols[theme.id() as usize])
    }

    /// Look up `[R, G, B, A]` with a fallback color.
    pub fn get_or(&self, row_id: u32, theme: UiTheme, fallback: [u8; 4]) -> [u8; 4] {
        self.get(row_id, theme).unwrap_or(fallback)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_synthetic_uicolor_exh_exd_8_columns() {
        // Minimal EXHF: 32B header + 8 UInt32 columns (ctype=7, coff=0,4,8,...,28)
        let mut exh = vec![0u8; 32 + 8 * 4];
        exh[0..4].copy_from_slice(b"EXHF");
        exh[8..10].copy_from_slice(&8u16.to_be_bytes());
        for i in 0..8usize {
            let off = 32 + i * 4;
            exh[off..off + 2].copy_from_slice(&7u16.to_be_bytes());
            exh[off + 2..off + 4].copy_from_slice(&((i * 4) as u16).to_be_bytes());
        }

        // Minimal EXDF: 32B header + 8B index (1 row: id=42 at offset 40) + 6B row hdr + 32B payload
        let mut exd = vec![0u8; 32 + 8 + 6 + 32];
        exd[0..4].copy_from_slice(b"EXDF");
        exd[8..12].copy_from_slice(&8u32.to_be_bytes());
        exd[32..36].copy_from_slice(&42u32.to_be_bytes());
        exd[36..40].copy_from_slice(&40u32.to_be_bytes());
        for t in 0..8u8 {
            let p = 40 + 6 + (t as usize) * 4;
            let rgba = [10 * t, 20 * t, 30 * t, 255];
            exd[p..p + 4].copy_from_slice(&rgba);
        }

        let tbl = UiColorTable::parse(&exh, &exd).expect("parse synthetic uicolor");
        assert_eq!(tbl.len(), 1);
        assert_eq!(tbl.get(42, UiTheme::Dark), Some([0, 0, 0, 255]));
        assert_eq!(tbl.get(42, UiTheme::ClearPink), Some([70, 140, 210, 255]));
        assert_eq!(tbl.get(999, UiTheme::Dark), None);
    }
}
