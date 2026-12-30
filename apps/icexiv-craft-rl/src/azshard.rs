#![forbid(unsafe_code)]

//! Exact binary `.azshard` shard format reader & streaming writer shared byte-for-byte
//! with Python `training/shard_format.py`.
//!
//! All multi-byte integers and IEEE-754 floats are encoded in **little-endian** byte order.
//! Supports writing v2 (`880` bytes/record, carrying training-only Top-10 root `Q_u(s,a)` +
//! reserved wire slots for full v2 layout compatibility) and reading both legacy v1 (`720` B)
//! and v2 (`880` B) shards seamlessly.
//!
//! ## File Header (`32` bytes, offset `0..32`)
//!
//! | Offset   | Size | Type       | Field          | Value / Description                 |
//! |----------|------|------------|----------------|-------------------------------------|
//! | `0..4`   | 4 B  | `[u8; 4]`  | `magic`        | `b"AZS1"`                           |
//! | `4..8`   | 4 B  | `u32`      | `version`      | `1` (720B) or `2` (880B, default)   |
//! | `8..10`  | 2 B  | `u16`      | `feature_dim`  | `128`                               |
//! | `10..12` | 2 B  | `u16`      | `num_actions`  | `38`                                |
//! | `12..16` | 4 B  | `u32`      | `flags`        | `0`                                 |
//! | `16..24` | 8 B  | `u64`      | `num_records`  | Number of records in file           |
//! | `24..32` | 8 B  | `u64`      | `reserved`     | `0`                                 |
//!
//! ## Fixed-Size v2 Record (`880` bytes, 16-byte aligned, C layout, zero hidden padding)
//!
//! Bytes `0..720` are strictly layout-compatible with v1 (`720` bytes):
//!
//! | Offset     | Size  | Type         | Field             | Description                                           |
//! |------------|-------|--------------|-------------------|-------------------------------------------------------|
//! | `0..512`   | 512 B | `[f32; 128]` | `features`        | 128-dim state/recipe/utility/mechanics input          |
//! | `512..664` | 152 B | `[f32; 38]`  | `policy_target`   | Improved search policy target over 38 actions         |
//! | `664..672` | 8 B   | `u64`        | `legal_mask`      | Bitmask of legal actions (bit `i` = action `i`)       |
//! | `672..676` | 4 B   | `f32`        | `z_mc`            | Undiscounted Monte Carlo episode utility              |
//! | `676..680` | 4 B   | `f32`        | `v_mix`           | Search root mixed value estimate                      |
//! | `680..684` | 4 B   | `f32`        | `steps_rem`       | Untruncated remaining advancing steps                 |
//! | `684..688` | 4 B   | `f32`        | `p_comp`          | Episode completion indicator (`0.0` or `1.0`)         |
//! | `688..692` | 4 B   | `f32`        | `p_full`          | Episode full-goal indicator (`0.0` or `1.0`)          |
//! | `692..696` | 4 B   | `f32`        | `q_ratio`         | Final quality ratio `Q_T / Q_max`                     |
//! | `696..708` | 12 B  | `[f32; 3]`   | `tiers_hit`       | 3-tier hit indicators `[I[Q>=Q1..3]]`                 |
//! | `708..712` | 4 B   | `f32`        | `sample_weight`   | Training sample loss weight                           |
//! | `712..713` | 1 B   | `u8`         | `is_full_search`  | `1` for full-cap search, `0` for fast-cap             |
//! | `713..714` | 1 B   | `u8`         | `train_aux_flags` | bit0=valid Top-10 Q, bit1=reserved                    |
//! | `714..716` | 2 B   | `[u8; 2]`    | `pad`             | Explicit zero padding                                 |
//! | `716..720` | 4 B   | `u32`        | `pad2`            | Explicit zero padding (16B alignment)                 |
//! | `720..760` | 40 B  | `[f32; 10]`  | `top_q_u`         | Root Top-10 `Q_u(s,a)` (`visits >= 2`, `is_full == 1`)|
//! | `760..800` | 40 B  | `[f32; 10]`  | `top_q_steps`     | Reserved wire slot (`0.0` when unused)                |
//! | `800..840` | 40 B  | `[f32; 10]`  | `katago_aux`      | Reserved wire slot (`0.0` when unused)                |
//! | `840..860` | 20 B  | `[u16; 10]`  | `top_visits`      | Root visit counts for Top-10 actions (`0` if empty)   |
//! | `860..870` | 10 B  | `[u8; 10]`   | `top_act_idx`     | Root action indices `0..37` (`255` if empty slot)     |
//! | `870..880` | 10 B  | `[u8; 10]`   | `pad_v2`          | Explicit zero padding (total `880` B, 16B aligned)    |

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// 4-byte `.azshard` file magic (`AZS1`).
pub const AZSHARD_MAGIC: [u8; 4] = *b"AZS1";
/// Legacy v1 binary format version (`720` bytes/record).
pub const AZSHARD_VERSION_V1: u32 = 1;
/// Current v2 binary format version (`880` bytes/record with Top-10 `Q_u` slots).
pub const AZSHARD_VERSION_V2: u32 = 2;
/// Default binary format version written by [`AzShardWriter`] (`2`).
pub const AZSHARD_VERSION: u32 = AZSHARD_VERSION_V2;
/// Feature vector dimension stored per record (`128`).
pub const AZSHARD_FEATURE_DIM: u16 = 128;
/// Action space dimension stored per record (`38`).
pub const AZSHARD_NUM_ACTIONS: u16 = 38;
/// Maximum number of top-visited root actions recorded for training-only `Q_u(s,a)` supervision.
pub const AZSHARD_TOP_Q_K: usize = 10;
/// Wire slot dimension for reserved v2 aux array.
pub const AZSHARD_KATAGO_AUX_DIM: usize = 10;
/// Sentinel action index for unused slots in `top_act_idx`.
pub const AZSHARD_EMPTY_ACTION_IDX: u8 = u8::MAX;
/// `train_aux_flags` bit 0: record carries valid root Top-10 `Q_u` entries (`is_full_search == 1`, `visits >= 2`).
pub const AZSHARD_AUX_FLAG_TOP_Q: u8 = 1 << 0;
/// `train_aux_flags` bit 1: reserved flag bit for v2 compatibility.
pub const AZSHARD_AUX_FLAG_KATAGO: u8 = 1 << 1;
/// Exact binary header size in bytes (`32`).
pub const AZSHARD_HEADER_BYTES: usize = 32;
/// Exact legacy v1 binary record size in bytes (`720`, 16-byte aligned).
pub const AZSHARD_RECORD_BYTES_V1: usize = 720;
/// Exact v2 binary record size in bytes (`880`, 16-byte aligned).
pub const AZSHARD_RECORD_BYTES_V2: usize = 880;
/// Current default binary record size in bytes (`880`, 16-byte aligned).
pub const AZSHARD_RECORD_BYTES: usize = AZSHARD_RECORD_BYTES_V2;

/// 32-byte `.azshard` file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AzShardHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub feature_dim: u16,
    pub num_actions: u16,
    pub flags: u32,
    pub num_records: u64,
    pub reserved: u64,
}

impl Default for AzShardHeader {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl AzShardHeader {
    pub const fn new(num_records: u64, flags: u32) -> Self {
        Self::new_with_version(AZSHARD_VERSION, num_records, flags)
    }

    pub const fn new_with_version(version: u32, num_records: u64, flags: u32) -> Self {
        Self {
            magic: AZSHARD_MAGIC,
            version,
            feature_dim: AZSHARD_FEATURE_DIM,
            num_actions: AZSHARD_NUM_ACTIONS,
            flags,
            num_records,
            reserved: 0,
        }
    }

    /// Exact byte size of each record for this header's format version (`720` for v1, `880` for v2).
    pub const fn record_bytes(&self) -> usize {
        match self.version {
            AZSHARD_VERSION_V1 => AZSHARD_RECORD_BYTES_V1,
            _ => AZSHARD_RECORD_BYTES_V2,
        }
    }

    /// Encode into exact 32-byte little-endian layout.
    pub fn to_le_bytes(&self) -> [u8; AZSHARD_HEADER_BYTES] {
        let mut buf = [0u8; AZSHARD_HEADER_BYTES];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..10].copy_from_slice(&self.feature_dim.to_le_bytes());
        buf[10..12].copy_from_slice(&self.num_actions.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.num_records.to_le_bytes());
        buf[24..32].copy_from_slice(&self.reserved.to_le_bytes());
        buf
    }

    /// Decode and validate a 32-byte little-endian header (accepts v1 and v2).
    pub fn from_le_bytes(buf: &[u8; AZSHARD_HEADER_BYTES]) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&buf[0..4]);
        if magic != AZSHARD_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid azshard magic: {magic:?}"),
            ));
        }
        let version = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        if version != AZSHARD_VERSION_V1 && version != AZSHARD_VERSION_V2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported azshard version {version}, expected {AZSHARD_VERSION_V1} or {AZSHARD_VERSION_V2}"
                ),
            ));
        }
        let feature_dim = u16::from_le_bytes([buf[8], buf[9]]);
        if feature_dim != AZSHARD_FEATURE_DIM {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unexpected azshard feature_dim {feature_dim}, expected {AZSHARD_FEATURE_DIM}"
                ),
            ));
        }
        let num_actions = u16::from_le_bytes([buf[10], buf[11]]);
        if num_actions != AZSHARD_NUM_ACTIONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unexpected azshard num_actions {num_actions}, expected {AZSHARD_NUM_ACTIONS}"
                ),
            ));
        }
        let flags = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let num_records = u64::from_le_bytes([
            buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
        ]);
        let reserved = u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]);
        Ok(Self {
            magic,
            version,
            feature_dim,
            num_actions,
            flags,
            num_records,
            reserved,
        })
    }
}

/// Fixed-size 880-byte (16-byte aligned, C layout, zero hidden padding) `.azshard` v2 record.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AzShardRecord {
    pub features: [f32; AZSHARD_FEATURE_DIM as usize],
    pub policy_target: [f32; AZSHARD_NUM_ACTIONS as usize],
    pub legal_mask: u64,
    pub z_mc: f32,
    pub v_mix: f32,
    pub steps_rem: f32,
    pub p_comp: f32,
    pub p_full: f32,
    pub q_ratio: f32,
    pub tiers_hit: [f32; 3],
    pub sample_weight: f32,
    pub is_full_search: u8,
    pub train_aux_flags: u8,
    pub pad: [u8; 2],
    pub pad2: u32,
    pub top_q_u: [f32; AZSHARD_TOP_Q_K],
    pub top_q_steps: [f32; AZSHARD_TOP_Q_K],
    pub katago_aux: [f32; AZSHARD_KATAGO_AUX_DIM],
    pub top_visits: [u16; AZSHARD_TOP_Q_K],
    pub top_act_idx: [u8; AZSHARD_TOP_Q_K],
    pub pad_v2: [u8; 10],
}

// Compile-time layout & alignment invariants (strictly 880 bytes, 16-byte aligned, zero hidden padding).
const _: () = assert!(std::mem::size_of::<AzShardRecord>() == AZSHARD_RECORD_BYTES);
const _: () = assert!(AZSHARD_RECORD_BYTES.is_multiple_of(16));
const _: () = assert!(std::mem::offset_of!(AzShardRecord, features) == 0);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, policy_target) == 512);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, legal_mask) == 664);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, z_mc) == 672);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, v_mix) == 676);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, steps_rem) == 680);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, p_comp) == 684);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, p_full) == 688);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, q_ratio) == 692);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, tiers_hit) == 696);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, sample_weight) == 708);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, is_full_search) == 712);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, train_aux_flags) == 713);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, pad) == 714);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, pad2) == 716);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, top_q_u) == 720);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, top_q_steps) == 760);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, katago_aux) == 800);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, top_visits) == 840);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, top_act_idx) == 860);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, pad_v2) == 870);

impl Default for AzShardRecord {
    fn default() -> Self {
        Self {
            features: [0.0; AZSHARD_FEATURE_DIM as usize],
            policy_target: [0.0; AZSHARD_NUM_ACTIONS as usize],
            legal_mask: 0,
            z_mc: 0.0,
            v_mix: 0.0,
            steps_rem: 0.0,
            p_comp: 0.0,
            p_full: 0.0,
            q_ratio: 0.0,
            tiers_hit: [0.0; 3],
            sample_weight: 1.0,
            is_full_search: 0,
            train_aux_flags: 0,
            pad: [0; 2],
            pad2: 0,
            top_q_u: [0.0; AZSHARD_TOP_Q_K],
            top_q_steps: [0.0; AZSHARD_TOP_Q_K],
            katago_aux: [0.0; AZSHARD_KATAGO_AUX_DIM],
            top_visits: [0; AZSHARD_TOP_Q_K],
            top_act_idx: [AZSHARD_EMPTY_ACTION_IDX; AZSHARD_TOP_Q_K],
            pad_v2: [0; 10],
        }
    }
}

impl AzShardRecord {
    fn write_v1_prefix(&self, buf: &mut [u8], write_aux_flags: bool) {
        let mut off = 0usize;
        for &v in &self.features {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 512);
        for &v in &self.policy_target {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 664);
        buf[off..off + 8].copy_from_slice(&self.legal_mask.to_le_bytes());
        off += 8;
        for v in [
            self.z_mc,
            self.v_mix,
            self.steps_rem,
            self.p_comp,
            self.p_full,
            self.q_ratio,
        ] {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 696);
        for &v in &self.tiers_hit {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 708);
        buf[off..off + 4].copy_from_slice(&self.sample_weight.to_le_bytes());
        off += 4;
        buf[off] = self.is_full_search;
        off += 1;
        buf[off] = if write_aux_flags {
            self.train_aux_flags
        } else {
            0
        };
        off += 1;
        // Always write canonical zero padding on disk for deterministic hashes.
        buf[off..off + 2].copy_from_slice(&[0u8; 2]);
        off += 2;
        buf[off..off + 4].copy_from_slice(&0u32.to_le_bytes());
        off += 4;
        debug_assert_eq!(off, AZSHARD_RECORD_BYTES_V1);
    }

    /// Encode legacy v1 720-byte prefix (used for backward-compatibility tests).
    pub fn write_le_bytes_v1(&self, buf: &mut [u8; AZSHARD_RECORD_BYTES_V1]) {
        self.write_v1_prefix(buf, false);
    }

    /// Encode v2 record into an exact 880-byte little-endian buffer without `unsafe`.
    pub fn write_le_bytes(&self, buf: &mut [u8; AZSHARD_RECORD_BYTES]) {
        self.write_v1_prefix(&mut buf[..AZSHARD_RECORD_BYTES_V1], true);
        let mut off = AZSHARD_RECORD_BYTES_V1;
        for &v in &self.top_q_u {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 760);
        for &v in &self.top_q_steps {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 800);
        for &v in &self.katago_aux {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 840);
        for &v in &self.top_visits {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
            off += 2;
        }
        debug_assert_eq!(off, 860);
        buf[off..off + AZSHARD_TOP_Q_K].copy_from_slice(&self.top_act_idx);
        off += AZSHARD_TOP_Q_K;
        debug_assert_eq!(off, 870);
        buf[off..off + 10].copy_from_slice(&[0u8; 10]);
        off += 10;
        debug_assert_eq!(off, AZSHARD_RECORD_BYTES);
    }

    /// Encode into an owned 880-byte little-endian array.
    pub fn to_le_bytes(&self) -> [u8; AZSHARD_RECORD_BYTES] {
        let mut buf = [0u8; AZSHARD_RECORD_BYTES];
        self.write_le_bytes(&mut buf);
        buf
    }

    #[inline]
    fn read_f32(b: &[u8], off: usize) -> f32 {
        f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    /// Decode a legacy 720-byte v1 little-endian buffer into an [`AzShardRecord`]
    /// with `train_aux_flags = 0` and empty v2 aux slots.
    pub fn from_le_bytes_v1(buf: &[u8; AZSHARD_RECORD_BYTES_V1]) -> Self {
        let mut rec = Self::default();
        for (i, slot) in rec.features.iter_mut().enumerate() {
            *slot = Self::read_f32(buf, i * 4);
        }
        for (i, slot) in rec.policy_target.iter_mut().enumerate() {
            *slot = Self::read_f32(buf, 512 + i * 4);
        }
        rec.legal_mask = u64::from_le_bytes([
            buf[664], buf[665], buf[666], buf[667], buf[668], buf[669], buf[670], buf[671],
        ]);
        rec.z_mc = Self::read_f32(buf, 672);
        rec.v_mix = Self::read_f32(buf, 676);
        rec.steps_rem = Self::read_f32(buf, 680);
        rec.p_comp = Self::read_f32(buf, 684);
        rec.p_full = Self::read_f32(buf, 688);
        rec.q_ratio = Self::read_f32(buf, 692);
        rec.tiers_hit = [
            Self::read_f32(buf, 696),
            Self::read_f32(buf, 700),
            Self::read_f32(buf, 704),
        ];
        rec.sample_weight = Self::read_f32(buf, 708);
        rec.is_full_search = buf[712];
        rec.train_aux_flags = 0;
        rec.pad = [0, 0];
        rec.pad2 = 0;
        rec
    }

    /// Decode an 880-byte v2 little-endian buffer into an [`AzShardRecord`].
    pub fn from_le_bytes(buf: &[u8; AZSHARD_RECORD_BYTES]) -> Self {
        let mut prefix = [0u8; AZSHARD_RECORD_BYTES_V1];
        prefix.copy_from_slice(&buf[..AZSHARD_RECORD_BYTES_V1]);
        let mut rec = Self::from_le_bytes_v1(&prefix);
        rec.train_aux_flags = buf[713];
        rec.pad = [buf[714], buf[715]];
        rec.pad2 = u32::from_le_bytes([buf[716], buf[717], buf[718], buf[719]]);
        for (i, slot) in rec.top_q_u.iter_mut().enumerate() {
            *slot = Self::read_f32(buf, 720 + i * 4);
        }
        for (i, slot) in rec.top_q_steps.iter_mut().enumerate() {
            *slot = Self::read_f32(buf, 760 + i * 4);
        }
        for (i, slot) in rec.katago_aux.iter_mut().enumerate() {
            *slot = Self::read_f32(buf, 800 + i * 4);
        }
        for (i, slot) in rec.top_visits.iter_mut().enumerate() {
            let off = 840 + i * 2;
            *slot = u16::from_le_bytes([buf[off], buf[off + 1]]);
        }
        rec.top_act_idx.copy_from_slice(&buf[860..870]);
        rec.pad_v2.copy_from_slice(&buf[870..880]);
        rec
    }

    /// Validate numerical sanity of a record (finite values, valid probability simplex & bounds).
    pub fn validate(&self) -> Result<(), String> {
        if self.features.iter().any(|v| !v.is_finite()) {
            return Err("non-finite feature value".to_string());
        }
        if self
            .policy_target
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid policy_target entry".to_string());
        }
        let pi_sum: f32 = self.policy_target.iter().sum();
        if (pi_sum - 1.0).abs() > 1e-2 {
            return Err(format!("policy_target sum {pi_sum} deviates from 1.0"));
        }
        for (name, v) in [
            ("z_mc", self.z_mc),
            ("v_mix", self.v_mix),
            ("steps_rem", self.steps_rem),
            ("p_comp", self.p_comp),
            ("p_full", self.p_full),
            ("q_ratio", self.q_ratio),
            ("sample_weight", self.sample_weight),
        ] {
            if !v.is_finite() {
                return Err(format!("non-finite scalar {name}"));
            }
        }
        if self.steps_rem < 0.0 {
            return Err(format!("negative steps_rem: {}", self.steps_rem));
        }
        if self.sample_weight < 0.0 {
            return Err(format!("negative sample_weight: {}", self.sample_weight));
        }
        if self.tiers_hit.iter().any(|v| !v.is_finite()) {
            return Err("non-finite tiers_hit".to_string());
        }
        if self.is_full_search > 1 {
            return Err(format!(
                "is_full_search must be 0 or 1, got {}",
                self.is_full_search
            ));
        }
        let valid_flags = AZSHARD_AUX_FLAG_TOP_Q | AZSHARD_AUX_FLAG_KATAGO;
        if (self.train_aux_flags & !valid_flags) != 0 {
            return Err(format!(
                "unknown train_aux_flags bits: {:#x}",
                self.train_aux_flags
            ));
        }
        if self.is_full_search == 0 {
            if (self.train_aux_flags & AZSHARD_AUX_FLAG_TOP_Q) != 0 {
                return Err("AZSHARD_AUX_FLAG_TOP_Q set while is_full_search == 0".to_string());
            }
            if self.top_visits.iter().any(|&v| v > 0) {
                return Err("non-zero top_visits while is_full_search == 0".to_string());
            }
        }
        for j in 0..AZSHARD_TOP_Q_K {
            let qu = self.top_q_u[j];
            let qs = self.top_q_steps[j];
            if !qu.is_finite() || !qs.is_finite() || qs < 0.0 {
                return Err(format!("invalid top_q[{j}] = ({qu}, {qs})"));
            }
            let vis = self.top_visits[j];
            let act = self.top_act_idx[j];
            if vis > 0 {
                if vis < 2 {
                    return Err(format!(
                        "top_visits[{j}] = {vis} < 2 violates anti-pollution minimum"
                    ));
                }
                if usize::from(act) >= usize::from(AZSHARD_NUM_ACTIONS) {
                    return Err(format!("top_act_idx[{j}] = {act} out of bounds"));
                }
                if ((self.legal_mask >> act) & 1) == 0 {
                    return Err(format!(
                        "top_act_idx[{j}] = {act} is not legal in legal_mask {:#x}",
                        self.legal_mask
                    ));
                }
                if !(0.0..=1.0).contains(&qu) {
                    return Err(format!("top_q_u[{j}] = {qu} out of [0, 1]"));
                }
            } else if act != AZSHARD_EMPTY_ACTION_IDX {
                return Err(format!(
                    "empty top_q slot {j} has top_act_idx={act} != {AZSHARD_EMPTY_ACTION_IDX}"
                ));
            }
        }
        if self.katago_aux.iter().any(|v| !v.is_finite()) {
            return Err("non-finite katago_aux entry".to_string());
        }
        Ok(())
    }
}

/// Streaming buffered writer for `.azshard` files (writes v2 880B records by default).
///
/// Writes a placeholder 32-byte header on creation, streams records via [`BufWriter`],
/// and back-patches the exact `num_records` header on [`Self::finish`].
pub struct AzShardWriter<W: Write + Seek = File> {
    writer: BufWriter<W>,
    version: u32,
    flags: u32,
    num_records: u64,
    scratch_v2: [u8; AZSHARD_RECORD_BYTES_V2],
    scratch_v1: [u8; AZSHARD_RECORD_BYTES_V1],
}

impl AzShardWriter<File> {
    /// Create (or truncate) a v2 `.azshard` file on disk, creating parent directories if needed.
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::create_with_flags(path, 0)
    }

    /// Create (or truncate) a v2 `.azshard` file with explicit header `flags`.
    pub fn create_with_flags(path: impl AsRef<Path>, flags: u32) -> io::Result<Self> {
        Self::create_with_version(path, AZSHARD_VERSION, flags)
    }

    /// Create (or truncate) an `.azshard` file with explicit `version` (`1` or `2`) and `flags`.
    pub fn create_with_version(
        path: impl AsRef<Path>,
        version: u32,
        flags: u32,
    ) -> io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        Self::from_writer_with_version(file, version, flags)
    }
}

impl<W: Write + Seek> AzShardWriter<W> {
    /// Wrap any seekable writer with a 256 KiB [`BufWriter`] and emit the initial v2 header.
    pub fn from_writer(inner: W, flags: u32) -> io::Result<Self> {
        Self::from_writer_with_version(inner, AZSHARD_VERSION, flags)
    }

    /// Wrap any seekable writer with an explicit shard `version` (`1` or `2`).
    pub fn from_writer_with_version(inner: W, version: u32, flags: u32) -> io::Result<Self> {
        if version != AZSHARD_VERSION_V1 && version != AZSHARD_VERSION_V2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported azshard version {version}"),
            ));
        }
        let mut writer = BufWriter::with_capacity(256 * 1024, inner);
        let placeholder = AzShardHeader::new_with_version(version, 0, flags).to_le_bytes();
        writer.write_all(&placeholder)?;
        Ok(Self {
            writer,
            version,
            flags,
            num_records: 0,
            scratch_v2: [0u8; AZSHARD_RECORD_BYTES_V2],
            scratch_v1: [0u8; AZSHARD_RECORD_BYTES_V1],
        })
    }

    /// Stream one record to the buffer.
    pub fn write_record(&mut self, rec: &AzShardRecord) -> io::Result<()> {
        if self.version == AZSHARD_VERSION_V1 {
            rec.write_le_bytes_v1(&mut self.scratch_v1);
            self.writer.write_all(&self.scratch_v1)?;
        } else {
            rec.write_le_bytes(&mut self.scratch_v2);
            self.writer.write_all(&self.scratch_v2)?;
        }
        self.num_records = self.num_records.saturating_add(1);
        Ok(())
    }

    /// Stream a batch of records.
    pub fn write_records(&mut self, records: &[AzShardRecord]) -> io::Result<()> {
        for rec in records {
            self.write_record(rec)?;
        }
        Ok(())
    }

    /// Number of records written so far.
    pub fn num_records(&self) -> u64 {
        self.num_records
    }

    /// Flush all buffered records, back-patch the 32-byte header with exact `num_records`,
    /// and flush the header.
    pub fn finish(mut self) -> io::Result<AzShardHeader> {
        let header = AzShardHeader::new_with_version(self.version, self.num_records, self.flags);
        self.writer.flush()?;
        self.writer.seek(SeekFrom::Start(0))?;
        self.writer.write_all(&header.to_le_bytes())?;
        self.writer.flush()?;
        Ok(header)
    }
}

/// Streaming buffered reader for `.azshard` files (supports both legacy v1 and v2).
pub struct AzShardReader<R: Read = File> {
    reader: BufReader<R>,
    header: AzShardHeader,
    read_count: u64,
    scratch_v2: [u8; AZSHARD_RECORD_BYTES_V2],
    scratch_v1: [u8; AZSHARD_RECORD_BYTES_V1],
}

impl AzShardReader<File> {
    /// Open an `.azshard` file, validate header fields AND exact file byte length.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        let reader = Self::from_reader(file)?;
        let rec_bytes = reader.header.record_bytes();
        let expected_len = AZSHARD_HEADER_BYTES as u64
            + reader
                .header
                .num_records
                .checked_mul(rec_bytes as u64)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "azshard size overflow")
                })?;
        if file_len != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "azshard file length mismatch: actual={file_len} bytes, expected={expected_len} bytes (header 32 + {} * {rec_bytes})",
                    reader.header.num_records
                ),
            ));
        }
        Ok(reader)
    }
}

impl<R: Read> AzShardReader<R> {
    /// Wrap any [`Read`] stream and parse/validate the 32-byte `.azshard` header.
    pub fn from_reader(inner: R) -> io::Result<Self> {
        let mut reader = BufReader::with_capacity(256 * 1024, inner);
        let mut hdr_buf = [0u8; AZSHARD_HEADER_BYTES];
        reader.read_exact(&mut hdr_buf)?;
        let header = AzShardHeader::from_le_bytes(&hdr_buf)?;
        Ok(Self {
            reader,
            header,
            read_count: 0,
            scratch_v2: [0u8; AZSHARD_RECORD_BYTES_V2],
            scratch_v1: [0u8; AZSHARD_RECORD_BYTES_V1],
        })
    }

    pub fn header(&self) -> AzShardHeader {
        self.header
    }

    pub fn num_records(&self) -> u64 {
        self.header.num_records
    }

    pub fn records_remaining(&self) -> u64 {
        self.header.num_records.saturating_sub(self.read_count)
    }

    /// Read the next record (promoting legacy v1 720B records to v2 with empty aux slots),
    /// returning `Ok(None)` at exact EOF.
    pub fn read_next(&mut self) -> io::Result<Option<AzShardRecord>> {
        if self.read_count >= self.header.num_records {
            return Ok(None);
        }
        let rec = if self.header.version == AZSHARD_VERSION_V1 {
            self.reader.read_exact(&mut self.scratch_v1)?;
            AzShardRecord::from_le_bytes_v1(&self.scratch_v1)
        } else {
            self.reader.read_exact(&mut self.scratch_v2)?;
            AzShardRecord::from_le_bytes(&self.scratch_v2)
        };
        self.read_count += 1;
        Ok(Some(rec))
    }

    /// Read all remaining records into a `Vec`.
    pub fn read_all_records(mut self) -> io::Result<Vec<AzShardRecord>> {
        let cap = usize::try_from(self.records_remaining()).unwrap_or(0);
        let mut out = Vec::with_capacity(cap);
        while let Some(rec) = self.read_next()? {
            out.push(rec);
        }
        Ok(out)
    }
}

/// Convenience helper: write a slice of records into an `.azshard` file and finalize the header.
pub fn write_shard_file(
    path: impl AsRef<Path>,
    records: &[AzShardRecord],
) -> io::Result<AzShardHeader> {
    let mut writer = AzShardWriter::create(path)?;
    writer.write_records(records)?;
    writer.finish()
}

/// Convenience helper: open, verify exact size & header, and load all records from an `.azshard` file.
pub fn read_shard_file(path: impl AsRef<Path>) -> io::Result<(AzShardHeader, Vec<AzShardRecord>)> {
    let reader = AzShardReader::open(path)?;
    let header = reader.header();
    let records = reader.read_all_records()?;
    Ok((header, records))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn azshard_exact_header_and_880b_record_layout() {
        assert_eq!(std::mem::size_of::<AzShardRecord>(), 880);
        assert_eq!(AZSHARD_HEADER_BYTES, 32);
        assert_eq!(AZSHARD_RECORD_BYTES_V1, 720);
        assert_eq!(AZSHARD_RECORD_BYTES_V2, 880);
        assert_eq!(AZSHARD_RECORD_BYTES, 880);
        assert_eq!(AZSHARD_RECORD_BYTES % 16, 0);

        let hdr = AzShardHeader::new(42, 7);
        let hdr_bytes = hdr.to_le_bytes();
        assert_eq!(&hdr_bytes[0..4], b"AZS1");
        assert_eq!(u32::from_le_bytes(hdr_bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u16::from_le_bytes(hdr_bytes[8..10].try_into().unwrap()),
            128
        );
        assert_eq!(
            u16::from_le_bytes(hdr_bytes[10..12].try_into().unwrap()),
            38
        );
        assert_eq!(u32::from_le_bytes(hdr_bytes[12..16].try_into().unwrap()), 7);
        assert_eq!(
            u64::from_le_bytes(hdr_bytes[16..24].try_into().unwrap()),
            42
        );
        assert_eq!(u64::from_le_bytes(hdr_bytes[24..32].try_into().unwrap()), 0);
        assert_eq!(AzShardHeader::from_le_bytes(&hdr_bytes).unwrap(), hdr);
    }

    #[test]
    fn azshard_streaming_write_and_verified_roundtrip_v2_and_legacy_v1() {
        let tmp_v2 = NamedTempFile::new().expect("temp v2 file");
        let tmp_v1 = NamedTempFile::new().expect("temp v1 file");

        let mut recs = Vec::new();
        for idx in 0..17usize {
            let mut r = AzShardRecord::default();
            for (j, f) in r.features.iter_mut().enumerate() {
                *f = ((idx * 131 + j) as f32) * 0.0025 - 0.5;
            }
            let a1 = idx % 35;
            let a2 = (idx + 7) % 38;
            r.policy_target[a1] = 0.7;
            r.policy_target[a2] += 0.3;
            r.legal_mask = (1u64 << a1) | (1u64 << a2) | 0b1111;
            r.z_mc = (idx as f32) / 16.0;
            r.v_mix = 0.5 + 0.02 * (idx as f32);
            r.steps_rem = (idx * 3 + 1) as f32;
            r.p_comp = if idx % 3 == 0 { 0.0 } else { 1.0 };
            r.p_full = if idx % 2 == 0 { 1.0 } else { 0.0 };
            r.q_ratio = ((idx + 1) as f32 / 17.0).min(1.0);
            r.tiers_hit = [1.0, if idx > 4 { 1.0 } else { 0.0 }, r.p_full];
            r.sample_weight = if idx % 4 == 0 { 1.0 } else { 0.25 };
            r.is_full_search = u8::from(idx % 4 == 0);
            if r.is_full_search == 1 {
                r.train_aux_flags |= AZSHARD_AUX_FLAG_TOP_Q;
                r.top_act_idx[0] = a1 as u8;
                r.top_visits[0] = 64;
                r.top_q_u[0] = 0.85;
                r.top_act_idx[1] = a2 as u8;
                r.top_visits[1] = 12;
                r.top_q_u[1] = 0.62;
            }
            r.validate().expect("record must be valid");
            recs.push(r);
        }

        let written_hdr = {
            let mut writer = AzShardWriter::create(tmp_v2.path()).expect("create writer");
            for r in &recs {
                writer.write_record(r).expect("write record");
            }
            assert_eq!(writer.num_records(), recs.len() as u64);
            writer.finish().expect("finish shard")
        };
        assert_eq!(written_hdr.version, AZSHARD_VERSION_V2);
        assert_eq!(written_hdr.num_records, recs.len() as u64);
        assert_eq!(
            std::fs::metadata(tmp_v2.path()).unwrap().len(),
            (AZSHARD_HEADER_BYTES + recs.len() * AZSHARD_RECORD_BYTES_V2) as u64
        );

        let (read_hdr, read_recs) = read_shard_file(tmp_v2.path()).expect("read back v2 shard");
        assert_eq!(read_hdr, written_hdr);
        assert_eq!(read_recs, recs);

        // Legacy v1 write + read compatibility
        let hdr_v1 = {
            let mut w1 = AzShardWriter::create_with_version(tmp_v1.path(), AZSHARD_VERSION_V1, 0)
                .expect("create v1 writer");
            w1.write_records(&recs).expect("write v1 records");
            w1.finish().expect("finish v1")
        };
        assert_eq!(hdr_v1.version, AZSHARD_VERSION_V1);
        assert_eq!(
            std::fs::metadata(tmp_v1.path()).unwrap().len(),
            (AZSHARD_HEADER_BYTES + recs.len() * AZSHARD_RECORD_BYTES_V1) as u64
        );
        let (rh1, rr1) = read_shard_file(tmp_v1.path()).expect("read back legacy v1 shard");
        assert_eq!(rh1, hdr_v1);
        assert_eq!(rr1.len(), recs.len());
        for (orig, back) in recs.iter().zip(rr1.iter()) {
            assert_eq!(back.features, orig.features);
            assert_eq!(back.policy_target, orig.policy_target);
            assert_eq!(back.legal_mask, orig.legal_mask);
            assert_eq!(back.z_mc, orig.z_mc);
            assert_eq!(back.v_mix, orig.v_mix);
            assert_eq!(back.is_full_search, orig.is_full_search);
            assert_eq!(back.train_aux_flags, 0);
            assert_eq!(back.top_visits, [0u16; AZSHARD_TOP_Q_K]);
            assert_eq!(
                back.top_act_idx,
                [AZSHARD_EMPTY_ACTION_IDX; AZSHARD_TOP_Q_K]
            );
            back.validate().expect("promoted v1 record valid");
        }
    }

    #[test]
    fn azshard_byte_offsets_match_python_struct_layout() {
        let mut r = AzShardRecord::default();
        r.features[0] = 1.25;
        r.features[127] = -3.5;
        r.policy_target[0] = 0.25;
        r.policy_target[37] = 0.75;
        r.legal_mask = 0x0000_003F_FFFF_FFFFu64;
        r.z_mc = 0.875;
        r.v_mix = 0.8125;
        r.steps_rem = 19.0;
        r.p_comp = 1.0;
        r.p_full = 1.0;
        r.q_ratio = 0.9375;
        r.tiers_hit = [1.0, 1.0, 0.0];
        r.sample_weight = 1.5;
        r.is_full_search = 1;
        r.train_aux_flags = AZSHARD_AUX_FLAG_TOP_Q;
        r.pad = [0xAA, 0xBB];
        r.pad2 = 0xDEAD_BEEF;
        r.top_q_u[0] = 0.9125;
        r.top_q_u[9] = 0.125;
        r.top_visits[0] = 123;
        r.top_visits[9] = 2;
        r.top_act_idx[0] = 5;
        r.top_act_idx[9] = 37;
        r.pad_v2 = [0xCC; 10];

        let raw = r.to_le_bytes();
        assert_eq!(f32::from_le_bytes(raw[0..4].try_into().unwrap()), 1.25);
        assert_eq!(f32::from_le_bytes(raw[508..512].try_into().unwrap()), -3.5);
        assert_eq!(f32::from_le_bytes(raw[512..516].try_into().unwrap()), 0.25);
        assert_eq!(f32::from_le_bytes(raw[660..664].try_into().unwrap()), 0.75);
        assert_eq!(
            u64::from_le_bytes(raw[664..672].try_into().unwrap()),
            0x0000_003F_FFFF_FFFFu64
        );
        assert_eq!(f32::from_le_bytes(raw[672..676].try_into().unwrap()), 0.875);
        assert_eq!(
            f32::from_le_bytes(raw[676..680].try_into().unwrap()),
            0.8125
        );
        assert_eq!(f32::from_le_bytes(raw[680..684].try_into().unwrap()), 19.0);
        assert_eq!(f32::from_le_bytes(raw[684..688].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(raw[688..692].try_into().unwrap()), 1.0);
        assert_eq!(
            f32::from_le_bytes(raw[692..696].try_into().unwrap()),
            0.9375
        );
        assert_eq!(f32::from_le_bytes(raw[696..700].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(raw[700..704].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(raw[704..708].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(raw[708..712].try_into().unwrap()), 1.5);
        assert_eq!(raw[712], 1);
        assert_eq!(raw[713], AZSHARD_AUX_FLAG_TOP_Q);
        assert_eq!(&raw[714..716], &[0, 0]);
        assert_eq!(&raw[716..720], &[0, 0, 0, 0]);
        assert_eq!(
            f32::from_le_bytes(raw[720..724].try_into().unwrap()),
            0.9125
        );
        assert_eq!(f32::from_le_bytes(raw[756..760].try_into().unwrap()), 0.125);
        assert_eq!(u16::from_le_bytes(raw[840..842].try_into().unwrap()), 123);
        assert_eq!(u16::from_le_bytes(raw[858..860].try_into().unwrap()), 2);
        assert_eq!(raw[860], 5);
        assert_eq!(raw[869], 37);
        assert_eq!(&raw[870..880], &[0; 10]);
    }
}
