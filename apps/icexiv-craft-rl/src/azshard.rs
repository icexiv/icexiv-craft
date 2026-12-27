#![forbid(unsafe_code)]

//! Exact binary `.azshard` shard format reader & streaming writer shared byte-for-byte
//! with Python `training/shard_format.py`.
//!
//! All multi-byte integers and IEEE-754 floats are encoded in **little-endian** byte order.
//!
//! ## File Header (`32` bytes, offset `0..32`)
//!
//! | Offset   | Size | Type       | Field          | Value / Description                 |
//! |----------|------|------------|----------------|-------------------------------------|
//! | `0..4`   | 4 B  | `[u8; 4]`  | `magic`        | `b"AZS1"`                           |
//! | `4..8`   | 4 B  | `u32`      | `version`      | `1`                                 |
//! | `8..10`  | 2 B  | `u16`      | `feature_dim`  | `128`                               |
//! | `10..12` | 2 B  | `u16`      | `num_actions`  | `38`                                |
//! | `12..16` | 4 B  | `u32`      | `flags`        | `0`                                 |
//! | `16..24` | 8 B  | `u64`      | `num_records`  | Number of 720B records in file      |
//! | `24..32` | 8 B  | `u64`      | `reserved`     | `0`                                 |
//!
//! ## Fixed-Size Record (`720` bytes, 16-byte aligned, C layout, zero hidden padding)
//!
//! Equivalent Python `struct` / NumPy dtype layout (`<128f38fQ10fB3BI`, total `720` bytes):
//!
//! | Offset     | Size  | Type         | Field            | Description                                  |
//! |------------|-------|--------------|------------------|----------------------------------------------|
//! | `0..512`   | 512 B | `[f32; 128]` | `features`       | 128-dim state/recipe/utility/mechanics input |
//! | `512..664` | 152 B | `[f32; 38]`  | `policy_target`  | Improved search policy target over 38 actions|
//! | `664..672` | 8 B   | `u64`        | `legal_mask`     | Bitmask of legal actions (bit `i` = action `i`)|
//! | `672..676` | 4 B   | `f32`        | `z_mc`           | Undiscounted Monte Carlo episode utility     |
//! | `676..680` | 4 B   | `f32`        | `v_mix`          | Search root mixed value estimate             |
//! | `680..684` | 4 B   | `f32`        | `steps_rem`      | Untruncated remaining advancing steps        |
//! | `684..688` | 4 B   | `f32`        | `p_comp`         | Episode completion indicator (`0.0` or `1.0`)|
//! | `688..692` | 4 B   | `f32`        | `p_full`         | Episode full-goal indicator (`0.0` or `1.0`) |
//! | `692..696` | 4 B   | `f32`        | `q_ratio`        | Final quality ratio `Q_T / Q_max`            |
//! | `696..708` | 12 B  | `[f32; 3]`   | `tiers_hit`      | 3-tier hit indicators `[I[Q>=Q1..3]]`        |
//! | `708..712` | 4 B   | `f32`        | `sample_weight`  | Training sample loss weight                  |
//! | `712..713` | 1 B   | `u8`         | `is_full_search` | `1` for full-cap search, `0` for fast-cap    |
//! | `713..716` | 3 B   | `[u8; 3]`    | `pad`            | Explicit zero padding                        |
//! | `716..720` | 4 B   | `u32`        | `pad2`           | Explicit zero padding (16B alignment)        |

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// 4-byte `.azshard` file magic (`AZS1`).
pub const AZSHARD_MAGIC: [u8; 4] = *b"AZS1";
/// Binary format version (`1`).
pub const AZSHARD_VERSION: u32 = 1;
/// Feature vector dimension stored per record (`128`).
pub const AZSHARD_FEATURE_DIM: u16 = 128;
/// Action space dimension stored per record (`38`).
pub const AZSHARD_NUM_ACTIONS: u16 = 38;
/// Exact binary header size in bytes (`32`).
pub const AZSHARD_HEADER_BYTES: usize = 32;
/// Exact fixed binary record size in bytes (`720`, 16-byte aligned).
pub const AZSHARD_RECORD_BYTES: usize = 720;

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
        Self {
            magic: AZSHARD_MAGIC,
            version: AZSHARD_VERSION,
            feature_dim: AZSHARD_FEATURE_DIM,
            num_actions: AZSHARD_NUM_ACTIONS,
            flags,
            num_records,
            reserved: 0,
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

    /// Decode and validate a 32-byte little-endian header.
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
        if version != AZSHARD_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported azshard version {version}, expected {AZSHARD_VERSION}"),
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

/// Fixed-size 720-byte (16-byte aligned, C layout, zero hidden padding) `.azshard` training record.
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
    pub pad: [u8; 3],
    pub pad2: u32,
}

// Compile-time layout & alignment invariants (strictly 720 bytes, 16-byte aligned, zero hidden padding).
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
const _: () = assert!(std::mem::offset_of!(AzShardRecord, pad) == 713);
const _: () = assert!(std::mem::offset_of!(AzShardRecord, pad2) == 716);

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
            pad: [0; 3],
            pad2: 0,
        }
    }
}

impl AzShardRecord {
    /// Encode record into an exact 720-byte little-endian buffer without `unsafe`.
    pub fn write_le_bytes(&self, buf: &mut [u8; AZSHARD_RECORD_BYTES]) {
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
        // Always write canonical zero padding on disk for deterministic hashes.
        buf[off..off + 3].copy_from_slice(&[0u8; 3]);
        off += 3;
        buf[off..off + 4].copy_from_slice(&0u32.to_le_bytes());
        off += 4;
        debug_assert_eq!(off, AZSHARD_RECORD_BYTES);
    }

    /// Encode into an owned 720-byte little-endian array.
    pub fn to_le_bytes(&self) -> [u8; AZSHARD_RECORD_BYTES] {
        let mut buf = [0u8; AZSHARD_RECORD_BYTES];
        self.write_le_bytes(&mut buf);
        buf
    }

    /// Decode a 720-byte little-endian buffer into an [`AzShardRecord`].
    pub fn from_le_bytes(buf: &[u8; AZSHARD_RECORD_BYTES]) -> Self {
        #[inline]
        fn read_f32(b: &[u8], off: usize) -> f32 {
            f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
        }

        let mut features = [0.0f32; AZSHARD_FEATURE_DIM as usize];
        for (i, slot) in features.iter_mut().enumerate() {
            *slot = read_f32(buf, i * 4);
        }
        let mut policy_target = [0.0f32; AZSHARD_NUM_ACTIONS as usize];
        for (i, slot) in policy_target.iter_mut().enumerate() {
            *slot = read_f32(buf, 512 + i * 4);
        }
        let legal_mask = u64::from_le_bytes([
            buf[664], buf[665], buf[666], buf[667], buf[668], buf[669], buf[670], buf[671],
        ]);
        let z_mc = read_f32(buf, 672);
        let v_mix = read_f32(buf, 676);
        let steps_rem = read_f32(buf, 680);
        let p_comp = read_f32(buf, 684);
        let p_full = read_f32(buf, 688);
        let q_ratio = read_f32(buf, 692);
        let tiers_hit = [read_f32(buf, 696), read_f32(buf, 700), read_f32(buf, 704)];
        let sample_weight = read_f32(buf, 708);
        let is_full_search = buf[712];
        let pad = [buf[713], buf[714], buf[715]];
        let pad2 = u32::from_le_bytes([buf[716], buf[717], buf[718], buf[719]]);
        Self {
            features,
            policy_target,
            legal_mask,
            z_mc,
            v_mix,
            steps_rem,
            p_comp,
            p_full,
            q_ratio,
            tiers_hit,
            sample_weight,
            is_full_search,
            pad,
            pad2,
        }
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
        Ok(())
    }
}

/// Streaming buffered writer for `.azshard` files.
///
/// Writes a placeholder 32-byte header on creation, streams 720-byte records via [`BufWriter`],
/// and back-patches the exact `num_records` header on [`Self::finish`].
pub struct AzShardWriter<W: Write + Seek = File> {
    writer: BufWriter<W>,
    flags: u32,
    num_records: u64,
    scratch: [u8; AZSHARD_RECORD_BYTES],
    finished: bool,
}

impl AzShardWriter<File> {
    /// Create (or truncate) an `.azshard` file on disk, creating parent directories if needed.
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::create_with_flags(path, 0)
    }

    /// Create (or truncate) an `.azshard` file with explicit header `flags`.
    pub fn create_with_flags(path: impl AsRef<Path>, flags: u32) -> io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        Self::from_writer(file, flags)
    }
}

impl<W: Write + Seek> AzShardWriter<W> {
    /// Wrap any seekable writer with a 256 KiB [`BufWriter`] and emit the initial header.
    pub fn from_writer(inner: W, flags: u32) -> io::Result<Self> {
        let mut writer = BufWriter::with_capacity(256 * 1024, inner);
        let placeholder = AzShardHeader::new(0, flags).to_le_bytes();
        writer.write_all(&placeholder)?;
        Ok(Self {
            writer,
            flags,
            num_records: 0,
            scratch: [0u8; AZSHARD_RECORD_BYTES],
            finished: false,
        })
    }

    /// Stream one 720-byte record to the buffer.
    pub fn write_record(&mut self, rec: &AzShardRecord) -> io::Result<()> {
        rec.write_le_bytes(&mut self.scratch);
        self.writer.write_all(&self.scratch)?;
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
        let header = AzShardHeader::new(self.num_records, self.flags);
        self.writer.flush()?;
        self.writer.seek(SeekFrom::Start(0))?;
        self.writer.write_all(&header.to_le_bytes())?;
        self.writer.flush()?;
        self.finished = true;
        Ok(header)
    }
}

/// Streaming buffered reader for `.azshard` files.
pub struct AzShardReader<R: Read = File> {
    reader: BufReader<R>,
    header: AzShardHeader,
    read_count: u64,
    scratch: [u8; AZSHARD_RECORD_BYTES],
}

impl AzShardReader<File> {
    /// Open an `.azshard` file, validate header fields AND exact file byte length.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        let reader = Self::from_reader(file)?;
        let expected_len = AZSHARD_HEADER_BYTES as u64
            + reader
                .header
                .num_records
                .checked_mul(AZSHARD_RECORD_BYTES as u64)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "azshard size overflow")
                })?;
        if file_len != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "azshard file length mismatch: actual={file_len} bytes, expected={expected_len} bytes (header 32 + {} * 720)",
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
            scratch: [0u8; AZSHARD_RECORD_BYTES],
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

    /// Read the next 720-byte record, returning `Ok(None)` at exact EOF.
    pub fn read_next(&mut self) -> io::Result<Option<AzShardRecord>> {
        if self.read_count >= self.header.num_records {
            return Ok(None);
        }
        self.reader.read_exact(&mut self.scratch)?;
        self.read_count += 1;
        Ok(Some(AzShardRecord::from_le_bytes(&self.scratch)))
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
    fn azshard_exact_header_and_720b_record_layout() {
        assert_eq!(std::mem::size_of::<AzShardRecord>(), 720);
        assert_eq!(AZSHARD_HEADER_BYTES, 32);
        assert_eq!(AZSHARD_RECORD_BYTES, 720);
        assert_eq!(AZSHARD_RECORD_BYTES % 16, 0);

        let hdr = AzShardHeader::new(42, 7);
        let hdr_bytes = hdr.to_le_bytes();
        assert_eq!(&hdr_bytes[0..4], b"AZS1");
        assert_eq!(u32::from_le_bytes(hdr_bytes[4..8].try_into().unwrap()), 1);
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
    fn azshard_streaming_write_and_verified_roundtrip() {
        let tmp = NamedTempFile::new().expect("temp file");
        let path = tmp.path();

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
            r.validate().expect("record must be valid");
            recs.push(r);
        }

        let written_hdr = {
            let mut writer = AzShardWriter::create(path).expect("create writer");
            for r in &recs {
                writer.write_record(r).expect("write record");
            }
            assert_eq!(writer.num_records(), recs.len() as u64);
            writer.finish().expect("finish shard")
        };
        assert_eq!(written_hdr.num_records, recs.len() as u64);

        let meta = std::fs::metadata(path).expect("stat shard");
        assert_eq!(
            meta.len(),
            (AZSHARD_HEADER_BYTES + recs.len() * AZSHARD_RECORD_BYTES) as u64
        );

        let (read_hdr, read_recs) = read_shard_file(path).expect("read back shard");
        assert_eq!(read_hdr, written_hdr);
        assert_eq!(read_recs.len(), recs.len());
        for (i, (orig, back)) in recs.iter().zip(read_recs.iter()).enumerate() {
            assert_eq!(orig, back, "record {i} mismatch after binary round-trip");
            back.validate().expect("read-back record must be valid");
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
        r.pad = [0xAA, 0xBB, 0xCC];
        r.pad2 = 0xDEAD_BEEF;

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
        assert_eq!(&raw[713..716], &[0, 0, 0]);
        assert_eq!(&raw[716..720], &[0, 0, 0, 0]);
    }
}
