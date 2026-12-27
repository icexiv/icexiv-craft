#![forbid(unsafe_code)]

//! Exact binary `.azppo` (`AZP1`) rollout shard format shared byte-for-byte
//! with Python `training/ppo_format.py`.
//!
//! All multi-byte integers and IEEE-754 floats are encoded in **little-endian** byte order.
//!
//! ## File Header (`32` bytes, offset `0..32`)
//!
//! | Offset   | Size | Type      | Field          | Value / Description                 |
//! |----------|------|-----------|----------------|-------------------------------------|
//! | `0..4`   | 4 B  | `[u8; 4]` | `magic`        | `b"AZP1"`                           |
//! | `4..8`   | 4 B  | `u32`     | `version`      | `1`                                 |
//! | `8..12`  | 4 B  | `u32`     | `record_bytes` | `608` (strict 16-byte alignment)    |
//! | `12..16` | 4 B  | `u32`     | `feature_dim`  | `128`                               |
//! | `16..20` | 4 B  | `u32`     | `num_actions`  | `38`                                |
//! | `20..24` | 4 B  | `u32`     | `flags`        | `0`                                 |
//! | `24..32` | 8 B  | `u64`     | `record_count` | Total number of 608B records        |
//!
//! ## Fixed-Size Record (`#[repr(C)]`, `608` bytes, 16-byte aligned, zero hidden padding)
//!
//! | Offset     | Size  | Type         | Field           | Description                                        |
//! |------------|-------|--------------|-----------------|----------------------------------------------------|
//! | `0..512`   | 512 B | `[f32; 128]` | `features`      | 128-dim state/recipe/utility/mechanics input       |
//! | `512..520` | 8 B   | `u64`        | `legal_mask`    | Legal action bitmask (bit `a` in `0..38`)          |
//! | `520..524` | 4 B   | `u32`        | `action_idx`    | Executed action index `0..37`                      |
//! | `524..528` | 4 B   | `u32`        | `flags`         | bit0=busted, bit1=truncated, bit2=completed, bit3=full_goal |
//! | `528..532` | 4 B   | `f32`        | `old_logp`      | Behavior policy `log pi_old(a|s)` (masked)         |
//! | `532..536` | 4 B   | `f32`        | `old_value`     | Critic `u_mean(s)` at rollout time                 |
//! | `536..540` | 4 B   | `f32`        | `advantage`     | GAE advantage (shaped + penalties)                 |
//! | `540..544` | 4 B   | `f32`        | `z_mc`          | Strictly unbiased terminal utility `[0, 1]`        |
//! | `544..548` | 4 B   | `f32`        | `steps_rem`     | Remaining advancing steps (`120.0` if truncated)   |
//! | `548..552` | 4 B   | `f32`        | `sample_weight` | Sample weight (default `1.0`)                      |
//! | `552..576` | 24 B  | `[f32; 6]`   | `aux_targets`   | `[p_comp, p_full, q_ratio, t1, t2, t3]`            |
//! | `576..580` | 4 B   | `u32`        | `episode_id`    | Episode ID                                         |
//! | `580..582` | 2 B   | `u16`        | `step_idx`      | Step index within episode                          |
//! | `582..583` | 1 B   | `u8`         | `bucket_id`     | Curriculum bucket/tier ID                          |
//! | `583..608` | 25 B  | `[u8; 25]`   | `reserved`      | Explicit zero padding                              |

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::mem::{offset_of, size_of};
use std::path::Path;

/// 4-byte `.azppo` file magic (`AZP1`).
pub const AZPPO_MAGIC: [u8; 4] = *b"AZP1";
/// Binary format version (`1`).
pub const AZPPO_VERSION: u32 = 1;
/// Exact fixed binary header size in bytes (`32`).
pub const AZPPO_HEADER_BYTES: usize = 32;
/// Exact fixed binary record size in bytes (`608`, 16-byte aligned).
pub const AZPPO_RECORD_BYTES: usize = 608;
/// Feature vector dimension stored per record (`128`).
pub const AZPPO_FEATURE_DIM: u32 = 128;
/// Action space dimension stored per record (`38`).
pub const AZPPO_NUM_ACTIONS: u32 = 38;

/// Record flag bit 0: episode busted (durability reached 0 without completing).
pub const AZPPO_FLAG_BUSTED: u32 = 1 << 0;
/// Record flag bit 1: episode truncated (step cap or horizon limit).
pub const AZPPO_FLAG_TRUNCATED: u32 = 1 << 1;
/// Record flag bit 2: episode completed successfully.
pub const AZPPO_FLAG_COMPLETED: u32 = 1 << 2;
/// Record flag bit 3: episode reached full quality goal.
pub const AZPPO_FLAG_FULL_GOAL: u32 = 1 << 3;

/// 32-byte `.azppo` (`AZP1`) file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AzPpoHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub record_bytes: u32,
    pub feature_dim: u32,
    pub num_actions: u32,
    pub flags: u32,
    pub record_count: u64,
}

impl Default for AzPpoHeader {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl AzPpoHeader {
    pub const fn new(record_count: u64, flags: u32) -> Self {
        Self {
            magic: AZPPO_MAGIC,
            version: AZPPO_VERSION,
            record_bytes: AZPPO_RECORD_BYTES as u32,
            feature_dim: AZPPO_FEATURE_DIM,
            num_actions: AZPPO_NUM_ACTIONS,
            flags,
            record_count,
        }
    }

    /// Encode into exact 32-byte little-endian layout.
    pub fn to_le_bytes(&self) -> [u8; AZPPO_HEADER_BYTES] {
        let mut buf = [0u8; AZPPO_HEADER_BYTES];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.record_bytes.to_le_bytes());
        buf[12..16].copy_from_slice(&self.feature_dim.to_le_bytes());
        buf[16..20].copy_from_slice(&self.num_actions.to_le_bytes());
        buf[20..24].copy_from_slice(&self.flags.to_le_bytes());
        buf[24..32].copy_from_slice(&self.record_count.to_le_bytes());
        buf
    }

    /// Decode and validate a 32-byte little-endian header.
    pub fn from_le_bytes(buf: &[u8; AZPPO_HEADER_BYTES]) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&buf[0..4]);
        if magic != AZPPO_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid azppo magic: {magic:?}"),
            ));
        }
        let version = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        if version != AZPPO_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported azppo version {version}, expected {AZPPO_VERSION}"),
            ));
        }
        let record_bytes = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if record_bytes as usize != AZPPO_RECORD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unexpected azppo record_bytes {record_bytes}, expected {AZPPO_RECORD_BYTES}"
                ),
            ));
        }
        let feature_dim = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if feature_dim != AZPPO_FEATURE_DIM {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected azppo feature_dim {feature_dim}, expected {AZPPO_FEATURE_DIM}"),
            ));
        }
        let num_actions = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        if num_actions != AZPPO_NUM_ACTIONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected azppo num_actions {num_actions}, expected {AZPPO_NUM_ACTIONS}"),
            ));
        }
        let flags = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        let record_count = u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]);
        Ok(Self {
            magic,
            version,
            record_bytes,
            feature_dim,
            num_actions,
            flags,
            record_count,
        })
    }
}

/// Fixed 608-byte `#[repr(C)]` PPO rollout record (`AZP1`).
#[repr(C)]
#[derive(Debug, Clone, PartialEq)]
pub struct AzPpoRecord {
    pub features: [f32; 128],
    pub legal_mask: u64,
    pub action_idx: u32,
    pub flags: u32,
    pub old_logp: f32,
    pub old_value: f32,
    pub advantage: f32,
    pub z_mc: f32,
    pub steps_rem: f32,
    pub sample_weight: f32,
    pub aux_targets: [f32; 6],
    pub episode_id: u32,
    pub step_idx: u16,
    pub bucket_id: u8,
    pub reserved: [u8; 25],
}

// Compile-time layout assertions enforcing exact byte-for-byte parity with `v1_ab_contracts.md`.
const _: () = {
    assert!(size_of::<AzPpoRecord>() == AZPPO_RECORD_BYTES);
    assert!(AZPPO_RECORD_BYTES.is_multiple_of(16));
    assert!(offset_of!(AzPpoRecord, features) == 0);
    assert!(offset_of!(AzPpoRecord, legal_mask) == 512);
    assert!(offset_of!(AzPpoRecord, action_idx) == 520);
    assert!(offset_of!(AzPpoRecord, flags) == 524);
    assert!(offset_of!(AzPpoRecord, old_logp) == 528);
    assert!(offset_of!(AzPpoRecord, old_value) == 532);
    assert!(offset_of!(AzPpoRecord, advantage) == 536);
    assert!(offset_of!(AzPpoRecord, z_mc) == 540);
    assert!(offset_of!(AzPpoRecord, steps_rem) == 544);
    assert!(offset_of!(AzPpoRecord, sample_weight) == 548);
    assert!(offset_of!(AzPpoRecord, aux_targets) == 552);
    assert!(offset_of!(AzPpoRecord, episode_id) == 576);
    assert!(offset_of!(AzPpoRecord, step_idx) == 580);
    assert!(offset_of!(AzPpoRecord, bucket_id) == 582);
    assert!(offset_of!(AzPpoRecord, reserved) == 583);
};

impl Default for AzPpoRecord {
    fn default() -> Self {
        Self {
            features: [0.0; 128],
            legal_mask: 0,
            action_idx: 0,
            flags: 0,
            old_logp: 0.0,
            old_value: 0.0,
            advantage: 0.0,
            z_mc: 0.0,
            steps_rem: 0.0,
            sample_weight: 1.0,
            aux_targets: [0.0; 6],
            episode_id: 0,
            step_idx: 0,
            bucket_id: 0,
            reserved: [0u8; 25],
        }
    }
}

impl AzPpoRecord {
    /// Validate numerical invariants (finite values, legal action bit, bounded targets).
    pub fn validate(&self) -> Result<(), String> {
        if self.features.iter().any(|x| !x.is_finite()) {
            return Err("non-finite feature value".to_string());
        }
        if self.legal_mask == 0 {
            return Err("empty legal_mask".to_string());
        }
        if self.action_idx >= AZPPO_NUM_ACTIONS {
            return Err(format!(
                "action_idx {} out of bounds (num_actions={})",
                self.action_idx, AZPPO_NUM_ACTIONS
            ));
        }
        if ((self.legal_mask >> self.action_idx) & 1) == 0 {
            return Err(format!(
                "action_idx {} not set in legal_mask 0x{:x}",
                self.action_idx, self.legal_mask
            ));
        }
        if !self.old_logp.is_finite() || self.old_logp > 1e-4 {
            return Err(format!("invalid old_logp {}", self.old_logp));
        }
        if !self.old_value.is_finite() {
            return Err(format!("non-finite old_value {}", self.old_value));
        }
        if !self.advantage.is_finite() {
            return Err(format!("non-finite advantage {}", self.advantage));
        }
        if !self.z_mc.is_finite() || !(0.0..=1.0).contains(&self.z_mc) {
            return Err(format!("invalid z_mc {}", self.z_mc));
        }
        if !self.steps_rem.is_finite() || self.steps_rem < 0.0 {
            return Err(format!("invalid steps_rem {}", self.steps_rem));
        }
        if !self.sample_weight.is_finite() || self.sample_weight < 0.0 {
            return Err(format!("invalid sample_weight {}", self.sample_weight));
        }
        for (i, &a) in self.aux_targets.iter().enumerate() {
            if !a.is_finite() || !(-1e-5..=1.0 + 1e-5).contains(&a) {
                return Err(format!("invalid aux_targets[{i}] = {a}"));
            }
        }
        Ok(())
    }

    /// Encode into exact 608-byte little-endian binary record.
    pub fn encode_into(&self, out: &mut [u8; AZPPO_RECORD_BYTES]) {
        let mut off = 0usize;
        for &v in &self.features {
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, 512);
        out[512..520].copy_from_slice(&self.legal_mask.to_le_bytes());
        out[520..524].copy_from_slice(&self.action_idx.to_le_bytes());
        out[524..528].copy_from_slice(&self.flags.to_le_bytes());
        out[528..532].copy_from_slice(&self.old_logp.to_le_bytes());
        out[532..536].copy_from_slice(&self.old_value.to_le_bytes());
        out[536..540].copy_from_slice(&self.advantage.to_le_bytes());
        out[540..544].copy_from_slice(&self.z_mc.to_le_bytes());
        out[544..548].copy_from_slice(&self.steps_rem.to_le_bytes());
        out[548..552].copy_from_slice(&self.sample_weight.to_le_bytes());
        for (i, &v) in self.aux_targets.iter().enumerate() {
            let p = 552 + i * 4;
            out[p..p + 4].copy_from_slice(&v.to_le_bytes());
        }
        out[576..580].copy_from_slice(&self.episode_id.to_le_bytes());
        out[580..582].copy_from_slice(&self.step_idx.to_le_bytes());
        out[582] = self.bucket_id;
        out[583..608].fill(0);
    }

    /// Encode into a freshly allocated 608-byte buffer.
    pub fn to_le_bytes(&self) -> [u8; AZPPO_RECORD_BYTES] {
        let mut buf = [0u8; AZPPO_RECORD_BYTES];
        self.encode_into(&mut buf);
        buf
    }

    /// Decode from an exact 608-byte little-endian buffer.
    pub fn from_le_bytes(buf: &[u8; AZPPO_RECORD_BYTES]) -> Self {
        let mut features = [0.0f32; 128];
        for (i, dst) in features.iter_mut().enumerate() {
            let p = i * 4;
            *dst = f32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
        }
        let legal_mask = u64::from_le_bytes([
            buf[512], buf[513], buf[514], buf[515], buf[516], buf[517], buf[518], buf[519],
        ]);
        let action_idx = u32::from_le_bytes([buf[520], buf[521], buf[522], buf[523]]);
        let flags = u32::from_le_bytes([buf[524], buf[525], buf[526], buf[527]]);
        let old_logp = f32::from_le_bytes([buf[528], buf[529], buf[530], buf[531]]);
        let old_value = f32::from_le_bytes([buf[532], buf[533], buf[534], buf[535]]);
        let advantage = f32::from_le_bytes([buf[536], buf[537], buf[538], buf[539]]);
        let z_mc = f32::from_le_bytes([buf[540], buf[541], buf[542], buf[543]]);
        let steps_rem = f32::from_le_bytes([buf[544], buf[545], buf[546], buf[547]]);
        let sample_weight = f32::from_le_bytes([buf[548], buf[549], buf[550], buf[551]]);
        let mut aux_targets = [0.0f32; 6];
        for (i, dst) in aux_targets.iter_mut().enumerate() {
            let p = 552 + i * 4;
            *dst = f32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
        }
        let episode_id = u32::from_le_bytes([buf[576], buf[577], buf[578], buf[579]]);
        let step_idx = u16::from_le_bytes([buf[580], buf[581]]);
        let bucket_id = buf[582];
        let mut reserved = [0u8; 25];
        reserved.copy_from_slice(&buf[583..608]);
        Self {
            features,
            legal_mask,
            action_idx,
            flags,
            old_logp,
            old_value,
            advantage,
            z_mc,
            steps_rem,
            sample_weight,
            aux_targets,
            episode_id,
            step_idx,
            bucket_id,
            reserved,
        }
    }
}

/// Streaming `.azppo` (`AZP1`) shard writer that patches the header `record_count` on `finish()`.
pub struct AzPpoWriter {
    writer: BufWriter<File>,
    flags: u32,
    count: u64,
    scratch: [u8; AZPPO_RECORD_BYTES],
}

impl AzPpoWriter {
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::create_with_flags(path, 0)
    }

    pub fn create_with_flags(path: impl AsRef<Path>, flags: u32) -> io::Result<Self> {
        let p = path.as_ref();
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(p)?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        let placeholder = AzPpoHeader::new(0, flags);
        writer.write_all(&placeholder.to_le_bytes())?;
        Ok(Self {
            writer,
            flags,
            count: 0,
            scratch: [0u8; AZPPO_RECORD_BYTES],
        })
    }

    pub fn write_record(&mut self, rec: &AzPpoRecord) -> io::Result<()> {
        rec.encode_into(&mut self.scratch);
        self.writer.write_all(&self.scratch)?;
        self.count += 1;
        Ok(())
    }

    pub fn record_count(&self) -> u64 {
        self.count
    }

    pub fn finish(mut self) -> io::Result<AzPpoHeader> {
        self.writer.flush()?;
        let header = AzPpoHeader::new(self.count, self.flags);
        self.writer.seek(SeekFrom::Start(0))?;
        self.writer.write_all(&header.to_le_bytes())?;
        self.writer.flush()?;
        Ok(header)
    }
}

/// Read an entire `.azppo` (`AZP1`) file and verify exact byte size against header count.
pub fn read_ppo_file(path: impl AsRef<Path>) -> io::Result<(AzPpoHeader, Vec<AzPpoRecord>)> {
    let file = File::open(path.as_ref())?;
    let file_len = file.metadata()?.len();
    if file_len < AZPPO_HEADER_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("azppo file too short: {file_len} bytes"),
        ));
    }
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut hdr_buf = [0u8; AZPPO_HEADER_BYTES];
    reader.read_exact(&mut hdr_buf)?;
    let header = AzPpoHeader::from_le_bytes(&hdr_buf)?;
    let expected_len = AZPPO_HEADER_BYTES as u64 + header.record_count * AZPPO_RECORD_BYTES as u64;
    if file_len != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "azppo byte length mismatch: actual={file_len}, expected={expected_len} ({} records)",
                header.record_count
            ),
        ));
    }
    let mut records = Vec::with_capacity(header.record_count as usize);
    let mut rec_buf = [0u8; AZPPO_RECORD_BYTES];
    for _ in 0..header.record_count {
        reader.read_exact(&mut rec_buf)?;
        records.push(AzPpoRecord::from_le_bytes(&rec_buf));
    }
    Ok((header, records))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_record_exact_sizes_and_offsets_match_contract() {
        assert_eq!(AZPPO_HEADER_BYTES, 32);
        assert_eq!(AZPPO_RECORD_BYTES, 608);
        assert_eq!(size_of::<AzPpoRecord>(), 608);
        assert_eq!(offset_of!(AzPpoRecord, features), 0);
        assert_eq!(offset_of!(AzPpoRecord, legal_mask), 512);
        assert_eq!(offset_of!(AzPpoRecord, action_idx), 520);
        assert_eq!(offset_of!(AzPpoRecord, flags), 524);
        assert_eq!(offset_of!(AzPpoRecord, old_logp), 528);
        assert_eq!(offset_of!(AzPpoRecord, old_value), 532);
        assert_eq!(offset_of!(AzPpoRecord, advantage), 536);
        assert_eq!(offset_of!(AzPpoRecord, z_mc), 540);
        assert_eq!(offset_of!(AzPpoRecord, steps_rem), 544);
        assert_eq!(offset_of!(AzPpoRecord, sample_weight), 548);
        assert_eq!(offset_of!(AzPpoRecord, aux_targets), 552);
        assert_eq!(offset_of!(AzPpoRecord, episode_id), 576);
        assert_eq!(offset_of!(AzPpoRecord, step_idx), 580);
        assert_eq!(offset_of!(AzPpoRecord, bucket_id), 582);
        assert_eq!(offset_of!(AzPpoRecord, reserved), 583);
    }

    #[test]
    fn azppo_writer_and_reader_round_trip_exact_bytes() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("test_rollout.azppo");

        let mut r0 = AzPpoRecord::default();
        for (i, f) in r0.features.iter_mut().enumerate() {
            *f = (i as f32) * 0.01 - 0.5;
        }
        r0.legal_mask = (1u64 << 0) | (1u64 << 5) | (1u64 << 37);
        r0.action_idx = 37;
        r0.flags = AZPPO_FLAG_COMPLETED | AZPPO_FLAG_FULL_GOAL;
        r0.old_logp = -0.42;
        r0.old_value = 0.87;
        r0.advantage = 0.11;
        r0.z_mc = 1.0;
        r0.steps_rem = 14.0;
        r0.sample_weight = 1.0;
        r0.aux_targets = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        r0.episode_id = 42;
        r0.step_idx = 7;
        r0.bucket_id = 4;
        r0.validate().expect("r0 valid");

        let r1 = AzPpoRecord {
            legal_mask: 1u64 << 2,
            action_idx: 2,
            flags: AZPPO_FLAG_TRUNCATED,
            old_logp: -0.01,
            old_value: 0.25,
            advantage: -0.43,
            z_mc: 0.0,
            steps_rem: 120.0,
            sample_weight: 1.0,
            aux_targets: [0.0; 6],
            episode_id: 43,
            step_idx: 119,
            bucket_id: 1,
            ..Default::default()
        };
        r1.validate().expect("r1 valid");

        let mut w = AzPpoWriter::create(&path).expect("create writer");
        w.write_record(&r0).expect("write r0");
        w.write_record(&r1).expect("write r1");
        let hdr = w.finish().expect("finish");
        assert_eq!(hdr.record_count, 2);
        assert_eq!(
            std::fs::metadata(&path).expect("meta").len(),
            (AZPPO_HEADER_BYTES + 2 * AZPPO_RECORD_BYTES) as u64
        );

        let (rhdr, recs) = read_ppo_file(&path).expect("read back");
        assert_eq!(rhdr, hdr);
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0], r0);
        assert_eq!(recs[1], r1);
        assert_eq!(recs[0].reserved, [0u8; 25]);
    }
}
