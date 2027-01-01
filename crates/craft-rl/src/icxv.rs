#![forbid(unsafe_code)]

//! Self-describing `ICXV` `abi_version = 1` binary checkpoint codec.
//!
//! Layout (all multi-byte integers and floats little-endian):
//! 1. Fixed 64-byte header (`magic = b"ICXV"`, `abi_version = 1`, `header_size = 64`).
//! 2. TLV stream starting at byte 64 (`tlv_count` records, each with an 8-byte header
//!    `{tag: u16, flags: u16, len: u32}` followed by `len` bytes + 0-padding to 4B alignment),
//!    then 0-padding up to 16B-aligned `tensor_offset`.
//! 3. Strict-order tensor payload `[tensor_offset .. tensor_offset + tensor_bytes)`:
//!    2D linear matrices stored row-major `[out, in]` in `weight_dtype` (`FP32` or `FP16`);
//!    all biases and LayerNorm `gamma`/`beta` vectors are always `f32`.
//! 4. 40-byte dual checksum trailer at `E = tensor_offset + tensor_bytes`:
//!    `[0..8]` FNV-1a-64 (`u64` LE) + `[8..40]` SHA-256 (32 raw bytes) covering `[0..E)`.

use std::fs;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::features_v2_afterstate::AfterstateFeatureVersion;
use crate::neural::fnv1a_64;
use crate::nnue_v2::{
    AfterstateActivation, AfterstateNnue, Axv2Metadata, FeatureBlockDesc, NNUE_COND_DUEL_DIM,
    NNUE_H1_DIM, NNUE_H3_DIM, NNUE_MAX_H2_DIM, NNUE_OUT_DIM, NNUE_PAIRWISE_DIM,
    afterstate_feature_blocks,
};
use crate::policy_v2_tiny::{
    PI_TINY_H1_DIM, PI_TINY_H2_DIM, PI_TINY_IN_DIM, PI_TINY_OUT_DIM, PiTiny, Pxv2Metadata,
    features_v2_blocks,
};

/// 4-byte binary magic for ICXV checkpoints.
pub const ICXV_MAGIC: [u8; 4] = *b"ICXV";

/// Supported ICXV binary ABI version 1 (Pre-state residual MLP).
pub const ICXV_ABI_VERSION_V1: u16 = 1;

/// Supported ICXV binary ABI version 2 (Route 4 Hybrid `V_as + PiTiny`).
pub const ICXV_ABI_VERSION_V2: u16 = 2;

/// Fixed ICXV header length in bytes (shared by `abi=1` and `abi=2`).
pub const ICXV_HEADER_SIZE: usize = 64;

/// Dual checksum trailer length in bytes (8B FNV-1a-64 + 32B SHA-256).
pub const ICXV_TRAILER_SIZE: usize = 40;

/// Header flag bit 0 (`abi=1`): model includes a Root-Folded FiLM conditioning network.
pub const ICXV_FLAG_HAS_FILM: u16 = 1 << 0;

/// Header flag bit 1 (`abi=1`): apply SiLU activation after `head_ln` before policy/value projections.
pub const ICXV_FLAG_HAS_HEAD_ACT: u16 = 1 << 1;

const ICXV_KNOWN_HEADER_FLAGS: u16 = ICXV_FLAG_HAS_FILM | ICXV_FLAG_HAS_HEAD_ACT;

/// Header flag bit 0 (`abi=2`): checkpoint bundles Pre-state `PiTiny` policy network alongside `V_as`.
pub const ICXV_V2_FLAG_HAS_POLICY: u16 = 1 << 0;

/// Header flag bit 1 (`abi=2`): `V_as` uses Stockfish-style Pairwise multiplicative gating (`256 -> 128 -> h2`).
pub const ICXV_V2_FLAG_V_PAIRWISE: u16 = 1 << 1;

/// Header flag bit 2 (`abi=2`): `V_as` includes the parallel `32 -> 11` zero-mean Condition-Dueling orb head.
pub const ICXV_V2_FLAG_V_COND_DUELING: u16 = 1 << 2;

const ICXV_V2_KNOWN_HEADER_FLAGS: u16 =
    ICXV_V2_FLAG_HAS_POLICY | ICXV_V2_FLAG_V_PAIRWISE | ICXV_V2_FLAG_V_COND_DUELING;

/// TLV flag bit 0: reader MUST understand this tag or reject the checkpoint.
pub const TLV_FLAG_REQUIRED: u16 = 1 << 0;

/// TLV tag: UTF-8 comma-separated canonical PascalCase action names (REQUIRED).
pub const TLV_TAG_ACTION_TABLE: u16 = 0x0001;

/// TLV tag: logical feature group schema table (REQUIRED for `abi=1`).
pub const TLV_TAG_FEATURE_SCHEMA: u16 = 0x0002;

/// TLV tag: value head layout and transform specification (REQUIRED for `abi=1`).
pub const TLV_TAG_HEAD_SPEC: u16 = 0x0003;

/// TLV tag: FiLM conditioning specification (REQUIRED when `HAS_FILM` is set in `abi=1`).
pub const TLV_TAG_FILM_SPEC: u16 = 0x0004;

/// TLV tag: Route 4 Hybrid search defaults + named `feature_blocks` JSON (REQUIRED for `abi=2`).
pub const TLV_TAG_HYBRID_SPEC: u16 = 0x0005;

/// TLV tag: optional UTF-8 JSON metadata blob.
pub const TLV_TAG_METADATA_JSON: u16 = 0x0010;

/// Canonical default `feature_mask_lo` for the 12-group 128-dim v1 schema (bits 0..12 = `0x0FFF`).
pub const ICXV_DEFAULT_FEATURE_MASK_LO: u64 = 0x0FFF;

/// Canonical default `feature_mask_hi` for the 12-group 128-dim v1 schema (`0`).
pub const ICXV_DEFAULT_FEATURE_MASK_HI: u64 = 0;

/// Canonical 38-action PascalCase table for ICXV v1:
/// indices `0..38` match `craft_sim::ExpertAction::ALL` in exact order
/// (`0..35` core actions + `35=FinalAppraisal, 36=TrainedEye, 37=MaterialMiracle`).
pub fn canonical_action_table_v1() -> Vec<String> {
    craft_sim::ExpertAction::ALL
        .iter()
        .map(|&a| crate::neural::action_canonical_name(a).to_string())
        .collect()
}

/// Canonical 12-group 128-dim `FEATURE_SCHEMA` TLV payload for ICXV v1.
pub fn canonical_feature_schema_v1() -> FeatureSchema {
    FeatureSchema {
        schema_ver: 1,
        entries: vec![
            FeatureGroupEntry {
                group_id: 1,
                offset: 0,
                dim: 14,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 2,
                offset: 14,
                dim: 12,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 3,
                offset: 26,
                dim: 18,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 4,
                offset: 44,
                dim: 16,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 5,
                offset: 60,
                dim: 10,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 6,
                offset: 70,
                dim: 10,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 7,
                offset: 80,
                dim: 10,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 8,
                offset: 90,
                dim: 7,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 9,
                offset: 97,
                dim: 6,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 10,
                offset: 103,
                dim: 6,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 11,
                offset: 109,
                dim: 12,
                flags: 1,
            },
            FeatureGroupEntry {
                group_id: 12,
                offset: 121,
                dim: 7,
                flags: 1,
            },
        ],
    }
}

/// Canonical 8-head 38-logit `HEAD_SPEC` TLV payload for ICXV v1 (dual 16-bin HL-Gauss + 6 aux).
pub fn canonical_head_spec_v1() -> HeadSpec {
    HeadSpec {
        entries: vec![
            HeadSpecEntry {
                head_kind: HeadKind::URaw,
                offset: 0,
                dim: 16,
                transform: HeadTransform::HLGaussUniform,
                flags: 1,
                range_min: -0.04,
                range_max: 1.04,
            },
            HeadSpecEntry {
                head_kind: HeadKind::ESteps,
                offset: 16,
                dim: 16,
                transform: HeadTransform::HLGaussUniform,
                flags: 1,
                range_min: 0.0,
                range_max: 160.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PComp,
                offset: 32,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PFull,
                offset: 33,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 1,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::EQualityRatio,
                offset: 34,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier1,
                offset: 35,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier2,
                offset: 36,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
            HeadSpecEntry {
                head_kind: HeadKind::PTier3,
                offset: 37,
                dim: 1,
                transform: HeadTransform::Sigmoid,
                flags: 0,
                range_min: 0.0,
                range_max: 1.0,
            },
        ],
    }
}

/// Canonical `FILM_SPEC` for ICXV v1 (`cond_dim=5`, `film_hidden=64`, `scale_bound=0.5`,
/// `cond_indices=[121, 122, 123, 124, 125]`, applying to all `num_blocks` Pre-LNs + `head_ln`).
pub fn canonical_film_spec_v1(num_blocks: u16) -> FilmSpec {
    let apply_mask = if num_blocks >= 31 {
        u32::MAX
    } else {
        (1u32 << (u32::from(num_blocks) + 1)) - 1
    };
    FilmSpec {
        cond_dim: 5,
        film_hidden: 64,
        apply_mask,
        scale_bound: 0.5,
        cond_indices: vec![121, 122, 123, 124, 125],
    }
}

/// Feature group entry flag bit 0: model requires this feature group to be understood by the client.
pub const FEATURE_GROUP_FLAG_REQUIRED: u16 = 1 << 0;

/// Highest feature group ID known by this `ICXV v1` client (`1..=12`).
pub const ICXV_MAX_KNOWN_FEATURE_GROUP_ID: u16 = 12;

/// Maximum sanity limits for untrusted checkpoint headers and TLVs.
pub const ICXV_MAX_FEATURE_DIM: usize = 2048;
pub const ICXV_MAX_HIDDEN_DIM: usize = 2048;
pub const ICXV_MAX_FF_DIM: usize = 4096;
pub const ICXV_MAX_FILM_HIDDEN: usize = 2048;
/// At most 31 residual blocks so `apply_mask: u32` can index blocks `0..num_blocks` plus `head_ln` at bit `num_blocks` without shift overflow.
pub const ICXV_MAX_BLOCKS: usize = 31;
pub const ICXV_MAX_ACTIONS: usize = 256;
pub const ICXV_MAX_VALUE_LOGITS: usize = 512;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum IcxvError {
    #[error("ICXV payload too short: got {actual} bytes, need at least {minimum}")]
    TooShort { actual: usize, minimum: usize },
    #[error("invalid ICXV magic: expected b\"ICXV\", got {0:?}")]
    InvalidMagic([u8; 4]),
    #[error("unsupported ICXV abi_version: {0} (supported: {ICXV_ABI_VERSION_V1})")]
    UnsupportedAbiVersion(u16),
    #[error("invalid ICXV header_size: {0} (expected {ICXV_HEADER_SIZE})")]
    InvalidHeaderSize(u16),
    #[error("invalid ICXV header field: {0}")]
    InvalidHeader(String),
    #[error("unsupported weight_dtype: {0}")]
    UnsupportedWeightDtype(u8),
    #[error("unsupported backbone_id: {0}")]
    UnsupportedBackbone(u8),
    #[error(
        "ICXV length mismatch: tensor_offset({tensor_offset}) + tensor_bytes({tensor_bytes}) + 40 != file_len({file_len})"
    )]
    LengthMismatch {
        tensor_offset: u64,
        tensor_bytes: u64,
        file_len: usize,
    },
    #[error("ICXV FNV-1a-64 checksum mismatch: expected {expected:#018x}, computed {actual:#018x}")]
    Fnv1aMismatch { expected: u64, actual: u64 },
    #[error("ICXV SHA-256 checksum mismatch")]
    Sha256Mismatch,
    #[error("unknown REQUIRED TLV tag {tag:#06x} (flags={flags:#06x})")]
    UnknownRequiredTlv { tag: u16, flags: u16 },
    #[error("malformed TLV {tag:#06x}: {reason}")]
    MalformedTlv { tag: u16, reason: String },
    #[error("missing required TLV {tag:#06x} ({name})")]
    MissingRequiredTlv { tag: u16, name: &'static str },
    #[error("tensor payload size mismatch: expected {expected} bytes, header declares {actual}")]
    TensorSizeMismatch { expected: usize, actual: usize },
    #[error("invalid tensor dimensions or weights: {0}")]
    InvalidWeights(String),
}

/// Storage data type for 2D linear weight matrices.
/// Biases and LayerNorm `gamma`/`beta` are always stored as `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WeightDtype {
    Fp32 = 0,
    Fp16 = 1,
    W8A16Reserved = 2,
}

impl WeightDtype {
    pub fn from_u8(v: u8) -> Result<Self, IcxvError> {
        match v {
            0 => Ok(Self::Fp32),
            1 => Ok(Self::Fp16),
            2 => Ok(Self::W8A16Reserved),
            _ => Err(IcxvError::UnsupportedWeightDtype(v)),
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> Option<usize> {
        match self {
            Self::Fp32 => Some(4),
            Self::Fp16 => Some(2),
            Self::W8A16Reserved => None,
        }
    }
}

/// Residual MLP / Hybrid NNUE backbone architecture identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BackboneId {
    PreLnSilu = 1,
    PreLnSwiGlu = 2,
    HybridAfterstateNnue = 3,
}

impl BackboneId {
    pub fn from_u8(v: u8) -> Result<Self, IcxvError> {
        match v {
            1 => Ok(Self::PreLnSilu),
            2 => Ok(Self::PreLnSwiGlu),
            3 => Ok(Self::HybridAfterstateNnue),
            _ => Err(IcxvError::UnsupportedBackbone(v)),
        }
    }
}

/// Parsed 64-byte ICXV v1 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IcxvHeader {
    pub abi_version: u16,
    pub header_size: u16,
    pub tlv_count: u16,
    pub flags: u16,
    pub weight_dtype: WeightDtype,
    pub backbone_id: BackboneId,
    pub reserved0: u16,
    pub feature_dim: u16,
    pub hidden_dim: u16,
    pub ff_dim: u16,
    pub num_blocks: u16,
    pub num_actions: u16,
    pub num_value_logits: u16,
    pub reserved1: u32,
    pub feature_mask_lo: u64,
    pub feature_mask_hi: u64,
    pub tensor_offset: u64,
    pub tensor_bytes: u64,
}

impl IcxvHeader {
    #[inline]
    pub const fn has_film(&self) -> bool {
        (self.flags & ICXV_FLAG_HAS_FILM) != 0
    }

    #[inline]
    pub const fn has_head_act(&self) -> bool {
        (self.flags & ICXV_FLAG_HAS_HEAD_ACT) != 0
    }

    /// Encode this header into exactly 64 little-endian bytes.
    pub fn to_bytes(&self) -> [u8; ICXV_HEADER_SIZE] {
        let mut buf = [0u8; ICXV_HEADER_SIZE];
        buf[0..4].copy_from_slice(&ICXV_MAGIC);
        buf[4..6].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.header_size.to_le_bytes());
        buf[8..10].copy_from_slice(&self.tlv_count.to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12] = self.weight_dtype as u8;
        buf[13] = self.backbone_id as u8;
        buf[14..16].copy_from_slice(&self.reserved0.to_le_bytes());
        buf[16..18].copy_from_slice(&self.feature_dim.to_le_bytes());
        buf[18..20].copy_from_slice(&self.hidden_dim.to_le_bytes());
        buf[20..22].copy_from_slice(&self.ff_dim.to_le_bytes());
        buf[22..24].copy_from_slice(&self.num_blocks.to_le_bytes());
        buf[24..26].copy_from_slice(&self.num_actions.to_le_bytes());
        buf[26..28].copy_from_slice(&self.num_value_logits.to_le_bytes());
        buf[28..32].copy_from_slice(&self.reserved1.to_le_bytes());
        buf[32..40].copy_from_slice(&self.feature_mask_lo.to_le_bytes());
        buf[40..48].copy_from_slice(&self.feature_mask_hi.to_le_bytes());
        buf[48..56].copy_from_slice(&self.tensor_offset.to_le_bytes());
        buf[56..64].copy_from_slice(&self.tensor_bytes.to_le_bytes());
        buf
    }

    /// Decode and validate the fixed 64-byte header.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IcxvError> {
        if bytes.len() < ICXV_HEADER_SIZE {
            return Err(IcxvError::TooShort {
                actual: bytes.len(),
                minimum: ICXV_HEADER_SIZE,
            });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != ICXV_MAGIC {
            return Err(IcxvError::InvalidMagic(magic));
        }
        let abi_version = read_u16_le(bytes, 4);
        if abi_version != ICXV_ABI_VERSION_V1 {
            return Err(IcxvError::UnsupportedAbiVersion(abi_version));
        }
        let header_size = read_u16_le(bytes, 6);
        if usize::from(header_size) != ICXV_HEADER_SIZE {
            return Err(IcxvError::InvalidHeaderSize(header_size));
        }
        let tlv_count = read_u16_le(bytes, 8);
        let flags = read_u16_le(bytes, 10);
        if (flags & !ICXV_KNOWN_HEADER_FLAGS) != 0 {
            return Err(IcxvError::InvalidHeader(format!(
                "unknown header flags: {flags:#06x}"
            )));
        }
        let weight_dtype = WeightDtype::from_u8(bytes[12])?;
        let backbone_id = BackboneId::from_u8(bytes[13])?;
        if backbone_id == BackboneId::HybridAfterstateNnue {
            return Err(IcxvError::UnsupportedBackbone(bytes[13]));
        }
        let reserved0 = read_u16_le(bytes, 14);
        if reserved0 != 0 {
            return Err(IcxvError::InvalidHeader(format!(
                "reserved0 must be 0, got {reserved0}"
            )));
        }
        let feature_dim = read_u16_le(bytes, 16);
        let hidden_dim = read_u16_le(bytes, 18);
        let ff_dim = read_u16_le(bytes, 20);
        let num_blocks = read_u16_le(bytes, 22);
        let num_actions = read_u16_le(bytes, 24);
        let num_value_logits = read_u16_le(bytes, 26);
        let reserved1 = read_u32_le(bytes, 28);
        if reserved1 != 0 {
            return Err(IcxvError::InvalidHeader(format!(
                "reserved1 must be 0, got {reserved1}"
            )));
        }
        let feature_mask_lo = read_u64_le(bytes, 32);
        let feature_mask_hi = read_u64_le(bytes, 40);
        let tensor_offset = read_u64_le(bytes, 48);
        let tensor_bytes = read_u64_le(bytes, 56);

        let f_dim = usize::from(feature_dim);
        let h_dim = usize::from(hidden_dim);
        let ff = usize::from(ff_dim);
        let blocks = usize::from(num_blocks);
        let actions = usize::from(num_actions);
        let val_logits = usize::from(num_value_logits);

        if f_dim == 0 || f_dim > ICXV_MAX_FEATURE_DIM {
            return Err(IcxvError::InvalidHeader(format!(
                "feature_dim out of range: {f_dim}"
            )));
        }
        if h_dim == 0 || h_dim > ICXV_MAX_HIDDEN_DIM {
            return Err(IcxvError::InvalidHeader(format!(
                "hidden_dim out of range: {h_dim}"
            )));
        }
        if ff == 0 || ff > ICXV_MAX_FF_DIM {
            return Err(IcxvError::InvalidHeader(format!(
                "ff_dim out of range: {ff}"
            )));
        }
        if backbone_id == BackboneId::PreLnSilu && ff != h_dim {
            return Err(IcxvError::InvalidHeader(format!(
                "PreLnSilu requires ff_dim ({ff}) == hidden_dim ({h_dim})"
            )));
        }
        if blocks > ICXV_MAX_BLOCKS {
            return Err(IcxvError::InvalidHeader(format!(
                "num_blocks out of range: {blocks}"
            )));
        }
        if actions == 0 || actions > ICXV_MAX_ACTIONS {
            return Err(IcxvError::InvalidHeader(format!(
                "num_actions out of range: {actions}"
            )));
        }
        if val_logits == 0 || val_logits > ICXV_MAX_VALUE_LOGITS {
            return Err(IcxvError::InvalidHeader(format!(
                "num_value_logits out of range: {val_logits}"
            )));
        }
        if tensor_offset < ICXV_HEADER_SIZE as u64 || !tensor_offset.is_multiple_of(16) {
            return Err(IcxvError::InvalidHeader(format!(
                "tensor_offset ({tensor_offset}) must be >= 64 and 16-byte aligned"
            )));
        }

        Ok(Self {
            abi_version,
            header_size,
            tlv_count,
            flags,
            weight_dtype,
            backbone_id,
            reserved0,
            feature_dim,
            hidden_dim,
            ff_dim,
            num_blocks,
            num_actions,
            num_value_logits,
            reserved1,
            feature_mask_lo,
            feature_mask_hi,
            tensor_offset,
            tensor_bytes,
        })
    }
}

/// One entry in `TLV_TAG_FEATURE_SCHEMA` (`0x0002`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureGroupEntry {
    pub group_id: u16,
    pub offset: u16,
    pub dim: u16,
    pub flags: u16,
}

/// Parsed `TLV_TAG_FEATURE_SCHEMA` (`0x0002`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureSchema {
    pub schema_ver: u16,
    pub entries: Vec<FeatureGroupEntry>,
}

/// Value head semantic kind in `TLV_TAG_HEAD_SPEC` (`0x0003`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadKind {
    URaw,
    PComp,
    PFull,
    ESteps,
    EQualityRatio,
    PTier1,
    PTier2,
    PTier3,
    Unknown(u16),
}

impl HeadKind {
    pub const fn from_u16(v: u16) -> Self {
        match v {
            1 => Self::URaw,
            2 => Self::PComp,
            3 => Self::PFull,
            4 => Self::ESteps,
            5 => Self::EQualityRatio,
            6 => Self::PTier1,
            7 => Self::PTier2,
            8 => Self::PTier3,
            other => Self::Unknown(other),
        }
    }

    pub const fn to_u16(self) -> u16 {
        match self {
            Self::URaw => 1,
            Self::PComp => 2,
            Self::PFull => 3,
            Self::ESteps => 4,
            Self::EQualityRatio => 5,
            Self::PTier1 => 6,
            Self::PTier2 => 7,
            Self::PTier3 => 8,
            Self::Unknown(v) => v,
        }
    }
}

/// Output transform for a value head in `TLV_TAG_HEAD_SPEC` (`0x0003`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadTransform {
    Identity,
    Sigmoid,
    HLGaussUniform,
    Unknown(u8),
}

impl HeadTransform {
    pub const fn from_u8_lossy(v: u8) -> Self {
        match v {
            0 => Self::Identity,
            1 => Self::Sigmoid,
            4 => Self::HLGaussUniform,
            other => Self::Unknown(other),
        }
    }

    pub fn from_u8(v: u8) -> Result<Self, IcxvError> {
        match Self::from_u8_lossy(v) {
            Self::Unknown(other) => Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_HEAD_SPEC,
                reason: format!("unsupported head transform: {other}"),
            }),
            known => Ok(known),
        }
    }

    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Identity => 0,
            Self::Sigmoid => 1,
            Self::HLGaussUniform => 4,
            Self::Unknown(v) => v,
        }
    }
}

/// Single 16-byte entry inside `TLV_TAG_HEAD_SPEC` (`0x0003`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadSpecEntry {
    pub head_kind: HeadKind,
    pub offset: u16,
    pub dim: u16,
    pub transform: HeadTransform,
    pub flags: u8,
    pub range_min: f32,
    pub range_max: f32,
}

/// Parsed `TLV_TAG_HEAD_SPEC` (`0x0003`).
#[derive(Debug, Clone, PartialEq)]
pub struct HeadSpec {
    pub entries: Vec<HeadSpecEntry>,
}

/// Parsed `TLV_TAG_FILM_SPEC` (`0x0004`).
#[derive(Debug, Clone, PartialEq)]
pub struct FilmSpec {
    pub cond_dim: u16,
    pub film_hidden: u16,
    pub apply_mask: u32,
    pub scale_bound: f32,
    pub cond_indices: Vec<u16>,
}

impl FilmSpec {
    /// Number of LayerNorm layers modulated by FiLM (`popcount(apply_mask)` over valid bits `0..=num_blocks`).
    #[inline]
    pub fn num_applied_layers(&self, num_blocks: usize) -> Result<usize, IcxvError> {
        let valid_mask = if num_blocks >= 31 {
            u32::MAX
        } else {
            (1u32 << (num_blocks + 1)) - 1
        };
        if (self.apply_mask & !valid_mask) != 0 {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FILM_SPEC,
                reason: format!(
                    "apply_mask {:#010x} sets bits beyond valid mask {valid_mask:#010x} (num_blocks={num_blocks})",
                    self.apply_mask
                ),
            });
        }
        let n_film = self.apply_mask.count_ones() as usize;
        if n_film == 0 {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FILM_SPEC,
                reason: "apply_mask must select at least one LayerNorm layer".to_string(),
            });
        }
        Ok(n_film)
    }
}

/// Raw extra TLV record (used for round-tripping or testing unknown OPTIONAL/REQUIRED TLVs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawTlv {
    pub tag: u16,
    pub flags: u16,
    pub payload: Vec<u8>,
}

/// Row-major 2D linear layer `[out_dim, in_dim]` + `f32` bias `[out_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearParams {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LinearParams {
    pub fn zeros(out_dim: usize, in_dim: usize) -> Self {
        Self {
            out_dim,
            in_dim,
            weight: vec![0.0; out_dim * in_dim],
            bias: vec![0.0; out_dim],
        }
    }

    pub fn validate(&self, name: &str) -> Result<(), IcxvError> {
        if self.weight.len() != self.out_dim * self.in_dim {
            return Err(IcxvError::InvalidWeights(format!(
                "{name}.weight len {} != {}*{}",
                self.weight.len(),
                self.out_dim,
                self.in_dim
            )));
        }
        if self.bias.len() != self.out_dim {
            return Err(IcxvError::InvalidWeights(format!(
                "{name}.bias len {} != {}",
                self.bias.len(),
                self.out_dim
            )));
        }
        Ok(())
    }
}

/// LayerNorm affine parameters (`f32` gamma & beta).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerNormParams {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNormParams {
    pub fn identity(dim: usize) -> Self {
        Self {
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
        }
    }

    pub fn validate(&self, dim: usize, name: &str) -> Result<(), IcxvError> {
        if self.gamma.len() != dim || self.beta.len() != dim {
            return Err(IcxvError::InvalidWeights(format!(
                "{name} gamma/beta len ({}, {}) != {dim}",
                self.gamma.len(),
                self.beta.len()
            )));
        }
        Ok(())
    }
}

/// Bounded FiLM conditioning MLP parameters (`fc1` + `fc2`).
#[derive(Debug, Clone, PartialEq)]
pub struct FilmParams {
    pub fc1: LinearParams,
    pub fc2: LinearParams,
}

/// Residual block parameters for either `PreLnSilu` or `PreLnSwiGlu`.
#[derive(Debug, Clone, PartialEq)]
pub enum BlockParams {
    PreLnSilu {
        ln: LayerNormParams,
        fc1: LinearParams,
        fc2: LinearParams,
    },
    PreLnSwiGlu {
        ln: LayerNormParams,
        gate_up: LinearParams,
        down: LinearParams,
    },
}

/// Complete unpacked ICXV v1 tensor set in `f32`.
#[derive(Debug, Clone, PartialEq)]
pub struct IcxvWeights {
    pub stem: LinearParams,
    pub film: Option<FilmParams>,
    pub blocks: Vec<BlockParams>,
    pub head_ln: LayerNormParams,
    pub policy: LinearParams,
    pub value: LinearParams,
}

/// Full decoded ICXV v1 checkpoint (header + TLVs + `f32` weights + verified digests).
#[derive(Debug, Clone, PartialEq)]
pub struct IcxvCheckpoint {
    pub header: IcxvHeader,
    pub action_table: Vec<String>,
    pub feature_schema: FeatureSchema,
    pub head_spec: HeadSpec,
    pub film_spec: Option<FilmSpec>,
    pub metadata_json: Option<String>,
    pub weights: IcxvWeights,
    pub fnv1a_64: u64,
    pub sha256: [u8; 32],
}

/// Branchless pure-safe IEEE-754 binary16 -> binary32 decode.
///
/// Exact for all 65,536 `u16` bit patterns: ±0, subnormals, normals, ±Inf, and NaN.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let h = u32::from(h);
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x03FF;

    // Magic float trick for exact subnormals & zero:
    // f32_bits((126 << 23) | mant) = 0.5 + mant * 2^-24; subtracting 0.5 yields mant * 2^-24.
    let subnorm_bits = (f32::from_bits((126u32 << 23) | mant) - 0.5f32).to_bits();
    let norm_bits = ((exp + 112) << 23) | (mant << 13);
    let inf_nan_bits = (0xFFu32 << 23) | (mant << 13);

    let mask_sub = 0u32.wrapping_sub(u32::from(exp == 0));
    let mask_inf = 0u32.wrapping_sub(u32::from(exp == 31));
    let mag =
        (norm_bits & !mask_sub & !mask_inf) | (subnorm_bits & mask_sub) | (inf_nan_bits & mask_inf);

    f32::from_bits(sign | mag)
}

/// Pure-safe IEEE-754 binary32 -> binary16 encode with round-to-nearest-even.
///
/// Handles ±0, subnormal rounding, normal rounding, overflow to ±Inf, and quiet NaN preservation.
#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp - 112;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = (14 - unbiased) as u32;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut h_mant = sig >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }

    let rem = mant & 0x1FFF;
    let mut h_exp_mant = ((unbiased as u32) << 10) | (mant >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (h_exp_mant & 1) != 0) {
        h_exp_mant += 1;
    }
    sign | (h_exp_mant as u16)
}

/// Bulk decode little-endian FP16 bytes into an `f32` vector (unrolled 4x for fast load).
pub fn decode_f16_le_slice(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len() * 2);
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let off = i * 2;
        dst[i] = f16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        dst[i + 1] = f16_to_f32(u16::from_le_bytes([src[off + 2], src[off + 3]]));
        dst[i + 2] = f16_to_f32(u16::from_le_bytes([src[off + 4], src[off + 5]]));
        dst[i + 3] = f16_to_f32(u16::from_le_bytes([src[off + 6], src[off + 7]]));
        i += 4;
    }
    while i < n {
        let off = i * 2;
        dst[i] = f16_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        i += 1;
    }
}

/// Bulk decode little-endian FP32 bytes into an `f32` vector.
pub fn decode_f32_le_slice(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len() * 4);
    for (out, chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0.iter()) {
        *out = f32::from_le_bytes(*chunk);
    }
}

/// Compute exact expected tensor payload byte length for a given header + optional FiLM spec.
pub fn expected_tensor_bytes(
    header: &IcxvHeader,
    film_spec: Option<&FilmSpec>,
) -> Result<usize, IcxvError> {
    let elem_bytes = header
        .weight_dtype
        .elem_bytes()
        .ok_or(IcxvError::UnsupportedWeightDtype(header.weight_dtype as u8))?;

    let d = usize::from(header.feature_dim);
    let h = usize::from(header.hidden_dim);
    let ff = usize::from(header.ff_dim);
    let b = usize::from(header.num_blocks);
    let a = usize::from(header.num_actions);
    let v = usize::from(header.num_value_logits);

    let ovf = || IcxvError::InvalidHeader("tensor size calculation overflow".to_string());
    let add_checked = |acc: usize, term: usize| acc.checked_add(term).ok_or_else(ovf);
    let mul_checked = |x: usize, y: usize| x.checked_mul(y).ok_or_else(ovf);

    let mut matrix_elems: usize = 0;
    let mut f32_vec_elems: usize = 0;

    // (1) stem
    matrix_elems = add_checked(matrix_elems, mul_checked(h, d)?)?;
    f32_vec_elems = add_checked(f32_vec_elems, h)?;

    // (2) optional FiLM
    if header.has_film() {
        let fs = film_spec.ok_or(IcxvError::MissingRequiredTlv {
            tag: TLV_TAG_FILM_SPEC,
            name: "FILM_SPEC",
        })?;
        let c = usize::from(fs.cond_dim);
        let f_hid = usize::from(fs.film_hidden);
        if f_hid > ICXV_MAX_FILM_HIDDEN {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FILM_SPEC,
                reason: format!("film_hidden {f_hid} exceeds max {ICXV_MAX_FILM_HIDDEN}"),
            });
        }
        let n_film = fs.num_applied_layers(b)?;
        let fc2_out = mul_checked(mul_checked(n_film, 2)?, h)?;
        matrix_elems = add_checked(matrix_elems, mul_checked(f_hid, c)?)?;
        matrix_elems = add_checked(matrix_elems, mul_checked(fc2_out, f_hid)?)?;
        f32_vec_elems = add_checked(f32_vec_elems, f_hid)?;
        f32_vec_elems = add_checked(f32_vec_elems, fc2_out)?;
    }

    // (3) B residual blocks
    for _ in 0..b {
        f32_vec_elems = add_checked(f32_vec_elems, mul_checked(2, h)?)?;
        match header.backbone_id {
            BackboneId::PreLnSilu => {
                let hh = mul_checked(h, h)?;
                matrix_elems = add_checked(matrix_elems, mul_checked(2, hh)?)?;
                f32_vec_elems = add_checked(f32_vec_elems, mul_checked(2, h)?)?;
            }
            BackboneId::PreLnSwiGlu => {
                let two_ff = mul_checked(2, ff)?;
                matrix_elems = add_checked(matrix_elems, mul_checked(two_ff, h)?)?;
                matrix_elems = add_checked(matrix_elems, mul_checked(h, ff)?)?;
                f32_vec_elems = add_checked(f32_vec_elems, two_ff)?;
                f32_vec_elems = add_checked(f32_vec_elems, h)?;
            }
            BackboneId::HybridAfterstateNnue => {
                return Err(IcxvError::UnsupportedBackbone(header.backbone_id as u8));
            }
        }
    }

    // (4) head_ln
    f32_vec_elems = add_checked(f32_vec_elems, mul_checked(2, h)?)?;

    // (5) policy head
    matrix_elems = add_checked(matrix_elems, mul_checked(a, h)?)?;
    f32_vec_elems = add_checked(f32_vec_elems, a)?;

    // (6) value head
    matrix_elems = add_checked(matrix_elems, mul_checked(v, h)?)?;
    f32_vec_elems = add_checked(f32_vec_elems, v)?;

    let matrix_bytes = mul_checked(matrix_elems, elem_bytes)?;
    let vec_bytes = mul_checked(f32_vec_elems, 4)?;
    add_checked(matrix_bytes, vec_bytes)
}

impl IcxvCheckpoint {
    /// Parse and verify a complete ICXV v1 checkpoint from bytes.
    ///
    /// Performs full header validation, dual checksum verification (FNV-1a-64 + SHA-256)
    /// over `[0 .. tensor_offset + tensor_bytes)`, TLV parsing (skipping unknown OPTIONAL TLVs
    /// and rejecting unknown REQUIRED TLVs), and strict-order tensor unpacking.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IcxvError> {
        let min_len = ICXV_HEADER_SIZE + ICXV_TRAILER_SIZE;
        if bytes.len() < min_len {
            return Err(IcxvError::TooShort {
                actual: bytes.len(),
                minimum: min_len,
            });
        }

        let header = IcxvHeader::from_bytes(bytes)?;
        let end_u64 = header
            .tensor_offset
            .checked_add(header.tensor_bytes)
            .ok_or(IcxvError::LengthMismatch {
                tensor_offset: header.tensor_offset,
                tensor_bytes: header.tensor_bytes,
                file_len: bytes.len(),
            })?;
        let total_u64 =
            end_u64
                .checked_add(ICXV_TRAILER_SIZE as u64)
                .ok_or(IcxvError::LengthMismatch {
                    tensor_offset: header.tensor_offset,
                    tensor_bytes: header.tensor_bytes,
                    file_len: bytes.len(),
                })?;
        if total_u64 != bytes.len() as u64 {
            return Err(IcxvError::LengthMismatch {
                tensor_offset: header.tensor_offset,
                tensor_bytes: header.tensor_bytes,
                file_len: bytes.len(),
            });
        }

        let end = end_u64 as usize;
        let payload_all = &bytes[..end];
        let trailer = &bytes[end..end + ICXV_TRAILER_SIZE];

        // Verify FNV-1a-64
        let expected_fnv = read_u64_le(trailer, 0);
        let actual_fnv = fnv1a_64(payload_all);
        if expected_fnv != actual_fnv {
            return Err(IcxvError::Fnv1aMismatch {
                expected: expected_fnv,
                actual: actual_fnv,
            });
        }

        // Verify SHA-256
        let expected_sha: [u8; 32] = trailer[8..40].try_into().unwrap();
        let actual_sha: [u8; 32] = Sha256::digest(payload_all).into();
        if expected_sha != actual_sha {
            return Err(IcxvError::Sha256Mismatch);
        }

        // Parse TLV stream [64 .. tensor_offset)
        let tensor_offset = usize::try_from(header.tensor_offset).map_err(|_| {
            IcxvError::InvalidHeader(format!(
                "tensor_offset {} does not fit in usize",
                header.tensor_offset
            ))
        })?;
        let mut pos = ICXV_HEADER_SIZE;
        let mut action_table: Option<Vec<String>> = None;
        let mut feature_schema: Option<FeatureSchema> = None;
        let mut head_spec: Option<HeadSpec> = None;
        let mut film_spec: Option<FilmSpec> = None;
        let mut metadata_json: Option<String> = None;

        for _ in 0..header.tlv_count {
            if tensor_offset.saturating_sub(pos) < 8 {
                return Err(IcxvError::MalformedTlv {
                    tag: 0,
                    reason: "TLV header extends past tensor_offset".to_string(),
                });
            }
            let tag = read_u16_le(bytes, pos);
            let tlv_flags = read_u16_le(bytes, pos + 2);
            let len_u32 = read_u32_le(bytes, pos + 4);
            pos += 8;

            let len = usize::try_from(len_u32).map_err(|_| IcxvError::MalformedTlv {
                tag,
                reason: format!("TLV len {len_u32} exceeds usize"),
            })?;
            let rem = tensor_offset - pos;
            if len > rem {
                return Err(IcxvError::MalformedTlv {
                    tag,
                    reason: format!(
                        "TLV payload len {len} exceeds remaining TLV region ({rem} bytes)"
                    ),
                });
            }
            let padded_len =
                len.checked_next_multiple_of(4)
                    .ok_or_else(|| IcxvError::MalformedTlv {
                        tag,
                        reason: format!("TLV payload len {len} overflows 4-byte alignment"),
                    })?;
            if padded_len > rem {
                return Err(IcxvError::MalformedTlv {
                    tag,
                    reason: format!(
                        "TLV padded len {padded_len} exceeds remaining TLV region ({rem} bytes)"
                    ),
                });
            }
            let payload = &bytes[pos..pos + len];
            if bytes[pos + len..pos + padded_len].iter().any(|&b| b != 0) {
                return Err(IcxvError::MalformedTlv {
                    tag,
                    reason: "non-zero 4-byte alignment padding after TLV payload".to_string(),
                });
            }
            pos += padded_len;

            match tag {
                TLV_TAG_ACTION_TABLE => {
                    if action_table.is_some() {
                        return Err(IcxvError::MalformedTlv {
                            tag,
                            reason: "duplicate ACTION_TABLE TLV".to_string(),
                        });
                    }
                    action_table = Some(parse_action_table_tlv(payload, header.num_actions)?);
                }
                TLV_TAG_FEATURE_SCHEMA => {
                    if feature_schema.is_some() {
                        return Err(IcxvError::MalformedTlv {
                            tag,
                            reason: "duplicate FEATURE_SCHEMA TLV".to_string(),
                        });
                    }
                    feature_schema = Some(parse_feature_schema_tlv(
                        payload,
                        header.feature_dim,
                        header.feature_mask_lo,
                        header.feature_mask_hi,
                    )?);
                }
                TLV_TAG_HEAD_SPEC => {
                    if head_spec.is_some() {
                        return Err(IcxvError::MalformedTlv {
                            tag,
                            reason: "duplicate HEAD_SPEC TLV".to_string(),
                        });
                    }
                    head_spec = Some(parse_head_spec_tlv(payload, header.num_value_logits)?);
                }
                TLV_TAG_FILM_SPEC => {
                    if !header.has_film() {
                        return Err(IcxvError::MalformedTlv {
                            tag,
                            reason: "FILM_SPEC present but header HAS_FILM flag is 0".to_string(),
                        });
                    }
                    if film_spec.is_some() {
                        return Err(IcxvError::MalformedTlv {
                            tag,
                            reason: "duplicate FILM_SPEC TLV".to_string(),
                        });
                    }
                    film_spec = Some(parse_film_spec_tlv(payload, header.feature_dim)?);
                }
                TLV_TAG_METADATA_JSON => {
                    if metadata_json.is_some() {
                        return Err(IcxvError::MalformedTlv {
                            tag,
                            reason: "duplicate METADATA_JSON TLV".to_string(),
                        });
                    }
                    let s = std::str::from_utf8(payload).map_err(|e| IcxvError::MalformedTlv {
                        tag,
                        reason: format!("invalid UTF-8 in METADATA_JSON: {e}"),
                    })?;
                    metadata_json = Some(s.to_string());
                }
                _ => {
                    if (tlv_flags & TLV_FLAG_REQUIRED) != 0 {
                        return Err(IcxvError::UnknownRequiredTlv {
                            tag,
                            flags: tlv_flags,
                        });
                    }
                    // Unknown OPTIONAL TLV: safely skipped.
                }
            }
        }

        let expected_tensor_offset =
            pos.checked_next_multiple_of(16)
                .ok_or_else(|| IcxvError::MalformedTlv {
                    tag: 0,
                    reason: "TLV stream end overflows 16-byte alignment".to_string(),
                })?;
        if expected_tensor_offset != tensor_offset {
            return Err(IcxvError::MalformedTlv {
                tag: 0,
                reason: format!(
                    "unexpected unparsed gap between TLV stream end ({pos}, 16B-aligned {expected_tensor_offset}) and tensor_offset ({tensor_offset})"
                ),
            });
        }
        if bytes[pos..tensor_offset].iter().any(|&b| b != 0) {
            return Err(IcxvError::MalformedTlv {
                tag: 0,
                reason: "non-zero 16-byte alignment padding before tensor_offset".to_string(),
            });
        }

        let action_table = action_table.ok_or(IcxvError::MissingRequiredTlv {
            tag: TLV_TAG_ACTION_TABLE,
            name: "ACTION_TABLE",
        })?;
        let feature_schema = feature_schema.ok_or(IcxvError::MissingRequiredTlv {
            tag: TLV_TAG_FEATURE_SCHEMA,
            name: "FEATURE_SCHEMA",
        })?;
        let head_spec = head_spec.ok_or(IcxvError::MissingRequiredTlv {
            tag: TLV_TAG_HEAD_SPEC,
            name: "HEAD_SPEC",
        })?;
        if header.has_film() && film_spec.is_none() {
            return Err(IcxvError::MissingRequiredTlv {
                tag: TLV_TAG_FILM_SPEC,
                name: "FILM_SPEC",
            });
        }

        let exp_bytes = expected_tensor_bytes(&header, film_spec.as_ref())?;
        if exp_bytes != header.tensor_bytes as usize {
            return Err(IcxvError::TensorSizeMismatch {
                expected: exp_bytes,
                actual: header.tensor_bytes as usize,
            });
        }

        let tensor_slice = &bytes[tensor_offset..end];
        let weights = unpack_weights(tensor_slice, &header, film_spec.as_ref())?;

        Ok(Self {
            header,
            action_table,
            feature_schema,
            head_spec,
            film_spec,
            metadata_json,
            weights,
            fnv1a_64: actual_fnv,
            sha256: actual_sha,
        })
    }

    /// Serialize this checkpoint to canonical ICXV v1 binary bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, IcxvError> {
        self.to_bytes_with_extra_tlvs(&[])
    }

    /// Serialize this checkpoint with optional extra raw TLVs appended to the TLV stream.
    /// Useful for forward-compatibility tests (unknown OPTIONAL/REQUIRED TLVs).
    pub fn to_bytes_with_extra_tlvs(&self, extra_tlvs: &[RawTlv]) -> Result<Vec<u8>, IcxvError> {
        self.validate_before_encode()?;

        let mut tlvs: Vec<RawTlv> = Vec::with_capacity(5 + extra_tlvs.len());
        tlvs.push(RawTlv {
            tag: TLV_TAG_ACTION_TABLE,
            flags: TLV_FLAG_REQUIRED,
            payload: encode_action_table_tlv(&self.action_table),
        });
        tlvs.push(RawTlv {
            tag: TLV_TAG_FEATURE_SCHEMA,
            flags: TLV_FLAG_REQUIRED,
            payload: encode_feature_schema_tlv(&self.feature_schema),
        });
        tlvs.push(RawTlv {
            tag: TLV_TAG_HEAD_SPEC,
            flags: TLV_FLAG_REQUIRED,
            payload: encode_head_spec_tlv(&self.head_spec),
        });
        if let Some(ref fs) = self.film_spec {
            tlvs.push(RawTlv {
                tag: TLV_TAG_FILM_SPEC,
                flags: TLV_FLAG_REQUIRED,
                payload: encode_film_spec_tlv(fs),
            });
        }
        if let Some(ref meta) = self.metadata_json {
            tlvs.push(RawTlv {
                tag: TLV_TAG_METADATA_JSON,
                flags: 0,
                payload: meta.as_bytes().to_vec(),
            });
        }
        tlvs.extend_from_slice(extra_tlvs);

        let mut tlv_stream = Vec::new();
        for tlv in &tlvs {
            tlv_stream.extend_from_slice(&tlv.tag.to_le_bytes());
            tlv_stream.extend_from_slice(&tlv.flags.to_le_bytes());
            tlv_stream.extend_from_slice(&(tlv.payload.len() as u32).to_le_bytes());
            tlv_stream.extend_from_slice(&tlv.payload);
            let pad = align_up(tlv.payload.len(), 4) - tlv.payload.len();
            tlv_stream.resize(tlv_stream.len() + pad, 0);
        }

        let tensor_offset = align_up(ICXV_HEADER_SIZE + tlv_stream.len(), 16);
        let tensor_pad = tensor_offset - (ICXV_HEADER_SIZE + tlv_stream.len());
        let tensor_bytes = expected_tensor_bytes(&self.header, self.film_spec.as_ref())?;

        let mut hdr = self.header;
        hdr.abi_version = ICXV_ABI_VERSION_V1;
        hdr.header_size = ICXV_HEADER_SIZE as u16;
        hdr.tlv_count = tlvs.len() as u16;
        hdr.reserved0 = 0;
        hdr.reserved1 = 0;
        hdr.tensor_offset = tensor_offset as u64;
        hdr.tensor_bytes = tensor_bytes as u64;

        let mut out = Vec::with_capacity(tensor_offset + tensor_bytes + ICXV_TRAILER_SIZE);
        out.extend_from_slice(&hdr.to_bytes());
        out.extend_from_slice(&tlv_stream);
        out.resize(out.len() + tensor_pad, 0);
        debug_assert_eq!(out.len(), tensor_offset);

        pack_weights(&mut out, &self.weights, &hdr, self.film_spec.as_ref())?;
        debug_assert_eq!(out.len(), tensor_offset + tensor_bytes);

        let fnv = fnv1a_64(&out);
        let sha: [u8; 32] = Sha256::digest(&out).into();
        out.extend_from_slice(&fnv.to_le_bytes());
        out.extend_from_slice(&sha);

        Ok(out)
    }

    fn validate_before_encode(&self) -> Result<(), IcxvError> {
        let h = usize::from(self.header.hidden_dim);
        let d = usize::from(self.header.feature_dim);
        let ff = usize::from(self.header.ff_dim);
        let b = usize::from(self.header.num_blocks);
        let a = usize::from(self.header.num_actions);
        let v = usize::from(self.header.num_value_logits);

        if self.action_table.len() != a {
            return Err(IcxvError::InvalidWeights(format!(
                "action_table len {} != num_actions {a}",
                self.action_table.len()
            )));
        }
        validate_action_names(&self.action_table)?;
        validate_feature_schema(
            &self.feature_schema,
            self.header.feature_dim,
            self.header.feature_mask_lo,
            self.header.feature_mask_hi,
        )?;
        validate_head_spec(&self.head_spec, self.header.num_value_logits)?;
        if b > ICXV_MAX_BLOCKS {
            return Err(IcxvError::InvalidHeader(format!(
                "num_blocks out of range: {b}"
            )));
        }
        if self.header.has_film() != self.film_spec.is_some()
            || self.header.has_film() != self.weights.film.is_some()
        {
            return Err(IcxvError::InvalidWeights(
                "HAS_FILM header flag, film_spec, and weights.film must agree".to_string(),
            ));
        }
        if self.weights.blocks.len() != b {
            return Err(IcxvError::InvalidWeights(format!(
                "weights.blocks len {} != num_blocks {b}",
                self.weights.blocks.len()
            )));
        }
        if self.weights.stem.out_dim != h || self.weights.stem.in_dim != d {
            return Err(IcxvError::InvalidWeights(
                "stem shape mismatch with header".to_string(),
            ));
        }
        self.weights.stem.validate("stem")?;

        if let (Some(fs), Some(fp)) = (&self.film_spec, &self.weights.film) {
            let c = usize::from(fs.cond_dim);
            let f_hid = usize::from(fs.film_hidden);
            if f_hid == 0 || f_hid > ICXV_MAX_FILM_HIDDEN {
                return Err(IcxvError::MalformedTlv {
                    tag: TLV_TAG_FILM_SPEC,
                    reason: format!("film_hidden {f_hid} out of range 1..={ICXV_MAX_FILM_HIDDEN}"),
                });
            }
            let n_film = fs.num_applied_layers(b)?;
            if fs.cond_indices.len() != c {
                return Err(IcxvError::InvalidWeights(
                    "film_spec.cond_indices len != cond_dim".to_string(),
                ));
            }
            if fp.fc1.out_dim != f_hid || fp.fc1.in_dim != c {
                return Err(IcxvError::InvalidWeights("film.fc1 shape mismatch".into()));
            }
            if fp.fc2.out_dim != n_film * 2 * h || fp.fc2.in_dim != f_hid {
                return Err(IcxvError::InvalidWeights("film.fc2 shape mismatch".into()));
            }
            fp.fc1.validate("film.fc1")?;
            fp.fc2.validate("film.fc2")?;
        }

        for (idx, blk) in self.weights.blocks.iter().enumerate() {
            match (self.header.backbone_id, blk) {
                (BackboneId::PreLnSilu, BlockParams::PreLnSilu { ln, fc1, fc2 }) => {
                    ln.validate(h, "block.ln")?;
                    if fc1.out_dim != h || fc1.in_dim != h || fc2.out_dim != h || fc2.in_dim != h {
                        return Err(IcxvError::InvalidWeights(format!(
                            "PreLnSilu block {idx} shape mismatch"
                        )));
                    }
                    fc1.validate("block.fc1")?;
                    fc2.validate("block.fc2")?;
                }
                (BackboneId::PreLnSwiGlu, BlockParams::PreLnSwiGlu { ln, gate_up, down }) => {
                    ln.validate(h, "block.ln")?;
                    if gate_up.out_dim != 2 * ff
                        || gate_up.in_dim != h
                        || down.out_dim != h
                        || down.in_dim != ff
                    {
                        return Err(IcxvError::InvalidWeights(format!(
                            "PreLnSwiGlu block {idx} shape mismatch"
                        )));
                    }
                    gate_up.validate("block.gate_up")?;
                    down.validate("block.down")?;
                }
                _ => {
                    return Err(IcxvError::InvalidWeights(format!(
                        "block {idx} variant does not match header backbone_id"
                    )));
                }
            }
        }

        self.weights.head_ln.validate(h, "head_ln")?;
        if self.weights.policy.out_dim != a || self.weights.policy.in_dim != h {
            return Err(IcxvError::InvalidWeights("policy shape mismatch".into()));
        }
        self.weights.policy.validate("policy")?;
        if self.weights.value.out_dim != v || self.weights.value.in_dim != h {
            return Err(IcxvError::InvalidWeights("value shape mismatch".into()));
        }
        self.weights.value.validate("value")?;

        Ok(())
    }
}

fn validate_action_names(names: &[String]) -> Result<(), IcxvError> {
    if names.is_empty() {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_ACTION_TABLE,
            reason: "empty ACTION_TABLE".to_string(),
        });
    }
    for (i, name) in names.iter().enumerate() {
        if name.is_empty() {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_ACTION_TABLE,
                reason: format!("empty action name at index {i}"),
            });
        }
        if name
            .bytes()
            .any(|b| b == 0 || b == b',' || b.is_ascii_whitespace())
        {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_ACTION_TABLE,
                reason: format!("invalid whitespace/comma/NUL in action name {name:?}"),
            });
        }
        if names[..i].iter().any(|prev| prev == name) {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_ACTION_TABLE,
                reason: format!("duplicate action name {name:?}"),
            });
        }
    }
    Ok(())
}

fn encode_action_table_tlv(actions: &[String]) -> Vec<u8> {
    actions.join(",").into_bytes()
}

fn parse_action_table_tlv(payload: &[u8], expected_count: u16) -> Result<Vec<String>, IcxvError> {
    let text = std::str::from_utf8(payload).map_err(|e| IcxvError::MalformedTlv {
        tag: TLV_TAG_ACTION_TABLE,
        reason: format!("invalid UTF-8: {e}"),
    })?;
    if text.is_empty() {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_ACTION_TABLE,
            reason: "empty ACTION_TABLE".to_string(),
        });
    }
    let names: Vec<String> = text.split(',').map(str::to_string).collect();
    if names.len() != usize::from(expected_count) {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_ACTION_TABLE,
            reason: format!(
                "action count {} != header num_actions {}",
                names.len(),
                expected_count
            ),
        });
    }
    validate_action_names(&names)?;
    Ok(names)
}

fn encode_feature_schema_tlv(schema: &FeatureSchema) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4 + 8 * schema.entries.len());
    buf.extend_from_slice(&schema.schema_ver.to_le_bytes());
    buf.extend_from_slice(&(schema.entries.len() as u16).to_le_bytes());
    for e in &schema.entries {
        buf.extend_from_slice(&e.group_id.to_le_bytes());
        buf.extend_from_slice(&e.offset.to_le_bytes());
        buf.extend_from_slice(&e.dim.to_le_bytes());
        buf.extend_from_slice(&e.flags.to_le_bytes());
    }
    buf
}

fn validate_feature_schema(
    schema: &FeatureSchema,
    feature_dim: u16,
    feature_mask_lo: u64,
    feature_mask_hi: u64,
) -> Result<(), IcxvError> {
    if schema.schema_ver != 1 {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FEATURE_SCHEMA,
            reason: format!(
                "unsupported feature schema_ver {} (expected 1)",
                schema.schema_ver
            ),
        });
    }
    let mut seen_lo: u64 = 0;
    let mut seen_hi: u64 = 0;
    let mut used = vec![false; usize::from(feature_dim)];

    for e in &schema.entries {
        if !(1..=128).contains(&e.group_id) {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FEATURE_SCHEMA,
                reason: format!("group_id {} out of valid range 1..=128", e.group_id),
            });
        }
        if e.dim == 0 {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FEATURE_SCHEMA,
                reason: format!("group {} has zero dim", e.group_id),
            });
        }
        let end = u32::from(e.offset) + u32::from(e.dim);
        if end > u32::from(feature_dim) {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FEATURE_SCHEMA,
                reason: format!(
                    "group {} range [{}..{end}) exceeds feature_dim {feature_dim}",
                    e.group_id, e.offset
                ),
            });
        }
        let bit_idx = u32::from(e.group_id - 1);
        if bit_idx < 64 {
            let bit = 1u64 << bit_idx;
            if (seen_lo & bit) != 0 {
                return Err(IcxvError::MalformedTlv {
                    tag: TLV_TAG_FEATURE_SCHEMA,
                    reason: format!("duplicate feature group_id {}", e.group_id),
                });
            }
            seen_lo |= bit;
        } else {
            let bit = 1u64 << (bit_idx - 64);
            if (seen_hi & bit) != 0 {
                return Err(IcxvError::MalformedTlv {
                    tag: TLV_TAG_FEATURE_SCHEMA,
                    reason: format!("duplicate feature group_id {}", e.group_id),
                });
            }
            seen_hi |= bit;
        }

        for slot in &mut used[usize::from(e.offset)..end as usize] {
            if *slot {
                return Err(IcxvError::MalformedTlv {
                    tag: TLV_TAG_FEATURE_SCHEMA,
                    reason: format!(
                        "feature group {} overlaps another group in [{}..{end})",
                        e.group_id, e.offset
                    ),
                });
            }
            *slot = true;
        }
    }

    if seen_lo != feature_mask_lo || seen_hi != feature_mask_hi {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FEATURE_SCHEMA,
            reason: format!(
                "FEATURE_SCHEMA group mask ({seen_lo:#018x}, {seen_hi:#018x}) does not match header feature_mask ({feature_mask_lo:#018x}, {feature_mask_hi:#018x})"
            ),
        });
    }
    Ok(())
}

fn parse_feature_schema_tlv(
    payload: &[u8],
    feature_dim: u16,
    feature_mask_lo: u64,
    feature_mask_hi: u64,
) -> Result<FeatureSchema, IcxvError> {
    if payload.len() < 4 {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FEATURE_SCHEMA,
            reason: "payload shorter than 4 bytes".to_string(),
        });
    }
    let schema_ver = read_u16_le(payload, 0);
    let num_groups = read_u16_le(payload, 2) as usize;
    let expected_len = 4 + 8 * num_groups;
    if payload.len() != expected_len {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FEATURE_SCHEMA,
            reason: format!("payload len {} != expected {expected_len}", payload.len()),
        });
    }
    let mut entries = Vec::with_capacity(num_groups);
    for i in 0..num_groups {
        let base = 4 + 8 * i;
        let group_id = read_u16_le(payload, base);
        let offset = read_u16_le(payload, base + 2);
        let dim = read_u16_le(payload, base + 4);
        let flags = read_u16_le(payload, base + 6);
        entries.push(FeatureGroupEntry {
            group_id,
            offset,
            dim,
            flags,
        });
    }
    let schema = FeatureSchema {
        schema_ver,
        entries,
    };
    validate_feature_schema(&schema, feature_dim, feature_mask_lo, feature_mask_hi)?;
    Ok(schema)
}

fn encode_head_spec_tlv(spec: &HeadSpec) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4 + 16 * spec.entries.len());
    buf.extend_from_slice(&(spec.entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
    for e in &spec.entries {
        buf.extend_from_slice(&e.head_kind.to_u16().to_le_bytes());
        buf.extend_from_slice(&e.offset.to_le_bytes());
        buf.extend_from_slice(&e.dim.to_le_bytes());
        buf.push(e.transform.to_u8());
        buf.push(e.flags);
        buf.extend_from_slice(&e.range_min.to_le_bytes());
        buf.extend_from_slice(&e.range_max.to_le_bytes());
    }
    buf
}

fn validate_head_spec(spec: &HeadSpec, num_value_logits: u16) -> Result<(), IcxvError> {
    let mut used = vec![false; usize::from(num_value_logits)];
    for (i, e) in spec.entries.iter().enumerate() {
        let kind_raw = e.head_kind.to_u16();
        let is_unknown_kind = matches!(e.head_kind, HeadKind::Unknown(_));
        if is_unknown_kind && (e.flags & 1) != 0 {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_HEAD_SPEC,
                reason: format!("unknown REQUIRED head_kind {kind_raw} at entry {i}"),
            });
        }
        if spec.entries[..i]
            .iter()
            .any(|prev| prev.head_kind == e.head_kind)
        {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_HEAD_SPEC,
                reason: format!("duplicate head_kind {kind_raw} at entry {i}"),
            });
        }

        let end = u32::from(e.offset) + u32::from(e.dim);
        if e.dim == 0 || end > u32::from(num_value_logits) {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_HEAD_SPEC,
                reason: format!(
                    "head {i} range [{}..{end}) invalid for num_value_logits {num_value_logits}",
                    e.offset
                ),
            });
        }
        for slot in &mut used[usize::from(e.offset)..end as usize] {
            if *slot {
                return Err(IcxvError::MalformedTlv {
                    tag: TLV_TAG_HEAD_SPEC,
                    reason: format!(
                        "head {i} logit range [{}..{end}) overlaps another head",
                        e.offset
                    ),
                });
            }
            *slot = true;
        }

        if !e.range_min.is_finite() || !e.range_max.is_finite() {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_HEAD_SPEC,
                reason: format!("head {i} has non-finite range"),
            });
        }

        if !is_unknown_kind {
            match e.transform {
                HeadTransform::Unknown(v) => {
                    return Err(IcxvError::MalformedTlv {
                        tag: TLV_TAG_HEAD_SPEC,
                        reason: format!("unsupported head transform {v} for known head {i}"),
                    });
                }
                HeadTransform::Identity | HeadTransform::Sigmoid => {
                    if e.dim != 1 {
                        return Err(IcxvError::MalformedTlv {
                            tag: TLV_TAG_HEAD_SPEC,
                            reason: format!(
                                "scalar transform {:?} at head {i} requires dim == 1, got {}",
                                e.transform, e.dim
                            ),
                        });
                    }
                }
                HeadTransform::HLGaussUniform => {
                    if e.dim < 2 || e.range_max <= e.range_min {
                        return Err(IcxvError::MalformedTlv {
                            tag: TLV_TAG_HEAD_SPEC,
                            reason: format!(
                                "HLGaussUniform head {i} requires dim>=2 and range_max>range_min"
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

fn parse_head_spec_tlv(payload: &[u8], num_value_logits: u16) -> Result<HeadSpec, IcxvError> {
    if payload.len() < 4 {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_HEAD_SPEC,
            reason: "payload shorter than 4 bytes".to_string(),
        });
    }
    let num_heads = read_u16_le(payload, 0) as usize;
    let reserved = read_u16_le(payload, 2);
    if reserved != 0 {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_HEAD_SPEC,
            reason: format!("reserved must be 0, got {reserved}"),
        });
    }
    let expected_len = 4 + 16 * num_heads;
    if payload.len() != expected_len {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_HEAD_SPEC,
            reason: format!("payload len {} != expected {expected_len}", payload.len()),
        });
    }
    let mut entries = Vec::with_capacity(num_heads);
    for i in 0..num_heads {
        let base = 4 + 16 * i;
        let kind_raw = read_u16_le(payload, base);
        let head_kind = HeadKind::from_u16(kind_raw);
        let offset = read_u16_le(payload, base + 2);
        let dim = read_u16_le(payload, base + 4);
        let transform = HeadTransform::from_u8_lossy(payload[base + 6]);
        let flags = payload[base + 7];
        let range_min = read_f32_le(payload, base + 8);
        let range_max = read_f32_le(payload, base + 12);

        entries.push(HeadSpecEntry {
            head_kind,
            offset,
            dim,
            transform,
            flags,
            range_min,
            range_max,
        });
    }
    let spec = HeadSpec { entries };
    validate_head_spec(&spec, num_value_logits)?;
    Ok(spec)
}

fn encode_film_spec_tlv(spec: &FilmSpec) -> Vec<u8> {
    let mut buf = Vec::with_capacity(12 + 2 * spec.cond_indices.len());
    buf.extend_from_slice(&spec.cond_dim.to_le_bytes());
    buf.extend_from_slice(&spec.film_hidden.to_le_bytes());
    buf.extend_from_slice(&spec.apply_mask.to_le_bytes());
    buf.extend_from_slice(&spec.scale_bound.to_le_bytes());
    for &idx in &spec.cond_indices {
        buf.extend_from_slice(&idx.to_le_bytes());
    }
    buf
}

fn parse_film_spec_tlv(payload: &[u8], feature_dim: u16) -> Result<FilmSpec, IcxvError> {
    if payload.len() < 12 {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FILM_SPEC,
            reason: "payload shorter than 12 bytes".to_string(),
        });
    }
    let cond_dim = read_u16_le(payload, 0);
    let film_hidden = read_u16_le(payload, 2);
    let apply_mask = read_u32_le(payload, 4);
    let scale_bound = read_f32_le(payload, 8);

    if cond_dim == 0 || film_hidden == 0 {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FILM_SPEC,
            reason: "cond_dim and film_hidden must be > 0".to_string(),
        });
    }
    if usize::from(film_hidden) > ICXV_MAX_FILM_HIDDEN {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FILM_SPEC,
            reason: format!("film_hidden {film_hidden} exceeds max {ICXV_MAX_FILM_HIDDEN}"),
        });
    }
    if !scale_bound.is_finite() || scale_bound <= 0.0 {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FILM_SPEC,
            reason: format!("invalid scale_bound: {scale_bound}"),
        });
    }
    let expected_len = 12 + 2 * usize::from(cond_dim);
    if payload.len() != expected_len {
        return Err(IcxvError::MalformedTlv {
            tag: TLV_TAG_FILM_SPEC,
            reason: format!("payload len {} != expected {expected_len}", payload.len()),
        });
    }
    let mut cond_indices = Vec::with_capacity(usize::from(cond_dim));
    for i in 0..usize::from(cond_dim) {
        let idx = read_u16_le(payload, 12 + 2 * i);
        if idx >= feature_dim {
            return Err(IcxvError::MalformedTlv {
                tag: TLV_TAG_FILM_SPEC,
                reason: format!("cond_indices[{i}] = {idx} >= feature_dim {feature_dim}"),
            });
        }
        cond_indices.push(idx);
    }
    Ok(FilmSpec {
        cond_dim,
        film_hidden,
        apply_mask,
        scale_bound,
        cond_indices,
    })
}

struct TensorReader<'a> {
    buf: &'a [u8],
    pos: usize,
    dtype: WeightDtype,
}

impl<'a> TensorReader<'a> {
    fn new(buf: &'a [u8], dtype: WeightDtype) -> Self {
        Self { buf, pos: 0, dtype }
    }

    fn read_matrix(&mut self, out_dim: usize, in_dim: usize) -> Result<Vec<f32>, IcxvError> {
        let count = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| IcxvError::InvalidWeights("matrix element count overflow".into()))?;
        let elem_bytes = self
            .dtype
            .elem_bytes()
            .ok_or(IcxvError::UnsupportedWeightDtype(self.dtype as u8))?;
        let byte_len = count
            .checked_mul(elem_bytes)
            .ok_or_else(|| IcxvError::InvalidWeights("matrix byte length overflow".into()))?;
        let next_pos = self
            .pos
            .checked_add(byte_len)
            .ok_or_else(|| IcxvError::InvalidWeights("tensor cursor overflow".into()))?;
        if next_pos > self.buf.len() {
            return Err(IcxvError::TensorSizeMismatch {
                expected: next_pos,
                actual: self.buf.len(),
            });
        }
        let slice = &self.buf[self.pos..next_pos];
        self.pos = next_pos;
        let mut out = vec![0.0f32; count];
        match self.dtype {
            WeightDtype::Fp32 => decode_f32_le_slice(slice, &mut out),
            WeightDtype::Fp16 => decode_f16_le_slice(slice, &mut out),
            WeightDtype::W8A16Reserved => {
                return Err(IcxvError::UnsupportedWeightDtype(self.dtype as u8));
            }
        }
        Ok(out)
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, IcxvError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| IcxvError::InvalidWeights("vector byte length overflow".into()))?;
        let next_pos = self
            .pos
            .checked_add(byte_len)
            .ok_or_else(|| IcxvError::InvalidWeights("tensor cursor overflow".into()))?;
        if next_pos > self.buf.len() {
            return Err(IcxvError::TensorSizeMismatch {
                expected: next_pos,
                actual: self.buf.len(),
            });
        }
        let slice = &self.buf[self.pos..next_pos];
        self.pos = next_pos;
        let mut out = vec![0.0f32; count];
        decode_f32_le_slice(slice, &mut out);
        Ok(out)
    }

    fn read_linear(&mut self, out_dim: usize, in_dim: usize) -> Result<LinearParams, IcxvError> {
        let weight = self.read_matrix(out_dim, in_dim)?;
        let bias = self.read_f32_vec(out_dim)?;
        Ok(LinearParams {
            out_dim,
            in_dim,
            weight,
            bias,
        })
    }

    fn read_ln(&mut self, dim: usize) -> Result<LayerNormParams, IcxvError> {
        let gamma = self.read_f32_vec(dim)?;
        let beta = self.read_f32_vec(dim)?;
        Ok(LayerNormParams { gamma, beta })
    }
}

fn unpack_weights(
    buf: &[u8],
    header: &IcxvHeader,
    film_spec: Option<&FilmSpec>,
) -> Result<IcxvWeights, IcxvError> {
    let mut r = TensorReader::new(buf, header.weight_dtype);
    let d = usize::from(header.feature_dim);
    let h = usize::from(header.hidden_dim);
    let ff = usize::from(header.ff_dim);
    let b = usize::from(header.num_blocks);
    let a = usize::from(header.num_actions);
    let v = usize::from(header.num_value_logits);

    // (1) stem
    let stem = r.read_linear(h, d)?;

    // (2) optional FiLM
    let film = if header.has_film() {
        let fs = film_spec.ok_or(IcxvError::MissingRequiredTlv {
            tag: TLV_TAG_FILM_SPEC,
            name: "FILM_SPEC",
        })?;
        let n_film = fs.num_applied_layers(b)?;
        let fc1 = r.read_linear(usize::from(fs.film_hidden), usize::from(fs.cond_dim))?;
        let fc2 = r.read_linear(n_film * 2 * h, usize::from(fs.film_hidden))?;
        Some(FilmParams { fc1, fc2 })
    } else {
        None
    };

    // (3) B residual blocks
    let mut blocks = Vec::with_capacity(b);
    for _ in 0..b {
        let ln = r.read_ln(h)?;
        match header.backbone_id {
            BackboneId::PreLnSilu => {
                let fc1 = r.read_linear(h, h)?;
                let fc2 = r.read_linear(h, h)?;
                blocks.push(BlockParams::PreLnSilu { ln, fc1, fc2 });
            }
            BackboneId::PreLnSwiGlu => {
                let gate_up = r.read_linear(2 * ff, h)?;
                let down = r.read_linear(h, ff)?;
                blocks.push(BlockParams::PreLnSwiGlu { ln, gate_up, down });
            }
            BackboneId::HybridAfterstateNnue => {
                return Err(IcxvError::UnsupportedBackbone(header.backbone_id as u8));
            }
        }
    }

    // (4) head_ln
    let head_ln = r.read_ln(h)?;

    // (5) policy
    let policy = r.read_linear(a, h)?;

    // (6) value
    let value = r.read_linear(v, h)?;

    if r.pos != buf.len() {
        return Err(IcxvError::TensorSizeMismatch {
            expected: r.pos,
            actual: buf.len(),
        });
    }

    Ok(IcxvWeights {
        stem,
        film,
        blocks,
        head_ln,
        policy,
        value,
    })
}

fn write_matrix(out: &mut Vec<u8>, data: &[f32], dtype: WeightDtype) -> Result<(), IcxvError> {
    match dtype {
        WeightDtype::Fp32 => {
            for &x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        WeightDtype::Fp16 => {
            for &x in data {
                out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
        }
        WeightDtype::W8A16Reserved => {
            return Err(IcxvError::UnsupportedWeightDtype(dtype as u8));
        }
    }
    Ok(())
}

fn write_f32_vec(out: &mut Vec<u8>, data: &[f32]) {
    for &x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn write_linear(
    out: &mut Vec<u8>,
    layer: &LinearParams,
    dtype: WeightDtype,
) -> Result<(), IcxvError> {
    write_matrix(out, &layer.weight, dtype)?;
    write_f32_vec(out, &layer.bias);
    Ok(())
}

fn write_ln(out: &mut Vec<u8>, ln: &LayerNormParams) {
    write_f32_vec(out, &ln.gamma);
    write_f32_vec(out, &ln.beta);
}

fn pack_weights(
    out: &mut Vec<u8>,
    weights: &IcxvWeights,
    header: &IcxvHeader,
    _film_spec: Option<&FilmSpec>,
) -> Result<(), IcxvError> {
    let dtype = header.weight_dtype;

    // (1) stem
    write_linear(out, &weights.stem, dtype)?;

    // (2) optional FiLM
    if let Some(ref fp) = weights.film {
        write_linear(out, &fp.fc1, dtype)?;
        write_linear(out, &fp.fc2, dtype)?;
    }

    // (3) B residual blocks
    for blk in &weights.blocks {
        match blk {
            BlockParams::PreLnSilu { ln, fc1, fc2 } => {
                write_ln(out, ln);
                write_linear(out, fc1, dtype)?;
                write_linear(out, fc2, dtype)?;
            }
            BlockParams::PreLnSwiGlu { ln, gate_up, down } => {
                write_ln(out, ln);
                write_linear(out, gate_up, dtype)?;
                write_linear(out, down, dtype)?;
            }
        }
    }

    // (4) head_ln
    write_ln(out, &weights.head_ln);

    // (5) policy
    write_linear(out, &weights.policy, dtype)?;

    // (6) value
    write_linear(out, &weights.value, dtype)?;

    Ok(())
}

#[inline]
const fn align_up(val: usize, align: usize) -> usize {
    val.div_ceil(align) * align
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

// ============================================================================
// ICXV abi=2 Single-File Codec (Route 4 Hybrid `V_as + PiTiny`)
// ============================================================================

/// Default HybridMcts search hyperparameters embedded in `ICXV abi=2` `TLV_TAG_HYBRID_SPEC`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridSearchDefaults {
    pub c_puct: f32,
    pub fpu_reduction: f32,
    pub root_1ply_blend: f32,
    pub max_mix: f32,
    pub seconds_scale: f32,
    pub broken_penalty_seconds: f32,
}

impl Default for HybridSearchDefaults {
    fn default() -> Self {
        Self {
            c_puct: 1.05,
            fpu_reduction: 0.04,
            root_1ply_blend: 0.25,
            max_mix: 0.80,
            seconds_scale: 75.0,
            broken_penalty_seconds: 160.0,
        }
    }
}

/// Parsed `TLV_TAG_HYBRID_SPEC` (`0x0005`) payload for `ICXV abi=2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridSpecV2 {
    #[serde(default)]
    pub search_defaults: HybridSearchDefaults,
    #[serde(default)]
    pub value_feature_blocks: Vec<FeatureBlockDesc>,
    #[serde(default)]
    pub policy_feature_blocks: Vec<FeatureBlockDesc>,
}

/// Fixed 64-byte header for `ICXV abi=2` (Route 4 Hybrid `V_as + PiTiny`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IcxvHeaderV2 {
    pub abi_version: u16,
    pub header_size: u16,
    pub tlv_count: u16,
    pub flags: u16,
    pub weight_dtype: WeightDtype,
    pub backbone_id: BackboneId,
    pub v_activation: u8,
    pub pi_activation: u8,
    pub v_in_dim: u16,
    pub v_h1_dim: u16,
    pub v_h2_dim: u16,
    pub v_h3_dim: u16,
    pub pi_in_dim: u16,
    pub pi_h1_dim: u16,
    pub pi_h2_dim: u16,
    pub num_actions: u16,
    pub v_feature_version: u16,
    pub pi_feature_version: u16,
    pub tensor_offset: u64,
    pub tensor_bytes: u64,
}

impl IcxvHeaderV2 {
    #[inline]
    pub const fn has_policy(&self) -> bool {
        (self.flags & ICXV_V2_FLAG_HAS_POLICY) != 0
    }

    #[inline]
    pub const fn has_v_pairwise(&self) -> bool {
        (self.flags & ICXV_V2_FLAG_V_PAIRWISE) != 0
    }

    #[inline]
    pub const fn has_v_cond_dueling(&self) -> bool {
        (self.flags & ICXV_V2_FLAG_V_COND_DUELING) != 0
    }

    pub fn to_bytes(&self) -> [u8; ICXV_HEADER_SIZE] {
        let mut buf = [0u8; ICXV_HEADER_SIZE];
        buf[0..4].copy_from_slice(&ICXV_MAGIC);
        buf[4..6].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.header_size.to_le_bytes());
        buf[8..10].copy_from_slice(&self.tlv_count.to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12] = self.weight_dtype as u8;
        buf[13] = self.backbone_id as u8;
        buf[14] = self.v_activation;
        buf[15] = self.pi_activation;
        buf[16..18].copy_from_slice(&self.v_in_dim.to_le_bytes());
        buf[18..20].copy_from_slice(&self.v_h1_dim.to_le_bytes());
        buf[20..22].copy_from_slice(&self.v_h2_dim.to_le_bytes());
        buf[22..24].copy_from_slice(&self.v_h3_dim.to_le_bytes());
        buf[24..26].copy_from_slice(&self.pi_in_dim.to_le_bytes());
        buf[26..28].copy_from_slice(&self.pi_h1_dim.to_le_bytes());
        buf[28..30].copy_from_slice(&self.pi_h2_dim.to_le_bytes());
        buf[30..32].copy_from_slice(&self.num_actions.to_le_bytes());
        buf[32..34].copy_from_slice(&self.v_feature_version.to_le_bytes());
        buf[34..36].copy_from_slice(&self.pi_feature_version.to_le_bytes());
        // [36..48] reserved = 0
        buf[48..56].copy_from_slice(&self.tensor_offset.to_le_bytes());
        buf[56..64].copy_from_slice(&self.tensor_bytes.to_le_bytes());
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IcxvError> {
        if bytes.len() < ICXV_HEADER_SIZE {
            return Err(IcxvError::TooShort {
                actual: bytes.len(),
                minimum: ICXV_HEADER_SIZE,
            });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != ICXV_MAGIC {
            return Err(IcxvError::InvalidMagic(magic));
        }
        let abi_version = read_u16_le(bytes, 4);
        if abi_version != ICXV_ABI_VERSION_V2 {
            return Err(IcxvError::UnsupportedAbiVersion(abi_version));
        }
        let header_size = read_u16_le(bytes, 6);
        if usize::from(header_size) != ICXV_HEADER_SIZE {
            return Err(IcxvError::InvalidHeaderSize(header_size));
        }
        let tlv_count = read_u16_le(bytes, 8);
        let flags = read_u16_le(bytes, 10);
        if (flags & !ICXV_V2_KNOWN_HEADER_FLAGS) != 0 {
            return Err(IcxvError::InvalidHeader(format!(
                "unknown abi=2 header flags: {flags:#06x}"
            )));
        }
        let weight_dtype = WeightDtype::from_u8(bytes[12])?;
        if weight_dtype.elem_bytes().is_none() {
            return Err(IcxvError::UnsupportedWeightDtype(bytes[12]));
        }
        let backbone_id = BackboneId::from_u8(bytes[13])?;
        if backbone_id != BackboneId::HybridAfterstateNnue {
            return Err(IcxvError::UnsupportedBackbone(bytes[13]));
        }
        let v_activation = bytes[14];
        let pi_activation = bytes[15];
        if AfterstateActivation::from_id(u32::from(v_activation)).is_none() {
            return Err(IcxvError::InvalidHeader(format!(
                "unknown abi=2 v_activation: {v_activation}"
            )));
        }
        let v_in_dim = read_u16_le(bytes, 16);
        let v_h1_dim = read_u16_le(bytes, 18);
        let v_h2_dim = read_u16_le(bytes, 20);
        let v_h3_dim = read_u16_le(bytes, 22);
        let pi_in_dim = read_u16_le(bytes, 24);
        let pi_h1_dim = read_u16_le(bytes, 26);
        let pi_h2_dim = read_u16_le(bytes, 28);
        let num_actions = read_u16_le(bytes, 30);
        let v_feature_version = read_u16_le(bytes, 32);
        let pi_feature_version = read_u16_le(bytes, 34);
        if bytes[36..48].iter().any(|&b| b != 0) {
            return Err(IcxvError::InvalidHeader(
                "abi=2 reserved header bytes [36..48] must be 0".to_string(),
            ));
        }
        let tensor_offset = read_u64_le(bytes, 48);
        let tensor_bytes = read_u64_le(bytes, 56);

        let fv =
            AfterstateFeatureVersion::from_id(u32::from(v_feature_version)).ok_or_else(|| {
                IcxvError::InvalidHeader(format!(
                    "unknown abi=2 v_feature_version: {v_feature_version}"
                ))
            })?;
        if usize::from(v_in_dim) != fv.feature_dim()
            || usize::from(v_h1_dim) != NNUE_H1_DIM
            || usize::from(v_h3_dim) != NNUE_H3_DIM
            || !(16..=NNUE_MAX_H2_DIM).contains(&usize::from(v_h2_dim))
            || !usize::from(v_h2_dim).is_multiple_of(8)
        {
            return Err(IcxvError::InvalidHeader(format!(
                "invalid abi=2 V_as shape: {v_in_dim}->{v_h1_dim}->{v_h2_dim}->{v_h3_dim}"
            )));
        }
        let has_policy = (flags & ICXV_V2_FLAG_HAS_POLICY) != 0;
        if has_policy {
            if usize::from(pi_in_dim) != PI_TINY_IN_DIM
                || usize::from(pi_h1_dim) != PI_TINY_H1_DIM
                || usize::from(pi_h2_dim) != PI_TINY_H2_DIM
                || usize::from(num_actions) != PI_TINY_OUT_DIM
                || pi_activation != 2
                || pi_feature_version != 2
            {
                return Err(IcxvError::InvalidHeader(format!(
                    "invalid abi=2 PiTiny shape/spec: {pi_in_dim}->{pi_h1_dim}->{pi_h2_dim}->{num_actions} act={pi_activation} fv={pi_feature_version}"
                )));
            }
        } else if usize::from(num_actions) != PI_TINY_OUT_DIM {
            return Err(IcxvError::InvalidHeader(format!(
                "abi=2 num_actions must be {PI_TINY_OUT_DIM}, got {num_actions}"
            )));
        }

        Ok(Self {
            abi_version,
            header_size,
            tlv_count,
            flags,
            weight_dtype,
            backbone_id,
            v_activation,
            pi_activation,
            v_in_dim,
            v_h1_dim,
            v_h2_dim,
            v_h3_dim,
            pi_in_dim,
            pi_h1_dim,
            pi_h2_dim,
            num_actions,
            v_feature_version,
            pi_feature_version,
            tensor_offset,
            tensor_bytes,
        })
    }
}

/// Exact expected tensor payload byte count for an `ICXV abi=2` header (2D matrices in
/// `weight_dtype`, 1D biases always in FP32 LE).
pub fn expected_tensor_bytes_v2(hdr: &IcxvHeaderV2) -> Result<usize, IcxvError> {
    let eb = hdr
        .weight_dtype
        .elem_bytes()
        .ok_or(IcxvError::UnsupportedWeightDtype(hdr.weight_dtype as u8))?;
    let v_in = usize::from(hdr.v_in_dim);
    let v_h1 = usize::from(hdr.v_h1_dim);
    let v_w2_in = if hdr.has_v_pairwise() { v_h1 / 2 } else { v_h1 };
    let v_h2 = usize::from(hdr.v_h2_dim);
    let v_h3 = usize::from(hdr.v_h3_dim);
    let v_duel_mat = if hdr.has_v_cond_dueling() {
        v_h3 * NNUE_COND_DUEL_DIM
    } else {
        0
    };
    let v_duel_bias = if hdr.has_v_cond_dueling() {
        NNUE_COND_DUEL_DIM
    } else {
        0
    };
    let v_mat = v_in * v_h1 + v_w2_in * v_h2 + v_h2 * v_h3 + v_h3 * NNUE_OUT_DIM + v_duel_mat;
    let v_bias = v_h1 + v_h2 + v_h3 + NNUE_OUT_DIM + v_duel_bias;
    let mut total = v_mat * eb + v_bias * 4;
    if hdr.has_policy() {
        let p_in = usize::from(hdr.pi_in_dim);
        let p_h1 = usize::from(hdr.pi_h1_dim);
        let p_h2 = usize::from(hdr.pi_h2_dim);
        let p_out = usize::from(hdr.num_actions);
        let p_mat = p_in * p_h1 + p_h1 * p_h2 + p_h2 * p_out;
        let p_bias = p_h1 + p_h2 + p_out;
        total += p_mat * eb + p_bias * 4;
    }
    Ok(total)
}

/// Full decoded `ICXV abi=2` checkpoint bundling Route 4 `V_as` + optional `PiTiny` in FP32 RAM.
#[derive(Debug, Clone)]
pub struct IcxvCheckpointV2 {
    pub header: IcxvHeaderV2,
    pub action_table: Vec<String>,
    pub hybrid_spec: HybridSpecV2,
    pub metadata_json: Option<String>,
    pub value_model: AfterstateNnue,
    pub policy_model: Option<PiTiny>,
    pub fnv1a_64: u64,
    pub sha256: [u8; 32],
}

fn write_matrix_v2(out: &mut Vec<u8>, data: &[f32], dtype: WeightDtype) -> Result<(), IcxvError> {
    match dtype {
        WeightDtype::Fp32 => {
            for &v in data {
                if !v.is_finite() {
                    return Err(IcxvError::InvalidWeights(
                        "non-finite f32 weight in ICXV abi=2 matrix".to_string(),
                    ));
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        WeightDtype::Fp16 => {
            for &v in data {
                if !v.is_finite() {
                    return Err(IcxvError::InvalidWeights(
                        "non-finite f32 weight in ICXV abi=2 FP16 matrix".to_string(),
                    ));
                }
                let h = f32_to_f16(v);
                if (h & 0x7C00) == 0x7C00 {
                    return Err(IcxvError::InvalidWeights(format!(
                        "weight {v} overflows IEEE-754 binary16 range"
                    )));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
        }
        WeightDtype::W8A16Reserved => {
            return Err(IcxvError::UnsupportedWeightDtype(dtype as u8));
        }
    }
    Ok(())
}

fn write_f32_vec_v2(out: &mut Vec<u8>, data: &[f32]) -> Result<(), IcxvError> {
    for &v in data {
        if !v.is_finite() {
            return Err(IcxvError::InvalidWeights(
                "non-finite f32 bias in ICXV abi=2".to_string(),
            ));
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

fn read_matrix_v2(
    src: &[u8],
    cursor: &mut usize,
    count: usize,
    dtype: WeightDtype,
) -> Result<Vec<f32>, IcxvError> {
    let eb = dtype
        .elem_bytes()
        .ok_or(IcxvError::UnsupportedWeightDtype(dtype as u8))?;
    let nbytes = count * eb;
    let slice = src
        .get(*cursor..*cursor + nbytes)
        .ok_or_else(|| IcxvError::InvalidWeights("truncated ICXV abi=2 matrix".to_string()))?;
    *cursor += nbytes;
    let mut dst = vec![0.0f32; count];
    match dtype {
        WeightDtype::Fp32 => decode_f32_le_slice(slice, &mut dst),
        WeightDtype::Fp16 => decode_f16_le_slice(slice, &mut dst),
        WeightDtype::W8A16Reserved => unreachable!(),
    }
    if dst.iter().any(|v| !v.is_finite()) {
        return Err(IcxvError::InvalidWeights(
            "non-finite decoded weight in ICXV abi=2 matrix".to_string(),
        ));
    }
    Ok(dst)
}

fn read_f32_vec_v2(src: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f32>, IcxvError> {
    read_matrix_v2(src, cursor, count, WeightDtype::Fp32)
}

impl IcxvCheckpointV2 {
    /// Construct a single-file `ICXV abi=2` checkpoint from `(V_as, optional PiTiny)`,
    /// preserving named `feature_blocks` for both networks inside `TLV_TAG_HYBRID_SPEC`.
    pub fn from_models(
        value: &AfterstateNnue,
        policy: Option<&PiTiny>,
        weight_dtype: WeightDtype,
        search_defaults: HybridSearchDefaults,
        metadata_json: Option<String>,
    ) -> Result<Self, IcxvError> {
        if weight_dtype.elem_bytes().is_none() {
            return Err(IcxvError::UnsupportedWeightDtype(weight_dtype as u8));
        }
        let has_policy = policy.is_some();
        let mut flags = if has_policy {
            ICXV_V2_FLAG_HAS_POLICY
        } else {
            0
        };
        if value.pairwise {
            flags |= ICXV_V2_FLAG_V_PAIRWISE;
        }
        if value.has_condition_dueling {
            flags |= ICXV_V2_FLAG_V_COND_DUELING;
        }
        let header = IcxvHeaderV2 {
            abi_version: ICXV_ABI_VERSION_V2,
            header_size: ICXV_HEADER_SIZE as u16,
            tlv_count: 0,
            flags,
            weight_dtype,
            backbone_id: BackboneId::HybridAfterstateNnue,
            v_activation: value.activation.id() as u8,
            pi_activation: if has_policy { 2 } else { 0 },
            v_in_dim: value.in_dim as u16,
            v_h1_dim: NNUE_H1_DIM as u16,
            v_h2_dim: value.h2_dim as u16,
            v_h3_dim: NNUE_H3_DIM as u16,
            pi_in_dim: if has_policy { PI_TINY_IN_DIM as u16 } else { 0 },
            pi_h1_dim: if has_policy { PI_TINY_H1_DIM as u16 } else { 0 },
            pi_h2_dim: if has_policy { PI_TINY_H2_DIM as u16 } else { 0 },
            num_actions: PI_TINY_OUT_DIM as u16,
            v_feature_version: value.feature_version.id() as u16,
            pi_feature_version: if has_policy { 2 } else { 0 },
            tensor_offset: 0,
            tensor_bytes: 0,
        };
        let hybrid_spec = HybridSpecV2 {
            search_defaults,
            value_feature_blocks: value.effective_feature_blocks(),
            policy_feature_blocks: policy
                .map(PiTiny::effective_feature_blocks)
                .unwrap_or_default(),
        };
        Ok(Self {
            header,
            action_table: canonical_action_table_v1(),
            hybrid_spec,
            metadata_json,
            value_model: value.clone(),
            policy_model: policy.cloned(),
            fnv1a_64: 0,
            sha256: [0u8; 32],
        })
    }

    /// Serialize to canonical `ICXV abi=2` binary bytes with 40B dual FNV-1a-64 + SHA-256 trailer.
    pub fn to_bytes(&self) -> Result<Vec<u8>, IcxvError> {
        let hybrid_spec_bytes =
            serde_json::to_vec(&self.hybrid_spec).map_err(|e| IcxvError::MalformedTlv {
                tag: TLV_TAG_HYBRID_SPEC,
                reason: format!("serialize HYBRID_SPEC JSON: {e}"),
            })?;

        let mut tlvs = vec![
            RawTlv {
                tag: TLV_TAG_ACTION_TABLE,
                flags: TLV_FLAG_REQUIRED,
                payload: encode_action_table_tlv(&self.action_table),
            },
            RawTlv {
                tag: TLV_TAG_HYBRID_SPEC,
                flags: TLV_FLAG_REQUIRED,
                payload: hybrid_spec_bytes,
            },
        ];
        if let Some(ref meta) = self.metadata_json {
            tlvs.push(RawTlv {
                tag: TLV_TAG_METADATA_JSON,
                flags: 0,
                payload: meta.as_bytes().to_vec(),
            });
        }

        let mut tlv_stream = Vec::new();
        for tlv in &tlvs {
            tlv_stream.extend_from_slice(&tlv.tag.to_le_bytes());
            tlv_stream.extend_from_slice(&tlv.flags.to_le_bytes());
            tlv_stream.extend_from_slice(&(tlv.payload.len() as u32).to_le_bytes());
            tlv_stream.extend_from_slice(&tlv.payload);
            let pad = align_up(tlv.payload.len(), 4) - tlv.payload.len();
            tlv_stream.resize(tlv_stream.len() + pad, 0);
        }

        let tensor_offset = align_up(ICXV_HEADER_SIZE + tlv_stream.len(), 16);
        let tensor_pad = tensor_offset - (ICXV_HEADER_SIZE + tlv_stream.len());
        let tensor_bytes = expected_tensor_bytes_v2(&self.header)?;

        let mut hdr = self.header;
        hdr.abi_version = ICXV_ABI_VERSION_V2;
        hdr.header_size = ICXV_HEADER_SIZE as u16;
        hdr.tlv_count = tlvs.len() as u16;
        hdr.tensor_offset = tensor_offset as u64;
        hdr.tensor_bytes = tensor_bytes as u64;

        let mut out = Vec::with_capacity(tensor_offset + tensor_bytes + ICXV_TRAILER_SIZE);
        out.extend_from_slice(&hdr.to_bytes());
        out.extend_from_slice(&tlv_stream);
        out.resize(out.len() + tensor_pad, 0);
        debug_assert_eq!(out.len(), tensor_offset);

        // Pack V_as: 2D matrices in weight_dtype, 1D biases in FP32
        write_matrix_v2(&mut out, &self.value_model.w1, hdr.weight_dtype)?;
        write_matrix_v2(&mut out, &self.value_model.w2, hdr.weight_dtype)?;
        write_matrix_v2(&mut out, &self.value_model.w3, hdr.weight_dtype)?;
        write_matrix_v2(&mut out, &self.value_model.w4, hdr.weight_dtype)?;
        if hdr.has_v_cond_dueling() {
            write_matrix_v2(&mut out, &self.value_model.w_dv, hdr.weight_dtype)?;
        }
        write_f32_vec_v2(&mut out, &self.value_model.b1)?;
        write_f32_vec_v2(&mut out, &self.value_model.b2)?;
        write_f32_vec_v2(&mut out, &self.value_model.b3)?;
        write_f32_vec_v2(&mut out, &self.value_model.b4)?;
        if hdr.has_v_cond_dueling() {
            write_f32_vec_v2(&mut out, &self.value_model.b_dv)?;
        }

        // Pack PiTiny (when HAS_POLICY is set): 2D matrices in weight_dtype, 1D biases in FP32
        if hdr.has_policy() {
            let pi = self.policy_model.as_ref().ok_or_else(|| {
                IcxvError::InvalidWeights(
                    "HAS_POLICY header flag set but policy_model is None".to_string(),
                )
            })?;
            write_matrix_v2(&mut out, &pi.w1, hdr.weight_dtype)?;
            write_matrix_v2(&mut out, &pi.w2, hdr.weight_dtype)?;
            write_matrix_v2(&mut out, &pi.w3, hdr.weight_dtype)?;
            write_f32_vec_v2(&mut out, &pi.b1)?;
            write_f32_vec_v2(&mut out, &pi.b2)?;
            write_f32_vec_v2(&mut out, &pi.b3)?;
        }
        debug_assert_eq!(out.len(), tensor_offset + tensor_bytes);

        let fnv = fnv1a_64(&out);
        let sha: [u8; 32] = Sha256::digest(&out).into();
        out.extend_from_slice(&fnv.to_le_bytes());
        out.extend_from_slice(&sha);
        Ok(out)
    }

    /// Parse, verify FNV-1a-64 + SHA-256 checksums, and unpack an `ICXV abi=2` binary buffer
    /// into pure FP32 L2-resident `AfterstateNnue` (+ optional `PiTiny`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IcxvError> {
        let min_len = ICXV_HEADER_SIZE + ICXV_TRAILER_SIZE;
        if bytes.len() < min_len {
            return Err(IcxvError::TooShort {
                actual: bytes.len(),
                minimum: min_len,
            });
        }
        let header = IcxvHeaderV2::from_bytes(bytes)?;
        let tensor_offset = header.tensor_offset as usize;
        let tensor_bytes = header.tensor_bytes as usize;
        let end = tensor_offset
            .checked_add(tensor_bytes)
            .ok_or(IcxvError::LengthMismatch {
                tensor_offset: header.tensor_offset,
                tensor_bytes: header.tensor_bytes,
                file_len: bytes.len(),
            })?;
        let expected_total =
            end.checked_add(ICXV_TRAILER_SIZE)
                .ok_or(IcxvError::LengthMismatch {
                    tensor_offset: header.tensor_offset,
                    tensor_bytes: header.tensor_bytes,
                    file_len: bytes.len(),
                })?;
        if expected_total != bytes.len()
            || tensor_offset < ICXV_HEADER_SIZE
            || !tensor_offset.is_multiple_of(16)
        {
            return Err(IcxvError::LengthMismatch {
                tensor_offset: header.tensor_offset,
                tensor_bytes: header.tensor_bytes,
                file_len: bytes.len(),
            });
        }

        let expected_fnv = read_u64_le(bytes, end);
        let actual_fnv = fnv1a_64(&bytes[..end]);
        if actual_fnv != expected_fnv {
            return Err(IcxvError::Fnv1aMismatch {
                expected: expected_fnv,
                actual: actual_fnv,
            });
        }
        let expected_sha = &bytes[end + 8..end + ICXV_TRAILER_SIZE];
        let actual_sha: [u8; 32] = Sha256::digest(&bytes[..end]).into();
        if actual_sha.as_slice() != expected_sha {
            return Err(IcxvError::Sha256Mismatch);
        }

        let mut pos = ICXV_HEADER_SIZE;
        let mut action_table: Option<Vec<String>> = None;
        let mut hybrid_spec: Option<HybridSpecV2> = None;
        let mut metadata_json: Option<String> = None;

        for _ in 0..header.tlv_count {
            if pos + 8 > tensor_offset {
                return Err(IcxvError::MalformedTlv {
                    tag: 0,
                    reason: "TLV header extends past tensor_offset".to_string(),
                });
            }
            let tag = read_u16_le(bytes, pos);
            let tlv_flags = read_u16_le(bytes, pos + 2);
            let len = read_u32_le(bytes, pos + 4) as usize;
            pos += 8;
            let padded_len = align_up(len, 4);
            if pos + padded_len > tensor_offset {
                return Err(IcxvError::MalformedTlv {
                    tag,
                    reason: "TLV payload extends past tensor_offset".to_string(),
                });
            }
            let payload = &bytes[pos..pos + len];
            let pad_slice = &bytes[pos + len..pos + padded_len];
            if pad_slice.iter().any(|&b| b != 0) {
                return Err(IcxvError::MalformedTlv {
                    tag,
                    reason: "non-zero TLV 4-byte alignment padding".to_string(),
                });
            }
            pos += padded_len;

            match tag {
                TLV_TAG_ACTION_TABLE => {
                    action_table = Some(parse_action_table_tlv(payload, header.num_actions)?);
                }
                TLV_TAG_HYBRID_SPEC => {
                    let parsed: HybridSpecV2 =
                        serde_json::from_slice(payload).map_err(|e| IcxvError::MalformedTlv {
                            tag,
                            reason: format!("parse HYBRID_SPEC JSON: {e}"),
                        })?;
                    hybrid_spec = Some(parsed);
                }
                TLV_TAG_METADATA_JSON => {
                    let s = std::str::from_utf8(payload).map_err(|e| IcxvError::MalformedTlv {
                        tag,
                        reason: format!("invalid UTF-8 in METADATA_JSON: {e}"),
                    })?;
                    metadata_json = Some(s.to_string());
                }
                _ => {
                    if (tlv_flags & TLV_FLAG_REQUIRED) != 0 {
                        return Err(IcxvError::UnknownRequiredTlv {
                            tag,
                            flags: tlv_flags,
                        });
                    }
                }
            }
        }

        let expected_tensor_offset = align_up(pos, 16);
        if expected_tensor_offset != tensor_offset
            || bytes[pos..tensor_offset].iter().any(|&b| b != 0)
        {
            return Err(IcxvError::MalformedTlv {
                tag: 0,
                reason: "invalid alignment padding before tensor_offset".to_string(),
            });
        }

        let action_table = action_table.ok_or(IcxvError::MissingRequiredTlv {
            tag: TLV_TAG_ACTION_TABLE,
            name: "ACTION_TABLE",
        })?;
        let mut hybrid_spec = hybrid_spec.ok_or(IcxvError::MissingRequiredTlv {
            tag: TLV_TAG_HYBRID_SPEC,
            name: "HYBRID_SPEC",
        })?;

        let exp_bytes = expected_tensor_bytes_v2(&header)?;
        if exp_bytes != tensor_bytes {
            return Err(IcxvError::TensorSizeMismatch {
                expected: exp_bytes,
                actual: tensor_bytes,
            });
        }

        let v_fv = AfterstateFeatureVersion::from_id(u32::from(header.v_feature_version))
            .ok_or_else(|| IcxvError::InvalidHeader("bad v_feature_version".to_string()))?;
        let v_act = AfterstateActivation::from_id(u32::from(header.v_activation))
            .ok_or_else(|| IcxvError::InvalidHeader("bad v_activation".to_string()))?;
        let v_in = usize::from(header.v_in_dim);
        let v_h2 = usize::from(header.v_h2_dim);

        if hybrid_spec.value_feature_blocks.is_empty() {
            hybrid_spec.value_feature_blocks = afterstate_feature_blocks(v_fv);
        }

        let tensor_slice = &bytes[tensor_offset..end];
        let mut cursor = 0usize;

        let v_pairwise = header.has_v_pairwise();
        let v_cond_duel = header.has_v_cond_dueling();
        let v_w2_in = if v_pairwise {
            NNUE_PAIRWISE_DIM
        } else {
            NNUE_H1_DIM
        };

        let w1 = read_matrix_v2(
            tensor_slice,
            &mut cursor,
            v_in * NNUE_H1_DIM,
            header.weight_dtype,
        )?;
        let w2 = read_matrix_v2(
            tensor_slice,
            &mut cursor,
            v_w2_in * v_h2,
            header.weight_dtype,
        )?;
        let w3 = read_matrix_v2(
            tensor_slice,
            &mut cursor,
            v_h2 * NNUE_H3_DIM,
            header.weight_dtype,
        )?;
        let w4_vec = read_matrix_v2(
            tensor_slice,
            &mut cursor,
            NNUE_H3_DIM * NNUE_OUT_DIM,
            header.weight_dtype,
        )?;
        let mut w_dv = [0.0f32; NNUE_H3_DIM * NNUE_COND_DUEL_DIM];
        if v_cond_duel {
            let w_dv_vec = read_matrix_v2(
                tensor_slice,
                &mut cursor,
                NNUE_H3_DIM * NNUE_COND_DUEL_DIM,
                header.weight_dtype,
            )?;
            w_dv.copy_from_slice(&w_dv_vec);
        }
        let b1_vec = read_f32_vec_v2(tensor_slice, &mut cursor, NNUE_H1_DIM)?;
        let b2 = read_f32_vec_v2(tensor_slice, &mut cursor, v_h2)?;
        let b3_vec = read_f32_vec_v2(tensor_slice, &mut cursor, NNUE_H3_DIM)?;
        let b4_vec = read_f32_vec_v2(tensor_slice, &mut cursor, NNUE_OUT_DIM)?;
        let mut b_dv = [0.0f32; NNUE_COND_DUEL_DIM];
        if v_cond_duel {
            let b_dv_vec = read_f32_vec_v2(tensor_slice, &mut cursor, NNUE_COND_DUEL_DIM)?;
            b_dv.copy_from_slice(&b_dv_vec);
        }

        let mut b1 = [0.0f32; NNUE_H1_DIM];
        b1.copy_from_slice(&b1_vec);
        let mut b3 = [0.0f32; NNUE_H3_DIM];
        b3.copy_from_slice(&b3_vec);
        let mut w4 = [0.0f32; NNUE_H3_DIM * NNUE_OUT_DIM];
        w4.copy_from_slice(&w4_vec);
        let mut b4 = [0.0f32; NNUE_OUT_DIM];
        b4.copy_from_slice(&b4_vec);

        let value_model = AfterstateNnue {
            feature_version: v_fv,
            in_dim: v_in,
            h2_dim: v_h2,
            activation: v_act,
            pairwise: v_pairwise,
            has_condition_dueling: v_cond_duel,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            w4,
            b4,
            w_dv,
            b_dv,
            metadata: Axv2Metadata {
                activation: v_act.name().to_string(),
                feature_dim: v_in,
                feature_version: v_fv.name().to_string(),
                h2_dim: v_h2,
                pairwise: v_pairwise,
                has_condition_dueling: v_cond_duel,
                feature_blocks: hybrid_spec.value_feature_blocks.clone(),
                note: "loaded from ICXV abi=2".to_string(),
                ..Axv2Metadata::default()
            },
        };

        let policy_model = if header.has_policy() {
            if hybrid_spec.policy_feature_blocks.is_empty() {
                hybrid_spec.policy_feature_blocks = features_v2_blocks();
            }
            let pw1 = read_matrix_v2(
                tensor_slice,
                &mut cursor,
                PI_TINY_IN_DIM * PI_TINY_H1_DIM,
                header.weight_dtype,
            )?;
            let pw2 = read_matrix_v2(
                tensor_slice,
                &mut cursor,
                PI_TINY_H1_DIM * PI_TINY_H2_DIM,
                header.weight_dtype,
            )?;
            let pw3 = read_matrix_v2(
                tensor_slice,
                &mut cursor,
                PI_TINY_H2_DIM * PI_TINY_OUT_DIM,
                header.weight_dtype,
            )?;
            let pb1_vec = read_f32_vec_v2(tensor_slice, &mut cursor, PI_TINY_H1_DIM)?;
            let pb2_vec = read_f32_vec_v2(tensor_slice, &mut cursor, PI_TINY_H2_DIM)?;
            let pb3_vec = read_f32_vec_v2(tensor_slice, &mut cursor, PI_TINY_OUT_DIM)?;

            let mut pb1 = [0.0f32; PI_TINY_H1_DIM];
            pb1.copy_from_slice(&pb1_vec);
            let mut pb2 = [0.0f32; PI_TINY_H2_DIM];
            pb2.copy_from_slice(&pb2_vec);
            let mut pb3 = [0.0f32; PI_TINY_OUT_DIM];
            pb3.copy_from_slice(&pb3_vec);

            Some(PiTiny {
                w1: pw1,
                b1: pb1,
                w2: pw2,
                b2: pb2,
                w3: pw3,
                b3: pb3,
                metadata: Pxv2Metadata {
                    activation: "leaky-relu".to_string(),
                    feature_dim: PI_TINY_IN_DIM,
                    feature_version: "features_v2".to_string(),
                    feature_blocks: hybrid_spec.policy_feature_blocks.clone(),
                    note: "loaded from ICXV abi=2".to_string(),
                    ..Pxv2Metadata::default()
                },
            })
        } else {
            None
        };
        debug_assert_eq!(cursor, tensor_slice.len());

        Ok(Self {
            header,
            action_table,
            hybrid_spec,
            metadata_json,
            value_model,
            policy_model,
            fnv1a_64: actual_fnv,
            sha256: actual_sha,
        })
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        let bytes = self.to_bytes().map_err(|e| e.to_string())?;
        let mut f =
            fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| e.to_string())
    }
}

/// Unified auto-dispatching ICXV checkpoint loader supporting both `abi=1` and `abi=2`.
#[derive(Debug, Clone)]
pub enum AnyIcxvCheckpoint {
    V1(Box<IcxvCheckpoint>),
    V2(Box<IcxvCheckpointV2>),
}

impl AnyIcxvCheckpoint {
    /// Peek the `abi_version` field from a raw `ICXV` byte buffer without unpacking tensors.
    pub fn peek_abi_version(bytes: &[u8]) -> Result<u16, IcxvError> {
        if bytes.len() < 6 {
            return Err(IcxvError::TooShort {
                actual: bytes.len(),
                minimum: 6,
            });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != ICXV_MAGIC {
            return Err(IcxvError::InvalidMagic(magic));
        }
        Ok(read_u16_le(bytes, 4))
    }

    /// Parse any supported `ICXV` checkpoint (`abi=1` or `abi=2`) automatically.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IcxvError> {
        match Self::peek_abi_version(bytes)? {
            ICXV_ABI_VERSION_V1 => Ok(Self::V1(Box::new(IcxvCheckpoint::from_bytes(bytes)?))),
            ICXV_ABI_VERSION_V2 => Ok(Self::V2(Box::new(IcxvCheckpointV2::from_bytes(bytes)?))),
            other => Err(IcxvError::UnsupportedAbiVersion(other)),
        }
    }
}

#[cfg(test)]
mod icxv_v2_tests {
    use super::*;
    use crate::afterstate_v2::{AfterstateV2, NextOrbMode};
    use crate::features_v2::StaticFeatureContextV2;
    use crate::features_v2_afterstate::{
        AfterstateStaticContext, encode_afterstate_dynamic_versioned,
    };
    use crate::nnue_v2::NNUE_H2_DIM_V21;
    use craft_sim::{CrafterProfile, ExpertState, damaged_waterway_component_preset};

    #[test]
    fn icxv_abi2_fp16_roundtrip_size_precision_feature_blocks_and_auto_dispatch() {
        let mut v_orig = AfterstateNnue::new_random_with_config(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            202_701,
        );
        for (i, w) in v_orig.w_dv.iter_mut().enumerate() {
            *w = ((i % 9) as f32 - 4.0) * 0.02;
        }
        for (k, b) in v_orig.b_dv.iter_mut().enumerate() {
            *b = (k as f32 - 5.0) * 0.015;
        }
        let pi_orig = PiTiny::new_random(202_702);
        let ckpt = IcxvCheckpointV2::from_models(
            &v_orig,
            Some(&pi_orig),
            WeightDtype::Fp16,
            HybridSearchDefaults::default(),
            Some(r#"{"tag":"model-v2-arch-test"}"#.to_string()),
        )
        .expect("build abi=2 ckpt");

        let bytes = ckpt.to_bytes().expect("encode abi=2 fp16");
        // Verify compact ~250 KiB single-file footprint on disk (< 265 KiB) & < 505 KiB FP32 RAM
        assert!(
            bytes.len() > 245 * 1024 && bytes.len() < 265 * 1024,
            "expected ~250 KiB FP16 ICXV abi=2 file, got {} bytes",
            bytes.len()
        );
        assert!(
            v_orig.instance_fp32_weight_bytes() + PiTiny::fp32_weight_bytes() <= 505 * 1024,
            "combined FP32 RAM must stay <= 505 KiB (< 512 KiB L2)"
        );

        // Auto-dispatch recognizes abi=2 and restores exact arch flags + feature_blocks + biases
        let AnyIcxvCheckpoint::V2(loaded) =
            AnyIcxvCheckpoint::from_bytes(&bytes).expect("auto-dispatch abi=2")
        else {
            panic!("expected AnyIcxvCheckpoint::V2");
        };
        assert_eq!(loaded.header.abi_version, ICXV_ABI_VERSION_V2);
        assert!(loaded.header.has_v_pairwise());
        assert!(loaded.header.has_v_cond_dueling());
        assert!(loaded.value_model.pairwise);
        assert!(loaded.value_model.has_condition_dueling);
        assert_eq!(
            loaded.value_model.metadata.feature_blocks,
            v_orig.metadata.feature_blocks
        );
        let pi_loaded = loaded.policy_model.as_ref().expect("policy present");
        assert_eq!(
            pi_loaded.metadata.feature_blocks,
            pi_orig.metadata.feature_blocks
        );
        assert_eq!(loaded.value_model.b4, v_orig.b4);
        assert_eq!(loaded.value_model.b_dv, v_orig.b_dv);
        assert_eq!(pi_loaded.b3, pi_orig.b3);

        // FP16 precision drift check on main V_as + Condition-Dueling head + 272d PiTiny
        let spec = damaged_waterway_component_preset(&CrafterProfile::default());
        let st = ExpertState::initial(&spec);
        let v_ctx = AfterstateStaticContext::new(
            &spec,
            spec.effective_quality_tiers(),
            spec.effective_utility_weights(),
            0.5,
            false,
        );
        let af = AfterstateV2 {
            state: st,
            next_orb_mode: NextOrbMode::FreshStatic,
        };
        let dyn_f = encode_afterstate_dynamic_versioned(
            AfterstateFeatureVersion::V2_1,
            &af,
            &spec,
            &v_ctx,
            None,
            85,
        );
        let v_out_orig = v_orig.eval_sparse_with_dueling(&v_orig.prepare_static(&v_ctx), &dyn_f);
        let v_out_fp16 = loaded
            .value_model
            .eval_sparse_with_dueling(&loaded.value_model.prepare_static(&v_ctx), &dyn_f);
        assert!(
            (v_out_orig.value.v_craft - v_out_fp16.value.v_craft).abs() < 1e-3,
            "FP16 V_as v_craft drift too large: {} vs {}",
            v_out_orig.value.v_craft,
            v_out_fp16.value.v_craft
        );
        let max_duel_diff = v_out_orig
            .d_raw
            .iter()
            .zip(v_out_fp16.d_raw.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_duel_diff < 2e-3,
            "FP16 V_as Condition-Dueling max drift too large: {max_duel_diff}"
        );

        let pi_ctx = StaticFeatureContextV2::from_spec(&spec, 0.5, false);
        let dyn_pi = pi_ctx.encode_state_dynamic_sparse(&st, None);
        let l_orig = pi_orig.eval_sparse_logits(&pi_orig.prepare_static(&pi_ctx), &dyn_pi);
        let l_fp16 = pi_loaded.eval_sparse_logits(&pi_loaded.prepare_static(&pi_ctx), &dyn_pi);
        let max_logit_diff = l_orig
            .iter()
            .zip(l_fp16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_logit_diff < 5e-3,
            "FP16 PiTiny max logit drift too large: {max_logit_diff}"
        );

        // Corrupt 1 byte in payload -> checksum must reject
        let mut bad = bytes.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0x5A;
        assert!(AnyIcxvCheckpoint::from_bytes(&bad).is_err());
    }
}
