#!/usr/bin/env python3
"""Validate ICXV weights & 1:1 symmetric manifest.json (model-* tags), stage dist/, and preview TOS/deploy plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import struct
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

MANIFEST_SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 256 * 1024
ICXV_MAGIC = b"ICXV"
ICXV_HEADER_SIZE = 64
ICXV_TRAILER_SIZE = 40
ICXV_MAX_ABI = 2
CANONICAL_FORMAT = "icxv"
PUBLISHED_EXT = ".icxv"
DEFAULT_DEPLOY_HOST = "deploy@icexiv.top"
DEFAULT_TOS_BUCKET = "icexiv"
DEFAULT_TOS_ENDPOINT = "https://tos-s3-cn-beijing.volces.com"
DEFAULT_REPO_NAME = "icexiv-craft"
DEFAULT_MANIFEST_NAME = "icexiv-craft-rl"
MODEL_RELEASE_TAG_PREFIX = "model-"

ICXV_FLAG_HAS_FILM = 0x0001
ICXV_FLAG_HAS_HEAD_ACT = 0x0002
ICXV_KNOWN_HEADER_FLAGS = ICXV_FLAG_HAS_FILM | ICXV_FLAG_HAS_HEAD_ACT

ICXV_V2_FLAG_HAS_POLICY = 0x0001
ICXV_V2_FLAG_V_PAIRWISE = 0x0002
ICXV_V2_FLAG_V_COND_DUELING = 0x0004
ICXV_V2_KNOWN_HEADER_FLAGS = (
    ICXV_V2_FLAG_HAS_POLICY | ICXV_V2_FLAG_V_PAIRWISE | ICXV_V2_FLAG_V_COND_DUELING
)

TLV_FLAG_REQUIRED = 0x0001
TLV_TAG_ACTION_TABLE = 0x0001
TLV_TAG_FEATURE_SCHEMA = 0x0002
TLV_TAG_HEAD_SPEC = 0x0003
TLV_TAG_FILM_SPEC = 0x0004
TLV_TAG_HYBRID_SPEC = 0x0005
TLV_TAG_METADATA_JSON = 0x0010

WEIGHT_DTYPE_FP32 = 0
WEIGHT_DTYPE_FP16 = 1
WEIGHT_DTYPE_ELEM_BYTES = {
    WEIGHT_DTYPE_FP32: 4,
    WEIGHT_DTYPE_FP16: 2,
}

BACKBONE_PRELN_SILU = 1
BACKBONE_PRELN_SWIGLU = 2
BACKBONE_HYBRID_AFTERSTATE_NNUE = 3

NNUE_H1_DIM = 256
NNUE_H3_DIM = 32
NNUE_OUT_DIM = 2
NNUE_COND_DUEL_DIM = 11
NNUE_MAX_H2_DIM = 128
V_FEATURE_VERSION_DIMS = {
    0: 367,
    1: 296,
}

PI_TINY_IN_DIM = 272
PI_TINY_H1_DIM = 112
PI_TINY_H2_DIM = 56
PI_TINY_OUT_DIM = 38

MODEL_VERSION_RE = re.compile(
    r"^v([1-9][0-9]*)(?:\.([1-9][0-9]*))?(?:-(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01]))?$"
)
MAX_DAYS_BY_MONTH = {
    1: 31,
    2: 29,
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}


@dataclass(frozen=True, order=True)
class ModelVersion:
    major: int
    minor: int = 0
    date_mmdd: tuple[int, int] | None = None

    def sort_key(self) -> tuple[int, int, int, int, int]:
        if self.date_mmdd is None:
            return (self.major, self.minor, 0, 0, 0)
        return (self.major, self.minor, 1, self.date_mmdd[0], self.date_mmdd[1])

    def __str__(self) -> str:
        base = f"v{self.major}" if self.minor == 0 else f"v{self.major}.{self.minor}"
        if self.date_mmdd is not None:
            return f"{base}-{self.date_mmdd[0]:02d}{self.date_mmdd[1]:02d}"
        return base

    def release_tag(self) -> str:
        return f"{MODEL_RELEASE_TAG_PREFIX}{self}"


def parse_model_version(value: str, label: str = "version") -> ModelVersion:
    if not isinstance(value, str):
        raise ValueError(f"invalid {label} {value!r}: expected v<X>[.<Y>][-MMDD]")
    match = MODEL_VERSION_RE.match(value)
    if not match:
        raise ValueError(
            f"invalid {label} {value!r}: expected v<X>[.<Y>][-MMDD] "
            "(e.g. v1, v1-1230, v1.1, v1.1-0115; no .0 or leading zeros)"
        )
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    mm, dd = match.group(3), match.group(4)
    date_mmdd: tuple[int, int] | None = None
    if mm is not None and dd is not None:
        m_i, d_i = int(mm), int(dd)
        if d_i > MAX_DAYS_BY_MONTH[m_i]:
            raise ValueError(f"invalid {label} {value!r}: invalid calendar date {mm}{dd}")
        date_mmdd = (m_i, d_i)
    return ModelVersion(major=major, minor=minor, date_mmdd=date_mmdd)


def validate_model_version(value: str, label: str = "version") -> None:
    parse_model_version(value, label=label)


def model_version_from_release_tag(tag: str, label: str = "release_tag") -> str:
    if not isinstance(tag, str) or not tag.startswith(MODEL_RELEASE_TAG_PREFIX):
        raise ValueError(
            f"invalid {label} {tag!r}: expected {MODEL_RELEASE_TAG_PREFIX}v<X>[.<Y>][-MMDD] "
            "(e.g. model-v1, model-v1-1230, model-v1.1, model-v2)"
        )
    version = tag[len(MODEL_RELEASE_TAG_PREFIX) :]
    validate_model_version(version, label=label)
    return version


def parse_model_release_tag(tag: str, label: str = "release_tag") -> ModelVersion:
    return parse_model_version(model_version_from_release_tag(tag, label=label), label=label)


def validate_model_release_tag(tag: str, label: str = "release_tag") -> None:
    model_version_from_release_tag(tag, label=label)


CAPABILITY_RULES = {
    "expert_puct": (1, 128, 38, 8),
    "unified_utility": (1, 128, 38, 8),
    "splendorous_175": (1, 128, 38, 8),
    "cosmic_steady_hand": (1, 128, 38, 8),
    "step_penalty_slider": (1, 128, 38, 8),
    "expected_steps": (1, 128, 38, 8),
    "auto_speed_mode": (1, 128, 38, 8),
    "full_38_actions": (1, 128, 38, 8),
    "hybrid_mcts": (2, 128, 38, 2),
}


@dataclass(frozen=True)
class IcxvHeader:
    abi_version: int
    flags: int
    weight_dtype: int
    backbone_id: int
    feature_dim: int
    hidden_dim: int
    ff_dim: int
    num_res_blocks: int
    action_dim: int
    value_heads: int
    has_film: bool
    param_count: int
    size_bytes: int
    fnv1a_64: str
    sha256: str


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 0x0100000001B3) & mask
    return h


def expected_icxv_tensor_layout(
    *,
    feature_dim: int,
    hidden_dim: int,
    ff_dim: int,
    num_blocks: int,
    action_dim: int,
    value_logits: int,
    weight_dtype: int,
    backbone_id: int,
    film_spec: tuple[int, int, int] | None = None,
) -> tuple[int, int]:
    """Return `(expected_tensor_bytes, param_count)` matching `crates/craft-rl/src/icxv.rs`."""
    elem_bytes = WEIGHT_DTYPE_ELEM_BYTES.get(weight_dtype)
    if elem_bytes is None:
        raise ValueError(f"unsupported ICXV weight_dtype={weight_dtype} (expected 0=FP32 or 1=FP16)")

    matrix_elems = 0
    f32_vec_elems = 0

    # (1) stem
    matrix_elems += hidden_dim * feature_dim
    f32_vec_elems += hidden_dim

    # (2) optional FiLM
    if film_spec is not None:
        cond_dim, film_hidden, apply_mask = film_spec
        valid_mask = 0xFFFFFFFF if num_blocks >= 31 else (1 << (num_blocks + 1)) - 1
        if (apply_mask & ~valid_mask) != 0:
            raise ValueError(
                f"FILM_SPEC apply_mask {apply_mask:#x} exceeds valid mask {valid_mask:#x} for num_blocks={num_blocks}"
            )
        n_film = bin(apply_mask).count("1")
        if n_film == 0:
            raise ValueError("FILM_SPEC apply_mask must select at least one LayerNorm layer")
        fc2_out = n_film * 2 * hidden_dim
        matrix_elems += film_hidden * cond_dim + fc2_out * film_hidden
        f32_vec_elems += film_hidden + fc2_out

    # (3) residual blocks
    for _ in range(num_blocks):
        f32_vec_elems += 2 * hidden_dim
        if backbone_id == BACKBONE_PRELN_SILU:
            matrix_elems += 2 * hidden_dim * hidden_dim
            f32_vec_elems += 2 * hidden_dim
        elif backbone_id == BACKBONE_PRELN_SWIGLU:
            two_ff = 2 * ff_dim
            matrix_elems += two_ff * hidden_dim + hidden_dim * ff_dim
            f32_vec_elems += two_ff + hidden_dim
        else:
            raise ValueError(f"unsupported ICXV backbone_id={backbone_id} (expected 1 or 2)")

    # (4) head_ln
    f32_vec_elems += 2 * hidden_dim

    # (5) policy head
    matrix_elems += action_dim * hidden_dim
    f32_vec_elems += action_dim

    # (6) value head
    matrix_elems += value_logits * hidden_dim
    f32_vec_elems += value_logits

    tensor_bytes = matrix_elems * elem_bytes + f32_vec_elems * 4
    param_count = matrix_elems + f32_vec_elems
    return tensor_bytes, param_count


def expected_icxv_v2_tensor_layout(
    *,
    v_in_dim: int,
    v_h1_dim: int,
    v_h2_dim: int,
    v_h3_dim: int,
    pi_in_dim: int,
    pi_h1_dim: int,
    pi_h2_dim: int,
    num_actions: int,
    weight_dtype: int,
    has_policy: bool,
    has_v_pairwise: bool,
    has_v_cond_dueling: bool,
) -> tuple[int, int]:
    """Return `(expected_tensor_bytes, param_count)` matching `expected_tensor_bytes_v2` in `icxv.rs`."""
    elem_bytes = WEIGHT_DTYPE_ELEM_BYTES.get(weight_dtype)
    if elem_bytes is None:
        raise ValueError(f"unsupported ICXV weight_dtype={weight_dtype} (expected 0=FP32 or 1=FP16)")

    v_w2_in = v_h1_dim // 2 if has_v_pairwise else v_h1_dim
    v_duel_mat = v_h3_dim * NNUE_COND_DUEL_DIM if has_v_cond_dueling else 0
    v_duel_bias = NNUE_COND_DUEL_DIM if has_v_cond_dueling else 0
    v_mat = v_in_dim * v_h1_dim + v_w2_in * v_h2_dim + v_h2_dim * v_h3_dim + v_h3_dim * NNUE_OUT_DIM + v_duel_mat
    v_bias = v_h1_dim + v_h2_dim + v_h3_dim + NNUE_OUT_DIM + v_duel_bias

    p_mat = 0
    p_bias = 0
    if has_policy:
        p_mat = pi_in_dim * pi_h1_dim + pi_h1_dim * pi_h2_dim + pi_h2_dim * num_actions
        p_bias = pi_h1_dim + pi_h2_dim + num_actions

    tensor_bytes = (v_mat + p_mat) * elem_bytes + (v_bias + p_bias) * 4
    param_count = v_mat + v_bias + p_mat + p_bias
    return tensor_bytes, param_count


def _inspect_icxv_v2_bytes(data: bytes) -> IcxvHeader:
    (
        _magic,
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
        reserved,
        tensor_offset,
        tensor_bytes,
    ) = struct.unpack("<4sHHHHBBBBHHHHHHHHHH12sQQ", data[:ICXV_HEADER_SIZE])

    if abi_version != 2:
        raise ValueError(f"unexpected ICXV v2 abi_version={abi_version}")
    if header_size != ICXV_HEADER_SIZE:
        raise ValueError(f"invalid ICXV header_size={header_size} (expected {ICXV_HEADER_SIZE})")
    if (flags & ~ICXV_V2_KNOWN_HEADER_FLAGS) != 0:
        raise ValueError(f"unknown ICXV abi=2 header flags={flags:#06x}")
    if weight_dtype not in WEIGHT_DTYPE_ELEM_BYTES:
        raise ValueError(f"unsupported ICXV weight_dtype={weight_dtype} (expected 0=FP32 or 1=FP16)")
    if backbone_id != BACKBONE_HYBRID_AFTERSTATE_NNUE:
        raise ValueError(
            f"unsupported ICXV abi=2 backbone_id={backbone_id} (expected {BACKBONE_HYBRID_AFTERSTATE_NNUE})"
        )
    if v_activation not in (0, 1, 2):
        raise ValueError(f"unknown ICXV abi=2 v_activation={v_activation}")
    if any(b != 0 for b in reserved):
        raise ValueError("non-zero ICXV abi=2 reserved header bytes [36..48]")

    expected_v_in = V_FEATURE_VERSION_DIMS.get(v_feature_version)
    if expected_v_in is None:
        raise ValueError(f"unknown ICXV abi=2 v_feature_version={v_feature_version}")
    if (
        v_in_dim != expected_v_in
        or v_h1_dim != NNUE_H1_DIM
        or v_h3_dim != NNUE_H3_DIM
        or not (16 <= v_h2_dim <= NNUE_MAX_H2_DIM)
        or (v_h2_dim % 8) != 0
    ):
        raise ValueError(
            f"invalid ICXV abi=2 V_as shape: {v_in_dim}->{v_h1_dim}->{v_h2_dim}->{v_h3_dim}"
        )

    has_policy = bool(flags & ICXV_V2_FLAG_HAS_POLICY)
    has_v_pairwise = bool(flags & ICXV_V2_FLAG_V_PAIRWISE)
    has_v_cond_dueling = bool(flags & ICXV_V2_FLAG_V_COND_DUELING)
    if has_policy:
        if (
            pi_in_dim != PI_TINY_IN_DIM
            or pi_h1_dim != PI_TINY_H1_DIM
            or pi_h2_dim != PI_TINY_H2_DIM
            or num_actions != PI_TINY_OUT_DIM
            or pi_activation != 2
            or pi_feature_version != 2
        ):
            raise ValueError(
                f"invalid ICXV abi=2 PiTiny shape/spec: {pi_in_dim}->{pi_h1_dim}->{pi_h2_dim}->{num_actions} "
                f"act={pi_activation} fv={pi_feature_version}"
            )
    elif num_actions != PI_TINY_OUT_DIM:
        raise ValueError(f"ICXV abi=2 num_actions must be {PI_TINY_OUT_DIM}, got {num_actions}")

    if tensor_offset < ICXV_HEADER_SIZE or (tensor_offset % 16) != 0:
        raise ValueError(f"invalid ICXV tensor_offset={tensor_offset} (must be >= 64 and 16B-aligned)")

    body_end = tensor_offset + tensor_bytes
    if body_end + ICXV_TRAILER_SIZE != len(data):
        raise ValueError(
            f"ICXV length mismatch: tensor_offset({tensor_offset}) + tensor_bytes({tensor_bytes}) + 40 != len({len(data)})"
        )

    body = data[:body_end]
    trailer = data[body_end:]
    (recorded_fnv,) = struct.unpack("<Q", trailer[:8])
    actual_fnv = fnv1a_64(body)
    if recorded_fnv != actual_fnv:
        raise ValueError(
            f"ICXV FNV-1a-64 checksum mismatch: recorded {recorded_fnv:016x} != actual {actual_fnv:016x}"
        )
    recorded_sha = trailer[8:40]
    actual_body_sha = hashlib.sha256(body).digest()
    if recorded_sha != actual_body_sha:
        raise ValueError("ICXV trailer SHA-256 checksum mismatch")

    pos = ICXV_HEADER_SIZE
    seen_tags: set[int] = set()
    has_action_table = False
    has_hybrid_spec = False

    for _ in range(tlv_count):
        if pos + 8 > tensor_offset:
            raise ValueError("ICXV TLV header truncated before tensor_offset")
        tag, tlv_flags, tlv_len = struct.unpack("<HHI", data[pos : pos + 8])
        pos += 8
        pad = (4 - (tlv_len % 4)) % 4
        if pos + tlv_len + pad > tensor_offset:
            raise ValueError(f"ICXV TLV {tag:#06x} payload overflows tensor_offset")
        payload = data[pos : pos + tlv_len]
        pad_bytes = data[pos + tlv_len : pos + tlv_len + pad]
        if any(b != 0 for b in pad_bytes):
            raise ValueError(f"ICXV TLV {tag:#06x} has non-zero 4-byte padding")
        pos += tlv_len + pad

        if tag in seen_tags and tag in (
            TLV_TAG_ACTION_TABLE,
            TLV_TAG_HYBRID_SPEC,
            TLV_TAG_METADATA_JSON,
        ):
            raise ValueError(f"duplicate ICXV abi=2 TLV tag {tag:#06x}")
        seen_tags.add(tag)

        if tag == TLV_TAG_ACTION_TABLE:
            names = payload.decode("utf-8").split(",") if payload else []
            if (
                len(names) != num_actions
                or any(not n or any(ch.isspace() or ch == "\x00" for ch in n) for n in names)
                or len(set(names)) != num_actions
            ):
                raise ValueError(
                    f"ICXV ACTION_TABLE invalid: count={len(names)} expected={num_actions}"
                )
            has_action_table = True
        elif tag == TLV_TAG_HYBRID_SPEC:
            try:
                spec = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"ICXV abi=2 HYBRID_SPEC invalid JSON: {exc}") from exc
            if not isinstance(spec, dict) or not isinstance(spec.get("search_defaults"), dict):
                raise ValueError("ICXV abi=2 HYBRID_SPEC must be a JSON object with search_defaults")
            v_blocks = spec.get("value_feature_blocks", [])
            if not isinstance(v_blocks, list):
                raise ValueError("ICXV abi=2 HYBRID_SPEC value_feature_blocks must be a list")
            if v_blocks:
                v_sum = sum(int(b["dim"]) for b in v_blocks if isinstance(b, dict) and "dim" in b)
                if len(v_blocks) != sum(1 for b in v_blocks if isinstance(b, dict) and "dim" in b) or v_sum != v_in_dim:
                    raise ValueError(
                        f"ICXV abi=2 HYBRID_SPEC value_feature_blocks dim sum {v_sum} != v_in_dim {v_in_dim}"
                    )
            p_blocks = spec.get("policy_feature_blocks", [])
            if not isinstance(p_blocks, list):
                raise ValueError("ICXV abi=2 HYBRID_SPEC policy_feature_blocks must be a list")
            if has_policy and p_blocks:
                p_sum = sum(int(b["dim"]) for b in p_blocks if isinstance(b, dict) and "dim" in b)
                if len(p_blocks) != sum(1 for b in p_blocks if isinstance(b, dict) and "dim" in b) or p_sum != pi_in_dim:
                    raise ValueError(
                        f"ICXV abi=2 HYBRID_SPEC policy_feature_blocks dim sum {p_sum} != pi_in_dim {pi_in_dim}"
                    )
            has_hybrid_spec = True
        elif tag == TLV_TAG_METADATA_JSON:
            payload.decode("utf-8")
        elif tlv_flags & TLV_FLAG_REQUIRED:
            raise ValueError(f"unknown REQUIRED ICXV abi=2 TLV tag {tag:#06x}")

    expected_offset = ((pos + 15) // 16) * 16
    if expected_offset != tensor_offset:
        raise ValueError(
            f"unexpected gap between TLV stream end ({pos}, aligned {expected_offset}) and tensor_offset ({tensor_offset})"
        )
    if any(b != 0 for b in data[pos:tensor_offset]):
        raise ValueError("non-zero 16-byte alignment padding before tensor_offset")

    if not has_action_table or not has_hybrid_spec:
        raise ValueError("missing required ICXV abi=2 TLV (ACTION_TABLE / HYBRID_SPEC)")

    exp_tensor_bytes, param_count = expected_icxv_v2_tensor_layout(
        v_in_dim=v_in_dim,
        v_h1_dim=v_h1_dim,
        v_h2_dim=v_h2_dim,
        v_h3_dim=v_h3_dim,
        pi_in_dim=pi_in_dim,
        pi_h1_dim=pi_h1_dim,
        pi_h2_dim=pi_h2_dim,
        num_actions=num_actions,
        weight_dtype=weight_dtype,
        has_policy=has_policy,
        has_v_pairwise=has_v_pairwise,
        has_v_cond_dueling=has_v_cond_dueling,
    )
    if exp_tensor_bytes != tensor_bytes:
        raise ValueError(
            f"ICXV abi=2 tensor payload size mismatch: got {tensor_bytes}B, expected {exp_tensor_bytes}B"
        )

    return IcxvHeader(
        abi_version=abi_version,
        flags=flags,
        weight_dtype=weight_dtype,
        backbone_id=backbone_id,
        feature_dim=v_in_dim,
        hidden_dim=v_h1_dim,
        ff_dim=v_h2_dim,
        num_res_blocks=0,
        action_dim=num_actions,
        value_heads=NNUE_OUT_DIM,
        has_film=False,
        param_count=param_count,
        size_bytes=len(data),
        fnv1a_64=f"{actual_fnv:016x}",
        sha256=hashlib.sha256(data).hexdigest(),
    )


def inspect_icxv_bytes(data: bytes) -> IcxvHeader:
    min_len = ICXV_HEADER_SIZE + ICXV_TRAILER_SIZE
    if len(data) < min_len:
        raise ValueError(f"ICXV binary truncated ({len(data)} < {min_len} bytes)")
    if data[:4] != ICXV_MAGIC:
        raise ValueError(f"invalid ICXV magic {data[:4]!r} (expected {ICXV_MAGIC!r})")

    (peek_abi,) = struct.unpack("<H", data[4:6])
    if peek_abi == 2:
        return _inspect_icxv_v2_bytes(data)
    if peek_abi != 1:
        raise ValueError(f"unsupported ICXV abi_version={peek_abi} (supported 1..={ICXV_MAX_ABI})")

    (
        _magic,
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
        _feature_mask_lo,
        _feature_mask_hi,
        tensor_offset,
        tensor_bytes,
    ) = struct.unpack("<4sHHHHBBHHHHHHHIQQQQ", data[:ICXV_HEADER_SIZE])

    if abi_version < 1 or abi_version > ICXV_MAX_ABI:
        raise ValueError(f"unsupported ICXV abi_version={abi_version} (supported 1..={ICXV_MAX_ABI})")
    if header_size != ICXV_HEADER_SIZE:
        raise ValueError(f"invalid ICXV header_size={header_size} (expected {ICXV_HEADER_SIZE})")
    if (flags & ~ICXV_KNOWN_HEADER_FLAGS) != 0:
        raise ValueError(f"unknown ICXV header flags={flags:#06x}")
    if weight_dtype not in WEIGHT_DTYPE_ELEM_BYTES:
        raise ValueError(f"unsupported ICXV weight_dtype={weight_dtype} (expected 0=FP32 or 1=FP16)")
    if backbone_id not in (BACKBONE_PRELN_SILU, BACKBONE_PRELN_SWIGLU):
        raise ValueError(f"unsupported ICXV backbone_id={backbone_id} (expected 1 or 2)")
    if reserved0 != 0 or reserved1 != 0:
        raise ValueError(f"non-zero ICXV reserved fields: reserved0={reserved0}, reserved1={reserved1}")
    if feature_dim == 0 or hidden_dim == 0 or num_actions == 0 or num_value_logits < 8:
        raise ValueError(
            f"invalid ICXV dimensions: f={feature_dim}, h={hidden_dim}, a={num_actions}, v={num_value_logits}"
        )
    if backbone_id == BACKBONE_PRELN_SWIGLU and ff_dim == 0:
        raise ValueError("PreLnSwiGlu requires ff_dim > 0")
    if tensor_offset < ICXV_HEADER_SIZE or (tensor_offset % 16) != 0:
        raise ValueError(f"invalid ICXV tensor_offset={tensor_offset} (must be >= 64 and 16B-aligned)")

    body_end = tensor_offset + tensor_bytes
    if body_end + ICXV_TRAILER_SIZE != len(data):
        raise ValueError(
            f"ICXV length mismatch: tensor_offset({tensor_offset}) + tensor_bytes({tensor_bytes}) + 40 != len({len(data)})"
        )

    body = data[:body_end]
    trailer = data[body_end:]
    (recorded_fnv,) = struct.unpack("<Q", trailer[:8])
    actual_fnv = fnv1a_64(body)
    if recorded_fnv != actual_fnv:
        raise ValueError(
            f"ICXV FNV-1a-64 checksum mismatch: recorded {recorded_fnv:016x} != actual {actual_fnv:016x}"
        )
    recorded_sha = trailer[8:40]
    actual_body_sha = hashlib.sha256(body).digest()
    if recorded_sha != actual_body_sha:
        raise ValueError("ICXV trailer SHA-256 checksum mismatch")

    # Parse TLV stream [64..tensor_offset)
    pos = ICXV_HEADER_SIZE
    seen_tags: set[int] = set()
    has_action_table = False
    has_feature_schema = False
    has_head_spec = False
    film_spec: tuple[int, int, int] | None = None
    has_film = bool(flags & ICXV_FLAG_HAS_FILM)

    for _ in range(tlv_count):
        if pos + 8 > tensor_offset:
            raise ValueError("ICXV TLV header truncated before tensor_offset")
        tag, tlv_flags, tlv_len = struct.unpack("<HHI", data[pos : pos + 8])
        pos += 8
        pad = (4 - (tlv_len % 4)) % 4
        if pos + tlv_len + pad > tensor_offset:
            raise ValueError(f"ICXV TLV {tag:#06x} payload overflows tensor_offset")
        payload = data[pos : pos + tlv_len]
        pad_bytes = data[pos + tlv_len : pos + tlv_len + pad]
        if any(b != 0 for b in pad_bytes):
            raise ValueError(f"ICXV TLV {tag:#06x} has non-zero 4-byte padding")
        pos += tlv_len + pad

        if tag in seen_tags and tag in (
            TLV_TAG_ACTION_TABLE,
            TLV_TAG_FEATURE_SCHEMA,
            TLV_TAG_HEAD_SPEC,
            TLV_TAG_FILM_SPEC,
            TLV_TAG_METADATA_JSON,
        ):
            raise ValueError(f"duplicate ICXV TLV tag {tag:#06x}")
        seen_tags.add(tag)

        if tag == TLV_TAG_ACTION_TABLE:
            names = payload.decode("utf-8").split(",") if payload else []
            if len(names) != num_actions or any(not n for n in names) or len(set(names)) != num_actions:
                raise ValueError(
                    f"ICXV ACTION_TABLE invalid: count={len(names)} expected={num_actions}"
                )
            has_action_table = True
        elif tag == TLV_TAG_FEATURE_SCHEMA:
            if len(payload) < 4:
                raise ValueError("ICXV FEATURE_SCHEMA truncated")
            _schema_ver, num_groups = struct.unpack("<HH", payload[:4])
            if len(payload) != 4 + 8 * num_groups:
                raise ValueError("ICXV FEATURE_SCHEMA length mismatch")
            has_feature_schema = True
        elif tag == TLV_TAG_HEAD_SPEC:
            if len(payload) < 4:
                raise ValueError("ICXV HEAD_SPEC truncated")
            num_heads, head_res = struct.unpack("<HH", payload[:4])
            if head_res != 0 or len(payload) != 4 + 16 * num_heads:
                raise ValueError("ICXV HEAD_SPEC malformed")
            used = [False] * num_value_logits
            for i in range(num_heads):
                _kind, offset, dim, _xform, _hflags, _rmin, _rmax = struct.unpack(
                    "<HHHBBff", payload[4 + 16 * i : 4 + 16 * (i + 1)]
                )
                if dim == 0 or offset + dim > num_value_logits:
                    raise ValueError(f"ICXV HEAD_SPEC entry {i} out of bounds")
                for slot in range(offset, offset + dim):
                    if used[slot]:
                        raise ValueError(f"ICXV HEAD_SPEC overlapping logit slot {slot}")
                    used[slot] = True
            has_head_spec = True
        elif tag == TLV_TAG_FILM_SPEC:
            if not has_film:
                raise ValueError("ICXV FILM_SPEC present when HAS_FILM flag is 0")
            if len(payload) < 12:
                raise ValueError("ICXV FILM_SPEC truncated")
            cond_dim, film_hidden, apply_mask, _scale_bound = struct.unpack("<HHI f", payload[:12])
            if cond_dim == 0 or film_hidden == 0 or len(payload) != 12 + 2 * cond_dim:
                raise ValueError("ICXV FILM_SPEC malformed")
            film_spec = (cond_dim, film_hidden, apply_mask)
        elif tag == TLV_TAG_METADATA_JSON:
            payload.decode("utf-8")
        elif tlv_flags & TLV_FLAG_REQUIRED:
            raise ValueError(f"unknown REQUIRED ICXV TLV tag {tag:#06x}")

    expected_offset = ((pos + 15) // 16) * 16
    if expected_offset != tensor_offset:
        raise ValueError(
            f"unexpected gap between TLV stream end ({pos}, aligned {expected_offset}) and tensor_offset ({tensor_offset})"
        )
    if any(b != 0 for b in data[pos:tensor_offset]):
        raise ValueError("non-zero 16-byte alignment padding before tensor_offset")

    if not has_action_table or not has_feature_schema or not has_head_spec:
        raise ValueError("missing required ICXV TLV (ACTION_TABLE / FEATURE_SCHEMA / HEAD_SPEC)")
    if has_film and film_spec is None:
        raise ValueError("ICXV HAS_FILM flag set but FILM_SPEC TLV missing")

    exp_tensor_bytes, param_count = expected_icxv_tensor_layout(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        ff_dim=ff_dim,
        num_blocks=num_blocks,
        action_dim=num_actions,
        value_logits=num_value_logits,
        weight_dtype=weight_dtype,
        backbone_id=backbone_id,
        film_spec=film_spec,
    )
    if exp_tensor_bytes != tensor_bytes:
        raise ValueError(
            f"ICXV tensor payload size mismatch: got {tensor_bytes}B, expected {exp_tensor_bytes}B"
        )

    return IcxvHeader(
        abi_version=abi_version,
        flags=flags,
        weight_dtype=weight_dtype,
        backbone_id=backbone_id,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        ff_dim=ff_dim,
        num_res_blocks=num_blocks,
        action_dim=num_actions,
        value_heads=num_value_logits,
        has_film=has_film,
        param_count=param_count,
        size_bytes=len(data),
        fnv1a_64=f"{actual_fnv:016x}",
        sha256=hashlib.sha256(data).hexdigest(),
    )


def validate_capabilities(model_id: str, capabilities: list[str], header: IcxvHeader) -> None:
    if not capabilities:
        raise ValueError(f"model {model_id!r}: capabilities must not be empty")
    seen: set[str] = set()
    for cap in capabilities:
        if cap in seen:
            raise ValueError(f"model {model_id!r}: duplicate capability {cap!r}")
        seen.add(cap)
        rule = CAPABILITY_RULES.get(cap)
        if rule is None:
            raise ValueError(f"model {model_id!r}: unknown capability {cap!r}")
        min_abi, min_f, min_a, min_v = rule
        eff_min_v = min(min_v, NNUE_OUT_DIM) if header.abi_version >= 2 else min_v
        if (
            header.abi_version < min_abi
            or header.feature_dim < min_f
            or header.action_dim < min_a
            or header.value_heads < eff_min_v
        ):
            raise ValueError(
                f"model {model_id!r}: capability {cap!r} requires abi>={min_abi}, f>={min_f}, a>={min_a}, v>={eff_min_v}, "
                f"but binary has abi={header.abi_version}, f={header.feature_dim}, a={header.action_dim}, v={header.value_heads}"
            )
    if "expert_puct" not in seen:
        raise ValueError(f"model {model_id!r}: missing base capability 'expert_puct'")


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_manifest_and_weights(
    repo_root: Path,
    registry_path: Path,
    manifest_path: Path,
    *,
    weights_dir: Path | None = None,
    verify_weights: bool = True,
    target_tag: str | None = None,
) -> tuple[dict, dict, list[dict]]:
    raw_manifest = manifest_path.read_bytes()
    if len(raw_manifest) > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"manifest {manifest_path} is {len(raw_manifest)} bytes (> {MAX_MANIFEST_BYTES})"
        )
    manifest = json.loads(raw_manifest.decode("utf-8"))
    registry = tomllib.loads(registry_path.read_text(encoding="utf-8"))

    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"unexpected schema_version: {manifest.get('schema_version')!r}")
    validate_model_release_tag(registry.get("release_tag", ""), label="registry release_tag")
    if target_tag is not None:
        validate_model_release_tag(target_tag, label="target_tag")

    mirrors = manifest.get("base_mirrors", {})
    for k in ("cn_cdn", "github_release"):
        val = mirrors.get(k, "")
        if not isinstance(val, str) or not val.startswith("https://"):
            raise ValueError(f"base_mirrors.{k} must be an https:// URL, got {val!r}")
    reg_mirrors = registry.get("base_mirrors", {})
    if mirrors != reg_mirrors:
        raise ValueError(
            f"base_mirrors mismatch: manifest={mirrors!r} vs registry={reg_mirrors!r}"
        )

    reg_models = registry.get("models", [])
    man_models = manifest.get("models", [])
    if len(reg_models) != len(man_models):
        raise ValueError(
            f"model count mismatch: manifest={len(man_models)} vs registry={len(reg_models)}"
        )

    man_by_id = {}
    for entry in man_models:
        mid = entry["id"]
        if mid in man_by_id:
            raise ValueError(f"duplicate model id in manifest: {mid!r}")
        man_by_id[mid] = entry

    default_id = manifest.get("default_model_id")
    if default_id not in man_by_id or man_by_id[default_id].get("deprecated"):
        raise ValueError(f"invalid default_model_id: {default_id!r}")

    cn_prefix = mirrors["cn_cdn"].rstrip("/") + "/"
    gh_prefix = mirrors["github_release"].rstrip("/") + "/"

    records = []
    seen_filenames: set[str] = set()
    historical_entries: list[tuple[str, str, str]] = []
    for reg in reg_models:
        mid = reg["id"]
        entry = man_by_id.get(mid)
        if entry is None:
            raise ValueError(f"registry model {mid!r} missing from manifest")
        if entry.get("format") != CANONICAL_FORMAT:
            raise ValueError(
                f"model {mid!r}: unexpected format {entry.get('format')!r}, expected {CANONICAL_FORMAT!r}"
            )
        parsed_version = parse_model_version(entry.get("version", ""), label=f"model {mid!r} version")
        if parsed_version.major != entry.get("abi_version"):
            raise ValueError(
                f"model {mid!r}: version major v{parsed_version.major} != abi_version {entry.get('abi_version')}"
            )
        if entry.get("version") != reg.get("version"):
            raise ValueError(
                f"model {mid!r}: version mismatch manifest={entry.get('version')!r} vs registry={reg.get('version')!r}"
            )
        filename = entry["filename"]
        if filename != reg["published_filename"] or not filename.endswith(PUBLISHED_EXT) or "/" in filename:
            raise ValueError(f"model {mid!r}: invalid filename {filename!r} (expected *{PUBLISHED_EXT})")
        if filename in seen_filenames:
            raise ValueError(f"duplicate published filename: {filename!r}")
        seen_filenames.add(filename)

        if entry["capabilities"] != reg["capabilities"]:
            raise ValueError(f"model {mid!r}: capabilities mismatch between manifest and registry")
        if entry.get("min_app_version") != reg.get("min_app_version"):
            raise ValueError(
                f"model {mid!r}: min_app_version mismatch manifest={entry.get('min_app_version')!r} "
                f"vs registry={reg.get('min_app_version')!r}"
            )
        if bool(entry.get("deprecated", False)) != bool(reg.get("deprecated", False)):
            raise ValueError(
                f"model {mid!r}: deprecated flag mismatch manifest={entry.get('deprecated')!r} "
                f"vs registry={reg.get('deprecated')!r}"
            )
        man_summary = entry.get("summary")
        reg_summary = reg.get("summary")
        if man_summary is not None and not isinstance(man_summary, str):
            raise ValueError(f"model {mid!r}: summary must be a string if present")
        if (man_summary or "").strip() != (reg_summary or "").strip():
            raise ValueError(
                f"model {mid!r}: summary mismatch between manifest and registry"
            )
        man_notes_url = entry.get("notes_url")
        reg_notes_url = reg.get("notes_url")
        if man_notes_url is not None:
            if (
                not isinstance(man_notes_url, str)
                or not man_notes_url.startswith("https://")
                or len(man_notes_url) <= len("https://")
                or any(ch.isspace() for ch in man_notes_url)
            ):
                raise ValueError(
                    f"model {mid!r}: notes_url must be a valid https:// URL, got {man_notes_url!r}"
                )
        if (man_notes_url or "").strip() != (reg_notes_url or "").strip():
            raise ValueError(
                f"model {mid!r}: notes_url mismatch manifest={man_notes_url!r} "
                f"vs registry={reg_notes_url!r}"
            )

        sha256_val = entry.get("sha256", "")
        if not isinstance(sha256_val, str) or not SHA256_RE.match(sha256_val):
            raise ValueError(f"model {mid!r}: invalid sha256 {sha256_val!r}")
        size_bytes = entry.get("size_bytes")
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes <= 0:
            raise ValueError(f"model {mid!r}: invalid size_bytes {size_bytes!r}")

        entry_tag = parsed_version.release_tag()

        if weights_dir is not None:
            source_path = weights_dir / filename
        else:
            source_path = Path(reg["source_path"])
            if not source_path.is_absolute():
                source_path = repo_root / source_path

        should_verify_bin = verify_weights and (target_tag is None or entry_tag == target_tag)
        if should_verify_bin:
            data = source_path.read_bytes()
            header = inspect_icxv_bytes(data)
            validate_capabilities(mid, entry["capabilities"], header)

            if entry["abi_version"] != header.abi_version:
                raise ValueError(
                    f"model {mid!r}: abi_version {entry['abi_version']} != binary {header.abi_version}"
                )
            expected_arch = {
                "feature_dim": header.feature_dim,
                "hidden_dim": header.hidden_dim,
                "num_res_blocks": header.num_res_blocks,
                "action_dim": header.action_dim,
                "value_heads": header.value_heads,
                "param_count": header.param_count,
            }
            if entry["arch"] != expected_arch:
                raise ValueError(f"model {mid!r}: arch mismatch {entry['arch']} != {expected_arch}")
            if entry["size_bytes"] != header.size_bytes:
                raise ValueError(
                    f"model {mid!r}: size_bytes {entry['size_bytes']} != binary {header.size_bytes}"
                )
            if entry["sha256"] != header.sha256:
                raise ValueError(
                    f"model {mid!r}: sha256 {entry['sha256']} != binary {header.sha256}"
                )
            if entry.get("fnv1a_64") != header.fnv1a_64:
                raise ValueError(
                    f"model {mid!r}: fnv1a_64 {entry.get('fnv1a_64')} != binary {header.fnv1a_64}"
                )
        elif verify_weights and target_tag is not None and weights_dir is not None:
            historical_entries.append((mid, entry_tag, filename))

        urls = entry["urls"]
        cn_url = urls.get("cn_cdn", "")
        gh_url = urls.get("github_release", "")
        if not cn_url.startswith(cn_prefix):
            raise ValueError(f"model {mid!r}: invalid cn_cdn URL {cn_url!r}")
        if not gh_url.startswith(gh_prefix):
            raise ValueError(f"model {mid!r}: invalid github_release URL {gh_url!r}")

        cn_rel = cn_url[len(cn_prefix) :]
        gh_rel = gh_url[len(gh_prefix) :]
        if (
            cn_rel != gh_rel
            or cn_rel.count("/") != 1
            or not cn_rel.endswith("/" + filename)
        ):
            raise ValueError(
                f"model {mid!r}: urls.cn_cdn ({cn_url!r}) and urls.github_release ({gh_url!r}) must share an exact 1:1 <tag>/{filename} path"
            )
        tag = cn_rel.split("/", 1)[0]
        tag_version = parse_model_release_tag(tag, label=f"model {mid!r} URL tag")
        if tag_version != parsed_version:
            raise ValueError(
                f"model {mid!r}: URL tag {tag!r} (version {tag_version}) conflicts with manifest version {entry['version']!r} "
                f"(tag must strictly equal model-{entry['version']})"
            )

        records.append(
            {
                "id": mid,
                "source_path": source_path,
                "filename": filename,
                "abi_version": entry["abi_version"],
                "size_bytes": entry["size_bytes"],
                "sha256": entry["sha256"],
                "fnv1a_64": entry.get("fnv1a_64"),
                "tag": tag,
                "tos_key": f"releases/{DEFAULT_REPO_NAME}/{tag}/{filename}",
            }
        )

    if target_tag is not None:
        if not any(rec["tag"] == target_tag for rec in records):
            raise ValueError(f"no model entry matches --tag {target_tag!r}")
        if verify_weights and weights_dir is not None:
            for mid, entry_tag, filename in historical_entries:
                stale_path = weights_dir / filename
                if stale_path.exists() or stale_path.is_symlink():
                    raise ValueError(
                        f"weights_dir {weights_dir} contains historical weight file {filename!r} "
                        f"(model {mid!r}, tag {entry_tag!r}) that does not match --tag {target_tag!r} "
                        "(remove stale historical weights to prevent cross-tag upload contamination)"
                    )

    return manifest, registry, records


def stage_dist(
    manifest: dict,
    records: list[dict],
    dist_dir: Path,
    release_tag: str | None,
) -> Path:
    dist_dir.mkdir(parents=True, exist_ok=True)
    for old in dist_dir.iterdir():
        if old.is_file() and (old.name.endswith(PUBLISHED_EXT) or old.name == "manifest.json"):
            old.unlink()

    staged_manifest = json.loads(json.dumps(manifest))
    if release_tag:
        validate_model_release_tag(release_tag, label="release_tag")
        to_stage = [rec for rec in records if rec["tag"] == release_tag]
        if not to_stage:
            available_tags = sorted({rec["tag"] for rec in records})
            if len(available_tags) == 1:
                raise ValueError(
                    f"--tag {release_tag!r} matches no model entry in manifest "
                    f"(must strictly equal {available_tags[0]}; update models/registry.toml and models/manifest.json first)"
                )
            raise ValueError(
                f"--tag {release_tag!r} matches no model entry in manifest "
                f"(must strictly match at least one model-* entry; available tags: {', '.join(available_tags)})"
            )
    else:
        to_stage = records

    for rec in to_stage:
        dst = dist_dir / rec["filename"]
        shutil.copy2(rec["source_path"], dst)
        copied_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        if copied_sha != rec["sha256"]:
            raise ValueError(f"post-copy SHA-256 mismatch for {dst}")

    out_manifest = dist_dir / "manifest.json"
    tmp_manifest = dist_dir / "manifest.json.tmp"
    encoded = json.dumps(staged_manifest, ensure_ascii=False, indent=2) + "\n"
    if len(encoded.encode("utf-8")) > MAX_MANIFEST_BYTES:
        raise ValueError("staged manifest.json exceeds 256 KiB limit")
    tmp_manifest.write_text(encoded, encoding="utf-8")
    tmp_manifest.replace(out_manifest)
    return out_manifest


def print_publish_plan(
    records: list[dict],
    dist_dir: Path,
    release_tag: str,
    deploy_host: str,
    run_id: str,
    dry_run: bool,
) -> None:
    mode = "DRY-RUN" if dry_run else "STAGED"
    current_records = [rec for rec in records if rec["tag"] == release_tag]
    historical_records = [rec for rec in records if rec["tag"] != release_tag]
    print(f"=== {DEFAULT_REPO_NAME} RL model publish ({mode}) ===")
    print(
        f"Verified {len(current_records)} current ICXV checkpoint(s) for {release_tag} "
        f"({len(records)} total in manifest) -> {dist_dir}/"
    )
    for rec in current_records:
        print(
            f"  - {rec['id']:<22} abi=v{rec['abi_version']} {rec['size_bytes']:>7}B "
            f"{rec['filename']:<20} sha256={rec['sha256'][:12]}... "
            f"tos=s3://{DEFAULT_TOS_BUCKET}/{rec['tos_key']}"
        )
    for rec in historical_records:
        print(
            f"  - {rec['id']:<22} abi=v{rec['abi_version']} {rec['size_bytes']:>7}B "
            f"{rec['filename']:<20} sha256={rec['sha256'][:12]}... "
            f"[retained historical: {rec['tag']}] tos=s3://{DEFAULT_TOS_BUCKET}/{rec['tos_key']}"
        )

    tmp_remote = f"{DEFAULT_MANIFEST_NAME}.json.{run_id}.tmp"
    manifest_src = dist_dir / "manifest.json"
    print("\n--- Org Reusable Workflow (CI) ---")
    print("uses: icexiv/.github/.github/workflows/mirror-release.yml@main")
    print("\n--- Equivalent S3-Compatible Volcengine TOS Upload ---")
    print("aws configure set default.s3.addressing_style virtual")
    print(
        f"aws s3 cp {shlex.quote(str(dist_dir))}/ "
        f"{shlex.quote(f's3://{DEFAULT_TOS_BUCKET}/releases/{DEFAULT_REPO_NAME}/{release_tag}/')} "
        f"--recursive --endpoint-url {shlex.quote(DEFAULT_TOS_ENDPOINT)} "
        "--cache-control 'public, max-age=31536000, immutable'"
    )
    print("\n--- Atomic Manifest Deploy Commands ---")
    print(
        f"rsync -t --chmod=F644 {shlex.quote(str(manifest_src))} "
        f"{shlex.quote(f'{deploy_host}:{tmp_remote}')}"
    )
    print(
        f"ssh {shlex.quote(deploy_host)} "
        f"{shlex.quote(f'publish-manifest {tmp_remote}')}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate ICXV checkpoints (model-* tags), stage dist/ release artifacts, and preview 1:1 TOS/deploy commands."
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--registry", type=Path, default=Path("models/registry.toml"))
    parser.add_argument("--manifest", type=Path, default=Path("models/manifest.json"))
    parser.add_argument("--weights-dir", type=Path, default=None, help="Optional directory containing published *.icxv files")
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument(
        "--tag",
        default=None,
        help="Target 1:1 model-* release tag to validate and stage into dist/ (preserves historical entries in dist/manifest.json)",
    )
    parser.add_argument("--deploy-host", default=DEFAULT_DEPLOY_HOST)
    parser.add_argument("--run-id", default="manual")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest & weights, stage dist/ artifacts, and print TOS/deploy commands without network calls",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify manifest.json and ICXV weights without modifying dist/",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Verify manifest schema, registry alignment, model-* tags, and 1:1 URLs without reading local .icxv weights",
    )
    args = parser.parse_args()

    repo_root = args.root.resolve()
    registry_path = args.registry if args.registry.is_absolute() else repo_root / args.registry
    manifest_path = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    dist_dir = args.dist if args.dist.is_absolute() else repo_root / args.dist
    weights_dir = None
    if args.weights_dir is not None:
        weights_dir = (
            args.weights_dir if args.weights_dir.is_absolute() else repo_root / args.weights_dir
        )

    manifest, registry, records = validate_manifest_and_weights(
        repo_root,
        registry_path,
        manifest_path,
        weights_dir=weights_dir,
        verify_weights=not args.metadata_only,
        target_tag=None if args.metadata_only else args.tag,
    )

    if args.verify_only or args.metadata_only:
        mode = "metadata-only" if args.metadata_only else "full-icxv"
        tag_info = f", tag={args.tag}" if (args.tag and not args.metadata_only) else ""
        print(
            f"OK: verified {manifest_path} ({len(records)} models, default={manifest['default_model_id']}, mode={mode}{tag_info})"
        )
        return 0

    effective_tag = args.tag or registry["release_tag"]
    stage_dist(manifest, records, dist_dir, args.tag)
    print_publish_plan(
        records, dist_dir, effective_tag, args.deploy_host, args.run_id, dry_run=args.dry_run
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
