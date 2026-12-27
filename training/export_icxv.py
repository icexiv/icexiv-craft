"""Byte-exact ICXV abi=1 binary exporter for icexiv-craft v1 models.

Guaranteed byte-for-byte identical to the Rust `icxv.rs` reader/writer:
  - Fixed 64B Little-Endian header (`<4sHHHHBBHHHHHHHIQQQQ`)
  - 4B-aligned TLV stream (`0x0001 ACTION_TABLE`, `0x0002 FEATURE_SCHEMA`,
    `0x0003 HEAD_SPEC`, `0x0004 FILM_SPEC`, `0x0010 METADATA_JSON`)
  - 16B-aligned tensor payload (FP32 or IEEE-754 FP16 2D row-major `[out, in]`
    weights; all biases and LN affine parameters always f32 LE)
  - 40B dual-checksum trailer: FNV-1a-64 (u64 LE) + SHA-256 (32B raw) over `[0..E)`
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from training.model import (
    BACKBONE_PRELN_SILU,
    BACKBONE_PRELN_SWIGLU,
    DEFAULT_ACTIONS_38,
    DEFAULT_FEATURE_SCHEMA_12,
    DEFAULT_HEAD_SPEC_8,
    CraftV1Net,
    popcount,
)

ICXV_MAGIC = b"ICXV"
ICXV_ABI_VERSION = 1
ICXV_HEADER_SIZE = 64
ICXV_TRAILER_SIZE = 40

FLAG_HAS_FILM = 0x0001
FLAG_HAS_HEAD_ACT = 0x0002

WEIGHT_DTYPE_FP32 = 0
WEIGHT_DTYPE_FP16 = 1
WEIGHT_DTYPE_W8A16_RESERVED = 2

TLV_FLAG_REQUIRED = 0x0001

TLV_ACTION_TABLE = 0x0001
TLV_FEATURE_SCHEMA = 0x0002
TLV_HEAD_SPEC = 0x0003
TLV_FILM_SPEC = 0x0004
TLV_METADATA_JSON = 0x0010

HEADER_STRUCT = struct.Struct("<4sHHHHBBHHHHHHHIQQQQ")
assert HEADER_STRUCT.size == ICXV_HEADER_SIZE

TLV_HEADER_STRUCT = struct.Struct("<HHI")
assert TLV_HEADER_STRUCT.size == 8

FEATURE_GROUP_STRUCT = struct.Struct("<HHHH")
assert FEATURE_GROUP_STRUCT.size == 8

HEAD_ENTRY_STRUCT = struct.Struct("<HHHBBff")
assert HEAD_ENTRY_STRUCT.size == 16

FNV1A64_OFFSET_BASIS = 0xCBF29CE484222325
FNV1A64_PRIME = 0x100000001B3
_MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64(data: Union[bytes, bytearray, memoryview]) -> int:
    """Compute standard 64-bit FNV-1a hash over `data`."""
    h = FNV1A64_OFFSET_BASIS
    prime = FNV1A64_PRIME
    mask = _MASK64
    for b in data:
        h ^= b
        h = (h * prime) & mask
    return h


def compute_feature_masks(
    feature_schema: Sequence[Tuple[int, int, int, int]],
) -> Tuple[int, int]:
    """Compute `(feature_mask_lo, feature_mask_hi)` where group_id g sets bit (g - 1)."""
    lo = 0
    hi = 0
    for gid, _off, _dim, _flags in feature_schema:
        if 1 <= gid <= 64:
            lo |= 1 << (gid - 1)
        elif 65 <= gid <= 128:
            hi |= 1 << (gid - 65)
        else:
            raise ValueError(f"feature group_id out of range 1..=128: {gid}")
    return lo, hi


def _pack_tlv(tag: int, flags: int, payload: bytes) -> bytes:
    pad_len = (4 - (len(payload) % 4)) % 4
    return TLV_HEADER_STRUCT.pack(tag, flags, len(payload)) + payload + (b"\x00" * pad_len)


def _encode_action_table(actions: Sequence[str]) -> bytes:
    if len(set(actions)) != len(actions):
        raise ValueError("action names must be unique")
    for name in actions:
        if not name or "," in name or any(ch.isspace() for ch in name):
            raise ValueError(f"invalid canonical action name: {name!r}")
    return ",".join(actions).encode("utf-8")


def _encode_feature_schema(
    feature_schema: Sequence[Tuple[int, int, int, int]],
    expected_feature_dim: int,
) -> bytes:
    total = 0
    cursor = 0
    buf = bytearray(struct.pack("<HH", 1, len(feature_schema)))
    for gid, off, dim, flags in feature_schema:
        if off != cursor:
            raise ValueError(
                f"FEATURE_SCHEMA group {gid} non-contiguous offset {off} != {cursor}"
            )
        buf.extend(FEATURE_GROUP_STRUCT.pack(gid, off, dim, flags))
        cursor += dim
        total += dim
    if total != expected_feature_dim:
        raise ValueError(
            f"FEATURE_SCHEMA dim sum {total} != feature_dim {expected_feature_dim}"
        )
    return bytes(buf)


def _encode_head_spec(
    head_spec: Sequence[Tuple[int, int, int, int, int, float, float]],
    expected_value_logits: int,
) -> bytes:
    cursor = 0
    buf = bytearray(struct.pack("<HH", len(head_spec), 0))
    for head_kind, off, dim, transform, flags, rmin, rmax in head_spec:
        if off != cursor:
            raise ValueError(
                f"HEAD_SPEC head_kind {head_kind} non-contiguous offset {off} != {cursor}"
            )
        buf.extend(
            HEAD_ENTRY_STRUCT.pack(head_kind, off, dim, transform, flags, rmin, rmax)
        )
        cursor += dim
    if cursor != expected_value_logits:
        raise ValueError(
            f"HEAD_SPEC dim sum {cursor} != num_value_logits {expected_value_logits}"
        )
    return bytes(buf)


def _encode_film_spec(
    cond_dim: int,
    film_hidden: int,
    apply_mask: int,
    scale_bound: float,
    cond_indices: Sequence[int],
) -> bytes:
    if len(cond_indices) != cond_dim:
        raise ValueError(f"cond_indices length {len(cond_indices)} != cond_dim {cond_dim}")
    header = struct.pack("<HHIf", cond_dim, film_hidden, apply_mask, float(scale_bound))
    idx_bytes = struct.pack(f"<{cond_dim}H", *(int(i) for i in cond_indices))
    return header + idx_bytes


def _tensor_to_weight_bytes(t: torch.Tensor, weight_dtype: int) -> bytes:
    arr = t.detach().cpu().contiguous().numpy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("cannot export non-finite weight tensor to ICXV")
    if weight_dtype == WEIGHT_DTYPE_FP32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes(order="C")
    if weight_dtype == WEIGHT_DTYPE_FP16:
        arr16 = np.ascontiguousarray(arr, dtype="<f2")
        if not np.all(np.isfinite(arr16)):
            raise ValueError("weight overflowed IEEE-754 FP16 during ICXV export")
        return arr16.tobytes(order="C")
    raise ValueError(f"unsupported weight_dtype for export: {weight_dtype}")


def _tensor_to_f32_bytes(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise ValueError("cannot export non-finite f32 bias/LN tensor to ICXV")
    return arr.tobytes(order="C")


def serialize_icxv_bytes(
    model: CraftV1Net,
    *,
    weight_dtype: Union[str, int] = "fp32",
    actions: Sequence[str] = DEFAULT_ACTIONS_38,
    feature_schema: Sequence[Tuple[int, int, int, int]] = DEFAULT_FEATURE_SCHEMA_12,
    head_spec: Optional[Sequence[Tuple[int, int, int, int, int, float, float]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Serialize a `CraftV1Net` to canonical ICXV abi=1 bytes.

    When `head_spec` is omitted, derives it dynamically from `model.build_head_spec()`
    so both `hl_gauss` (with `cfg.u_min..cfg.u_max`, 38 logits) and `scalar`
    (8 Sigmoid logits: `U_RAW [0,1]`, `E_STEPS [0,160]`, 6 Aux) export automatically.
    """
    if isinstance(weight_dtype, str):
        key = weight_dtype.lower()
        if key == "fp32":
            dtype_code = WEIGHT_DTYPE_FP32
        elif key == "fp16":
            dtype_code = WEIGHT_DTYPE_FP16
        else:
            raise ValueError(f"unsupported weight_dtype string: {weight_dtype!r}")
    else:
        dtype_code = int(weight_dtype)
        if dtype_code not in (WEIGHT_DTYPE_FP32, WEIGHT_DTYPE_FP16):
            raise ValueError(f"unsupported weight_dtype code: {dtype_code}")

    if len(actions) != model.num_actions:
        raise ValueError(
            f"actions length {len(actions)} != model.num_actions {model.num_actions}"
        )
    if model.backbone_id == BACKBONE_PRELN_SILU and model.ff_dim != model.hidden_dim:
        raise ValueError(
            f"ICXV v1 requires ff_dim == hidden_dim for PreLnSilu, "
            f"got ff_dim={model.ff_dim} != hidden_dim={model.hidden_dim}"
        )

    resolved_head_spec = (
        model.build_head_spec() if head_spec is None else head_spec
    )

    flags = 0
    if model.has_film and model.film is not None:
        flags |= FLAG_HAS_FILM
    if model.has_head_act:
        flags |= FLAG_HAS_HEAD_ACT

    feature_mask_lo, feature_mask_hi = compute_feature_masks(feature_schema)

    # 1. Build TLVs
    tlv_chunks = [
        _pack_tlv(TLV_ACTION_TABLE, TLV_FLAG_REQUIRED, _encode_action_table(actions)),
        _pack_tlv(
            TLV_FEATURE_SCHEMA,
            TLV_FLAG_REQUIRED,
            _encode_feature_schema(feature_schema, model.feature_dim),
        ),
        _pack_tlv(
            TLV_HEAD_SPEC,
            TLV_FLAG_REQUIRED,
            _encode_head_spec(resolved_head_spec, model.num_value_logits),
        ),
    ]

    if flags & FLAG_HAS_FILM:
        assert model.film is not None
        tlv_chunks.append(
            _pack_tlv(
                TLV_FILM_SPEC,
                TLV_FLAG_REQUIRED,
                _encode_film_spec(
                    model.film.cond_dim,
                    model.film.film_hidden,
                    model.film.apply_mask,
                    model.film.scale_bound,
                    model.film.cond_indices,
                ),
            )
        )

    meta_obj: Dict[str, Any] = {
        "exporter": "icexiv-craft/training/export_icxv.py",
        "abi_version": ICXV_ABI_VERSION,
        "backbone": model.backbone,
        "use_film": bool(flags & FLAG_HAS_FILM),
        "value_head_mode": model.value_head_mode,
        "weight_dtype": "fp32" if dtype_code == WEIGHT_DTYPE_FP32 else "fp16",
    }
    if metadata:
        meta_obj.update(metadata)
    meta_bytes = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tlv_chunks.append(_pack_tlv(TLV_METADATA_JSON, 0, meta_bytes))

    tlv_blob = b"".join(tlv_chunks)
    tlv_count = len(tlv_chunks)

    cur_after_tlvs = ICXV_HEADER_SIZE + len(tlv_blob)
    align_pad = (16 - (cur_after_tlvs % 16)) % 16
    tensor_offset = cur_after_tlvs + align_pad
    assert tensor_offset % 16 == 0

    # 2. Build tensor payload in exact ICXV v1 topological order
    payload = bytearray()
    # (1) stem
    payload.extend(_tensor_to_weight_bytes(model.stem.weight, dtype_code))
    payload.extend(_tensor_to_f32_bytes(model.stem.bias))

    # (2) optional film
    if flags & FLAG_HAS_FILM:
        assert model.film is not None
        n_film = popcount(model.film.apply_mask)
        assert model.film.fc2.weight.shape == (
            n_film * 2 * model.hidden_dim,
            model.film.film_hidden,
        )
        payload.extend(_tensor_to_weight_bytes(model.film.fc1.weight, dtype_code))
        payload.extend(_tensor_to_f32_bytes(model.film.fc1.bias))
        payload.extend(_tensor_to_weight_bytes(model.film.fc2.weight, dtype_code))
        payload.extend(_tensor_to_f32_bytes(model.film.fc2.bias))

    # (3) blocks 0..B
    for blk in model.blocks:
        payload.extend(_tensor_to_f32_bytes(blk.ln.weight))
        payload.extend(_tensor_to_f32_bytes(blk.ln.bias))
        if model.backbone_id == BACKBONE_PRELN_SILU:
            payload.extend(_tensor_to_weight_bytes(blk.fc1.weight, dtype_code))
            payload.extend(_tensor_to_f32_bytes(blk.fc1.bias))
            payload.extend(_tensor_to_weight_bytes(blk.fc2.weight, dtype_code))
            payload.extend(_tensor_to_f32_bytes(blk.fc2.bias))
        elif model.backbone_id == BACKBONE_PRELN_SWIGLU:
            payload.extend(_tensor_to_weight_bytes(blk.gate_up.weight, dtype_code))
            payload.extend(_tensor_to_f32_bytes(blk.gate_up.bias))
            payload.extend(_tensor_to_weight_bytes(blk.down.weight, dtype_code))
            payload.extend(_tensor_to_f32_bytes(blk.down.bias))
        else:
            raise ValueError(f"unsupported backbone_id: {model.backbone_id}")

    # (4) head_ln
    payload.extend(_tensor_to_f32_bytes(model.head_ln.weight))
    payload.extend(_tensor_to_f32_bytes(model.head_ln.bias))

    # (5) policy head
    payload.extend(_tensor_to_weight_bytes(model.policy_head.weight, dtype_code))
    payload.extend(_tensor_to_f32_bytes(model.policy_head.bias))

    # (6) value head
    payload.extend(_tensor_to_weight_bytes(model.value_head.weight, dtype_code))
    payload.extend(_tensor_to_f32_bytes(model.value_head.bias))

    tensor_bytes = len(payload)

    # 3. Pack 64B header
    header_bytes = HEADER_STRUCT.pack(
        ICXV_MAGIC,
        ICXV_ABI_VERSION,
        ICXV_HEADER_SIZE,
        tlv_count,
        flags,
        dtype_code,
        model.backbone_id,
        0,  # reserved0
        model.feature_dim,
        model.hidden_dim,
        model.ff_dim,
        model.num_blocks,
        model.num_actions,
        model.num_value_logits,
        0,  # reserved1
        feature_mask_lo,
        feature_mask_hi,
        tensor_offset,
        tensor_bytes,
    )

    body = header_bytes + tlv_blob + (b"\x00" * align_pad) + bytes(payload)
    assert len(body) == tensor_offset + tensor_bytes

    # 4. Append 40B dual-checksum trailer: FNV-1a-64 (u64 LE) + SHA-256 (32B raw)
    fnv = fnv1a_64(body)
    sha = hashlib.sha256(body).digest()
    full = body + struct.pack("<Q", fnv) + sha
    assert tensor_offset + tensor_bytes + ICXV_TRAILER_SIZE == len(full)
    return full


def export_icxv(
    model: CraftV1Net,
    output_path: Union[str, Path],
    *,
    weight_dtype: Union[str, int] = "fp32",
    actions: Sequence[str] = DEFAULT_ACTIONS_38,
    feature_schema: Sequence[Tuple[int, int, int, int]] = DEFAULT_FEATURE_SCHEMA_12,
    head_spec: Optional[Sequence[Tuple[int, int, int, int, int, float, float]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    atomic: bool = True,
) -> Path:
    """Export a `CraftV1Net` directly to an `.icxv` binary file on disk."""
    raw = serialize_icxv_bytes(
        model,
        weight_dtype=weight_dtype,
        actions=actions,
        feature_schema=feature_schema,
        head_spec=head_spec,
        metadata=metadata,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp") if atomic else out
    with open(tmp, "wb") as f:
        f.write(raw)
        f.flush()
    if atomic:
        os.replace(tmp, out)
    return out
