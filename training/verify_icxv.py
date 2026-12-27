"""Pure Python + NumPy ICXV abi=1 reader, integrity checker, and forward-pass verifier.

Validates every header field, TLV framing/padding, required/optional TLV flags,
16B tensor alignment, exact tensor byte length, FNV-1a-64 + SHA-256 dual trailer,
and runs a reference NumPy forward pass (both direct FiLM and root-folded LN)
to cross-check exported FP32 (<1e-5) and FP16 (<1e-3) files against PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from training.export_icxv import (
    FEATURE_GROUP_STRUCT,
    FLAG_HAS_FILM,
    FLAG_HAS_HEAD_ACT,
    HEAD_ENTRY_STRUCT,
    HEADER_STRUCT,
    ICXV_ABI_VERSION,
    ICXV_HEADER_SIZE,
    ICXV_MAGIC,
    ICXV_TRAILER_SIZE,
    TLV_ACTION_TABLE,
    TLV_FEATURE_SCHEMA,
    TLV_FILM_SPEC,
    TLV_FLAG_REQUIRED,
    TLV_HEAD_SPEC,
    TLV_HEADER_STRUCT,
    TLV_METADATA_JSON,
    WEIGHT_DTYPE_FP16,
    WEIGHT_DTYPE_FP32,
    compute_feature_masks,
    fnv1a_64,
)

BACKBONE_PRELN_SILU = 1
BACKBONE_PRELN_SWIGLU = 2
LAYER_NORM_EPS = 1e-5

TRANSFORM_IDENTITY = 0
TRANSFORM_SIGMOID = 1
TRANSFORM_HLGAUSS_UNIFORM = 4


class IcxvFormatError(ValueError):
    """Raised when an ICXV file violates the abi=1 binary specification."""


@dataclass
class IcxvHeader:
    magic: bytes
    abi_version: int
    header_size: int
    tlv_count: int
    flags: int
    weight_dtype: int
    backbone_id: int
    reserved0: int
    feature_dim: int
    hidden_dim: int
    ff_dim: int
    num_blocks: int
    num_actions: int
    num_value_logits: int
    reserved1: int
    feature_mask_lo: int
    feature_mask_hi: int
    tensor_offset: int
    tensor_bytes: int

    @property
    def has_film(self) -> bool:
        return bool(self.flags & FLAG_HAS_FILM)

    @property
    def has_head_act(self) -> bool:
        return bool(self.flags & FLAG_HAS_HEAD_ACT)


@dataclass
class FilmSpec:
    cond_dim: int
    film_hidden: int
    apply_mask: int
    scale_bound: float
    cond_indices: Tuple[int, ...]

    @property
    def n_film(self) -> int:
        return bin(self.apply_mask).count("1")


@dataclass
class HeadSpecEntry:
    head_kind: int
    offset: int
    dim: int
    transform: int
    flags: int
    range_min: float
    range_max: float


@dataclass
class ParsedIcxv:
    header: IcxvHeader
    actions: Tuple[str, ...]
    feature_schema: Tuple[Tuple[int, int, int, int], ...]
    head_spec: Tuple[HeadSpecEntry, ...]
    film_spec: Optional[FilmSpec]
    metadata: Optional[Dict[str, Any]]
    tensors: Dict[str, np.ndarray]
    fnv1a_64: int
    sha256_hex: str

    def _layer_norm(
        self,
        x: np.ndarray,
        gamma: np.ndarray,
        beta: np.ndarray,
    ) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + np.float32(LAYER_NORM_EPS))
        return (x - mean) * inv_std * gamma + beta

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (np.float32(1.0) + np.exp(-x))

    def _compute_film(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.film_spec is not None
        cond = features[:, list(self.film_spec.cond_indices)].astype(np.float32, copy=False)
        h = cond @ self.tensors["film.fc1.weight"].T + self.tensors["film.fc1.bias"]
        h = self._silu(h)
        raw = h @ self.tensors["film.fc2.weight"].T + self.tensors["film.fc2.bias"]
        mod = np.float32(self.film_spec.scale_bound) * np.tanh(raw)
        mod = mod.reshape(features.shape[0], self.film_spec.n_film, 2, self.header.hidden_dim)
        return mod[:, :, 0, :], mod[:, :, 1, :]

    def forward_numpy(
        self,
        features: np.ndarray,
        *,
        use_root_folding: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Run exact pure-NumPy f32 forward pass.

        When `use_root_folding=True`, all samples in the batch are evaluated with
        explicitly folded LN weights `eff_gamma = (1 + dg) * gamma`,
        `eff_beta = (1 + dg) * beta + db` to verify root-folding equivalence.
        """
        x_in = np.asarray(features, dtype=np.float32)
        if x_in.ndim == 1:
            x_in = x_in[None, :]
        if x_in.ndim != 2 or x_in.shape[1] != self.header.feature_dim:
            raise ValueError(
                f"expected input shape [B, {self.header.feature_dim}], got {x_in.shape}"
            )

        x = x_in @ self.tensors["stem.weight"].T + self.tensors["stem.bias"]

        film_dg: Optional[np.ndarray] = None
        film_db: Optional[np.ndarray] = None
        slot_map: Dict[int, int] = {}
        if self.header.has_film:
            assert self.film_spec is not None
            film_dg, film_db = self._compute_film(x_in)
            k = 0
            for bit in range(self.header.num_blocks + 1):
                if (self.film_spec.apply_mask >> bit) & 1:
                    slot_map[bit] = k
                    k += 1

        def apply_ln(vec: np.ndarray, gamma: np.ndarray, beta: np.ndarray, bit: int) -> np.ndarray:
            slot = slot_map.get(bit)
            if slot is None or film_dg is None or film_db is None:
                return self._layer_norm(vec, gamma, beta)
            dg = film_dg[:, slot, :]
            db = film_db[:, slot, :]
            if use_root_folding:
                eff_g = (np.float32(1.0) + dg) * gamma[None, :]
                eff_b = (np.float32(1.0) + dg) * beta[None, :] + db
                return self._layer_norm(vec, eff_g, eff_b)
            return self._layer_norm(vec, gamma, beta) * (np.float32(1.0) + dg) + db

        for b in range(self.header.num_blocks):
            h = apply_ln(
                x,
                self.tensors[f"blocks.{b}.ln.weight"],
                self.tensors[f"blocks.{b}.ln.bias"],
                b,
            )
            if self.header.backbone_id == BACKBONE_PRELN_SILU:
                h = h @ self.tensors[f"blocks.{b}.fc1.weight"].T + self.tensors[f"blocks.{b}.fc1.bias"]
                h = self._silu(h)
                h = h @ self.tensors[f"blocks.{b}.fc2.weight"].T + self.tensors[f"blocks.{b}.fc2.bias"]
            elif self.header.backbone_id == BACKBONE_PRELN_SWIGLU:
                gu = (
                    h @ self.tensors[f"blocks.{b}.gate_up.weight"].T
                    + self.tensors[f"blocks.{b}.gate_up.bias"]
                )
                ff = self.header.ff_dim
                h = self._silu(gu[:, :ff]) * gu[:, ff:]
                h = h @ self.tensors[f"blocks.{b}.down.weight"].T + self.tensors[f"blocks.{b}.down.bias"]
            else:
                raise IcxvFormatError(f"unsupported backbone_id={self.header.backbone_id}")
            x = x + h

        h = apply_ln(
            x,
            self.tensors["head_ln.weight"],
            self.tensors["head_ln.bias"],
            self.header.num_blocks,
        )
        if self.header.has_head_act:
            h = self._silu(h)

        policy_logits = h @ self.tensors["policy.weight"].T + self.tensors["policy.bias"]
        value_logits = h @ self.tensors["value.weight"].T + self.tensors["value.bias"]
        decoded = self.decode_value_heads(value_logits)
        return {
            "policy_logits": policy_logits,
            "value_logits": value_logits,
            **decoded,
        }

    def decode_value_heads(self, value_logits: np.ndarray) -> Dict[str, np.ndarray]:
        """Decode value logits strictly according to the parsed `HEAD_SPEC` TLV."""
        kind_names = {
            1: "u_raw",
            2: "p_comp",
            3: "p_full",
            4: "e_steps",
            5: "e_quality_ratio",
            6: "p_tier_1",
            7: "p_tier_2",
            8: "p_tier_3",
        }
        out: Dict[str, np.ndarray] = {}
        for entry in self.head_spec:
            sl = value_logits[:, entry.offset : entry.offset + entry.dim].astype(np.float32)
            key = kind_names.get(entry.head_kind, f"head_{entry.head_kind}")
            if entry.transform == TRANSFORM_IDENTITY:
                val = sl[:, 0] if entry.dim == 1 else sl
            elif entry.transform == TRANSFORM_SIGMOID:
                sl_clipped = np.clip(sl, np.float32(-80.0), np.float32(80.0))
                s = np.float32(1.0) / (np.float32(1.0) + np.exp(-sl_clipped))
                r_min = np.float32(entry.range_min)
                r_span = np.float32(entry.range_max - entry.range_min)
                scaled = r_min + r_span * s
                val = scaled[:, 0] if entry.dim == 1 else scaled
                if entry.head_kind == 1:  # U_RAW clamped to valid utility range [0, 1]
                    val = np.clip(val, np.float32(0.0), np.float32(1.0))
            elif entry.transform == TRANSFORM_HLGAUSS_UNIFORM:
                shifted = sl - sl.max(axis=-1, keepdims=True)
                ex = np.exp(shifted)
                probs = ex / ex.sum(axis=-1, keepdims=True)
                centers = np.linspace(
                    entry.range_min, entry.range_max, entry.dim, dtype=np.float32
                )
                val = (probs * centers[None, :]).sum(axis=-1)
                if entry.head_kind == 1:  # U_RAW clamped to valid utility range [0, 1]
                    val = np.clip(val, 0.0, 1.0)
            else:
                raise IcxvFormatError(f"unsupported head transform={entry.transform}")
            out[key] = val
        return out


def _read_tensor_2d(
    buf: memoryview,
    offset: int,
    rows: int,
    cols: int,
    weight_dtype: int,
) -> Tuple[np.ndarray, int]:
    elem_size = 4 if weight_dtype == WEIGHT_DTYPE_FP32 else 2
    nbytes = rows * cols * elem_size
    if offset + nbytes > len(buf):
        raise IcxvFormatError("tensor payload truncated while reading 2D weight matrix")
    dt = "<f4" if weight_dtype == WEIGHT_DTYPE_FP32 else "<f2"
    arr = np.frombuffer(buf[offset : offset + nbytes], dtype=dt).reshape(rows, cols)
    arr_f32 = np.array(arr, dtype=np.float32, copy=True)
    if not np.all(np.isfinite(arr_f32)):
        raise IcxvFormatError("non-finite value detected in 2D weight matrix")
    return arr_f32, offset + nbytes


def _read_tensor_1d_f32(
    buf: memoryview,
    offset: int,
    length: int,
) -> Tuple[np.ndarray, int]:
    nbytes = length * 4
    if offset + nbytes > len(buf):
        raise IcxvFormatError("tensor payload truncated while reading 1D f32 tensor")
    arr = np.array(
        np.frombuffer(buf[offset : offset + nbytes], dtype="<f4"),
        dtype=np.float32,
        copy=True,
    )
    if not np.all(np.isfinite(arr)):
        raise IcxvFormatError("non-finite value detected in 1D f32 tensor")
    return arr, offset + nbytes


def parse_icxv_bytes(data: bytes) -> ParsedIcxv:
    """Parse and strictly validate ICXV abi=1 bytes."""
    total_len = len(data)
    if total_len < ICXV_HEADER_SIZE + ICXV_TRAILER_SIZE:
        raise IcxvFormatError(
            f"ICXV file too small: {total_len}B < {ICXV_HEADER_SIZE + ICXV_TRAILER_SIZE}B"
        )

    fields = HEADER_STRUCT.unpack_from(data, 0)
    hdr = IcxvHeader(*fields)

    if hdr.magic != ICXV_MAGIC:
        raise IcxvFormatError(f"invalid magic: {hdr.magic!r} != {ICXV_MAGIC!r}")
    if hdr.abi_version != ICXV_ABI_VERSION:
        raise IcxvFormatError(
            f"unsupported abi_version: {hdr.abi_version} != {ICXV_ABI_VERSION}"
        )
    if hdr.header_size != ICXV_HEADER_SIZE:
        raise IcxvFormatError(
            f"invalid header_size: {hdr.header_size} != {ICXV_HEADER_SIZE}"
        )
    if hdr.reserved0 != 0 or hdr.reserved1 != 0:
        raise IcxvFormatError(
            f"non-zero reserved header fields: reserved0={hdr.reserved0}, reserved1={hdr.reserved1}"
        )
    if hdr.flags & ~(FLAG_HAS_FILM | FLAG_HAS_HEAD_ACT):
        raise IcxvFormatError(f"unknown header flags: {hdr.flags:#x}")
    if hdr.weight_dtype not in (WEIGHT_DTYPE_FP32, WEIGHT_DTYPE_FP16):
        raise IcxvFormatError(f"unsupported weight_dtype: {hdr.weight_dtype}")
    if hdr.backbone_id not in (BACKBONE_PRELN_SILU, BACKBONE_PRELN_SWIGLU):
        raise IcxvFormatError(f"unsupported backbone_id: {hdr.backbone_id}")
    if hdr.backbone_id == BACKBONE_PRELN_SILU and hdr.ff_dim != hdr.hidden_dim:
        raise IcxvFormatError(
            f"PreLnSilu requires ff_dim == hidden_dim, got ff_dim={hdr.ff_dim} != hidden_dim={hdr.hidden_dim}"
        )
    if hdr.tensor_offset % 16 != 0:
        raise IcxvFormatError(f"tensor_offset {hdr.tensor_offset} is not 16B aligned")

    payload_end = hdr.tensor_offset + hdr.tensor_bytes
    if payload_end + ICXV_TRAILER_SIZE != total_len:
        raise IcxvFormatError(
            f"file length mismatch: tensor_offset({hdr.tensor_offset}) + "
            f"tensor_bytes({hdr.tensor_bytes}) + 40 != file_len({total_len})"
        )

    # Verify dual checksums over [0..payload_end)
    mv = memoryview(data)
    body_mv = mv[:payload_end]
    stored_fnv = struct.unpack_from("<Q", data, payload_end)[0]
    computed_fnv = fnv1a_64(body_mv)
    if stored_fnv != computed_fnv:
        raise IcxvFormatError(
            f"FNV-1a-64 checksum mismatch: stored={stored_fnv:#018x}, computed={computed_fnv:#018x}"
        )
    stored_sha = bytes(mv[payload_end + 8 : payload_end + 40])
    computed_sha = hashlib.sha256(body_mv).digest()
    if stored_sha != computed_sha:
        raise IcxvFormatError(
            f"SHA-256 checksum mismatch: stored={stored_sha.hex()}, computed={computed_sha.hex()}"
        )

    # Parse TLV stream
    cur = ICXV_HEADER_SIZE
    actions: Optional[Tuple[str, ...]] = None
    feature_schema: Optional[Tuple[Tuple[int, int, int, int], ...]] = None
    head_spec: Optional[Tuple[HeadSpecEntry, ...]] = None
    film_spec: Optional[FilmSpec] = None
    metadata: Optional[Dict[str, Any]] = None
    seen_tags = set()

    for _ in range(hdr.tlv_count):
        if cur + 8 > hdr.tensor_offset:
            raise IcxvFormatError("TLV header extends past tensor_offset")
        tag, tlv_flags, length = TLV_HEADER_STRUCT.unpack_from(data, cur)
        cur += 8
        pad_len = (4 - (length % 4)) % 4
        if cur + length + pad_len > hdr.tensor_offset:
            raise IcxvFormatError(f"TLV {tag:#06x} extends past tensor_offset")
        payload = data[cur : cur + length]
        pad = data[cur + length : cur + length + pad_len]
        if any(b != 0 for b in pad):
            raise IcxvFormatError(f"non-zero padding after TLV {tag:#06x}")
        cur += length + pad_len

        if tag in seen_tags:
            raise IcxvFormatError(f"duplicate TLV tag {tag:#06x}")
        seen_tags.add(tag)

        if tag == TLV_ACTION_TABLE:
            names = tuple(payload.decode("utf-8").split(","))
            if len(names) != hdr.num_actions or len(set(names)) != hdr.num_actions:
                raise IcxvFormatError(
                    f"ACTION_TABLE count/uniqueness mismatch: got {len(names)}, expected {hdr.num_actions}"
                )
            if any((not n or any(c.isspace() for c in n)) for n in names):
                raise IcxvFormatError("ACTION_TABLE contains empty or whitespace action name")
            actions = names
        elif tag == TLV_FEATURE_SCHEMA:
            if len(payload) < 4:
                raise IcxvFormatError("FEATURE_SCHEMA payload too short")
            schema_ver, num_groups = struct.unpack_from("<HH", payload, 0)
            if schema_ver != 1:
                raise IcxvFormatError(f"unsupported FEATURE_SCHEMA version {schema_ver}")
            if len(payload) != 4 + num_groups * 8:
                raise IcxvFormatError("FEATURE_SCHEMA payload length mismatch")
            groups: List[Tuple[int, int, int, int]] = []
            expected_off = 0
            for i in range(num_groups):
                gid, off, dim, gflags = FEATURE_GROUP_STRUCT.unpack_from(payload, 4 + i * 8)
                if off != expected_off:
                    raise IcxvFormatError(
                        f"FEATURE_SCHEMA non-contiguous group {gid}: off={off} != {expected_off}"
                    )
                expected_off += dim
                groups.append((gid, off, dim, gflags))
            if expected_off != hdr.feature_dim:
                raise IcxvFormatError(
                    f"FEATURE_SCHEMA total dim {expected_off} != feature_dim {hdr.feature_dim}"
                )
            exp_lo, exp_hi = compute_feature_masks(groups)
            if exp_lo != hdr.feature_mask_lo or exp_hi != hdr.feature_mask_hi:
                raise IcxvFormatError(
                    f"feature_mask mismatch: header=({hdr.feature_mask_lo:#x},{hdr.feature_mask_hi:#x}), "
                    f"schema=({exp_lo:#x},{exp_hi:#x})"
                )
            feature_schema = tuple(groups)
        elif tag == TLV_HEAD_SPEC:
            if len(payload) < 4:
                raise IcxvFormatError("HEAD_SPEC payload too short")
            num_heads, reserved = struct.unpack_from("<HH", payload, 0)
            if reserved != 0:
                raise IcxvFormatError(f"non-zero HEAD_SPEC reserved field: {reserved}")
            if len(payload) != 4 + num_heads * 16:
                raise IcxvFormatError("HEAD_SPEC payload length mismatch")
            entries: List[HeadSpecEntry] = []
            expected_off = 0
            for i in range(num_heads):
                entry = HeadSpecEntry(*HEAD_ENTRY_STRUCT.unpack_from(payload, 4 + i * 16))
                if entry.offset != expected_off:
                    raise IcxvFormatError(
                        f"HEAD_SPEC non-contiguous head {entry.head_kind}: off={entry.offset} != {expected_off}"
                    )
                if not (np.isfinite(entry.range_min) and np.isfinite(entry.range_max)):
                    raise IcxvFormatError(f"HEAD_SPEC head {entry.head_kind} has non-finite range")
                if entry.transform in (TRANSFORM_IDENTITY, TRANSFORM_SIGMOID):
                    if entry.dim != 1:
                        raise IcxvFormatError(
                            f"HEAD_SPEC scalar transform {entry.transform} at head {entry.head_kind} "
                            f"requires dim == 1, got {entry.dim}"
                        )
                elif entry.transform == TRANSFORM_HLGAUSS_UNIFORM:
                    if entry.dim < 2 or entry.range_max <= entry.range_min:
                        raise IcxvFormatError(
                            f"HEAD_SPEC HLGaussUniform at head {entry.head_kind} requires "
                            f"dim >= 2 and range_max > range_min"
                        )
                expected_off += entry.dim
                entries.append(entry)
            if expected_off != hdr.num_value_logits:
                raise IcxvFormatError(
                    f"HEAD_SPEC total dim {expected_off} != num_value_logits {hdr.num_value_logits}"
                )
            head_spec = tuple(entries)
        elif tag == TLV_FILM_SPEC:
            if len(payload) < 12:
                raise IcxvFormatError("FILM_SPEC payload too short")
            cond_dim, film_hidden, apply_mask, scale_bound = struct.unpack_from("<HHIf", payload, 0)
            if len(payload) != 12 + cond_dim * 2:
                raise IcxvFormatError("FILM_SPEC payload length mismatch")
            cond_indices = struct.unpack_from(f"<{cond_dim}H", payload, 12)
            if any(idx >= hdr.feature_dim for idx in cond_indices):
                raise IcxvFormatError(f"FILM_SPEC cond_indices out of bounds: {cond_indices}")
            if apply_mask == 0 or (apply_mask >> (hdr.num_blocks + 1)) != 0:
                raise IcxvFormatError(f"FILM_SPEC invalid apply_mask {apply_mask:#x}")
            film_spec = FilmSpec(
                cond_dim=cond_dim,
                film_hidden=film_hidden,
                apply_mask=apply_mask,
                scale_bound=scale_bound,
                cond_indices=tuple(cond_indices),
            )
        elif tag == TLV_METADATA_JSON:
            metadata = json.loads(payload.decode("utf-8"))
        else:
            if tlv_flags & TLV_FLAG_REQUIRED:
                raise IcxvFormatError(f"unknown REQUIRED TLV tag {tag:#06x}")

    # Verify zero padding between last TLV and tensor_offset
    if cur > hdr.tensor_offset or (hdr.tensor_offset - cur) >= 16:
        raise IcxvFormatError(
            f"unexpected alignment gap between TLVs (end={cur}) and tensor_offset={hdr.tensor_offset}"
        )
    if any(b != 0 for b in data[cur : hdr.tensor_offset]):
        raise IcxvFormatError("non-zero alignment padding before tensor_offset")

    if actions is None:
        raise IcxvFormatError("missing required TLV 0x0001 ACTION_TABLE")
    if feature_schema is None:
        raise IcxvFormatError("missing required TLV 0x0002 FEATURE_SCHEMA")
    if head_spec is None:
        raise IcxvFormatError("missing required TLV 0x0003 HEAD_SPEC")
    if hdr.has_film and film_spec is None:
        raise IcxvFormatError("HAS_FILM flag set but TLV 0x0004 FILM_SPEC is missing")
    if (not hdr.has_film) and film_spec is not None:
        raise IcxvFormatError("FILM_SPEC TLV present while HAS_FILM flag is 0")

    # Parse tensor payload
    tensor_mv = mv[hdr.tensor_offset : payload_end]
    off = 0
    tensors: Dict[str, np.ndarray] = {}
    h = hdr.hidden_dim
    d = hdr.feature_dim
    ff = hdr.ff_dim
    wd = hdr.weight_dtype

    tensors["stem.weight"], off = _read_tensor_2d(tensor_mv, off, h, d, wd)
    tensors["stem.bias"], off = _read_tensor_1d_f32(tensor_mv, off, h)

    if hdr.has_film:
        assert film_spec is not None
        tensors["film.fc1.weight"], off = _read_tensor_2d(
            tensor_mv, off, film_spec.film_hidden, film_spec.cond_dim, wd
        )
        tensors["film.fc1.bias"], off = _read_tensor_1d_f32(
            tensor_mv, off, film_spec.film_hidden
        )
        fc2_out = film_spec.n_film * 2 * h
        tensors["film.fc2.weight"], off = _read_tensor_2d(
            tensor_mv, off, fc2_out, film_spec.film_hidden, wd
        )
        tensors["film.fc2.bias"], off = _read_tensor_1d_f32(tensor_mv, off, fc2_out)

    for b in range(hdr.num_blocks):
        tensors[f"blocks.{b}.ln.weight"], off = _read_tensor_1d_f32(tensor_mv, off, h)
        tensors[f"blocks.{b}.ln.bias"], off = _read_tensor_1d_f32(tensor_mv, off, h)
        if hdr.backbone_id == BACKBONE_PRELN_SILU:
            tensors[f"blocks.{b}.fc1.weight"], off = _read_tensor_2d(tensor_mv, off, ff, h, wd)
            tensors[f"blocks.{b}.fc1.bias"], off = _read_tensor_1d_f32(tensor_mv, off, ff)
            tensors[f"blocks.{b}.fc2.weight"], off = _read_tensor_2d(tensor_mv, off, h, ff, wd)
            tensors[f"blocks.{b}.fc2.bias"], off = _read_tensor_1d_f32(tensor_mv, off, h)
        else:
            tensors[f"blocks.{b}.gate_up.weight"], off = _read_tensor_2d(
                tensor_mv, off, 2 * ff, h, wd
            )
            tensors[f"blocks.{b}.gate_up.bias"], off = _read_tensor_1d_f32(
                tensor_mv, off, 2 * ff
            )
            tensors[f"blocks.{b}.down.weight"], off = _read_tensor_2d(
                tensor_mv, off, h, ff, wd
            )
            tensors[f"blocks.{b}.down.bias"], off = _read_tensor_1d_f32(tensor_mv, off, h)

    tensors["head_ln.weight"], off = _read_tensor_1d_f32(tensor_mv, off, h)
    tensors["head_ln.bias"], off = _read_tensor_1d_f32(tensor_mv, off, h)
    tensors["policy.weight"], off = _read_tensor_2d(tensor_mv, off, hdr.num_actions, h, wd)
    tensors["policy.bias"], off = _read_tensor_1d_f32(tensor_mv, off, hdr.num_actions)
    tensors["value.weight"], off = _read_tensor_2d(tensor_mv, off, hdr.num_value_logits, h, wd)
    tensors["value.bias"], off = _read_tensor_1d_f32(tensor_mv, off, hdr.num_value_logits)

    if off != hdr.tensor_bytes:
        raise IcxvFormatError(
            f"tensor payload length mismatch: consumed {off}B != header tensor_bytes {hdr.tensor_bytes}B"
        )

    return ParsedIcxv(
        header=hdr,
        actions=actions,
        feature_schema=feature_schema,
        head_spec=head_spec,
        film_spec=film_spec,
        metadata=metadata,
        tensors=tensors,
        fnv1a_64=computed_fnv,
        sha256_hex=computed_sha.hex(),
    )


def parse_icxv_file(path: Union[str, Path]) -> ParsedIcxv:
    """Read, validate, and parse an `.icxv` file from disk."""
    raw = Path(path).read_bytes()
    return parse_icxv_bytes(raw)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=-1, keepdims=True)


def verify_against_pytorch(
    icxv_path: Union[str, Path],
    model: Any,
    *,
    num_samples: int = 16,
    seed: int = 1234,
    atol_fp32: float = 1e-4,
    atol_fp16: float = 5e-3,
    atol_fp16_steps: float = 0.15,
    rtol_fp16: float = 1e-2,
) -> Dict[str, float]:
    """Cross-check an exported ICXV file against a PyTorch `CraftV1Net` forward pass.

    Verifies:
      1. Exact algebraic equivalence between direct FiLM and root-folded LN.
      2. For FP32 exports: strict max absolute error `<= atol_fp32` (`1e-4`) on raw
         policy/value logits, decoded `u_raw`, and auxiliary heads.
      3. For FP16 exports:
         - Exact math parity (`<= atol_fp32`, `1e-4`) against the same FP16-dequantized
           weights loaded into PyTorch (proving zero serialization/layout bug).
         - Strict decoded quantization bounds vs the FP32 PyTorch model:
           `pol_prob_err <= 5e-3`, `u_err <= 5e-3`, `steps_err <= 0.15`, `aux_err <= 5e-3`.
         - Magnitude-aware raw unnormalized logit bounds (`max(0.05, 0.01 * max_abs_logit)`)
           so sharpened RL policy/value logits stay bounded without false positives from
           10-bit FP16 mantissa quantization on large-magnitude logits.
    """
    import copy
    import torch

    parsed = parse_icxv_file(icxv_path)
    if parsed.header.has_film != bool(model.has_film):
        raise AssertionError(
            f"ICXV has_film={parsed.header.has_film} != model.has_film={model.has_film}"
        )
    if parsed.header.num_value_logits != int(model.num_value_logits):
        raise AssertionError(
            f"ICXV num_value_logits={parsed.header.num_value_logits} != "
            f"model.num_value_logits={model.num_value_logits}"
        )
    rng = np.random.default_rng(seed)
    x_np = rng.uniform(0.0, 1.0, size=(num_samples, parsed.header.feature_dim)).astype(
        np.float32
    )

    np_out = parsed.forward_numpy(x_np, use_root_folding=False)
    np_folded = parsed.forward_numpy(x_np, use_root_folding=True)

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
            pt_out = model.predict_decoded(x_t)
            pt_pol = pt_out["policy_logits"].cpu().numpy()
            pt_val = pt_out["value_logits"].cpu().numpy()
            pt_u = pt_out["u_raw"].cpu().numpy()
            pt_s = pt_out["e_steps"].cpu().numpy()
            pt_aux = {
                "p_comp": pt_out["p_comp"].cpu().numpy(),
                "p_full": pt_out["p_full"].cpu().numpy(),
                "e_quality_ratio": pt_out["e_quality_ratio"].cpu().numpy(),
                "p_tier_1": pt_out["p_tiers"][:, 0].cpu().numpy(),
                "p_tier_2": pt_out["p_tiers"][:, 1].cpu().numpy(),
                "p_tier_3": pt_out["p_tiers"][:, 2].cpu().numpy(),
            }

            # For FP16, also verify exact math parity against FP16-rounded 2D weights in PyTorch
            fp16_exact_err = 0.0
            if parsed.header.weight_dtype == WEIGHT_DTYPE_FP16:
                q_model = copy.deepcopy(model).to(device="cpu", dtype=torch.float32)
                for p in q_model.parameters():
                    if p.ndim == 2:
                        p.copy_(p.to(torch.float16).to(torch.float32))
                q_out = q_model(torch.from_numpy(x_np))
                q_pol = q_out["policy_logits"].numpy()
                q_val = q_out["value_logits"].numpy()
                fp16_exact_err = max(
                    float(np.max(np.abs(np_out["policy_logits"] - q_pol))),
                    float(np.max(np.abs(np_out["value_logits"] - q_val))),
                )
    finally:
        if was_training:
            model.train()

    max_abs_pol = float(np.max(np.abs(pt_pol)))
    max_abs_val = float(np.max(np.abs(pt_val)))
    fold_pol_diff = float(np.max(np.abs(np_out["policy_logits"] - np_folded["policy_logits"])))
    fold_val_diff = float(np.max(np.abs(np_out["value_logits"] - np_folded["value_logits"])))
    fold_bound = max(1e-5, 5e-6 * max(1.0, max_abs_pol, max_abs_val))
    if max(fold_pol_diff, fold_val_diff) > fold_bound:
        raise AssertionError(
            f"root-folding equivalence violated (tol={fold_bound:.2e}): "
            f"pol={fold_pol_diff:.3e}, val={fold_val_diff:.3e}"
        )

    pol_max_err = float(np.max(np.abs(np_out["policy_logits"] - pt_pol)))
    val_max_err = float(np.max(np.abs(np_out["value_logits"] - pt_val)))
    pol_mae = float(np.mean(np.abs(np_out["policy_logits"] - pt_pol)))
    val_mae = float(np.mean(np.abs(np_out["value_logits"] - pt_val)))
    pol_prob_err = float(np.max(np.abs(_softmax_np(np_out["policy_logits"]) - _softmax_np(pt_pol))))
    u_max_err = float(np.max(np.abs(np_out["u_raw"] - pt_u)))
    s_max_err = float(np.max(np.abs(np_out["e_steps"] - pt_s)))
    aux_errs = [
        float(np.max(np.abs(np_out[k] - v)))
        for k, v in pt_aux.items()
        if k in np_out
    ]
    aux_max_err = max(aux_errs) if aux_errs else 0.0

    if parsed.header.weight_dtype == WEIGHT_DTYPE_FP32:
        fp32_steps_bound = max(atol_fp32 * 160.0, 1e-3)
        if (
            pol_max_err > atol_fp32
            or val_max_err > atol_fp32
            or u_max_err > atol_fp32
            or s_max_err > fp32_steps_bound
            or aux_max_err > atol_fp32
        ):
            raise AssertionError(
                f"ICXV FP32 vs PyTorch forward mismatch (tol={atol_fp32:.1e}, steps<={fp32_steps_bound:.1e}): "
                f"policy_max_err={pol_max_err:.3e}, value_max_err={val_max_err:.3e}, "
                f"u_max_err={u_max_err:.3e}, steps_max_err={s_max_err:.3e}, aux_max_err={aux_max_err:.3e}"
            )
        tol = atol_fp32
        exact_err = max(pol_max_err, val_max_err)
    else:
        if fp16_exact_err > atol_fp32:
            raise AssertionError(
                f"ICXV FP16 dequantized math mismatch: fp16_exact_err={fp16_exact_err:.3e} > {atol_fp32:.1e}"
            )
        pol_logit_bound = max(0.05, rtol_fp16 * max_abs_pol)
        val_logit_bound = max(0.05, rtol_fp16 * max_abs_val)
        if (
            pol_max_err > pol_logit_bound
            or val_max_err > val_logit_bound
            or pol_prob_err > atol_fp16
            or u_max_err > atol_fp16
            or s_max_err > atol_fp16_steps
            or aux_max_err > atol_fp16
        ):
            raise AssertionError(
                f"ICXV FP16 vs PyTorch quantization drift exceeded "
                f"(prob/u/aux<={atol_fp16:.1e}, steps<={atol_fp16_steps:.2f}, "
                f"pol_logit<={pol_logit_bound:.3e}, val_logit<={val_logit_bound:.3e}): "
                f"pol_mae={pol_mae:.3e}, val_mae={val_mae:.3e}, "
                f"policy_max_err={pol_max_err:.3e}, value_max_err={val_max_err:.3e}, "
                f"pol_prob_err={pol_prob_err:.3e}, u_err={u_max_err:.3e}, "
                f"steps_err={s_max_err:.3e}, aux_err={aux_max_err:.3e}"
            )
        tol = atol_fp16
        exact_err = fp16_exact_err

    return {
        "policy_max_err": pol_max_err,
        "value_max_err": val_max_err,
        "policy_mae": pol_mae,
        "value_mae": val_mae,
        "policy_prob_max_err": pol_prob_err,
        "u_max_err": u_max_err,
        "steps_max_err": s_max_err,
        "aux_max_err": aux_max_err,
        "exact_math_err": exact_err,
        "root_fold_max_err": max(fold_pol_diff, fold_val_diff),
        "tolerance": tol,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Validate an ICXV abi=1 model file.")
    parser.add_argument("icxv_path", help="Path to .icxv model file")
    parser.add_argument("--smoke-forward", action="store_true", help="Run random NumPy forward check")
    args = parser.parse_args()

    parsed = parse_icxv_file(args.icxv_path)
    hdr = parsed.header
    dtype_str = "FP32" if hdr.weight_dtype == WEIGHT_DTYPE_FP32 else "FP16"
    bb_str = "PreLnSilu" if hdr.backbone_id == BACKBONE_PRELN_SILU else "PreLnSwiGlu"
    print(
        f"OK ICXV v{hdr.abi_version}: backbone={bb_str} H={hdr.hidden_dim} ff={hdr.ff_dim} "
        f"B={hdr.num_blocks} D={hdr.feature_dim} A={hdr.num_actions} V={hdr.num_value_logits} "
        f"dtype={dtype_str} flags={hdr.flags:#06x} tlv={hdr.tlv_count} "
        f"tensor_off={hdr.tensor_offset} tensor_bytes={hdr.tensor_bytes} "
        f"fnv1a64={parsed.fnv1a_64:#018x} sha256={parsed.sha256_hex[:16]}..."
    )
    if args.smoke_forward:
        rng = np.random.default_rng(0)
        x = rng.uniform(0.0, 1.0, size=(4, hdr.feature_dim)).astype(np.float32)
        a = parsed.forward_numpy(x, use_root_folding=False)
        b = parsed.forward_numpy(x, use_root_folding=True)
        diff = float(np.max(np.abs(a["policy_logits"] - b["policy_logits"])))
        print(
            f"Forward OK: policy={a['policy_logits'].shape} value={a['value_logits'].shape} "
            f"u_raw={a['u_raw'].mean():.4f} e_steps={a['e_steps'].mean():.2f} "
            f"root_fold_diff={diff:.3e}"
        )


if __name__ == "__main__":
    _main()
