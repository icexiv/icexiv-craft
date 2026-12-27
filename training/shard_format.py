"""Shared `.azshard` v1 binary sample shard format (zero-copy mmap).

Exact Little-Endian byte layout shared with the Rust 24T self-play Actor (`azshard.rs`):

32-byte header:
  - [0..4]   magic: [u8; 4] = b"AZS1"
  - [4..8]   version: u32 = 1
  - [8..10]  feature_dim: u16 = 128
  - [10..12] num_actions: u16 = 38
  - [12..16] flags: u32 = 0
  - [16..24] num_records: u64
  - [24..32] reserved: u64 = 0

Fixed-length 720-byte record (16-byte aligned, no implicit padding):
  - [0..512]   features: <f4[128]
  - [512..664] policy_target: <f4[38]     (Gumbel improved policy pi_improved)
  - [664..672] legal_mask: <u8            (u64 bitmask, up to 64 actions)
  - [672..676] z_mc: <f4                  (true terminal utility)
  - [676..680] v_mix: <f4                 (search root mixed value)
  - [680..684] steps_rem: <f4             (true remaining steps, uncapped)
  - [684..688] p_comp: <f4
  - [688..692] p_full: <f4
  - [692..696] q_ratio: <f4
  - [696..708] tiers_hit: <f4[3]
  - [708..712] sample_weight: <f4
  - [712..713] is_full_search: u1         (KataGo Playout Cap: 1=policy+value, 0=value/steps/aux only)
  - [713..720] pad: u1[7]
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple, Union

import numpy as np

AZSHARD_MAGIC = b"AZS1"
AZSHARD_VERSION = 1
AZSHARD_HEADER_SIZE = 32
AZSHARD_RECORD_SIZE = 720
AZSHARD_FEATURE_DIM = 128
AZSHARD_NUM_ACTIONS = 38

_HEADER_STRUCT = struct.Struct("<4sIHHIQQ")
assert _HEADER_STRUCT.size == AZSHARD_HEADER_SIZE

RECORD_DTYPE = np.dtype(
    [
        ("features", "<f4", (AZSHARD_FEATURE_DIM,)),
        ("policy_target", "<f4", (AZSHARD_NUM_ACTIONS,)),
        ("legal_mask", "<u8"),
        ("z_mc", "<f4"),
        ("v_mix", "<f4"),
        ("steps_rem", "<f4"),
        ("p_comp", "<f4"),
        ("p_full", "<f4"),
        ("q_ratio", "<f4"),
        ("tiers_hit", "<f4", (3,)),
        ("sample_weight", "<f4"),
        ("is_full_search", "u1"),
        ("pad", "u1", (7,)),
    ],
    align=False,
)
assert RECORD_DTYPE.itemsize == AZSHARD_RECORD_SIZE
assert RECORD_DTYPE.itemsize % 16 == 0


@dataclass(frozen=True)
class AzShardHeader:
    magic: bytes = AZSHARD_MAGIC
    version: int = AZSHARD_VERSION
    feature_dim: int = AZSHARD_FEATURE_DIM
    num_actions: int = AZSHARD_NUM_ACTIONS
    flags: int = 0
    num_records: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        self.validate()
        return _HEADER_STRUCT.pack(
            self.magic,
            self.version,
            self.feature_dim,
            self.num_actions,
            self.flags,
            self.num_records,
            self.reserved,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "AzShardHeader":
        if len(data) < AZSHARD_HEADER_SIZE:
            raise ValueError(
                f"azshard header truncated: expected {AZSHARD_HEADER_SIZE}B, got {len(data)}B"
            )
        magic, version, feature_dim, num_actions, flags, num_records, reserved = (
            _HEADER_STRUCT.unpack_from(data, 0)
        )
        hdr = cls(
            magic=magic,
            version=version,
            feature_dim=feature_dim,
            num_actions=num_actions,
            flags=flags,
            num_records=num_records,
            reserved=reserved,
        )
        hdr.validate()
        return hdr

    def validate(self) -> None:
        if self.magic != AZSHARD_MAGIC:
            raise ValueError(f"invalid azshard magic: {self.magic!r} != {AZSHARD_MAGIC!r}")
        if self.version != AZSHARD_VERSION:
            raise ValueError(
                f"unsupported azshard version: {self.version} != {AZSHARD_VERSION}"
            )
        if self.feature_dim != AZSHARD_FEATURE_DIM:
            raise ValueError(
                f"unexpected azshard feature_dim: {self.feature_dim} != {AZSHARD_FEATURE_DIM}"
            )
        if self.num_actions != AZSHARD_NUM_ACTIONS:
            raise ValueError(
                f"unexpected azshard num_actions: {self.num_actions} != {AZSHARD_NUM_ACTIONS}"
            )
        if self.reserved != 0:
            raise ValueError(f"non-zero azshard reserved header field: {self.reserved}")


def empty_records(num_records: int) -> np.ndarray:
    """Allocate a zero-initialized structured numpy array of `num_records` records."""
    return np.zeros(int(num_records), dtype=RECORD_DTYPE)


def write_shard(
    path: Union[str, Path],
    records: np.ndarray,
    *,
    flags: int = 0,
    atomic: bool = True,
) -> AzShardHeader:
    """Write a `.azshard` file from a `RECORD_DTYPE` structured numpy array."""
    arr = np.ascontiguousarray(records, dtype=RECORD_DTYPE)
    if arr.ndim != 1:
        raise ValueError(f"records must be 1-D, got shape {arr.shape}")

    hdr = AzShardHeader(flags=flags, num_records=int(arr.shape[0]))
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    target = out_path.with_suffix(out_path.suffix + ".tmp") if atomic else out_path
    with open(target, "wb") as f:
        f.write(hdr.pack())
        if arr.size > 0:
            f.write(arr.tobytes(order="C"))
        f.flush()
    if atomic:
        os.replace(target, out_path)
    return hdr


def read_shard_header(path: Union[str, Path]) -> AzShardHeader:
    """Read and validate only the 32-byte `.azshard` header."""
    p = Path(path)
    with open(p, "rb") as f:
        raw = f.read(AZSHARD_HEADER_SIZE)
    hdr = AzShardHeader.unpack(raw)
    expected_size = AZSHARD_HEADER_SIZE + hdr.num_records * AZSHARD_RECORD_SIZE
    actual_size = p.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"azshard size mismatch for {p}: file has {actual_size}B, "
            f"header expects {expected_size}B ({hdr.num_records} records)"
        )
    return hdr


def open_shard_mmap(
    path: Union[str, Path],
    mode: str = "r",
) -> Tuple[AzShardHeader, np.ndarray]:
    """Open a `.azshard` file via zero-copy `np.memmap`."""
    p = Path(path)
    hdr = read_shard_header(p)
    if hdr.num_records == 0:
        return hdr, np.empty((0,), dtype=RECORD_DTYPE)
    mm = np.memmap(
        p,
        dtype=RECORD_DTYPE,
        mode=mode,
        offset=AZSHARD_HEADER_SIZE,
        shape=(hdr.num_records,),
    )
    return hdr, mm


def decode_legal_mask(
    legal_mask_u64: np.ndarray,
    num_actions: int = AZSHARD_NUM_ACTIONS,
) -> np.ndarray:
    """Decode uint64 bitmasks `[N]` into boolean legal action masks `[N, num_actions]`."""
    masks = np.asarray(legal_mask_u64, dtype=np.uint64)
    shifts = np.arange(num_actions, dtype=np.uint64)
    return ((masks[:, None] >> shifts[None, :]) & np.uint64(1)) != 0


def encode_legal_mask(legal_bool: np.ndarray) -> np.ndarray:
    """Encode boolean legal action masks `[N, A]` (A <= 64) into uint64 bitmasks `[N]`."""
    arr = np.asarray(legal_bool, dtype=np.bool_)
    if arr.ndim != 2 or arr.shape[1] > 64:
        raise ValueError(f"expected shape [N, <=64], got {arr.shape}")
    shifts = np.arange(arr.shape[1], dtype=np.uint64)
    bits = arr.astype(np.uint64) << shifts[None, :]
    return np.bitwise_or.reduce(bits, axis=1)


class MultiShardReader:
    """Zero-copy mmap reader spanning one or more `.azshard` files.

    Supports global indexing and vectorized mini-batch slicing without loading
    entire shards into RAM.
    """

    def __init__(self, paths: Sequence[Union[str, Path]]):
        resolved = [Path(p) for p in paths]
        if not resolved:
            raise ValueError("MultiShardReader requires at least one .azshard path")
        self.paths: List[Path] = resolved
        self.headers: List[AzShardHeader] = []
        self.shards: List[np.ndarray] = []
        offsets: List[int] = [0]
        for p in resolved:
            hdr, mm = open_shard_mmap(p, mode="r")
            self.headers.append(hdr)
            self.shards.append(mm)
            offsets.append(offsets[-1] + hdr.num_records)
        self._offsets = np.asarray(offsets, dtype=np.int64)
        self._total = int(offsets[-1])

    def __len__(self) -> int:
        return self._total

    def close(self) -> None:
        for mm in self.shards:
            if isinstance(mm, np.memmap) and mm._mmap is not None:
                mm._mmap.close()
        self.shards.clear()

    def __enter__(self) -> "MultiShardReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def take(self, indices: np.ndarray) -> np.ndarray:
        """Gather arbitrary global record indices into a contiguous `RECORD_DTYPE` batch."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError(f"indices must be 1-D, got shape {idx.shape}")
        if idx.size == 0:
            return np.empty((0,), dtype=RECORD_DTYPE)
        if len(self.shards) == 1:
            return np.array(self.shards[0][idx], copy=True)

        out = np.empty(idx.shape[0], dtype=RECORD_DTYPE)
        shard_ids = np.searchsorted(self._offsets[1:], idx, side="right")
        for s_id in np.unique(shard_ids):
            pos = np.nonzero(shard_ids == s_id)[0]
            local_idx = idx[pos] - self._offsets[s_id]
            out[pos] = self.shards[int(s_id)][local_idx]
        return out

    def load_all(self) -> np.ndarray:
        """Concatenate all records into a single in-memory structured array."""
        if len(self.shards) == 1:
            return np.array(self.shards[0], copy=True)
        non_empty = [s for s in self.shards if len(s) > 0]
        if not non_empty:
            return np.empty((0,), dtype=RECORD_DTYPE)
        return np.concatenate(non_empty, axis=0)


def discover_shards(inputs: Iterable[Union[str, Path]]) -> List[Path]:
    """Expand files, directories, and glob patterns into sorted `.azshard` paths."""
    found: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found.extend(sorted(p.glob("*.azshard")))
        elif p.is_file():
            found.append(p)
        else:
            matches = sorted(Path().glob(str(item)))
            found.extend(m for m in matches if m.is_file())
    # Deduplicate preserving order
    seen = set()
    unique: List[Path] = []
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def generate_synthetic_shard(
    path: Union[str, Path],
    num_records: int,
    *,
    seed: int = 42,
    full_search_ratio: float = 0.25,
) -> AzShardHeader:
    """Generate a learnable synthetic `.azshard` file for smoke tests and unit tests.

    Produces structured 128-D observations (including FiLM condition slots `[121..126]`),
    correlated teacher policy/value/steps/aux targets, realistic >80-step episodes up to
    155 steps, and KataGo Playout Cap `is_full_search` flags.
    """
    rng = np.random.default_rng(seed)
    n = int(num_records)
    rec = empty_records(n)
    if n == 0:
        return write_shard(path, rec)

    # Fixed teacher projections for deterministic learnable signal across shards.
    teacher_rng = np.random.default_rng(20261227)
    w_pol = teacher_rng.normal(0.0, 0.55, size=(AZSHARD_FEATURE_DIM, AZSHARD_NUM_ACTIONS)).astype(
        np.float32
    )
    w_u = teacher_rng.normal(0.0, 0.40, size=(AZSHARD_FEATURE_DIM,)).astype(np.float32)
    w_s = teacher_rng.normal(0.0, 0.35, size=(AZSHARD_FEATURE_DIM,)).astype(np.float32)
    w_aux = teacher_rng.normal(0.0, 0.35, size=(AZSHARD_FEATURE_DIM, 6)).astype(np.float32)

    feats = np.zeros((n, AZSHARD_FEATURE_DIM), dtype=np.float32)
    # Continuous physics-like ratios in [0, 1.5]
    feats[:, :26] = rng.uniform(0.0, 1.2, size=(n, 26)).astype(np.float32)
    # Sparse binary buff / flag features
    feats[:, 26:109] = (rng.random((n, 83)) < 0.18).astype(np.float32)
    # Static context + condition distribution
    feats[:, 109:121] = rng.dirichlet(np.ones(12), size=n).astype(np.float32)
    # FiLM condition slice [121..126] = [w_hq, w_1, w_2, w_3, u]
    w_simplex = rng.dirichlet(np.array([1.0, 1.0, 1.0, 1.0]), size=n).astype(np.float32)
    speed_u = rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32)
    feats[:, 121:125] = w_simplex
    feats[:, 125:126] = speed_u
    feats[:, 126:128] = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)

    # Legal action mask: always allow at least 6 actions so softmax is well-defined
    legal_bool = rng.random((n, AZSHARD_NUM_ACTIONS)) < 0.55
    legal_bool[:, :6] = True

    # Teacher policy logits + FiLM-like condition interaction
    cond_mod = 1.0 + 0.35 * (speed_u - 0.5)
    raw_logits = (feats @ w_pol) * cond_mod
    raw_logits = np.where(legal_bool, raw_logits, -1e9)
    raw_logits = raw_logits - raw_logits.max(axis=1, keepdims=True)
    probs = np.exp(raw_logits) * legal_bool
    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)

    # Value / steps / aux targets
    u_true = 1.0 / (1.0 + np.exp(-np.clip(feats @ w_u + 0.5 * (w_simplex[:, 0] - 0.25), -6.0, 6.0)))
    z_mc = np.clip(u_true + rng.normal(0.0, 0.08, size=n), 0.0, 1.0).astype(np.float32)
    v_mix = np.clip(u_true + rng.normal(0.0, 0.03, size=n), 0.0, 1.0).astype(np.float32)

    # Remaining steps spanning 1..155 (including >80 long crafts, modulated by speed_u)
    base_steps = 15.0 + 135.0 * (1.0 / (1.0 + np.exp(-np.clip(feats @ w_s - 0.6 * speed_u[:, 0], -5.0, 5.0))))
    steps_rem = np.clip(base_steps + rng.normal(0.0, 3.0, size=n), 1.0, 155.0).astype(np.float32)

    aux_p = 1.0 / (1.0 + np.exp(-np.clip(feats @ w_aux, -5.0, 5.0))).astype(np.float32)
    is_full = (rng.random(n) < full_search_ratio).astype(np.uint8)
    # Guarantee at least one full-search sample when ratio > 0 and n > 0
    if full_search_ratio > 0.0 and is_full.sum() == 0:
        is_full[0] = 1

    rec["features"] = feats
    rec["policy_target"] = probs.astype(np.float32)
    rec["legal_mask"] = encode_legal_mask(legal_bool)
    rec["z_mc"] = z_mc
    rec["v_mix"] = v_mix
    rec["steps_rem"] = steps_rem
    rec["p_comp"] = aux_p[:, 0]
    rec["p_full"] = aux_p[:, 1]
    rec["q_ratio"] = aux_p[:, 2]
    rec["tiers_hit"] = aux_p[:, 3:6]
    rec["sample_weight"] = np.ones(n, dtype=np.float32)
    rec["is_full_search"] = is_full
    rec["pad"] = 0

    return write_shard(path, rec)
