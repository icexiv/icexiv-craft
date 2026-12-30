"""Shared `.azshard` binary sample shard format (zero-copy mmap, v2 880B + legacy v1 720B).

Exact Little-Endian byte layout shared with the Rust 24T self-play Actor (`azshard.rs`):

32-byte header:
  - [0..4]   magic: [u8; 4] = b"AZS1"
  - [4..8]   version: u32 = 1 (720B) or 2 (880B, default)
  - [8..10]  feature_dim: u16 = 128
  - [10..12] num_actions: u16 = 38
  - [12..16] flags: u32 = 0
  - [16..24] num_records: u64
  - [24..32] reserved: u64 = 0

Fixed-length v2 880-byte record (16-byte aligned, no implicit padding; bytes 0..720 match v1):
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
  - [713..714] train_aux_flags: u1        (bit0=valid Top-10 Q, bit1=reserved)
  - [714..716] pad: u1[2]
  - [716..720] pad2: <u4
  - [720..760] top_q_u: <f4[10]           (root Top-10 Q_u(s,a), strictly is_full==1 & visits>=2)
  - [760..800] top_q_steps: <f4[10]       (reserved wire slot for v2 compat)
  - [800..840] katago_aux: <f4[10]        (reserved wire slot for v2 compat)
  - [840..860] top_visits: <u2[10]        (root visit counts, 0 for unused slots)
  - [860..870] top_act_idx: u1[10]        (action idx 0..37, 255 for unused slots)
  - [870..880] pad_v2: u1[10]
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

AZSHARD_MAGIC = b"AZS1"
AZSHARD_VERSION_V1 = 1
AZSHARD_VERSION_V2 = 2
AZSHARD_VERSION = AZSHARD_VERSION_V2
AZSHARD_HEADER_SIZE = 32
AZSHARD_RECORD_SIZE_V1 = 720
AZSHARD_RECORD_SIZE_V2 = 880
AZSHARD_RECORD_SIZE = AZSHARD_RECORD_SIZE_V2
AZSHARD_FEATURE_DIM = 128
AZSHARD_NUM_ACTIONS = 38
AZSHARD_TOP_Q_K = 10
AZSHARD_KATAGO_AUX_DIM = 10
AZSHARD_EMPTY_ACTION_IDX = 255
AZSHARD_AUX_FLAG_TOP_Q = 1 << 0
AZSHARD_AUX_FLAG_KATAGO = 1 << 1

_HEADER_STRUCT = struct.Struct("<4sIHHIQQ")
assert _HEADER_STRUCT.size == AZSHARD_HEADER_SIZE

RECORD_DTYPE_V1 = np.dtype(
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
assert RECORD_DTYPE_V1.itemsize == AZSHARD_RECORD_SIZE_V1
assert RECORD_DTYPE_V1.itemsize % 16 == 0

RECORD_DTYPE_V2 = np.dtype(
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
        ("train_aux_flags", "u1"),
        ("pad", "u1", (2,)),
        ("pad2", "<u4"),
        ("top_q_u", "<f4", (AZSHARD_TOP_Q_K,)),
        ("top_q_steps", "<f4", (AZSHARD_TOP_Q_K,)),
        ("katago_aux", "<f4", (AZSHARD_KATAGO_AUX_DIM,)),
        ("top_visits", "<u2", (AZSHARD_TOP_Q_K,)),
        ("top_act_idx", "u1", (AZSHARD_TOP_Q_K,)),
        ("pad_v2", "u1", (10,)),
    ],
    align=False,
)
assert RECORD_DTYPE_V2.itemsize == AZSHARD_RECORD_SIZE_V2
assert RECORD_DTYPE_V2.itemsize % 16 == 0

RECORD_DTYPE = RECORD_DTYPE_V2

RECORD_V2_OFFSETS: Dict[str, int] = {
    "features": 0,
    "policy_target": 512,
    "legal_mask": 664,
    "z_mc": 672,
    "v_mix": 676,
    "steps_rem": 680,
    "p_comp": 684,
    "p_full": 688,
    "q_ratio": 692,
    "tiers_hit": 696,
    "sample_weight": 708,
    "is_full_search": 712,
    "train_aux_flags": 713,
    "pad": 714,
    "pad2": 716,
    "top_q_u": 720,
    "top_q_steps": 760,
    "katago_aux": 800,
    "top_visits": 840,
    "top_act_idx": 860,
    "pad_v2": 870,
}
for _fname, _expected_off in RECORD_V2_OFFSETS.items():
    assert RECORD_DTYPE_V2.fields[_fname][1] == _expected_off, (
        f"AZS1 v2 offset mismatch for {_fname}: "
        f"{RECORD_DTYPE_V2.fields[_fname][1]} != {_expected_off}"
    )


def record_size_for_version(version: int) -> int:
    if version == AZSHARD_VERSION_V1:
        return AZSHARD_RECORD_SIZE_V1
    if version == AZSHARD_VERSION_V2:
        return AZSHARD_RECORD_SIZE_V2
    raise ValueError(f"unsupported azshard version: {version}")


def record_dtype_for_version(version: int) -> np.dtype:
    if version == AZSHARD_VERSION_V1:
        return RECORD_DTYPE_V1
    if version == AZSHARD_VERSION_V2:
        return RECORD_DTYPE_V2
    raise ValueError(f"unsupported azshard version: {version}")


@dataclass(frozen=True)
class AzShardHeader:
    magic: bytes = AZSHARD_MAGIC
    version: int = AZSHARD_VERSION
    feature_dim: int = AZSHARD_FEATURE_DIM
    num_actions: int = AZSHARD_NUM_ACTIONS
    flags: int = 0
    num_records: int = 0
    reserved: int = 0

    @property
    def record_size(self) -> int:
        return record_size_for_version(self.version)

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
        if self.version not in (AZSHARD_VERSION_V1, AZSHARD_VERSION_V2):
            raise ValueError(
                f"unsupported azshard version: {self.version} "
                f"(expected {AZSHARD_VERSION_V1} or {AZSHARD_VERSION_V2})"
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


def empty_records(num_records: int, *, version: int = AZSHARD_VERSION) -> np.ndarray:
    """Allocate a zero-initialized structured numpy array of `num_records` records."""
    dt = record_dtype_for_version(version)
    arr = np.zeros(int(num_records), dtype=dt)
    if version == AZSHARD_VERSION_V2 and arr.size > 0:
        arr["top_act_idx"] = AZSHARD_EMPTY_ACTION_IDX
    return arr


def promote_records_to_v2(records: np.ndarray) -> np.ndarray:
    """Ensure a structured shard array uses `RECORD_DTYPE_V2` (zero-fills aux on legacy v1)."""
    if records.dtype == RECORD_DTYPE_V2:
        return np.array(records, copy=True)
    if records.dtype != RECORD_DTYPE_V1:
        raise ValueError(f"unsupported shard record dtype: {records.dtype}")
    out = empty_records(len(records), version=AZSHARD_VERSION_V2)
    if len(records) == 0:
        return out
    for field in (
        "features",
        "policy_target",
        "legal_mask",
        "z_mc",
        "v_mix",
        "steps_rem",
        "p_comp",
        "p_full",
        "q_ratio",
        "tiers_hit",
        "sample_weight",
        "is_full_search",
    ):
        out[field] = records[field]
    out["train_aux_flags"] = 0
    return out


def write_shard(
    path: Union[str, Path],
    records: np.ndarray,
    *,
    flags: int = 0,
    version: Optional[int] = None,
    atomic: bool = True,
) -> AzShardHeader:
    """Write a `.azshard` file from a `RECORD_DTYPE_V2` (or `RECORD_DTYPE_V1`) structured array."""
    if version is None:
        resolved_ver = (
            AZSHARD_VERSION_V1 if records.dtype == RECORD_DTYPE_V1 else AZSHARD_VERSION_V2
        )
    else:
        resolved_ver = int(version)
    dt = record_dtype_for_version(resolved_ver)
    arr = np.ascontiguousarray(records, dtype=dt)
    if arr.ndim != 1:
        raise ValueError(f"records must be 1-D, got shape {arr.shape}")

    hdr = AzShardHeader(version=resolved_ver, flags=flags, num_records=int(arr.shape[0]))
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
    """Read and validate the 32-byte `.azshard` header and exact file byte length."""
    p = Path(path)
    with open(p, "rb") as f:
        raw = f.read(AZSHARD_HEADER_SIZE)
    hdr = AzShardHeader.unpack(raw)
    expected_size = AZSHARD_HEADER_SIZE + hdr.num_records * hdr.record_size
    actual_size = p.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"azshard size mismatch for {p}: file has {actual_size}B, "
            f"header expects {expected_size}B ({hdr.num_records} records * {hdr.record_size}B)"
        )
    return hdr


def open_shard_mmap(
    path: Union[str, Path],
    mode: str = "r",
) -> Tuple[AzShardHeader, np.ndarray]:
    """Open a `.azshard` (v1 or v2) file via zero-copy `np.memmap`."""
    p = Path(path)
    hdr = read_shard_header(p)
    dt = record_dtype_for_version(hdr.version)
    if hdr.num_records == 0:
        return hdr, np.empty((0,), dtype=dt)
    mm = np.memmap(
        p,
        dtype=dt,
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
    """Zero-copy mmap reader spanning one or more `.azshard` (v1 and/or v2) files.

    Always returns unified `RECORD_DTYPE_V2` batches from `take()` / `load_all()`,
    transparently promoting legacy v1 shards with `train_aux_flags = 0`.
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
        """Gather arbitrary global record indices into a contiguous `RECORD_DTYPE_V2` batch."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError(f"indices must be 1-D, got shape {idx.shape}")
        if idx.size == 0:
            return np.empty((0,), dtype=RECORD_DTYPE_V2)
        if len(self.shards) == 1:
            return promote_records_to_v2(self.shards[0][idx])

        out = empty_records(idx.shape[0], version=AZSHARD_VERSION_V2)
        shard_ids = np.searchsorted(self._offsets[1:], idx, side="right")
        for s_id in np.unique(shard_ids):
            pos = np.nonzero(shard_ids == s_id)[0]
            local_idx = idx[pos] - self._offsets[s_id]
            out[pos] = promote_records_to_v2(self.shards[int(s_id)][local_idx])
        return out

    def load_all(self) -> np.ndarray:
        """Concatenate all records into a single in-memory `RECORD_DTYPE_V2` structured array."""
        if len(self.shards) == 1:
            return promote_records_to_v2(self.shards[0])
        non_empty = [promote_records_to_v2(s) for s in self.shards if len(s) > 0]
        if not non_empty:
            return np.empty((0,), dtype=RECORD_DTYPE_V2)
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
    version: int = AZSHARD_VERSION,
) -> AzShardHeader:
    """Generate a learnable synthetic `.azshard` file for smoke tests and unit tests.

    Produces structured 128-D observations (including FiLM condition slots `[121..126]`),
    correlated teacher policy/value/steps/aux targets, realistic >80-step episodes up to
    155 steps, KataGo Playout Cap `is_full_search` flags, and (for v2) Top-10 `Q_u(s,a)` labels.
    """
    rng = np.random.default_rng(seed)
    n = int(num_records)
    rec = empty_records(n, version=version)
    if n == 0:
        return write_shard(path, rec, version=version)

    # Fixed teacher projections for deterministic learnable signal across shards.
    teacher_rng = np.random.default_rng(20261227)
    w_pol = teacher_rng.normal(0.0, 0.55, size=(AZSHARD_FEATURE_DIM, AZSHARD_NUM_ACTIONS)).astype(
        np.float32
    )
    w_u = teacher_rng.normal(0.0, 0.40, size=(AZSHARD_FEATURE_DIM,)).astype(np.float32)
    w_s = teacher_rng.normal(0.0, 0.35, size=(AZSHARD_FEATURE_DIM,)).astype(np.float32)
    w_aux = teacher_rng.normal(0.0, 0.35, size=(AZSHARD_FEATURE_DIM, 6)).astype(np.float32)
    w_qu = teacher_rng.normal(0.0, 0.35, size=(AZSHARD_FEATURE_DIM, AZSHARD_NUM_ACTIONS)).astype(
        np.float32
    )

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

    if version == AZSHARD_VERSION_V2:
        q_u_all = 1.0 / (1.0 + np.exp(-np.clip(feats @ w_qu, -5.0, 5.0))).astype(np.float32)

        aux_flags = np.zeros(n, dtype=np.uint8)
        top_act = np.full((n, AZSHARD_TOP_Q_K), AZSHARD_EMPTY_ACTION_IDX, dtype=np.uint8)
        top_vis = np.zeros((n, AZSHARD_TOP_Q_K), dtype=np.uint16)
        top_qu = np.zeros((n, AZSHARD_TOP_Q_K), dtype=np.float32)

        for i in range(n):
            if is_full[i] == 0:
                continue
            legal_ids = np.nonzero(legal_bool[i])[0]
            k_keep = min(AZSHARD_TOP_Q_K, legal_ids.size)
            order = legal_ids[np.argsort(-probs[i, legal_ids])[:k_keep]]
            vis = np.maximum(2, np.round(probs[i, order] * 256.0).astype(np.int64))
            vis = np.minimum(vis, 65535).astype(np.uint16)
            top_act[i, :k_keep] = order.astype(np.uint8)
            top_vis[i, :k_keep] = vis
            top_qu[i, :k_keep] = q_u_all[i, order]
            aux_flags[i] |= AZSHARD_AUX_FLAG_TOP_Q

        rec["train_aux_flags"] = aux_flags
        rec["top_act_idx"] = top_act
        rec["top_visits"] = top_vis
        rec["top_q_u"] = top_qu
        rec["top_q_steps"] = 0.0
        rec["katago_aux"] = 0.0
        rec["pad2"] = 0
        rec["pad_v2"] = 0

    return write_shard(path, rec, version=version)
