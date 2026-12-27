"""Shared `.azppo` (`AZP1`) binary PPO rollout format (zero-copy mmap + GPU loader).

Exact Little-Endian byte layout shared with Rust `azppo.rs` (`v1_ab_contracts.md`):

32-byte header (`<4sIIIIIQ`):
  - [0..4]   magic: [u8; 4] = b"AZP1"
  - [4..8]   version: u32 = 1
  - [8..12]  record_bytes: u32 = 608 (strictly 16-byte aligned)
  - [12..16] feature_dim: u32 = 128
  - [16..20] num_actions: u32 = 38
  - [20..24] flags: u32 = 0
  - [24..32] record_count: u64

Fixed-length 608-byte record (`#[repr(C)]`, Little-Endian, zero undefined padding):
  - [0..512]   features: <f4[128]
  - [512..520] legal_mask: <u8            (u64 bitmask, bit a=1 means action a legal)
  - [520..524] action_idx: <u4            (executed action index 0..37)
  - [524..528] flags: <u4                 (bit0=busted, bit1=truncated, bit2=completed, bit3=full_goal)
  - [528..532] old_logp: <f4              (behavior policy log pi_old(a|s) over legal_mask)
  - [532..536] old_value: <f4             (critic u_mean(s) at collection time)
  - [536..540] advantage: <f4             (GAE advantage with shaping + penalties)
  - [540..544] z_mc: <f4                  (strictly unbiased terminal utility in [0, 1])
  - [544..548] steps_rem: <f4             (remaining steps; 120.0 on truncated episodes)
  - [548..552] sample_weight: <f4         (default 1.0)
  - [552..576] aux_targets: <f4[6]        ([p_comp, p_full, q_ratio, t1, t2, t3])
  - [576..580] episode_id: <u4
  - [580..582] step_idx: <u2
  - [582..583] bucket_id: u1
  - [583..608] reserved: u1[25]           (all-zero padding)
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from training.shard_format import decode_legal_mask, encode_legal_mask

AZPPO_MAGIC = b"AZP1"
AZPPO_VERSION = 1
AZPPO_HEADER_SIZE = 32
AZPPO_RECORD_SIZE = 608
AZPPO_FEATURE_DIM = 128
AZPPO_NUM_ACTIONS = 38
AZPPO_NUM_AUX = 6

PPO_FLAG_BUSTED = 1 << 0
PPO_FLAG_TRUNCATED = 1 << 1
PPO_FLAG_COMPLETED = 1 << 2
PPO_FLAG_FULL_GOAL = 1 << 3

_HEADER_STRUCT = struct.Struct("<4sIIIIIQ")
assert _HEADER_STRUCT.size == AZPPO_HEADER_SIZE

PPO_RECORD_DTYPE = np.dtype(
    [
        ("features", "<f4", (AZPPO_FEATURE_DIM,)),
        ("legal_mask", "<u8"),
        ("action_idx", "<u4"),
        ("flags", "<u4"),
        ("old_logp", "<f4"),
        ("old_value", "<f4"),
        ("advantage", "<f4"),
        ("z_mc", "<f4"),
        ("steps_rem", "<f4"),
        ("sample_weight", "<f4"),
        ("aux_targets", "<f4", (AZPPO_NUM_AUX,)),
        ("episode_id", "<u4"),
        ("step_idx", "<u2"),
        ("bucket_id", "u1"),
        ("reserved", "u1", (25,)),
    ],
    align=False,
)

PPO_RECORD_OFFSETS: Dict[str, int] = {
    "features": 0,
    "legal_mask": 512,
    "action_idx": 520,
    "flags": 524,
    "old_logp": 528,
    "old_value": 532,
    "advantage": 536,
    "z_mc": 540,
    "steps_rem": 544,
    "sample_weight": 548,
    "aux_targets": 552,
    "episode_id": 576,
    "step_idx": 580,
    "bucket_id": 582,
    "reserved": 583,
}

assert PPO_RECORD_DTYPE.itemsize == AZPPO_RECORD_SIZE
assert PPO_RECORD_DTYPE.itemsize == 608
assert PPO_RECORD_DTYPE.itemsize % 16 == 0
for _field_name, _expected_offset in PPO_RECORD_OFFSETS.items():
    assert PPO_RECORD_DTYPE.fields[_field_name][1] == _expected_offset, (
        f"AZP1 offset mismatch for {_field_name}: "
        f"{PPO_RECORD_DTYPE.fields[_field_name][1]} != {_expected_offset}"
    )


@dataclass(frozen=True)
class AzPpoHeader:
    magic: bytes = AZPPO_MAGIC
    version: int = AZPPO_VERSION
    record_bytes: int = AZPPO_RECORD_SIZE
    feature_dim: int = AZPPO_FEATURE_DIM
    num_actions: int = AZPPO_NUM_ACTIONS
    flags: int = 0
    record_count: int = 0

    def pack(self) -> bytes:
        self.validate()
        return _HEADER_STRUCT.pack(
            self.magic,
            self.version,
            self.record_bytes,
            self.feature_dim,
            self.num_actions,
            self.flags,
            self.record_count,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "AzPpoHeader":
        if len(data) < AZPPO_HEADER_SIZE:
            raise ValueError(
                f"azppo header truncated: expected {AZPPO_HEADER_SIZE}B, got {len(data)}B"
            )
        (
            magic,
            version,
            record_bytes,
            feature_dim,
            num_actions,
            flags,
            record_count,
        ) = _HEADER_STRUCT.unpack_from(data, 0)
        hdr = cls(
            magic=magic,
            version=version,
            record_bytes=record_bytes,
            feature_dim=feature_dim,
            num_actions=num_actions,
            flags=flags,
            record_count=record_count,
        )
        hdr.validate()
        return hdr

    def validate(self) -> None:
        if self.magic != AZPPO_MAGIC:
            raise ValueError(f"invalid azppo magic: {self.magic!r} != {AZPPO_MAGIC!r}")
        if self.version != AZPPO_VERSION:
            raise ValueError(
                f"unsupported azppo version: {self.version} != {AZPPO_VERSION}"
            )
        if self.record_bytes != AZPPO_RECORD_SIZE:
            raise ValueError(
                f"unexpected azppo record_bytes: {self.record_bytes} != {AZPPO_RECORD_SIZE}"
            )
        if self.feature_dim != AZPPO_FEATURE_DIM:
            raise ValueError(
                f"unexpected azppo feature_dim: {self.feature_dim} != {AZPPO_FEATURE_DIM}"
            )
        if self.num_actions != AZPPO_NUM_ACTIONS:
            raise ValueError(
                f"unexpected azppo num_actions: {self.num_actions} != {AZPPO_NUM_ACTIONS}"
            )


def empty_ppo_records(num_records: int) -> np.ndarray:
    """Allocate a zero-initialized structured numpy array of `num_records` AZP1 records."""
    return np.zeros(int(num_records), dtype=PPO_RECORD_DTYPE)


def write_azppo(
    path: Union[str, Path],
    records: np.ndarray,
    *,
    flags: int = 0,
    atomic: bool = True,
) -> AzPpoHeader:
    """Write a `.azppo` (`AZP1`) file from a `PPO_RECORD_DTYPE` structured numpy array."""
    arr = np.ascontiguousarray(records, dtype=PPO_RECORD_DTYPE)
    if arr.ndim != 1:
        raise ValueError(f"records must be 1-D, got shape {arr.shape}")

    hdr = AzPpoHeader(flags=flags, record_count=int(arr.shape[0]))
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


def read_azppo_header(path: Union[str, Path]) -> AzPpoHeader:
    """Read and validate the 32-byte `AZP1` header and exact file byte length."""
    p = Path(path)
    with open(p, "rb") as f:
        raw = f.read(AZPPO_HEADER_SIZE)
    hdr = AzPpoHeader.unpack(raw)
    expected_size = AZPPO_HEADER_SIZE + hdr.record_count * AZPPO_RECORD_SIZE
    actual_size = p.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"azppo size mismatch for {p}: file has {actual_size}B, "
            f"header expects {expected_size}B ({hdr.record_count} records)"
        )
    return hdr


def open_azppo_mmap(
    path: Union[str, Path],
    mode: str = "r",
) -> Tuple[AzPpoHeader, np.ndarray]:
    """Open a `.azppo` file via zero-copy `np.memmap`."""
    p = Path(path)
    hdr = read_azppo_header(p)
    if hdr.record_count == 0:
        return hdr, np.empty((0,), dtype=PPO_RECORD_DTYPE)
    mm = np.memmap(
        p,
        dtype=PPO_RECORD_DTYPE,
        mode=mode,
        offset=AZPPO_HEADER_SIZE,
        shape=(hdr.record_count,),
    )
    return hdr, mm


def ppo_records_to_tensors(
    batch: np.ndarray,
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> Dict[str, torch.Tensor]:
    """Convert a structured `PPO_RECORD_DTYPE` numpy array to device tensors."""
    features = torch.from_numpy(np.ascontiguousarray(batch["features"], dtype=np.float32))
    legal_mask = torch.from_numpy(decode_legal_mask(batch["legal_mask"], AZPPO_NUM_ACTIONS))
    action_idx = torch.from_numpy(np.ascontiguousarray(batch["action_idx"], dtype=np.int64))
    flags = torch.from_numpy(np.ascontiguousarray(batch["flags"], dtype=np.int64))
    old_logp = torch.from_numpy(np.ascontiguousarray(batch["old_logp"], dtype=np.float32))
    old_value = torch.from_numpy(np.ascontiguousarray(batch["old_value"], dtype=np.float32))
    advantage = torch.from_numpy(np.ascontiguousarray(batch["advantage"], dtype=np.float32))
    z_mc = torch.from_numpy(np.ascontiguousarray(batch["z_mc"], dtype=np.float32))
    steps_rem = torch.from_numpy(np.ascontiguousarray(batch["steps_rem"], dtype=np.float32))
    sample_weight = torch.from_numpy(
        np.ascontiguousarray(batch["sample_weight"], dtype=np.float32)
    )
    aux_targets = torch.from_numpy(
        np.ascontiguousarray(batch["aux_targets"], dtype=np.float32)
    )

    tensors = {
        "features": features,
        "legal_mask": legal_mask,
        "action_idx": action_idx,
        "flags": flags,
        "old_logp": old_logp,
        "old_value": old_value,
        "advantage": advantage,
        "z_mc": z_mc,
        "steps_rem": steps_rem,
        "sample_weight": sample_weight,
        "aux_targets": aux_targets,
    }
    if device.type == "cuda":
        return {
            k: v.pin_memory().to(device, non_blocking=non_blocking)
            for k, v in tensors.items()
        }
    return {k: v.to(device) for k, v in tensors.items()}


class AzPpoGpuBatchSampler:
    """High-throughput GPU-preloaded mini-batch sampler for `.azppo` tensors (400k+ sps)."""

    def __init__(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        batch_size: int = 2048,
        seed: int = 42,
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self.tensors = tensors
        self.batch_size = int(batch_size)
        self.num_samples = int(tensors["features"].shape[0])
        self.device = tensors["features"].device
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))

    def __len__(self) -> int:
        return self.num_samples

    @property
    def steps_per_epoch(self) -> int:
        if self.num_samples == 0:
            return 0
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def iter_epoch(self, *, shuffle: bool = True) -> Iterator[Dict[str, torch.Tensor]]:
        n = self.num_samples
        if n == 0:
            return
        if shuffle:
            perm = torch.randperm(n, device=self.device, generator=self._gen)
            for start in range(0, n, self.batch_size):
                idx = perm[start : min(n, start + self.batch_size)]
                yield {k: v.index_select(0, idx) for k, v in self.tensors.items()}
        else:
            for start in range(0, n, self.batch_size):
                end = min(n, start + self.batch_size)
                yield {k: v[start:end] for k, v in self.tensors.items()}


class AzPpoReader:
    """Zero-copy mmap reader spanning one or more `.azppo` (`AZP1`) files."""

    def __init__(self, paths: Union[str, Path, Sequence[Union[str, Path]]]):
        if isinstance(paths, (str, Path)):
            resolved = [Path(paths)]
        else:
            resolved = [Path(p) for p in paths]
        if not resolved:
            raise ValueError("AzPpoReader requires at least one .azppo path")
        self.paths: List[Path] = resolved
        self.headers: List[AzPpoHeader] = []
        self.shards: List[np.ndarray] = []
        offsets: List[int] = [0]
        for p in resolved:
            hdr, mm = open_azppo_mmap(p, mode="r")
            self.headers.append(hdr)
            self.shards.append(mm)
            offsets.append(offsets[-1] + hdr.record_count)
        self._offsets = np.asarray(offsets, dtype=np.int64)
        self._total = int(offsets[-1])

    def __len__(self) -> int:
        return self._total

    def close(self) -> None:
        for mm in self.shards:
            if isinstance(mm, np.memmap) and mm._mmap is not None:
                mm._mmap.close()
        self.shards.clear()

    def __enter__(self) -> "AzPpoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def take(self, indices: np.ndarray) -> np.ndarray:
        """Gather arbitrary global record indices into a contiguous `PPO_RECORD_DTYPE` batch."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError(f"indices must be 1-D, got shape {idx.shape}")
        if idx.size == 0:
            return np.empty((0,), dtype=PPO_RECORD_DTYPE)
        if len(self.shards) == 1:
            return np.array(self.shards[0][idx], copy=True)

        out = np.empty(idx.shape[0], dtype=PPO_RECORD_DTYPE)
        shard_ids = np.searchsorted(self._offsets[1:], idx, side="right")
        for s_id in np.unique(shard_ids):
            pos = np.nonzero(shard_ids == s_id)[0]
            local_idx = idx[pos] - self._offsets[s_id]
            out[pos] = self.shards[int(s_id)][local_idx]
        return out

    def load_all(self) -> np.ndarray:
        """Concatenate all records into a single contiguous in-memory structured array."""
        if len(self.shards) == 1:
            return np.array(self.shards[0], copy=True)
        non_empty = [s for s in self.shards if len(s) > 0]
        if not non_empty:
            return np.empty((0,), dtype=PPO_RECORD_DTYPE)
        return np.concatenate(non_empty, axis=0)

    def preload_to_device(
        self,
        device: torch.device,
        *,
        indices: Optional[np.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        """Preload all (or indexed) `.azppo` records directly onto `device`."""
        recs = self.load_all() if indices is None else self.take(indices)
        return ppo_records_to_tensors(recs, device, non_blocking=False)

    def make_gpu_sampler(
        self,
        device: torch.device,
        *,
        batch_size: int = 2048,
        indices: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> AzPpoGpuBatchSampler:
        """Preload records onto `device` and return an `AzPpoGpuBatchSampler`."""
        tensors = self.preload_to_device(device, indices=indices)
        return AzPpoGpuBatchSampler(tensors, batch_size=batch_size, seed=seed)


def discover_azppo(inputs: Iterable[Union[str, Path]]) -> List[Path]:
    """Expand files, directories, and glob patterns into sorted `.azppo` paths."""
    found: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found.extend(sorted(p.glob("*.azppo")))
        elif p.is_file():
            found.append(p)
        else:
            matches = sorted(Path().glob(str(item)))
            found.extend(m for m in matches if m.is_file())
    seen = set()
    unique: List[Path] = []
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def generate_synthetic_azppo(
    path: Union[str, Path],
    num_records: int,
    *,
    seed: int = 42,
) -> AzPpoHeader:
    """Generate a valid, learnable synthetic `.azppo` (`AZP1`) file for tests/smoke runs."""
    rng = np.random.default_rng(seed)
    n = int(num_records)
    rec = empty_ppo_records(n)
    if n == 0:
        return write_azppo(path, rec)

    teacher_rng = np.random.default_rng(20261228)
    w_pol = teacher_rng.normal(0.0, 0.50, size=(AZPPO_FEATURE_DIM, AZPPO_NUM_ACTIONS)).astype(
        np.float32
    )
    w_u = teacher_rng.normal(0.0, 0.40, size=(AZPPO_FEATURE_DIM,)).astype(np.float32)
    w_s = teacher_rng.normal(0.0, 0.35, size=(AZPPO_FEATURE_DIM,)).astype(np.float32)
    w_aux = teacher_rng.normal(0.0, 0.35, size=(AZPPO_FEATURE_DIM, AZPPO_NUM_AUX)).astype(
        np.float32
    )

    feats = np.zeros((n, AZPPO_FEATURE_DIM), dtype=np.float32)
    feats[:, :26] = rng.uniform(0.0, 1.2, size=(n, 26)).astype(np.float32)
    feats[:, 26:109] = (rng.random((n, 83)) < 0.18).astype(np.float32)
    feats[:, 109:121] = rng.dirichlet(np.ones(12), size=n).astype(np.float32)
    feats[:, 121:125] = rng.dirichlet(np.ones(4), size=n).astype(np.float32)
    feats[:, 125:128] = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)

    legal_bool = rng.random((n, AZPPO_NUM_ACTIONS)) < 0.55
    legal_bool[:, :6] = True

    raw_logits = np.where(legal_bool, feats @ w_pol, -1e9)
    raw_logits = raw_logits - raw_logits.max(axis=1, keepdims=True)
    exp_l = np.exp(raw_logits) * legal_bool
    probs = exp_l / np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-12)
    log_probs = np.log(np.maximum(probs, 1e-12))

    # Sample executed action strictly from legal actions
    cdf = np.cumsum(probs, axis=1)
    u_draw = rng.random((n, 1))
    action_idx = np.clip((cdf < u_draw).sum(axis=1), 0, AZPPO_NUM_ACTIONS - 1).astype(np.uint32)
    # Defensive guarantee action_idx is legal
    for i in range(n):
        if not legal_bool[i, action_idx[i]]:
            action_idx[i] = np.uint32(np.nonzero(legal_bool[i])[0][0])

    old_logp = log_probs[np.arange(n), action_idx].astype(np.float32)

    u_true = 1.0 / (1.0 + np.exp(-np.clip(feats @ w_u, -6.0, 6.0)))
    old_value = np.clip(u_true + rng.normal(0.0, 0.05, size=n), 0.0, 1.0).astype(np.float32)

    # Simulate realistic outcomes: ~85% completed, ~10% busted, ~5% truncated
    outcome_u = rng.random(n)
    busted = outcome_u < 0.10
    truncated = (outcome_u >= 0.10) & (outcome_u < 0.15)
    completed = ~(busted | truncated)
    full_goal = completed & (u_true > 0.70)

    flags = (
        busted.astype(np.uint32) * PPO_FLAG_BUSTED
        + truncated.astype(np.uint32) * PPO_FLAG_TRUNCATED
        + completed.astype(np.uint32) * PPO_FLAG_COMPLETED
        + full_goal.astype(np.uint32) * PPO_FLAG_FULL_GOAL
    )

    z_mc = np.where(
        completed,
        np.clip(u_true + rng.normal(0.0, 0.06, size=n), 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    # Advantage includes explicit negative penalties (-0.18) on bust/trunc, decoupled from z_mc
    adv_target = np.where(completed, z_mc + 0.02, -0.18).astype(np.float32)
    advantage = (adv_target - old_value + rng.normal(0.0, 0.04, size=n)).astype(np.float32)

    base_steps = 10.0 + 90.0 * (1.0 / (1.0 + np.exp(-np.clip(feats @ w_s, -5.0, 5.0))))
    steps_rem = np.where(truncated, 120.0, np.clip(base_steps, 1.0, 115.0)).astype(np.float32)

    aux_prob = 1.0 / (1.0 + np.exp(-np.clip(feats @ w_aux, -5.0, 5.0)))
    aux_targets = np.zeros((n, AZPPO_NUM_AUX), dtype=np.float32)
    aux_targets[:, 0] = completed.astype(np.float32)
    aux_targets[:, 1] = full_goal.astype(np.float32)
    aux_targets[:, 2] = np.where(completed, np.clip(aux_prob[:, 2], 0.0, 1.0), 0.0).astype(
        np.float32
    )
    aux_targets[:, 3] = (completed & (aux_prob[:, 3] > 0.4)).astype(np.float32)
    aux_targets[:, 4] = (completed & (aux_prob[:, 4] > 0.55)).astype(np.float32)
    aux_targets[:, 5] = (completed & (aux_prob[:, 5] > 0.7)).astype(np.float32)

    ep_len = 16
    episode_id = (np.arange(n, dtype=np.uint32) // ep_len).astype(np.uint32)
    step_idx = (np.arange(n, dtype=np.uint16) % ep_len).astype(np.uint16)
    bucket_id = (episode_id % 8).astype(np.uint8)

    rec["features"] = feats
    rec["legal_mask"] = encode_legal_mask(legal_bool)
    rec["action_idx"] = action_idx
    rec["flags"] = flags
    rec["old_logp"] = old_logp
    rec["old_value"] = old_value
    rec["advantage"] = advantage
    rec["z_mc"] = z_mc
    rec["steps_rem"] = steps_rem
    rec["sample_weight"] = np.ones(n, dtype=np.float32)
    rec["aux_targets"] = aux_targets
    rec["episode_id"] = episode_id
    rec["step_idx"] = step_idx
    rec["bucket_id"] = bucket_id
    rec["reserved"] = 0

    return write_azppo(path, rec)
