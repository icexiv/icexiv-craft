#!/usr/bin/env python3
"""Unified 3-Stage Controlled-Variable Trainer for icexiv-craft v1 (Model A & Model B).

Runs the exact same zero-leakage training methodology and seed schedule for both:
  - Model A (`--arch old_icxv`): `use_film=False`, `value_head_mode="scalar"`, default `H=192, B=3`
  - Model B (`--arch new_icxv`): `use_film=True`, `value_head_mode="hl_gauss"`, default `H=192, B=4`

Three clean, resumable stages with pure AdamW (no Muon, no 0-sim Phase 3):
  - Stage 0 (BC Safety Base Warmup):
      Zero-leakage `bc-teacher-v1` trajectories (or shared `--bc-shard`), pure AdamW
      `1.5e-3 -> 3e-4` for 6 epochs, followed immediately by `val-ood-v1` baseline check.
  - Stage 1 (High-Throughput Masked PPO Base):
      16 rounds x 12,288 eps (`196,608` eps) 0-sim `ppo-rollout-v1` (`B=8`, `shaping_alpha`
      annealed `0.15 -> 0.0` over first 8 rounds, `trunc_penalty = bust_penalty = -0.18`,
      `temp: 1.0 -> 0.85`), GPU Masked Clipped PPO with pure AdamW `5e-4 -> 1.5e-4`
      (`3 ppo_epochs/round`), `val-ood-v1` every 4 rounds.
  - Stage 2 (Symmetric High-Density AZ Refinement + Clean Cooldown):
      12 Stable + 4 Online Cooldown rounds (`8,192` eps/round, `full_prob=0.45`,
      `full_sims=256`, `fast_sims=64`, Reanalyze `192` -> `256` in Cooldown,
      `c_scale=0.30`, `u_search_min=0.18`).
      Pure AdamW (`lr=3.5e-4` constant + `online_ema=0.995` in Stable; per-round linear
      annealing `3.5e-4 -> 2e-5` with rollback-safe `window_floor` — `stable_rounds` if
      rolled back from a drifted tail, else `stable_rounds - 1` — and
      `cd_steps = round_steps` in Cooldown, enabling `TailSWA` strictly on the trailing
      half `c_idx >= cooldown_rounds // 2`).
      Optional pure Stage 2 export-and-discard Top-10 `Q_u` auxiliary head (`w_train_aux_q_u`,
      linearly annealed `1.0 -> 0.0` over Cooldown) and optional `weight_row_l2_max` guardrail.
      Final 4-way Gate (`best_stable` / `best_cooldown` / `cooldown_end` / `cooldown_swa`)
      -> verified FP32 + FP16 `.icxv` export + final `val-ood-v1` -> `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.export_icxv import export_icxv  # noqa: E402
from training.model import CraftV1Config, CraftV1Net  # noqa: E402
from training.optim import _extract_checkpoint_state_dict  # noqa: E402
from training.ppo_format import AZPPO_RECORD_SIZE  # noqa: E402
from training.shard_format import AZSHARD_RECORD_SIZE, open_shard_mmap  # noqa: E402
from training.train_loop import (  # noqa: E402
    PpoTrainConfig,
    TrainConfig,
    build_craft_v1_config,
    compute_weight_health,
    craft_v1_config_from_dict,
    run_ppo_training,
    run_training,
)
from training.verify_icxv import verify_against_pytorch  # noqa: E402

AUTO_GPU_PRELOAD_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
MISSING_BIN_HINT = (
    'RUSTFLAGS="-C target-cpu=native" cargo build --release -p icexiv-craft-rl'
)


@dataclass(frozen=True)
class ArchSpec:
    name: str
    default_hidden_dim: int
    default_num_blocks: int
    use_film: bool
    value_head_mode: str


ARCH_SPECS: Dict[str, ArchSpec] = {
    "old_icxv": ArchSpec(
        name="old_icxv",
        default_hidden_dim=192,
        default_num_blocks=3,
        use_film=False,
        value_head_mode="scalar",
    ),
    "new_icxv": ArchSpec(
        name="new_icxv",
        default_hidden_dim=192,
        default_num_blocks=4,
        use_film=True,
        value_head_mode="hl_gauss",
    ),
}


@dataclass(frozen=True)
class UnifiedPreset:
    name: str
    # Stage 0: BC
    bc_episodes: int
    bc_sims: int
    bc_epochs: int
    bc_batch_size: int
    # Stage 1: Masked PPO
    ppo_rounds: int
    ppo_episodes_per_round: int
    ppo_shaping_anneal_rounds: int
    ppo_epochs: int
    ppo_batch_size: int
    ppo_val_every: int
    # Stage 2: Symmetric AZ
    az_stable_rounds: int
    az_cooldown_rounds: int
    az_episodes_per_round: int
    az_full_prob: float
    az_full_sims: int
    az_fast_sims: int
    az_reanalyze_rounds: int
    az_reanalyze_sims_stable: int
    az_reanalyze_sims_cooldown: int
    az_replay_window: int
    az_epochs: int
    az_batch_size: int
    # Validation
    val_pure_sims: int
    val_search_sims: int


PRESETS: Dict[str, UnifiedPreset] = {
    "smoke": UnifiedPreset(
        name="smoke",
        bc_episodes=128,
        bc_sims=32,
        bc_epochs=2,
        bc_batch_size=256,
        ppo_rounds=2,
        ppo_episodes_per_round=128,
        ppo_shaping_anneal_rounds=1,
        ppo_epochs=2,
        ppo_batch_size=256,
        ppo_val_every=1,
        az_stable_rounds=2,
        az_cooldown_rounds=2,
        az_episodes_per_round=128,
        az_full_prob=0.45,
        az_full_sims=32,
        az_fast_sims=16,
        az_reanalyze_rounds=1,
        az_reanalyze_sims_stable=32,
        az_reanalyze_sims_cooldown=48,
        az_replay_window=2,
        az_epochs=2,
        az_batch_size=256,
        val_pure_sims=0,
        val_search_sims=16,
    ),
    "ab_full": UnifiedPreset(
        name="ab_full",
        bc_episodes=4096,
        bc_sims=192,
        bc_epochs=6,
        bc_batch_size=2048,
        ppo_rounds=16,
        ppo_episodes_per_round=12288,
        ppo_shaping_anneal_rounds=8,
        ppo_epochs=3,
        ppo_batch_size=2048,
        ppo_val_every=4,
        az_stable_rounds=12,
        az_cooldown_rounds=4,
        az_episodes_per_round=8192,
        az_full_prob=0.45,
        az_full_sims=256,
        az_fast_sims=64,
        az_reanalyze_rounds=1,
        az_reanalyze_sims_stable=192,
        az_reanalyze_sims_cooldown=256,
        az_replay_window=6,
        az_epochs=3,
        az_batch_size=2048,
        val_pure_sims=0,
        val_search_sims=64,
    ),
}


@dataclass
class UnifiedConfig:
    arch: str = "new_icxv"  # "old_icxv" | "new_icxv"
    preset: str = "smoke"  # "smoke" | "ab_full"
    run_dir: str = "/tmp/icexiv_v1_unified"
    bin_path: str = str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl")
    bc_shard: Optional[str] = None
    backbone: str = "preln_silu"
    hidden_dim: Optional[int] = None
    ff_dim: Optional[int] = None
    num_blocks: Optional[int] = None
    threads: int = 28
    actor_batch_size: int = 8
    seed: int = 20261228
    device: str = "auto"
    precision: str = "bf16"
    resume: bool = False
    dry_run: bool = False
    keep_all_shards: bool = False
    preload_to_gpu: Optional[bool] = None  # None = auto when active window < 4 GiB

    # Stage 0: BC
    bc_episodes: int = 128
    bc_sims: int = 32
    bc_epochs: int = 2
    bc_batch_size: int = 256
    bc_lr_start: float = 1.5e-3
    bc_lr_end: float = 3.0e-4

    # Stage 1: Masked PPO
    ppo_rounds: int = 2
    ppo_episodes_per_round: int = 128
    ppo_shaping_alpha_start: float = 0.15
    ppo_shaping_anneal_rounds: int = 1
    ppo_trunc_penalty: float = -0.18
    ppo_bust_penalty: float = -0.18
    ppo_temp_start: float = 1.0
    ppo_temp_end: float = 0.85
    ppo_lr_start: float = 5.0e-4
    ppo_lr_end: float = 1.5e-4
    ppo_epochs: int = 2
    ppo_batch_size: int = 256
    ppo_clip_eps: float = 0.20
    ppo_ent_coef_start: float = 0.005
    ppo_ent_coef_end: float = 0.001
    ppo_val_every: int = 1

    # Stage 2: Symmetric High-Density AZ
    az_stable_rounds: int = 2
    az_cooldown_rounds: int = 2
    az_episodes_per_round: int = 128
    az_full_prob: float = 0.45
    az_full_sims: int = 32
    az_fast_sims: int = 16
    az_reanalyze_rounds: int = 1
    az_reanalyze_sims_stable: int = 32
    az_reanalyze_sims_cooldown: int = 48
    az_c_scale: float = 0.30
    az_u_search_min: float = 0.18
    az_replay_window: int = 2
    az_latest_policy_share: float = 0.45
    az_epochs: int = 2
    az_batch_size: int = 256
    az_lr_stable: float = 3.5e-4
    az_lr_cooldown_end: float = 2.0e-5
    az_mix_alpha: float = 0.50
    az_broken_policy_weight: float = 0.50

    # Shared pure AdamW regularization & EMA
    weight_decay: float = 1.0e-3
    value_head_weight_decay: float = 1.5e-2
    film_weight_decay: float = 1.2e-2
    aux_label_smoothing: float = 0.02
    ema_decay: float = 0.995
    val_holdout_frac: float = 0.05

    # Pure Stage 2 export-and-discard Top-10 Q_u auxiliary head + optional row L2 guardrail
    # Run 1 baseline: w_train_aux_q_u=0.0 (disabled). Run 2: w_train_aux_q_u=0.04, annealed 1.0->0.0 in Cooldown.
    w_train_aux_q_u: float = 0.0
    train_aux_hidden: int = 128
    train_aux_cooldown_end: float = 0.0
    weight_row_l2_max: float = 0.0

    # Validation
    val_pure_sims: int = 0
    val_search_sims: int = 16

    def arch_spec(self) -> ArchSpec:
        if self.arch not in ARCH_SPECS:
            raise ValueError(f"unsupported arch={self.arch!r} (expected old_icxv|new_icxv)")
        return ARCH_SPECS[self.arch]

    def resolved_hidden_dim(self) -> int:
        return (
            self.arch_spec().default_hidden_dim
            if self.hidden_dim is None
            else int(self.hidden_dim)
        )

    def resolved_num_blocks(self) -> int:
        return (
            self.arch_spec().default_num_blocks
            if self.num_blocks is None
            else int(self.num_blocks)
        )

    def resolved_use_film(self) -> bool:
        return self.arch_spec().use_film

    def resolved_value_head_mode(self) -> str:
        return self.arch_spec().value_head_mode

    def resolved_az_total_rounds(self) -> int:
        return max(0, int(self.az_stable_rounds)) + max(0, int(self.az_cooldown_rounds))

    def resolved_cooldown_swa_start_idx(self) -> int:
        """Trailing half of cooldown rounds (`c_idx >= cd // 2`: 1 for 2, 2 for 4)."""
        cd = max(0, int(self.az_cooldown_rounds))
        return cd // 2

    def resolved_stage2_use_train_aux(self) -> bool:
        return float(self.w_train_aux_q_u) > 0.0


def ppo_round_schedule(
    round_idx: int,
    cfg: UnifiedConfig,
) -> Dict[str, float]:
    """Compute deterministic per-round Stage 1 Masked PPO schedule values."""
    total = max(1, int(cfg.ppo_rounds))
    r = max(0, int(round_idx))

    anneal_n = int(cfg.ppo_shaping_anneal_rounds)
    if anneal_n <= 0 or r >= anneal_n:
        shaping_alpha = 0.0
    elif anneal_n == 1:
        shaping_alpha = float(cfg.ppo_shaping_alpha_start)
    else:
        frac_sh = float(r) / float(anneal_n - 1)
        shaping_alpha = max(0.0, float(cfg.ppo_shaping_alpha_start) * (1.0 - frac_sh))

    temp_frac = float(r) / float(max(1, total - 1)) if total > 1 else 0.0
    temp = float(cfg.ppo_temp_start) + (
        float(cfg.ppo_temp_end) - float(cfg.ppo_temp_start)
    ) * temp_frac

    lr_span = float(cfg.ppo_lr_start) - float(cfg.ppo_lr_end)
    lr_start = float(cfg.ppo_lr_start) - lr_span * (float(r) / float(total))
    lr_end = float(cfg.ppo_lr_start) - lr_span * (float(r + 1) / float(total))

    ent_span = float(cfg.ppo_ent_coef_start) - float(cfg.ppo_ent_coef_end)
    ent_start = float(cfg.ppo_ent_coef_start) - ent_span * (float(r) / float(total))
    ent_end = float(cfg.ppo_ent_coef_start) - ent_span * (float(r + 1) / float(total))

    return {
        "shaping_alpha": shaping_alpha,
        "temp": temp,
        "lr_start": lr_start,
        "lr_end": lr_end,
        "ent_coef_start": ent_start,
        "ent_coef_end": ent_end,
        "trunc_penalty": float(cfg.ppo_trunc_penalty),
        "bust_penalty": float(cfg.ppo_bust_penalty),
    }


def cooldown_round_lr_bounds(
    cooldown_idx: int,
    cooldown_rounds: int,
    *,
    min_lr_ratio: float,
) -> Tuple[float, float]:
    """Return contiguous `(lr_start_scale, lr_end_scale)` for Stage 2 cooldown round `cooldown_idx`."""
    if cooldown_rounds <= 0:
        return 1.0, 1.0
    span = 1.0 - float(min_lr_ratio)
    start_s = 1.0 - span * (float(cooldown_idx) / float(cooldown_rounds))
    end_s = 1.0 - span * (float(cooldown_idx + 1) / float(cooldown_rounds))
    return max(min_lr_ratio, start_s), max(min_lr_ratio, end_s)


def cooldown_round_aux_scale_bounds(
    cooldown_idx: int,
    cooldown_rounds: int,
    *,
    end_scale: float = 0.0,
) -> Tuple[float, float]:
    """Return contiguous `(start_scale, end_scale)` for Stage 2 Top-10 Q_u aux annealing (`1.0 -> 0.0`)."""
    if cooldown_rounds <= 0:
        return 1.0, 1.0
    floor = max(0.0, float(end_scale))
    span = 1.0 - floor
    s0 = 1.0 - span * (float(cooldown_idx) / float(cooldown_rounds))
    s1 = 1.0 - span * (float(cooldown_idx + 1) / float(cooldown_rounds))
    return max(floor, s0), max(floor, s1)


def resolve_cooldown_window_floor(
    stable_rounds: int,
    best_stable_round: Optional[int] = None,
) -> int:
    """Resolve Stage 2 Cooldown replay `window_floor` with rollback protection.

    - If Cooldown rolled back to an earlier Stable round (`best_stable_round < stable_rounds - 1`),
      never mix the drifted `stable_rounds - 1` shard into Cooldown; clamp `window_floor` to
      `stable_rounds` so Cooldown uses strictly fresh on-policy Cooldown shards.
    - If there is no rollback (`best_stable_round is None` or `best_stable_round >= stable_rounds - 1`),
      keep `max(0, stable_rounds - 1)`.
    """
    sr = max(0, int(stable_rounds))
    if sr == 0:
        return 0
    if best_stable_round is not None and int(best_stable_round) < sr - 1:
        return sr
    return sr - 1


def az_reanalyze_sources(
    current_round: int,
    *,
    reanalyze_rounds: int,
    replay_window: int,
    window_floor: int = 0,
) -> List[int]:
    """Return prior Stage 2 round indices to reanalyze before training `current_round`."""
    if current_round <= 0 or reanalyze_rounds <= 0:
        return []
    k_win = max(1, int(replay_window))
    window_start = max(int(window_floor), current_round - k_win + 1)
    n_rean = min(int(reanalyze_rounds), current_round - window_start)
    if n_rean <= 0:
        return []
    return list(range(current_round - n_rean, current_round))


def _latest_reanalyze_round_for(
    source_round: int,
    current_round: int,
    *,
    reanalyze_rounds: int,
    replay_window: int,
    stable_rounds: int,
    cooldown_window_floor: Optional[int] = None,
) -> Optional[int]:
    cd_wf = (
        max(0, int(stable_rounds) - 1)
        if cooldown_window_floor is None
        else max(0, int(cooldown_window_floor))
    )
    for k in range(current_round, source_round, -1):
        wf = cd_wf if k >= stable_rounds else 0
        srcs = az_reanalyze_sources(
            k,
            reanalyze_rounds=reanalyze_rounds,
            replay_window=replay_window,
            window_floor=wf,
        )
        if source_round in srcs:
            return k
    return None


def compute_az_replay_window_shards(
    run_dir: Path,
    current_round: int,
    *,
    replay_window: int,
    reanalyze_rounds: int,
    stable_rounds: int,
    cooldown_window_floor: Optional[int] = None,
) -> List[Path]:
    """Compute Stage 2 sliding replay window shards with rollback-aware Cooldown `window_floor`."""
    k_win = max(1, int(replay_window))
    cd_wf = (
        max(0, int(stable_rounds) - 1)
        if cooldown_window_floor is None
        else max(0, int(cooldown_window_floor))
    )
    window_floor = cd_wf if current_round >= stable_rounds else 0
    start_r = max(window_floor, current_round - k_win + 1)
    az_root = run_dir / "stage2_az" / "rounds"

    shards: List[Path] = []
    for j in range(start_r, current_round + 1):
        if j == current_round:
            shards.append(az_root / f"r{j:02d}" / "selfplay.azshard")
            continue
        latest_k = _latest_reanalyze_round_for(
            j,
            current_round,
            reanalyze_rounds=reanalyze_rounds,
            replay_window=k_win,
            stable_rounds=stable_rounds,
            cooldown_window_floor=cd_wf,
        )
        if latest_k is not None:
            shards.append(az_root / f"r{latest_k:02d}" / f"reanalyzed_from_r{j:02d}.azshard")
        else:
            shards.append(az_root / f"r{j:02d}" / "selfplay.azshard")
    return shards


def compute_shard_policy_weights(
    shard_full_counts: Sequence[int],
    *,
    latest_target_share: float = 0.45,
    hist_decay: float = 0.7,
) -> Tuple[float, ...]:
    """Compute recency-decayed policy KL weights preserving `latest_target_share` for newest shard."""
    n = len(shard_full_counts)
    if n <= 1:
        return tuple(1.0 for _ in range(n))
    target = float(latest_target_share)
    decay = float(hist_decay)

    n_latest = max(0, int(shard_full_counts[-1]))
    hist_counts = [max(0, int(c)) for c in shard_full_counts[:-1]]
    if n_latest == 0 or sum(hist_counts) == 0:
        return tuple(1.0 for _ in range(n))

    decays = [decay ** ((n - 2) - i) for i in range(n - 1)]
    eff_hist = sum(c * d for c, d in zip(hist_counts, decays))
    if eff_hist <= 0.0:
        return tuple(1.0 for _ in range(n))

    raw_share = n_latest / float(n_latest + eff_hist)
    scale = (
        1.0
        if raw_share >= target
        else ((1.0 - target) / target) * (float(n_latest) / float(eff_hist))
    )
    hist_weights = [max(1e-4, min(1.0, scale * d)) for d in decays]
    return tuple(hist_weights + [1.0])


def compute_val_ood_score(
    val_pure: Dict[str, Any],
    val_search: Dict[str, Any],
) -> float:
    """Composite validation gating score on frozen `val-ood-v1` (60% Search + 40% Pure)."""
    po = val_pure["overall"] if "overall" in val_pure else val_pure
    so = val_search["overall"] if "overall" in val_search else val_search
    pure_s = (
        0.55 * float(po["mean_utility"])
        + 0.30 * float(po["full_goal_rate"])
        + 0.15 * float(po["completion_rate"])
    )
    search_s = (
        0.55 * float(so["mean_utility"])
        + 0.30 * float(so["full_goal_rate"])
        + 0.15 * float(so["completion_rate"])
    )
    avg_u_mae = 0.5 * (float(po.get("u_raw_mae", 0.0)) + float(so.get("u_raw_mae", 0.0)))
    return 0.60 * search_s + 0.40 * pure_s - 0.05 * avg_u_mae


def select_best_round(
    round_metrics: Dict[str, Dict[str, Any]],
    candidate_rounds: Iterable[int],
) -> int:
    best_r: Optional[int] = None
    best_score = float("-inf")
    for r in candidate_rounds:
        rec = round_metrics.get(str(r))
        if rec is None:
            continue
        score = rec.get("val_ood_score")
        if score is None:
            score = compute_val_ood_score(rec["val_ood_pure"], rec["val_ood_search"])
        score_f = float(score)
        if best_r is None or score_f >= best_score:
            best_r = int(r)
            best_score = score_f
    if best_r is None:
        raise ValueError("select_best_round received no valid candidate rounds")
    return best_r


def select_4way_gate_winner(
    candidates: Dict[str, Dict[str, Any]],
) -> Tuple[str, float]:
    """Select highest-scoring candidate in the 4-way Gate (`best_stable`, `best_cooldown`, `cooldown_end`, `cooldown_swa`)."""
    if not candidates:
        raise ValueError("select_4way_gate_winner received empty candidates")
    best_name: Optional[str] = None
    best_score = float("-inf")
    for name, info in candidates.items():
        sc = float(info["score"])
        if best_name is None or sc > best_score:
            best_name = name
            best_score = sc
    assert best_name is not None
    return best_name, best_score


def select_3way_gate_winner(
    candidates: Dict[str, Dict[str, Any]],
) -> Tuple[str, float]:
    """Backward-compatible alias for `select_4way_gate_winner`."""
    return select_4way_gate_winner(candidates)


def estimate_peak_disk_bytes(cfg: UnifiedConfig) -> int:
    """Conservative peak disk estimate (bytes) across Stage 0 + Stage 1 + Stage 2."""
    est_steps_per_ep = 40
    bc_bytes = (
        0
        if cfg.bc_shard is not None
        else int(cfg.bc_episodes) * est_steps_per_ep * AZSHARD_RECORD_SIZE
    )
    ppo_one_bytes = int(cfg.ppo_episodes_per_round) * est_steps_per_ep * AZPPO_RECORD_SIZE
    az_shard_bytes = int(cfg.az_episodes_per_round) * est_steps_per_ep * AZSHARD_RECORD_SIZE
    az_traj_bytes = int(cfg.az_episodes_per_round) * est_steps_per_ep * 1_200

    total_az = cfg.resolved_az_total_rounds()
    if cfg.keep_all_shards:
        peak_ppo = int(cfg.ppo_rounds) * ppo_one_bytes
        peak_az_shards = total_az * 2 * az_shard_bytes
        peak_az_trajs = total_az * az_traj_bytes
    else:
        peak_ppo = ppo_one_bytes if cfg.ppo_rounds > 0 else 0
        peak_az_shards = (int(cfg.az_replay_window) + 2) * az_shard_bytes if total_az > 0 else 0
        peak_az_trajs = (max(1, int(cfg.az_reanalyze_rounds)) + 1) * az_traj_bytes if total_az > 0 else 0

    ckpt_overhead = 512 * 1024 * 1024  # checkpoints + ICXV + JSON logs
    return int(bc_bytes + max(peak_ppo, peak_az_shards + peak_az_trajs) + ckpt_overhead)


def _pipeline_existing_bytes(run_dir: Path) -> int:
    total = 0
    for sub in ("stage0_bc", "stage1_ppo", "stage2_az", "gate", "final"):
        root = run_dir / sub
        if not root.exists():
            continue
        for p in root.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                continue
    return total


def check_disk_space(run_dir: Path, cfg: UnifiedConfig) -> Tuple[int, int]:
    """Verify sufficient free disk space on `run_dir`'s mount (credits existing bytes on resume)."""
    probe = run_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_bytes = int(shutil.disk_usage(probe).free)
    est_bytes = estimate_peak_disk_bytes(cfg)
    existing_bytes = _pipeline_existing_bytes(run_dir) if cfg.resume else 0
    net_needed = max(0, est_bytes - existing_bytes)
    if free_bytes < net_needed:
        raise RuntimeError(
            f"insufficient free disk space at {probe}: "
            f"{free_bytes / (1024**3):.2f} GiB available < "
            f"{net_needed / (1024**3):.2f} GiB net needed "
            f"(est_peak={est_bytes / (1024**3):.2f} GiB, "
            f"existing_credited={existing_bytes / (1024**3):.2f} GiB, resume={cfg.resume}) "
            f"for preset={cfg.preset}. Pass --run-dir on a larger mount."
        )
    return free_bytes, net_needed


def prune_expired_az_artifacts(
    run_dir: Path,
    completed_round: int,
    *,
    total_rounds: int,
    stable_rounds: int,
    replay_window: int,
    reanalyze_rounds: int,
    cooldown_window_floor: Optional[int] = None,
) -> Dict[str, Any]:
    """Safely prune expired out-of-window Stage 2 `.azshard` and `.aztraj` files."""
    rounds_root = (run_dir / "stage2_az" / "rounds").resolve()
    if not rounds_root.exists():
        return {"deleted_files": [], "freed_bytes": 0}

    cd_wf = (
        max(0, int(stable_rounds) - 1)
        if cooldown_window_floor is None
        else max(0, int(cooldown_window_floor))
    )

    keep: Set[Path] = set()
    for p in compute_az_replay_window_shards(
        run_dir,
        completed_round,
        replay_window=replay_window,
        reanalyze_rounds=reanalyze_rounds,
        stable_rounds=stable_rounds,
        cooldown_window_floor=cd_wf,
    ):
        keep.add(p.resolve())

    for r_fut in range(completed_round + 1, total_rounds):
        for p in compute_az_replay_window_shards(
            run_dir,
            r_fut,
            replay_window=replay_window,
            reanalyze_rounds=reanalyze_rounds,
            stable_rounds=stable_rounds,
            cooldown_window_floor=cd_wf,
        ):
            keep.add(p.resolve())
        wf = cd_wf if r_fut >= stable_rounds else 0
        for src_r in az_reanalyze_sources(
            r_fut,
            reanalyze_rounds=reanalyze_rounds,
            replay_window=replay_window,
            window_floor=wf,
        ):
            keep.add((rounds_root / f"r{src_r:02d}" / "selfplay.aztraj").resolve())

    deleted_files: List[str] = []
    freed_bytes = 0
    for r_dir in sorted(rounds_root.glob("r*")):
        if not r_dir.is_dir():
            continue
        for cand in list(r_dir.glob("*.azshard")) + list(r_dir.glob("*.aztraj")):
            resolved = cand.resolve()
            if rounds_root not in resolved.parents:
                continue
            if resolved not in keep and resolved.is_file():
                sz = resolved.stat().st_size
                resolved.unlink()
                deleted_files.append(str(resolved))
                freed_bytes += sz

    return {"deleted_files": deleted_files, "freed_bytes": freed_bytes}


def _validate_run_dir(run_dir: Path) -> Path:
    resolved = run_dir.resolve()
    home = Path.home().resolve()
    for forbidden in (home / ".config", home / ".local" / "share", home / ".cache", REPO_ROOT):
        fb = forbidden.resolve()
        if resolved == fb or fb in resolved.parents:
            raise ValueError(
                f"refusing to write unified run artifacts inside forbidden path {fb}: got {resolved}"
            )
    return resolved


def _clean_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    for k in ("NIX_LDFLAGS", "NIX_CFLAGS_LINK", "NIX_CFLAGS_COMPILE", "PKG_CONFIG_PATH"):
        env.pop(k, None)
    return env


def _run_rust_cmd(cmd: List[str], *, label: str) -> Tuple[str, float]:
    t0 = time.perf_counter()
    print(f"\n[{label}] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_clean_subprocess_env(),
        text=True,
        capture_output=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.stdout:
        for line in proc.stdout.rstrip().splitlines():
            print(f"  {line}", flush=True)
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr, flush=True)
        raise RuntimeError(f"[{label}] exited with code {proc.returncode}")
    return proc.stdout, dt


_ACTOR_LINE_RE = re.compile(
    r"actor-v1 done -> (?P<path>\S+) \((?P<bytes>\d+) bytes, (?P<records>\d+) records: "
    r"full=(?P<full>\d+), fast=(?P<fast>\d+)\) \| eps=(?P<eps>\d+) \| sims=(?P<sims>\d+) \| "
    r"wall=(?P<wall>[0-9.]+)s \| (?P<sims_per_sec>[0-9.]+) sims/s \| (?P<rec_per_sec>[0-9.]+) rec/s \| "
    r"comp=(?P<comp>[0-9.]+)% full=(?P<full_rate>[0-9.]+)% util=(?P<util>[0-9.]+) steps=(?P<steps>[0-9.]+)"
)


def parse_rust_summary_stdout(stdout: str) -> Dict[str, Any]:
    """Parse JSON or key=value summary lines from `bc-teacher-v1`, `ppo-rollout-v1`, or `actor-v1`."""
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if not s:
            continue
        m_act = _ACTOR_LINE_RE.search(s)
        if m_act:
            return {
                "bytes": int(m_act.group("bytes")),
                "records": int(m_act.group("records")),
                "full_records": int(m_act.group("full")),
                "fast_records": int(m_act.group("fast")),
                "episodes": int(m_act.group("eps")),
                "sims": int(m_act.group("sims")),
                "wall_secs": float(m_act.group("wall")),
                "sims_per_sec": float(m_act.group("sims_per_sec")),
                "records_per_sec": float(m_act.group("rec_per_sec")),
                "completion_rate": float(m_act.group("comp")) / 100.0,
                "full_goal_rate": float(m_act.group("full_rate")) / 100.0,
                "mean_utility": float(m_act.group("util")),
                "mean_steps": float(m_act.group("steps")),
            }
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

    # Fallback regex extraction for single-line key=value summaries
    out: Dict[str, Any] = {}
    for pat, key, scale in (
        (r"comp=([0-9.]+)%", "completion_rate", 0.01),
        (r"full=([0-9.]+)%", "full_goal_rate", 0.01),
        (r"util=([0-9.]+)", "mean_utility", 1.0),
        (r"\brecords=(\d+)", "records", 1.0),
        (r"breaks=(\d+)", "breaks", 1.0),
        (r"timeouts=(\d+)", "timeouts", 1.0),
        (r"\beps_per_s=([0-9.]+)", "eps_per_s", 1.0),
        (r"(?:elapsed_s|wall)=([0-9.]+)s?", "elapsed_s", 1.0),
    ):
        m = re.search(pat, stdout)
        if m:
            val = float(m.group(1)) * scale
            out[key] = int(val) if key in ("records", "breaks", "timeouts") else val
    if "records" not in out:
        m_rec = re.search(r"(\d+)\s+records", stdout)
        if m_rec:
            out["records"] = int(m_rec.group(1))
    if "eps_per_s" not in out:
        m_eps = re.search(r"([0-9.]+)\s+eps/s", stdout)
        if m_eps:
            out["eps_per_s"] = float(m_eps.group(1))
    return out


def _load_state(state_path: Path) -> Dict[str, Any]:
    if state_path.exists():
        data = json.loads(state_path.read_text(encoding="utf-8"))
        data.setdefault("stage0_done", False)
        data.setdefault("stage0_metrics", None)
        data.setdefault("stage1_completed_rounds", [])
        data.setdefault("stage1_metrics", {})
        data.setdefault("stage2_completed_rounds", [])
        data.setdefault("stage2_metrics", {})
        data.setdefault("best_stable_round", None)
        data.setdefault("best_cooldown_round", None)
        data.setdefault("gate_done", False)
        data.setdefault("gate_metrics", None)
        data.setdefault("final_done", False)
        return data
    return {
        "stage0_done": False,
        "stage0_metrics": None,
        "stage1_completed_rounds": [],
        "stage1_metrics": {},
        "stage2_completed_rounds": [],
        "stage2_metrics": {},
        "best_stable_round": None,
        "best_cooldown_round": None,
        "gate_done": False,
        "gate_metrics": None,
        "final_done": False,
    }


def _save_state_atomic(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def _append_metrics_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _inspect_shards(paths: Sequence[Path]) -> Tuple[int, List[int], int]:
    total_recs = 0
    full_counts: List[int] = []
    total_bytes = 0
    for p in paths:
        total_bytes += p.stat().st_size
        hdr, mm = open_shard_mmap(p, mode="r")
        total_recs += int(hdr.num_records)
        full_counts.append(int(np.count_nonzero(mm["is_full_search"] > 0)))
        if hasattr(mm, "_mmap") and mm._mmap is not None:
            mm._mmap.close()
    return total_recs, full_counts, total_bytes


def _effective_train_records(paths: Sequence[Path], val_holdout_frac: float) -> int:
    total_recs = 0
    last_len = 0
    for p in paths:
        hdr, mm = open_shard_mmap(p, mode="r")
        last_len = int(hdr.num_records)
        total_recs += last_len
        if hasattr(mm, "_mmap") and mm._mmap is not None:
            mm._mmap.close()
    if val_holdout_frac > 0.0 and last_len > 0:
        n_hold = int(round(last_len * float(val_holdout_frac)))
        if 1 <= n_hold < total_recs:
            return total_recs - min(n_hold, last_len)
    return total_recs


def _resolve_gpu_preload(cfg: UnifiedConfig, window_bytes: int) -> bool:
    if cfg.preload_to_gpu is not None:
        return bool(cfg.preload_to_gpu)
    return window_bytes < AUTO_GPU_PRELOAD_MAX_BYTES


def _run_val_ood_pair(
    runner: Callable[[List[str], str], Tuple[str, float]],
    bin_path: Path,
    weights_path: Path,
    out_dir: Path,
    *,
    pure_sims: int,
    search_sims: int,
    c_scale: float,
    threads: int,
    tag: str,
    prefix: str = "val_ood",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pure_json = out_dir / f"{prefix}_pure.json"
    search_json = out_dir / f"{prefix}_search.json"

    runner(
        [
            str(bin_path),
            "val-ood-v1",
            "--weights",
            str(weights_path),
            "--sims",
            str(pure_sims),
            "--c-scale",
            f"{c_scale:.4f}",
            "--threads",
            str(threads),
            "--out-json",
            str(pure_json),
        ],
        f"{tag} val-ood-v1 Pure (sims={pure_sims})",
    )
    runner(
        [
            str(bin_path),
            "val-ood-v1",
            "--weights",
            str(weights_path),
            "--sims",
            str(search_sims),
            "--c-scale",
            f"{c_scale:.4f}",
            "--threads",
            str(threads),
            "--out-json",
            str(search_json),
        ],
        f"{tag} val-ood-v1 Search (sims={search_sims})",
    )
    return (
        json.loads(pure_json.read_text(encoding="utf-8")),
        json.loads(search_json.read_text(encoding="utf-8")),
    )


def _export_state_dict_to_icxv(
    model_cfg: CraftV1Config,
    state_dict: Dict[str, torch.Tensor],
    *,
    pt_out: Optional[Path],
    icxv_dtypes: Sequence[Tuple[str, Path]],
    metadata: Dict[str, Any],
    model_factory: Optional[Callable[[CraftV1Config], CraftV1Net]] = None,
) -> Tuple[CraftV1Net, Dict[str, Dict[str, float]], Dict[str, float]]:
    make_model = model_factory or CraftV1Net
    model = make_model(model_cfg).to("cpu")
    model.load_state_dict({k: v.detach().cpu() for k, v in state_dict.items()}, strict=True)
    wh = compute_weight_health(model)
    if pt_out is not None:
        pt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_config": asdict(model_cfg),
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "metadata": metadata,
            },
            pt_out,
        )
    verify_reports: Dict[str, Dict[str, float]] = {}
    for dt, out_path in icxv_dtypes:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_icxv(model, out_path, weight_dtype=dt, metadata=metadata)
        verify_reports[dt] = verify_against_pytorch(out_path, model)
    return model, verify_reports, wh


def build_execution_plan(cfg: UnifiedConfig) -> Dict[str, Any]:
    """Construct a deterministic dry-run execution plan across Stage 0, Stage 1, and Stage 2."""
    run_dir = _validate_run_dir(Path(cfg.run_dir))
    spec = cfg.arch_spec()
    hidden_dim = cfg.resolved_hidden_dim()
    num_blocks = cfg.resolved_num_blocks()

    bc_shard_path = (
        Path(cfg.bc_shard).resolve()
        if cfg.bc_shard is not None
        else (run_dir / "stage0_bc" / "bc_teacher.azshard")
    )

    stage1_plan: List[Dict[str, Any]] = []
    for r in range(cfg.ppo_rounds):
        sched = ppo_round_schedule(r, cfg)
        r_dir = run_dir / "stage1_ppo" / f"r{r:02d}"
        run_val = ((r + 1) % max(1, cfg.ppo_val_every) == 0) or (r == cfg.ppo_rounds - 1)
        stage1_plan.append(
            {
                "round": r,
                "episodes": cfg.ppo_episodes_per_round,
                "shaping_alpha": round(sched["shaping_alpha"], 5),
                "temp": round(sched["temp"], 4),
                "trunc_penalty": sched["trunc_penalty"],
                "bust_penalty": sched["bust_penalty"],
                "lr_segment": [round(sched["lr_start"], 7), round(sched["lr_end"], 7)],
                "ent_coef_segment": [
                    round(sched["ent_coef_start"], 5),
                    round(sched["ent_coef_end"], 5),
                ],
                "ppo_epochs": cfg.ppo_epochs,
                "run_val_ood": run_val,
                "azppo": str(r_dir / "rollout.azppo"),
                "checkpoint": str(r_dir / "train" / "checkpoint_last.pt"),
                "exported_fp16_icxv": str(r_dir / "train" / "model_v1_fp16.icxv"),
            }
        )

    stable_rounds = int(cfg.az_stable_rounds)
    cooldown_rounds = int(cfg.az_cooldown_rounds)
    total_az_rounds = cfg.resolved_az_total_rounds()
    swa_start_c_idx = cfg.resolved_cooldown_swa_start_idx()
    cd_min_ratio = float(cfg.az_lr_cooldown_end) / max(1e-12, float(cfg.az_lr_stable))

    stage2_plan: List[Dict[str, Any]] = []
    for r in range(total_az_rounds):
        in_cooldown = r >= stable_rounds
        c_idx = r - stable_rounds
        wf = max(0, stable_rounds - 1) if in_cooldown else 0
        rean_srcs = az_reanalyze_sources(
            r,
            reanalyze_rounds=cfg.az_reanalyze_rounds,
            replay_window=cfg.az_replay_window,
            window_floor=wf,
        )
        win_shards = compute_az_replay_window_shards(
            run_dir,
            r,
            replay_window=cfg.az_replay_window,
            reanalyze_rounds=cfg.az_reanalyze_rounds,
            stable_rounds=stable_rounds,
        )
        if in_cooldown:
            lr_s, lr_e = cooldown_round_lr_bounds(
                c_idx, cooldown_rounds, min_lr_ratio=cd_min_ratio
            )
            aux_s, aux_e = cooldown_round_aux_scale_bounds(
                c_idx, cooldown_rounds, end_scale=cfg.train_aux_cooldown_end
            )
            swa_enabled = c_idx >= swa_start_c_idx
            reset_swa = (not swa_enabled) or (c_idx == swa_start_c_idx)
            rean_sims = cfg.az_reanalyze_sims_cooldown
        else:
            lr_s, lr_e = 1.0, 1.0
            aux_s, aux_e = 1.0, 1.0
            swa_enabled = False
            reset_swa = True
            rean_sims = cfg.az_reanalyze_sims_stable

        r_dir = run_dir / "stage2_az" / "rounds" / f"r{r:02d}"
        stage2_plan.append(
            {
                "round": r,
                "phase": "online_cooldown" if in_cooldown else "stable",
                "cooldown_idx": c_idx if in_cooldown else None,
                "window_floor": wf,
                "epochs": cfg.az_epochs,
                "full_prob": cfg.az_full_prob,
                "full_sims": cfg.az_full_sims,
                "fast_sims": cfg.az_fast_sims,
                "reanalyze_sims": rean_sims,
                "c_scale": cfg.az_c_scale,
                "u_search_min": cfg.az_u_search_min,
                "lr_scale_segment": [round(lr_s, 5), round(lr_e, 5)],
                "train_aux_scale_segment": [round(aux_s, 4), round(aux_e, 4)],
                "swa_enabled": swa_enabled,
                "reset_swa": reset_swa,
                "reanalyze_sources": rean_srcs,
                "replay_window_shards": [str(p) for p in win_shards],
                "checkpoint": str(r_dir / "train" / "checkpoint_last.pt"),
                "exported_fp16_icxv": str(r_dir / "train" / "model_v1_fp16.icxv"),
            }
        )

    return {
        "run_dir": str(run_dir),
        "preset": cfg.preset,
        "arch": {
            "name": spec.name,
            "backbone": cfg.backbone,
            "hidden_dim": hidden_dim,
            "ff_dim": cfg.ff_dim,
            "num_blocks": num_blocks,
            "use_film": spec.use_film,
            "value_head_mode": spec.value_head_mode,
        },
        "optimizer": {
            "name": "adamw",
            "weight_decay": cfg.weight_decay,
            "value_head_weight_decay": cfg.value_head_weight_decay,
            "film_weight_decay": cfg.film_weight_decay,
            "aux_label_smoothing": cfg.aux_label_smoothing,
            "ema_decay": cfg.ema_decay,
            "weight_row_l2_max": cfg.weight_row_l2_max,
        },
        "stage2_train_aux": {
            "enabled": cfg.resolved_stage2_use_train_aux(),
            "w_train_aux_q_u": cfg.w_train_aux_q_u,
            "train_aux_hidden": cfg.train_aux_hidden,
            "train_aux_cooldown_end": cfg.train_aux_cooldown_end,
        },
        "estimated_peak_disk_gib": round(estimate_peak_disk_bytes(cfg) / (1024**3), 3),
        "stage0_bc": {
            "shared_bc_shard": cfg.bc_shard is not None,
            "bc_shard": str(bc_shard_path),
            "episodes": cfg.bc_episodes,
            "sims": cfg.bc_sims,
            "epochs": cfg.bc_epochs,
            "lr_range": [cfg.bc_lr_start, cfg.bc_lr_end],
            "checkpoint": str(run_dir / "stage0_bc" / "train" / "checkpoint_last.pt"),
            "exported_fp16_icxv": str(run_dir / "stage0_bc" / "train" / "model_v1_fp16.icxv"),
        },
        "stage1_ppo": stage1_plan,
        "stage2_az": {
            "stable_rounds": stable_rounds,
            "cooldown_rounds": cooldown_rounds,
            "cooldown_swa_start_idx": swa_start_c_idx,
            "rounds": stage2_plan,
        },
        "gate_dir": str(run_dir / "gate"),
        "final_dir": str(run_dir / "final"),
        "summary_json": str(run_dir / "summary.json"),
    }


def run_unified_pipeline(
    cfg: UnifiedConfig,
    *,
    rust_runner: Optional[Callable[[List[str], str], Tuple[str, float]]] = None,
    model_factory: Optional[Callable[[CraftV1Config], CraftV1Net]] = None,
) -> Dict[str, Any]:
    """Execute the full resumable 3-stage unified pipeline (Stage 0 BC -> Stage 1 PPO -> Stage 2 AZ)."""
    plan = build_execution_plan(cfg)
    if cfg.dry_run:
        print(json.dumps(plan, indent=2))
        return plan

    run_dir = _validate_run_dir(Path(cfg.run_dir))
    bin_path = Path(cfg.bin_path)
    if rust_runner is None and not bin_path.exists():
        raise FileNotFoundError(
            f"icexiv-craft-rl binary not found at {bin_path}; build it first with:\n"
            f"  {MISSING_BIN_HINT}"
        )
    runner: Callable[[List[str], str], Tuple[str, float]] = (
        rust_runner if rust_runner is not None else (lambda cmd, label: _run_rust_cmd(cmd, label=label))
    )

    state_path = run_dir / "pipeline_state.json"
    metrics_jsonl = run_dir / "metrics.jsonl"
    summary_path = run_dir / "summary.json"
    state = (
        _load_state(state_path)
        if cfg.resume
        else {
            "stage0_done": False,
            "stage0_metrics": None,
            "stage1_completed_rounds": [],
            "stage1_metrics": {},
            "stage2_completed_rounds": [],
            "stage2_metrics": {},
            "best_stable_round": None,
            "best_cooldown_round": None,
            "gate_done": False,
            "gate_metrics": None,
            "final_done": False,
        }
    )

    if cfg.resume and state.get("final_done") and summary_path.exists():
        print(f"[Unified Resume] Pipeline already complete -> {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    free_bytes, net_needed = check_disk_space(run_dir, cfg)
    est_bytes = estimate_peak_disk_bytes(cfg)
    hidden_dim = cfg.resolved_hidden_dim()
    num_blocks = cfg.resolved_num_blocks()
    use_film = cfg.resolved_use_film()
    value_head_mode = cfg.resolved_value_head_mode()

    print(
        f"[Unified Preflight] arch={cfg.arch} (H={hidden_dim}, B={num_blocks}, "
        f"film={use_film}, vh={value_head_mode}) | preset={cfg.preset} | run_dir={run_dir} | "
        f"seed={cfg.seed} | free={free_bytes / (1024**3):.2f} GiB | "
        f"net_needed={net_needed / (1024**3):.2f} GiB (est_peak={est_bytes / (1024**3):.2f} GiB)",
        flush=True,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.resume and metrics_jsonl.exists():
        metrics_jsonl.unlink()

    pipeline_t0 = time.perf_counter()

    # =========================================================================
    # STAGE 0: Zero-Leakage BC Safety Base Warmup
    # =========================================================================
    s0_dir = run_dir / "stage0_bc"
    s0_train_dir = s0_dir / "train"
    s0_ckpt = s0_train_dir / "checkpoint_last.pt"
    s0_fp16 = s0_train_dir / "model_v1_fp16.icxv"
    bc_shard_path = (
        Path(cfg.bc_shard).resolve()
        if cfg.bc_shard is not None
        else (s0_dir / "bc_teacher.azshard")
    )

    if cfg.resume and state.get("stage0_done") and s0_ckpt.exists() and s0_fp16.exists():
        print(f"\n[Stage 0 BC Resume] Skipping completed Stage 0 -> {s0_fp16}", flush=True)
        s0_metrics = state["stage0_metrics"]
    else:
        s0_t0 = time.perf_counter()
        s0_dir.mkdir(parents=True, exist_ok=True)
        bc_collect_stats: Dict[str, Any] = {}
        if cfg.bc_shard is not None:
            if not bc_shard_path.exists():
                raise FileNotFoundError(f"--bc-shard does not exist: {bc_shard_path}")
            print(f"\n[Stage 0 BC] Using shared BC shard -> {bc_shard_path}", flush=True)
        elif not (cfg.resume and bc_shard_path.exists()):
            bc_out, _ = runner(
                [
                    str(bin_path),
                    "bc-teacher-v1",
                    "--out",
                    str(bc_shard_path),
                    "--episodes",
                    str(cfg.bc_episodes),
                    "--seed",
                    str(cfg.seed),
                    "--threads",
                    str(cfg.threads),
                    "--sims",
                    str(cfg.bc_sims),
                ],
                "Stage 0 BC Teacher Rollout",
            )
            bc_collect_stats = parse_rust_summary_stdout(bc_out)

        bc_recs, _, bc_bytes = _inspect_shards([bc_shard_path])
        bc_train_recs = _effective_train_records([bc_shard_path], cfg.val_holdout_frac)
        bc_spe = max(1, (bc_train_recs + cfg.bc_batch_size - 1) // cfg.bc_batch_size)
        bc_total_steps = max(1, bc_spe * cfg.bc_epochs)
        bc_end_scale = max(1e-4, float(cfg.bc_lr_end) / max(1e-12, float(cfg.bc_lr_start)))
        bc_preload = _resolve_gpu_preload(cfg, bc_bytes)

        s0_train_cfg = TrainConfig(
            train_shards=(str(bc_shard_path),),
            val_shards=(),
            val_holdout_frac=cfg.val_holdout_frac,
            out_dir=str(s0_train_dir),
            backbone=cfg.backbone,
            hidden_dim=hidden_dim,
            ff_dim=cfg.ff_dim,
            num_blocks=num_blocks,
            has_film=use_film,
            use_film=use_film,
            has_head_act=True,
            value_head_mode=value_head_mode,
            arch_preset=cfg.arch,
            epochs=cfg.bc_epochs,
            batch_size=cfg.bc_batch_size,
            optimizer="adamw",
            decay_style="linear",
            adamw_lr=cfg.bc_lr_start,
            weight_decay=cfg.weight_decay,
            film_weight_decay=cfg.film_weight_decay,
            value_head_weight_decay=cfg.value_head_weight_decay,
            mix_alpha=0.0,
            broken_policy_weight=1.0,
            aux_label_smoothing=cfg.aux_label_smoothing,
            use_train_aux=False,
            w_train_aux_q_u=0.0,
            weight_row_l2_max=cfg.weight_row_l2_max,
            precision=cfg.precision,
            ema_decay=cfg.ema_decay,
            disable_swa=True,
            export_source="ema",
            export_dtypes=("fp16",),
            verify_exports=True,
            cooldown_steps=bc_total_steps,
            lr_segment_start=1.0,
            lr_segment_end=bc_end_scale,
            preload_to_gpu=bc_preload,
            seed=cfg.seed + 101,
            device=cfg.device,
        )
        print(
            f"\n[Stage 0 BC GPU Train] recs={bc_recs} ({bc_bytes / (1024**2):.1f} MiB, "
            f"ep={cfg.bc_epochs}, lr={cfg.bc_lr_start:.1e}->{cfg.bc_lr_end:.1e}, "
            f"preload_gpu={bc_preload})",
            flush=True,
        )
        s0_train_sum = run_training(s0_train_cfg, model_factory=model_factory)

        s0_val_pure, s0_val_search = _run_val_ood_pair(
            runner,
            bin_path,
            s0_fp16,
            s0_dir,
            pure_sims=cfg.val_pure_sims,
            search_sims=cfg.val_search_sims,
            c_scale=cfg.az_c_scale,
            threads=cfg.threads,
            tag="Stage 0 BC",
        )
        s0_score = compute_val_ood_score(s0_val_pure, s0_val_search)
        s0_wall = time.perf_counter() - s0_t0
        po, so = s0_val_pure["overall"], s0_val_search["overall"]
        print(
            f"[Stage 0 BC Done] wall={s0_wall:.1f}s | Pure Comp={po['completion_rate']*100:.2f}% "
            f"Full={po['full_goal_rate']*100:.2f}% | Search Comp={so['completion_rate']*100:.2f}% "
            f"Full={so['full_goal_rate']*100:.2f}% | score={s0_score:.4f}",
            flush=True,
        )
        s0_metrics = {
            "stage": "stage0_bc",
            "wall_secs": s0_wall,
            "bc_shard": str(bc_shard_path),
            "collector": bc_collect_stats,
            "train": {
                "n_train": s0_train_sum["n_train"],
                "n_val": s0_train_sum["n_val"],
                "avg_samples_per_sec": s0_train_sum["avg_samples_per_sec"],
                "loss_start": s0_train_sum["history"][0]["train_loss"],
                "loss_end": s0_train_sum["history"][-1]["train_loss"],
                "holdout_val": s0_train_sum["final_val_swa"],
            },
            "val_ood_score": s0_score,
            "val_ood_pure": po,
            "val_ood_search": so,
        }
        state["stage0_done"] = True
        state["stage0_metrics"] = s0_metrics
        _save_state_atomic(state_path, state)
        _append_metrics_jsonl(metrics_jsonl, s0_metrics)

    # Track current active weights moving from Stage 0 -> Stage 1 -> Stage 2
    cur_ckpt = s0_ckpt
    cur_fp16 = s0_fp16
    cur_state_key = "ema_state_dict"

    # =========================================================================
    # STAGE 1: High-Throughput Masked PPO Base
    # =========================================================================
    for r in range(cfg.ppo_rounds):
        r_dir = run_dir / "stage1_ppo" / f"r{r:02d}"
        train_dir = r_dir / "train"
        azppo_path = r_dir / "rollout.azppo"
        r_ckpt = train_dir / "checkpoint_last.pt"
        r_fp16 = train_dir / "model_v1_fp16.icxv"

        if (
            cfg.resume
            and r in state["stage1_completed_rounds"]
            and r_ckpt.exists()
            and r_fp16.exists()
        ):
            print(f"\n[Stage 1 PPO Resume] Skipping completed r{r:02d} -> {r_fp16}", flush=True)
            cur_ckpt = r_ckpt
            cur_fp16 = r_fp16
            cur_state_key = "model_state_dict"
            continue

        r_t0 = time.perf_counter()
        r_dir.mkdir(parents=True, exist_ok=True)
        sched = ppo_round_schedule(r, cfg)

        ppo_out, _ = runner(
            [
                str(bin_path),
                "ppo-rollout-v1",
                "--model",
                str(cur_fp16),
                "--out",
                str(azppo_path),
                "--episodes",
                str(cfg.ppo_episodes_per_round),
                "--seed",
                str(cfg.seed + 10_000 + r * 1009),
                "--threads",
                str(cfg.threads),
                "--batch-size",
                str(cfg.actor_batch_size),
                "--shaping-alpha",
                f"{sched['shaping_alpha']:.5f}",
                "--trunc-penalty",
                f"{sched['trunc_penalty']:.4f}",
                "--bust-penalty",
                f"{sched['bust_penalty']:.4f}",
                "--temp",
                f"{sched['temp']:.4f}",
            ],
            f"Stage 1 PPO r{r:02d}/{cfg.ppo_rounds - 1:02d} Rollout",
        )
        rollout_stats = parse_rust_summary_stdout(ppo_out)

        ppo_cfg = PpoTrainConfig(
            out_dir=str(train_dir),
            backbone=cfg.backbone,
            hidden_dim=hidden_dim,
            ff_dim=cfg.ff_dim,
            num_blocks=num_blocks,
            use_film=use_film,
            has_head_act=True,
            value_head_mode=value_head_mode,
            arch_preset=cfg.arch,
            ppo_epochs=cfg.ppo_epochs,
            batch_size=cfg.ppo_batch_size,
            clip_eps=cfg.ppo_clip_eps,
            ent_coef_start=sched["ent_coef_start"],
            ent_coef_end=sched["ent_coef_end"],
            lr=sched["lr_start"],
            lr_end=sched["lr_end"],
            weight_decay=cfg.weight_decay,
            film_weight_decay=cfg.film_weight_decay,
            value_head_weight_decay=cfg.value_head_weight_decay,
            aux_label_smoothing=cfg.aux_label_smoothing,
            weight_row_l2_max=cfg.weight_row_l2_max,
            ema_decay=cfg.ema_decay,
            export_source="model",
            export_dtypes=("fp16",),
            verify_exports=True,
            init_from=str(cur_ckpt) if r == 0 else None,
            init_state_key=cur_state_key,
            resume_from=str(cur_ckpt) if r > 0 else None,
            precision=cfg.precision,
            val_holdout_frac=cfg.val_holdout_frac,
            seed=cfg.seed + 20_000 + r * 131,
            device=cfg.device,
        )
        print(
            f"\n[Stage 1 PPO r{r:02d} GPU Update] shaping={sched['shaping_alpha']:.4f} "
            f"temp={sched['temp']:.3f} lr={sched['lr_start']:.2e}->{sched['lr_end']:.2e} "
            f"ent={sched['ent_coef_start']:.4f}->{sched['ent_coef_end']:.4f}",
            flush=True,
        )
        ppo_train_sum = run_ppo_training([azppo_path], ppo_cfg, model_factory=model_factory)

        run_val = ((r + 1) % max(1, cfg.ppo_val_every) == 0) or (r == cfg.ppo_rounds - 1)
        val_pure_o = None
        val_search_o = None
        val_score = None
        if run_val:
            vp, vs = _run_val_ood_pair(
                runner,
                bin_path,
                r_fp16,
                r_dir,
                pure_sims=cfg.val_pure_sims,
                search_sims=cfg.val_search_sims,
                c_scale=cfg.az_c_scale,
                threads=cfg.threads,
                tag=f"Stage 1 PPO r{r:02d}",
            )
            val_pure_o = vp["overall"]
            val_search_o = vs["overall"]
            val_score = compute_val_ood_score(vp, vs)
            print(
                f"[Stage 1 PPO r{r:02d} val-ood] Pure Comp={val_pure_o['completion_rate']*100:.2f}% "
                f"Full={val_pure_o['full_goal_rate']*100:.2f}% | "
                f"Search Comp={val_search_o['completion_rate']*100:.2f}% "
                f"Full={val_search_o['full_goal_rate']*100:.2f}% | score={val_score:.4f}",
                flush=True,
            )

        r_wall = time.perf_counter() - r_t0
        ppo_rec = {
            "stage": f"stage1_ppo_r{r:02d}",
            "round": r,
            "wall_secs": r_wall,
            "schedule": sched,
            "rollout": rollout_stats,
            "train": {
                "n_train": ppo_train_sum["n_train"],
                "n_val": ppo_train_sum["n_val"],
                "approx_kl": ppo_train_sum["approx_kl"],
                "clip_frac": ppo_train_sum["clip_frac"],
                "entropy": ppo_train_sum["entropy"],
                "val_u_mae": ppo_train_sum["val_u_mae"],
                "val_value_ece_mc": ppo_train_sum["val_value_ece_mc"],
                "val_aux_bce": ppo_train_sum["val_aux_bce"],
                "avg_samples_per_sec": ppo_train_sum["avg_samples_per_sec"],
            },
            "val_ood_score": val_score,
            "val_ood_pure": val_pure_o,
            "val_ood_search": val_search_o,
        }
        _append_metrics_jsonl(metrics_jsonl, ppo_rec)
        if r not in state["stage1_completed_rounds"]:
            state["stage1_completed_rounds"].append(r)
        state["stage1_metrics"][str(r)] = ppo_rec
        _save_state_atomic(state_path, state)

        # Prune on-policy `.azppo` shard immediately after training unless --keep-all-shards
        if not cfg.keep_all_shards and azppo_path.exists():
            azppo_path.unlink()

        cur_ckpt = r_ckpt
        cur_fp16 = r_fp16
        cur_state_key = "model_state_dict"

    stage1_final_ckpt = cur_ckpt
    stage1_final_fp16 = cur_fp16
    stage1_final_state_key = cur_state_key

    # =========================================================================
    # STAGE 2: Symmetric High-Density AZ Refinement + Clean Online Cooldown
    # =========================================================================
    stable_rounds = int(cfg.az_stable_rounds)
    cooldown_rounds = int(cfg.az_cooldown_rounds)
    total_az_rounds = cfg.resolved_az_total_rounds()
    swa_start_c_idx = cfg.resolved_cooldown_swa_start_idx()
    cd_min_ratio = float(cfg.az_lr_cooldown_end) / max(1e-12, float(cfg.az_lr_stable))

    az_last_ckpt: Optional[Path] = None
    az_last_fp16: Path = stage1_final_fp16
    prev_global_step = 0

    for r in range(total_az_rounds):
        in_cooldown = r >= stable_rounds
        c_idx = r - stable_rounds

        if in_cooldown and c_idx == 0:
            best_stable_r = state.get("best_stable_round")
            if best_stable_r is None and stable_rounds > 0:
                best_stable_r = select_best_round(state["stage2_metrics"], range(stable_rounds))
                state["best_stable_round"] = best_stable_r
                _save_state_atomic(state_path, state)
            if best_stable_r is not None:
                best_m = state["stage2_metrics"][str(best_stable_r)]
                az_last_ckpt = (
                    run_dir / "stage2_az" / "rounds" / f"r{best_stable_r:02d}" / "train" / "checkpoint_last.pt"
                )
                az_last_fp16 = (
                    run_dir / "stage2_az" / "rounds" / f"r{best_stable_r:02d}" / "train" / "model_v1_fp16.icxv"
                )
                prev_global_step = int(best_m["train"]["global_step"])
                cd_wf_init = resolve_cooldown_window_floor(stable_rounds, best_stable_r)
                rollback_gap = max(0, (stable_rounds - 1) - int(best_stable_r))
                print(
                    f"\n[Stage 2 Stable -> Cooldown] Starting from best Stable Round {best_stable_r:02d} "
                    f"(score={best_m['val_ood_score']:.4f}, rollback_gap={rollback_gap}, "
                    f"window_floor={cd_wf_init})",
                    flush=True,
                )

        r_dir = run_dir / "stage2_az" / "rounds" / f"r{r:02d}"
        train_dir = r_dir / "train"
        sp_shard = r_dir / "selfplay.azshard"
        sp_traj = r_dir / "selfplay.aztraj"
        r_ckpt = train_dir / "checkpoint_last.pt"
        r_fp16 = train_dir / "model_v1_fp16.icxv"

        cd_wf = (
            resolve_cooldown_window_floor(stable_rounds, state.get("best_stable_round"))
            if in_cooldown
            else None
        )
        wf = cd_wf if in_cooldown else 0
        assert wf is not None
        rean_srcs = az_reanalyze_sources(
            r,
            reanalyze_rounds=cfg.az_reanalyze_rounds,
            replay_window=cfg.az_replay_window,
            window_floor=wf,
        )
        replay_shards = compute_az_replay_window_shards(
            run_dir,
            r,
            replay_window=cfg.az_replay_window,
            reanalyze_rounds=cfg.az_reanalyze_rounds,
            stable_rounds=stable_rounds,
            cooldown_window_floor=cd_wf,
        )

        if (
            cfg.resume
            and r in state["stage2_completed_rounds"]
            and r_ckpt.exists()
            and r_fp16.exists()
        ):
            print(f"\n[Stage 2 AZ Resume] Skipping completed r{r:02d} -> {r_fp16}", flush=True)
            az_last_ckpt = r_ckpt
            az_last_fp16 = r_fp16
            rm = state["stage2_metrics"].get(str(r), {})
            prev_global_step = int(rm.get("train", {}).get("global_step", prev_global_step))
            continue

        r_t0 = time.perf_counter()
        r_dir.mkdir(parents=True, exist_ok=True)
        phase_label = (
            f"Stage 2 Cooldown c{c_idx:02d}/R{r:02d}" if in_cooldown else f"Stage 2 Stable R{r:02d}"
        )

        # 1. High-density Self-Play (`actor-v1`)
        sp_out, _ = runner(
            [
                str(bin_path),
                "actor-v1",
                "--weights",
                str(az_last_fp16),
                "--episodes",
                str(cfg.az_episodes_per_round),
                "--threads",
                str(cfg.threads),
                "--batch-size",
                str(cfg.actor_batch_size),
                "--full-prob",
                f"{cfg.az_full_prob:.4f}",
                "--full-sims",
                str(cfg.az_full_sims),
                "--fast-sims",
                str(cfg.az_fast_sims),
                "--c-scale",
                f"{cfg.az_c_scale:.4f}",
                "--u-search-min",
                f"{cfg.az_u_search_min:.4f}",
                "--seed",
                str(cfg.seed + 50_000 + r * 1009),
                "--out-shard",
                str(sp_shard),
                "--save-traj",
                str(sp_traj),
                "--verify",
            ],
            f"{phase_label} Self-Play",
        )
        actor_stats = parse_rust_summary_stdout(sp_out)

        # 2. Reanalyze prior trajectory (`192` sims in Stable, `256` sims in Cooldown)
        rean_sims = cfg.az_reanalyze_sims_cooldown if in_cooldown else cfg.az_reanalyze_sims_stable
        reanalyze_stats: List[Dict[str, Any]] = []
        for k in rean_srcs:
            src_traj = run_dir / "stage2_az" / "rounds" / f"r{k:02d}" / "selfplay.aztraj"
            dst_shard = r_dir / f"reanalyzed_from_r{k:02d}.azshard"
            rean_out, _ = runner(
                [
                    str(bin_path),
                    "actor-v1",
                    "--weights",
                    str(az_last_fp16),
                    "--reanalyze-traj",
                    str(src_traj),
                    "--reanalyze-sims",
                    str(rean_sims),
                    "--c-scale",
                    f"{cfg.az_c_scale:.4f}",
                    "--u-search-min",
                    f"{cfg.az_u_search_min:.4f}",
                    "--threads",
                    str(cfg.threads),
                    "--batch-size",
                    str(cfg.actor_batch_size),
                    "--seed",
                    str(cfg.seed + 60_000 + r * 1009 + k * 37),
                    "--out-shard",
                    str(dst_shard),
                    "--verify",
                ],
                f"{phase_label} Reanalyze r{k:02d} (sims={rean_sims})",
            )
            rs = parse_rust_summary_stdout(rean_out)
            rs["source_round"] = k
            reanalyze_stats.append(rs)

        # 3. Pure AdamW GPU Update
        total_recs, shard_full_counts, window_bytes = _inspect_shards(replay_shards)
        n_train_eff = _effective_train_records(replay_shards, cfg.val_holdout_frac)
        steps_per_epoch = max(1, (n_train_eff + cfg.az_batch_size - 1) // cfg.az_batch_size)
        round_steps = steps_per_epoch * cfg.az_epochs
        shard_pol_weights = compute_shard_policy_weights(
            shard_full_counts, latest_target_share=cfg.az_latest_policy_share
        )
        use_preload = _resolve_gpu_preload(cfg, window_bytes)

        if in_cooldown:
            lr_seg_start, lr_seg_end = cooldown_round_lr_bounds(
                c_idx, cooldown_rounds, min_lr_ratio=cd_min_ratio
            )
            aux_seg_start, aux_seg_end = cooldown_round_aux_scale_bounds(
                c_idx, cooldown_rounds, end_scale=cfg.train_aux_cooldown_end
            )
            warmup_steps = 0
            wsd_horizon = 0
            # Per-round exact `cd_steps = round_steps` with exact linear segment bounds
            cd_steps = round_steps
            swa_enabled = c_idx >= swa_start_c_idx
            disable_swa = not swa_enabled
            reset_swa = (not swa_enabled) or (c_idx == swa_start_c_idx)
            swa_start_frac: Optional[float] = 0.0 if swa_enabled else None
            init_from = None
            resume_from = str(az_last_ckpt)
        elif r == 0:
            lr_seg_start, lr_seg_end = None, None
            aux_seg_start, aux_seg_end = 1.0, 1.0
            warmup_steps = min(200, max(1, round_steps // 4))
            wsd_horizon = max(round_steps * 4, 2000)
            cd_steps = 0
            disable_swa = True
            reset_swa = True
            swa_start_frac = None
            # Warm-start Stage 2 R00 weights cleanly from Stage 1 final checkpoint (fresh Stage 2 AdamW)
            init_from = str(stage1_final_ckpt)
            resume_from = None
        else:
            lr_seg_start, lr_seg_end = None, None
            aux_seg_start, aux_seg_end = 1.0, 1.0
            warmup_steps = 0
            wsd_horizon = max(prev_global_step + round_steps * 4, 2000)
            cd_steps = 0
            disable_swa = True
            reset_swa = True
            swa_start_frac = None
            init_from = None
            resume_from = str(az_last_ckpt)

        stage2_use_aux = cfg.resolved_stage2_use_train_aux()
        train_cfg = TrainConfig(
            train_shards=tuple(str(p) for p in replay_shards),
            val_shards=(),
            val_holdout_frac=cfg.val_holdout_frac,
            out_dir=str(train_dir),
            backbone=cfg.backbone,
            hidden_dim=hidden_dim,
            ff_dim=cfg.ff_dim,
            num_blocks=num_blocks,
            has_film=use_film,
            use_film=use_film,
            has_head_act=True,
            value_head_mode=value_head_mode,
            arch_preset=cfg.arch,
            epochs=cfg.az_epochs,
            batch_size=cfg.az_batch_size,
            optimizer="adamw",
            decay_style="linear",
            adamw_lr=cfg.az_lr_stable,
            weight_decay=cfg.weight_decay,
            film_weight_decay=cfg.film_weight_decay,
            value_head_weight_decay=cfg.value_head_weight_decay,
            mix_alpha=cfg.az_mix_alpha,
            broken_policy_weight=cfg.az_broken_policy_weight,
            aux_label_smoothing=cfg.aux_label_smoothing,
            use_train_aux=stage2_use_aux,
            train_aux_hidden=cfg.train_aux_hidden,
            w_train_aux_q_u=cfg.w_train_aux_q_u if stage2_use_aux else 0.0,
            train_aux_scale_start=aux_seg_start,
            train_aux_scale_end=aux_seg_end,
            weight_row_l2_max=cfg.weight_row_l2_max,
            precision=cfg.precision,
            ema_decay=cfg.ema_decay,
            disable_swa=disable_swa,
            swa_start_frac=swa_start_frac,
            export_source="ema",
            export_dtypes=("fp16",),
            verify_exports=True,
            init_from=init_from,
            init_state_key=stage1_final_state_key,
            resume_from=resume_from,
            cooldown_steps=cd_steps,
            lr_segment_start=lr_seg_start,
            lr_segment_end=lr_seg_end,
            reset_swa=reset_swa,
            warmup_steps=warmup_steps,
            wsd_total_steps=wsd_horizon,
            stable_frac=0.99,
            shard_policy_weights=shard_pol_weights,
            preload_to_gpu=use_preload,
            seed=cfg.seed + 70_000 + r * 131,
            device=cfg.device,
        )
        print(
            f"\n[{phase_label} GPU Train] shards={[p.parent.name + '/' + p.name for p in replay_shards]} "
            f"(recs={total_recs}, ep={cfg.az_epochs}, preload_gpu={use_preload}, "
            f"swa={'on' if not disable_swa else 'off'}, "
            f"lr_seg={None if lr_seg_start is None else [round(lr_seg_start, 4), round(lr_seg_end or 0.0, 4)]})",
            flush=True,
        )
        train_sum = run_training(train_cfg, model_factory=model_factory)
        prev_global_step = int(train_sum["global_step"])

        # 4. val-ood-v1 evaluation
        val_pure, val_search = _run_val_ood_pair(
            runner,
            bin_path,
            r_fp16,
            r_dir,
            pure_sims=cfg.val_pure_sims,
            search_sims=cfg.val_search_sims,
            c_scale=cfg.az_c_scale,
            threads=cfg.threads,
            tag=phase_label,
        )
        val_score = compute_val_ood_score(val_pure, val_search)
        r_wall = time.perf_counter() - r_t0
        po, so = val_pure["overall"], val_search["overall"]
        print(
            f"[{phase_label} Done] wall={r_wall:.1f}s | Pure Comp={po['completion_rate']*100:.2f}% "
            f"Full={po['full_goal_rate']*100:.2f}% | Search Comp={so['completion_rate']*100:.2f}% "
            f"Full={so['full_goal_rate']*100:.2f}% | score={val_score:.4f}",
            flush=True,
        )

        az_rec = {
            "stage": f"stage2_az_r{r:02d}",
            "phase": "online_cooldown" if in_cooldown else "stable",
            "round": r,
            "wall_secs": r_wall,
            "window_floor": wf,
            "replay_window_shards": [str(p) for p in replay_shards],
            "shard_policy_weights": list(shard_pol_weights),
            "actor": actor_stats,
            "reanalyze": reanalyze_stats,
            "train": {
                "global_step": train_sum["global_step"],
                "n_train": train_sum["n_train"],
                "n_val": train_sum["n_val"],
                "swa_snapshots": train_sum["swa_snapshots"],
                "avg_samples_per_sec": train_sum["avg_samples_per_sec"],
                "lr_start": train_sum["history"][0]["lr_scale"],
                "lr_end": train_sum["history"][-1]["lr_scale"],
                "loss_start": train_sum["history"][0]["train_loss"],
                "loss_end": train_sum["history"][-1]["train_loss"],
                "holdout_val": train_sum["final_val_swa"],
            },
            "val_ood_score": val_score,
            "val_ood_pure": po,
            "val_ood_search": so,
        }
        _append_metrics_jsonl(metrics_jsonl, az_rec)
        if r not in state["stage2_completed_rounds"]:
            state["stage2_completed_rounds"].append(r)
        state["stage2_metrics"][str(r)] = az_rec
        _save_state_atomic(state_path, state)

        if not cfg.keep_all_shards:
            prune_res = prune_expired_az_artifacts(
                run_dir,
                r,
                total_rounds=total_az_rounds,
                stable_rounds=stable_rounds,
                replay_window=cfg.az_replay_window,
                reanalyze_rounds=cfg.az_reanalyze_rounds,
                cooldown_window_floor=cd_wf,
            )
            if prune_res["deleted_files"]:
                print(
                    f"[Stage 2 Prune r{r:02d}] deleted {len(prune_res['deleted_files'])} file(s), "
                    f"freed {prune_res['freed_bytes'] / (1024**2):.1f} MiB",
                    flush=True,
                )

        az_last_ckpt = r_ckpt
        az_last_fp16 = r_fp16

    if state.get("best_stable_round") is None and stable_rounds > 0:
        state["best_stable_round"] = select_best_round(
            state["stage2_metrics"], range(stable_rounds)
        )
        _save_state_atomic(state_path, state)

    if state.get("best_cooldown_round") is None and cooldown_rounds > 0:
        state["best_cooldown_round"] = select_best_round(
            state["stage2_metrics"], range(stable_rounds, total_az_rounds)
        )
        _save_state_atomic(state_path, state)

    # =========================================================================
    # 4-Way Gate (`best_stable` / `best_cooldown` / `cooldown_end` / `cooldown_swa`) + Final Export
    # =========================================================================
    gate_dir = run_dir / "gate"
    gate_selected_pt = gate_dir / "selected_model.pt"

    if cfg.resume and state.get("gate_done") and state.get("gate_metrics") and gate_selected_pt.exists():
        gate_metrics = state["gate_metrics"]
        print(
            f"\n[4-Way Gate Resume] winner={gate_metrics['winner']} "
            f"(score={gate_metrics['winner_score']:.4f})",
            flush=True,
        )
    else:
        gate_dir.mkdir(parents=True, exist_ok=True)
        candidates: Dict[str, Dict[str, Any]] = {}
        candidate_sds: Dict[str, Dict[str, torch.Tensor]] = {}
        model_cfg: Optional[CraftV1Config] = None

        if stable_rounds > 0:
            best_r = int(state["best_stable_round"])
            best_dir = run_dir / "stage2_az" / "rounds" / f"r{best_r:02d}"
            best_ckpt_path = best_dir / "train" / "checkpoint_last.pt"
            best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            model_cfg = craft_v1_config_from_dict(best_ckpt["model_config"])
            best_sd = _extract_checkpoint_state_dict(best_ckpt, "ema_state_dict", best_ckpt_path)
            best_pure = json.loads((best_dir / "val_ood_pure.json").read_text(encoding="utf-8"))
            best_search = json.loads((best_dir / "val_ood_search.json").read_text(encoding="utf-8"))
            candidates["best_stable"] = {
                "round": best_r,
                "score": compute_val_ood_score(best_pure, best_search),
                "val_ood_pure": best_pure,
                "val_ood_search": best_search,
            }
            candidate_sds["best_stable"] = best_sd

        if cooldown_rounds > 0:
            best_cd_r = int(state["best_cooldown_round"])
            best_cd_dir = run_dir / "stage2_az" / "rounds" / f"r{best_cd_r:02d}"
            best_cd_ckpt_path = best_cd_dir / "train" / "checkpoint_last.pt"
            best_cd_ckpt = torch.load(best_cd_ckpt_path, map_location="cpu", weights_only=False)
            if model_cfg is None:
                model_cfg = craft_v1_config_from_dict(best_cd_ckpt["model_config"])
            best_cd_sd = _extract_checkpoint_state_dict(
                best_cd_ckpt, "ema_state_dict", best_cd_ckpt_path
            )
            best_cd_pure = json.loads(
                (best_cd_dir / "val_ood_pure.json").read_text(encoding="utf-8")
            )
            best_cd_search = json.loads(
                (best_cd_dir / "val_ood_search.json").read_text(encoding="utf-8")
            )
            best_cd_pt = gate_dir / "best_cooldown.pt"
            best_cd_fp32 = gate_dir / "best_cooldown_fp32.icxv"
            best_cd_fp16 = gate_dir / "best_cooldown_fp16.icxv"
            _, best_cd_verify, best_cd_wh = _export_state_dict_to_icxv(
                model_cfg,
                best_cd_sd,
                pt_out=best_cd_pt,
                icxv_dtypes=[("fp32", best_cd_fp32), ("fp16", best_cd_fp16)],
                metadata={
                    "source": f"best_cooldown_r{best_cd_r:02d}",
                    "round": best_cd_r,
                    "arch": cfg.arch,
                    "preset": cfg.preset,
                },
                model_factory=model_factory,
            )
            candidates["best_cooldown"] = {
                "round": best_cd_r,
                "score": compute_val_ood_score(best_cd_pure, best_cd_search),
                "weight_health": best_cd_wh,
                "verify_fp32": best_cd_verify["fp32"],
                "verify_fp16": best_cd_verify["fp16"],
                "checkpoint": str(best_cd_pt),
                "fp32_icxv": str(best_cd_fp32),
                "fp16_icxv": str(best_cd_fp16),
                "val_ood_pure": best_cd_pure,
                "val_ood_search": best_cd_search,
            }
            candidate_sds["best_cooldown"] = best_cd_sd

            end_r = total_az_rounds - 1
            end_dir = run_dir / "stage2_az" / "rounds" / f"r{end_r:02d}"
            end_ckpt_path = end_dir / "train" / "checkpoint_last.pt"
            end_ckpt = torch.load(end_ckpt_path, map_location="cpu", weights_only=False)
            if model_cfg is None:
                model_cfg = craft_v1_config_from_dict(end_ckpt["model_config"])
            end_sd = _extract_checkpoint_state_dict(end_ckpt, "ema_state_dict", end_ckpt_path)
            end_pure = json.loads((end_dir / "val_ood_pure.json").read_text(encoding="utf-8"))
            end_search = json.loads((end_dir / "val_ood_search.json").read_text(encoding="utf-8"))
            candidates["cooldown_end"] = {
                "round": end_r,
                "score": compute_val_ood_score(end_pure, end_search),
                "val_ood_pure": end_pure,
                "val_ood_search": end_search,
            }
            candidate_sds["cooldown_end"] = end_sd

            swa_info = end_ckpt.get("swa_state_dict") or {}
            if swa_info.get("num_averaged", 0) > 0 and swa_info.get("avg_state"):
                swa_sd = _extract_checkpoint_state_dict(end_ckpt, "swa_state_dict", end_ckpt_path)
                swa_fp16 = gate_dir / "cooldown_swa_fp16.icxv"
                _, swa_verify, swa_wh = _export_state_dict_to_icxv(
                    model_cfg,
                    swa_sd,
                    pt_out=None,
                    icxv_dtypes=[("fp16", swa_fp16)],
                    metadata={
                        "source": f"cooldown_swa_{swa_info['num_averaged']}",
                        "arch": cfg.arch,
                        "preset": cfg.preset,
                    },
                    model_factory=model_factory,
                )
                swa_pure, swa_search = _run_val_ood_pair(
                    runner,
                    bin_path,
                    swa_fp16,
                    gate_dir,
                    pure_sims=cfg.val_pure_sims,
                    search_sims=cfg.val_search_sims,
                    c_scale=cfg.az_c_scale,
                    threads=cfg.threads,
                    tag=f"4-Way Gate Cooldown SWA ({swa_info['num_averaged']} snaps)",
                    prefix="val_ood_swa",
                )
                candidates["cooldown_swa"] = {
                    "score": compute_val_ood_score(swa_pure, swa_search),
                    "swa_snapshots": int(swa_info["num_averaged"]),
                    "weight_health": swa_wh,
                    "verify_fp16": swa_verify["fp16"],
                    "val_ood_pure": swa_pure,
                    "val_ood_search": swa_search,
                }
                candidate_sds["cooldown_swa"] = swa_sd

        if not candidates:
            # Degenerate case where Stage 2 has 0 rounds: fall back to Stage 1 / Stage 0 final
            fb_ckpt = torch.load(stage1_final_ckpt, map_location="cpu", weights_only=False)
            model_cfg = craft_v1_config_from_dict(fb_ckpt["model_config"])
            fb_sd = _extract_checkpoint_state_dict(
                fb_ckpt, stage1_final_state_key, stage1_final_ckpt
            )
            fb_fp16 = gate_dir / "fallback_fp16.icxv"
            _export_state_dict_to_icxv(
                model_cfg,
                fb_sd,
                pt_out=None,
                icxv_dtypes=[("fp16", fb_fp16)],
                metadata={"source": "stage1_final", "arch": cfg.arch},
                model_factory=model_factory,
            )
            fb_pure, fb_search = _run_val_ood_pair(
                runner,
                bin_path,
                fb_fp16,
                gate_dir,
                pure_sims=cfg.val_pure_sims,
                search_sims=cfg.val_search_sims,
                c_scale=cfg.az_c_scale,
                threads=cfg.threads,
                tag="Fallback Gate",
                prefix="val_ood_fb",
            )
            candidates["stage1_final"] = {
                "score": compute_val_ood_score(fb_pure, fb_search),
                "val_ood_pure": fb_pure,
                "val_ood_search": fb_search,
            }
            candidate_sds["stage1_final"] = fb_sd

        assert model_cfg is not None
        winner_name, winner_score = select_4way_gate_winner(candidates)
        winner_sd = candidate_sds[winner_name]

        _export_state_dict_to_icxv(
            model_cfg,
            winner_sd,
            pt_out=gate_selected_pt,
            icxv_dtypes=[],
            metadata={"source": winner_name, "arch": cfg.arch, "preset": cfg.preset},
            model_factory=model_factory,
        )
        print(
            f"\n[4-Way Gate] winner={winner_name} (score={winner_score:.4f}) | "
            f"candidates={ {k: round(v['score'], 4) for k, v in candidates.items()} }",
            flush=True,
        )
        gate_metrics = {
            "winner": winner_name,
            "winner_score": winner_score,
            "selected_pt": str(gate_selected_pt),
            "candidates": {
                k: {
                    **({"round": v["round"]} if "round" in v else {}),
                    **(
                        {"fp16_icxv": v["fp16_icxv"], "fp32_icxv": v["fp32_icxv"]}
                        if "fp16_icxv" in v
                        else {}
                    ),
                    "score": v["score"],
                    "val_ood_pure": v["val_ood_pure"]["overall"],
                    "val_ood_search": v["val_ood_search"]["overall"],
                }
                for k, v in candidates.items()
            },
        }
        state["gate_done"] = True
        state["gate_metrics"] = gate_metrics
        _save_state_atomic(state_path, state)
        _append_metrics_jsonl(metrics_jsonl, {"stage": "gate", **gate_metrics})

    # Final Export (FP32 + FP16 `.icxv`) + `verify_icxv` + Final `val-ood-v1` -> `summary.json`
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_pt = final_dir / "model_final.pt"
    final_fp32 = final_dir / "model_v1_fp32.icxv"
    final_fp16 = final_dir / "model_v1_fp16.icxv"

    win_ckpt = torch.load(gate_selected_pt, map_location="cpu", weights_only=False)
    final_model_cfg = craft_v1_config_from_dict(win_ckpt["model_config"])
    final_sd = _extract_checkpoint_state_dict(win_ckpt, "model_state_dict", gate_selected_pt)
    _, verify_reports, final_wh = _export_state_dict_to_icxv(
        final_model_cfg,
        final_sd,
        pt_out=final_pt,
        icxv_dtypes=[("fp32", final_fp32), ("fp16", final_fp16)],
        metadata={
            "arch": cfg.arch,
            "preset": cfg.preset,
            "winner": gate_metrics["winner"],
            "seed": cfg.seed,
        },
        model_factory=model_factory,
    )

    final_val_pure, final_val_search = _run_val_ood_pair(
        runner,
        bin_path,
        final_fp16,
        final_dir,
        pure_sims=cfg.val_pure_sims,
        search_sims=cfg.val_search_sims,
        c_scale=cfg.az_c_scale,
        threads=cfg.threads,
        tag="Final Export",
        prefix="val_ood_final",
    )
    final_score = compute_val_ood_score(final_val_pure, final_val_search)
    total_wall = time.perf_counter() - pipeline_t0

    summary: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "arch": cfg.arch,
        "preset": cfg.preset,
        "seed": cfg.seed,
        "total_wall_secs": total_wall,
        "config": asdict(cfg),
        "stage0_bc": state["stage0_metrics"],
        "stage1_ppo": [
            state["stage1_metrics"][str(r)]
            for r in range(cfg.ppo_rounds)
            if str(r) in state["stage1_metrics"]
        ],
        "stage2_az": {
            "stable_rounds": stable_rounds,
            "cooldown_rounds": cooldown_rounds,
            "best_stable_round": state["best_stable_round"],
            "best_cooldown_round": state.get("best_cooldown_round"),
            "cooldown_window_floor": (
                resolve_cooldown_window_floor(stable_rounds, state.get("best_stable_round"))
                if cooldown_rounds > 0
                else None
            ),
            "rounds": [
                state["stage2_metrics"][str(r)]
                for r in range(total_az_rounds)
                if str(r) in state["stage2_metrics"]
            ],
        },
        "gate": gate_metrics,
        "final_winner": gate_metrics["winner"],
        "final_score": final_score,
        "final_weight_health": final_wh,
        "final_checkpoint": str(final_pt),
        "final_fp32_icxv": str(final_fp32),
        "final_fp32_bytes": final_fp32.stat().st_size,
        "final_fp16_icxv": str(final_fp16),
        "final_fp16_bytes": final_fp16.stat().st_size,
        "verify_reports": verify_reports,
        "final_val_ood_pure": final_val_pure,
        "final_val_ood_search": final_val_search,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _append_metrics_jsonl(
        metrics_jsonl,
        {
            "stage": "final",
            "winner": gate_metrics["winner"],
            "score": final_score,
            "weight_health": final_wh,
            "val_ood_pure": final_val_pure["overall"],
            "val_ood_search": final_val_search["overall"],
        },
    )
    state["final_done"] = True
    _save_state_atomic(state_path, state)
    print(
        f"\n=== UNIFIED PIPELINE COMPLETE ({total_wall:.1f}s) | arch={cfg.arch} "
        f"winner={gate_metrics['winner']} score={final_score:.4f} -> {summary_path} ===",
        flush=True,
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> UnifiedConfig:
    p = argparse.ArgumentParser(
        description="Unified 3-stage controlled-variable trainer (BC + Masked PPO + Symmetric AZ)."
    )
    p.add_argument(
        "--arch",
        choices=tuple(ARCH_SPECS.keys()),
        default="new_icxv",
        help="Model architecture preset: old_icxv (Model A) or new_icxv (Model B)",
    )
    p.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="smoke",
        help="Training schedule preset: smoke or ab_full (12+4)",
    )
    p.add_argument("--stable-rounds", type=int, default=None, help="Override Stage 2 AZ stable rounds")
    p.add_argument("--cooldown-rounds", type=int, default=None, help="Override Stage 2 AZ cooldown rounds")
    p.add_argument(
        "--w-train-aux-q-u",
        type=float,
        default=0.0,
        help="Stage 2 export-and-discard Top-10 Q_u aux weight (0.0=disabled Run 1, 0.04=Run 2)",
    )
    p.add_argument("--train-aux-hidden", type=int, default=128)
    p.add_argument(
        "--train-aux-cooldown-end",
        type=float,
        default=0.0,
        help="Linear cooldown end scale for Top-10 Q_u aux (default 0.0: strict 1.0 -> 0.0)",
    )
    p.add_argument(
        "--weight-row-l2-max",
        type=float,
        default=0.0,
        help="Optional 2D trunk weight row L2 cap guardrail (e.g. 4.0; 0.0=disabled)",
    )
    p.add_argument("--hidden-dim", type=int, default=None, help="Override arch default hidden_dim")
    p.add_argument("--ff-dim", type=int, default=None, help="Optional override ff_dim")
    p.add_argument("--num-blocks", type=int, default=None, help="Override arch default num_blocks")
    p.add_argument("--backbone", choices=("preln_silu", "preln_swiglu"), default="preln_silu")
    p.add_argument(
        "--bc-shard",
        default=None,
        help="Optional pre-generated shared Stage 0 .azshard (auto-generated via bc-teacher-v1 if omitted)",
    )
    p.add_argument(
        "--bin",
        dest="bin_path",
        default=str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl"),
        help="Path to icexiv-craft-rl release binary",
    )
    p.add_argument("--threads", type=int, default=28)
    p.add_argument("--run-dir", default="/tmp/icexiv_v1_unified")
    p.add_argument("--seed", type=int, default=20261228)
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--keep-all-shards", action="store_true")
    p.add_argument("--preload-to-gpu", dest="preload_to_gpu", action="store_true", default=None)
    p.add_argument("--no-preload-to-gpu", dest="preload_to_gpu", action="store_false")
    args = p.parse_args(argv)

    pr = PRESETS[args.preset]
    return UnifiedConfig(
        arch=args.arch,
        preset=args.preset,
        run_dir=args.run_dir,
        bin_path=args.bin_path,
        bc_shard=args.bc_shard,
        backbone=args.backbone,
        hidden_dim=args.hidden_dim,
        ff_dim=args.ff_dim,
        num_blocks=args.num_blocks,
        threads=args.threads,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
        resume=args.resume,
        dry_run=args.dry_run,
        keep_all_shards=args.keep_all_shards,
        preload_to_gpu=args.preload_to_gpu,
        bc_episodes=pr.bc_episodes,
        bc_sims=pr.bc_sims,
        bc_epochs=pr.bc_epochs,
        bc_batch_size=pr.bc_batch_size,
        ppo_rounds=pr.ppo_rounds,
        ppo_episodes_per_round=pr.ppo_episodes_per_round,
        ppo_shaping_anneal_rounds=pr.ppo_shaping_anneal_rounds,
        ppo_epochs=pr.ppo_epochs,
        ppo_batch_size=pr.ppo_batch_size,
        ppo_val_every=pr.ppo_val_every,
        az_stable_rounds=(
            pr.az_stable_rounds if args.stable_rounds is None else int(args.stable_rounds)
        ),
        az_cooldown_rounds=(
            pr.az_cooldown_rounds if args.cooldown_rounds is None else int(args.cooldown_rounds)
        ),
        az_episodes_per_round=pr.az_episodes_per_round,
        az_full_prob=pr.az_full_prob,
        az_full_sims=pr.az_full_sims,
        az_fast_sims=pr.az_fast_sims,
        az_reanalyze_rounds=pr.az_reanalyze_rounds,
        az_reanalyze_sims_stable=pr.az_reanalyze_sims_stable,
        az_reanalyze_sims_cooldown=pr.az_reanalyze_sims_cooldown,
        az_replay_window=pr.az_replay_window,
        az_epochs=pr.az_epochs,
        az_batch_size=pr.az_batch_size,
        w_train_aux_q_u=float(args.w_train_aux_q_u),
        train_aux_hidden=int(args.train_aux_hidden),
        train_aux_cooldown_end=float(args.train_aux_cooldown_end),
        weight_row_l2_max=float(args.weight_row_l2_max),
        val_pure_sims=pr.val_pure_sims,
        val_search_sims=pr.val_search_sims,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    run_unified_pipeline(cfg)


if __name__ == "__main__":
    main()
