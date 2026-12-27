#!/usr/bin/env python3
"""Automated iterative M4.2 training orchestrator for icexiv-craft v1.

Chains the complete zero-leakage closed loop end-to-end with resumable state:
  - Phase 1 — Stable Plateau (`R00 .. R{S-1}`, e.g. 20 rounds for `full`):
      * Round 0 (Cold Start): 28T Rust `actor-v1 --cold-start` (Playout Cap 25% full / 75% fast,
        `c_scale=0.20`, zero-bias `comp_sum` anti-suicide tree ordering, mid/endgame greedy)
        -> GPU Muon (`wd=2e-2`) + AdamW (`value_head wd=1e-2`, `stem/policy wd=3e-3`) WSD training
        (`r0_epochs=6`, explicit warmup, SWA disabled, export strictly `online_ema`)
        -> 480-ep 8-bucket `val-ood-v1` (Pure-RL `sims=0` + Search `sims=64`)
      * Round 1..S-1: Iterative self-play (`--weights <prev_ema_fp16.icxv>`) + Reanalyze
        (`192`-sim) + sliding replay window (latest K rounds, `0.7^age` recency decay,
        `latest_policy_share=0.45`) -> `early_epochs=3` (R01..R10) then `epochs_per_round=2`
        -> safe automatic pruning of expired out-of-window shards/trajectories.
      * Selects the **best Stable checkpoint** by composite `val-ood-v1` Pure + Search score
        (rather than blindly taking the final round) to enter Online Cooldown.
  - Phase 2 — Online WSD Cooldown (`R{S} .. R{S+C-1}`, e.g. 4 rounds for `full`, total 24 rounds):
      * Runs `C` rounds with **fresh online self-play + Reanalyze data** while monotonically
        decaying LR from `1.0 -> 0.02` across all `C` rounds (`2` epochs/round, `reset_swa=True`
        on first cooldown round and `False` thereafter to accumulate cross-round `TailSWA`).
      * Evaluates `best_stable`, `cooldown_end` (`online_ema`), and `cooldown_swa` on 480-ep
        `val-ood-v1`, selecting the winner by 3-way validation gating.
  - Phase 3 — Frozen-Backbone On-Policy Value Head Calibration (optional, `calib_episodes > 0`):
      * Runs 28T Rust `actor-v1 --on-policy-calib` (80% `sims=0` / 20% `sims=16`, zero noise,
        zero tree shaping, unbiased weights) to collect `calib_episodes` (default `12,000` for `full`).
      * Freezes `stem/film/blocks/head_ln/policy_head` (`--freeze-backbone-value-only`),
        calibrating ONLY `value_head` with fresh `AdamW lr=5e-4, wd=1e-3` decaying `1.0 -> 0.05`
        over `4` epochs on pure `z_mc` (`mix_alpha=0.0`, full `w_u/w_s/w_aux`).
      * Evaluates calibrated model on 480-ep `val-ood-v1` and gate-selects with non-regression
        checks on score, `U_MAE`, `E_STEPS MAE`, and `Aux BCE`, exporting verified final
        `model_v1_fp32.icxv` and `model_v1_fp16.icxv`.

All artifacts (shards, trajectories, checkpoints, ICXV weights, JSON metrics) are
written strictly under `--run-dir` (default: `/tmp/icexiv_m4_run`).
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.export_icxv import export_icxv  # noqa: E402
from training.model import CraftV1Config, CraftV1Net  # noqa: E402
from training.optim import _extract_checkpoint_state_dict  # noqa: E402
from training.shard_format import open_shard_mmap  # noqa: E402
from training.train_loop import TrainConfig, compute_weight_health, run_training  # noqa: E402
from training.verify_icxv import verify_against_pytorch  # noqa: E402

AUTO_GPU_PRELOAD_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
COOLDOWN_MIN_LR_RATIO = 0.02


@dataclass(frozen=True)
class M4Preset:
    name: str
    rounds: int
    cooldown_rounds: int
    episodes_per_round: int
    full_prob: float
    full_sims: int
    fast_sims: int
    replay_window: int
    reanalyze_rounds: int
    reanalyze_sims: int
    r0_epochs: int
    early_rounds: int
    early_epochs: int
    epochs_per_round: int
    batch_size: int
    val_pure_sims: int
    val_search_sims: int
    latest_policy_share: float
    calib_episodes: int
    calib_epochs: int


PRESETS: Dict[str, M4Preset] = {
    "smoke": M4Preset(
        name="smoke",
        rounds=4,
        cooldown_rounds=2,
        episodes_per_round=128,
        full_prob=0.25,
        full_sims=192,
        fast_sims=32,
        replay_window=2,
        reanalyze_rounds=1,
        reanalyze_sims=48,
        r0_epochs=4,
        early_rounds=0,
        early_epochs=2,
        epochs_per_round=2,
        batch_size=512,
        val_pure_sims=0,
        val_search_sims=32,
        latest_policy_share=0.45,
        calib_episodes=256,
        calib_epochs=4,
    ),
    "medium": M4Preset(
        name="medium",
        rounds=8,
        cooldown_rounds=2,
        episodes_per_round=2048,
        full_prob=0.25,
        full_sims=256,
        fast_sims=48,
        replay_window=4,
        reanalyze_rounds=1,
        reanalyze_sims=128,
        r0_epochs=6,
        early_rounds=4,
        early_epochs=3,
        epochs_per_round=2,
        batch_size=2048,
        val_pure_sims=0,
        val_search_sims=64,
        latest_policy_share=0.45,
        calib_episodes=4000,
        calib_epochs=4,
    ),
    "full": M4Preset(
        name="full",
        rounds=24,
        cooldown_rounds=4,
        episodes_per_round=8192,
        full_prob=0.25,
        full_sims=384,
        fast_sims=48,
        replay_window=6,
        reanalyze_rounds=1,
        reanalyze_sims=192,
        r0_epochs=6,
        early_rounds=10,
        early_epochs=3,
        epochs_per_round=2,
        batch_size=2048,
        val_pure_sims=0,
        val_search_sims=64,
        latest_policy_share=0.45,
        calib_episodes=12000,
        calib_epochs=4,
    ),
}


@dataclass
class M4Config:
    run_dir: str = "/tmp/icexiv_m4_run"
    preset: str = "smoke"
    bin_path: str = str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl")
    rounds: int = 4
    cooldown_rounds: int = 2
    episodes_per_round: int = 128
    threads: int = 28
    full_prob: float = 0.25
    full_sims: int = 192
    fast_sims: int = 32
    c_scale: float = 0.20
    replay_window: int = 2
    reanalyze_rounds: int = 1
    reanalyze_sims: int = 48
    backbone: str = "preln_silu"
    hidden_dim: int = 256
    ff_dim: Optional[int] = None
    num_blocks: int = 4
    precision: str = "bf16"
    r0_epochs: int = 4
    early_rounds: int = 0
    early_epochs: int = 2
    epochs_per_round: int = 2
    batch_size: int = 512
    muon_lr: float = 1.2e-2
    adamw_lr: float = 1.5e-3
    weight_decay: float = 3e-3
    muon_weight_decay: float = 2e-2
    film_weight_decay: float = 1e-2
    value_head_weight_decay: float = 1e-2
    broken_policy_weight: float = 0.50
    log_every: int = 50
    preload_to_gpu: Optional[bool] = None  # None = auto when active window < 4 GiB
    val_pure_sims: int = 0
    val_search_sims: int = 32
    val_holdout_frac: float = 0.05
    latest_policy_share: float = 0.45
    calib_episodes: int = 256
    calib_epochs: int = 4
    value_calib_lr: float = 5e-4
    value_calib_weight_decay: float = 1e-3
    keep_all_shards: bool = False
    seed: int = 20261227
    device: str = "auto"
    resume: bool = False
    dry_run: bool = False

    def resolved_cooldown_rounds(self) -> int:
        if self.rounds <= 1:
            return 0
        return max(0, min(int(self.cooldown_rounds), int(self.rounds) - 1))

    def resolved_stable_rounds(self) -> int:
        return max(1, int(self.rounds) - self.resolved_cooldown_rounds())

    def epochs_for_round(self, r: int) -> int:
        if r == 0:
            return max(int(self.epochs_per_round), int(self.r0_epochs))
        if 1 <= r <= int(self.early_rounds) and r < self.resolved_stable_rounds():
            return max(int(self.epochs_per_round), int(self.early_epochs))
        return int(self.epochs_per_round)


_ACTOR_LINE_RE = re.compile(
    r"actor-v1 done -> (?P<path>\S+) \((?P<bytes>\d+) bytes, (?P<records>\d+) records: "
    r"full=(?P<full>\d+), fast=(?P<fast>\d+)\) \| eps=(?P<eps>\d+) \| sims=(?P<sims>\d+) \| "
    r"wall=(?P<wall>[0-9.]+)s \| (?P<sims_per_sec>[0-9.]+) sims/s \| (?P<rec_per_sec>[0-9.]+) rec/s \| "
    r"comp=(?P<comp>[0-9.]+)% full=(?P<full_rate>[0-9.]+)% util=(?P<util>[0-9.]+) steps=(?P<steps>[0-9.]+)"
)


def parse_actor_stdout(stdout: str) -> Dict[str, Any]:
    """Extract structured throughput & rollout stats from `icexiv-craft-rl actor-v1` stdout."""
    for line in reversed(stdout.splitlines()):
        m = _ACTOR_LINE_RE.search(line)
        if m:
            return {
                "bytes": int(m.group("bytes")),
                "records": int(m.group("records")),
                "full_records": int(m.group("full")),
                "fast_records": int(m.group("fast")),
                "episodes": int(m.group("eps")),
                "sims": int(m.group("sims")),
                "wall_secs": float(m.group("wall")),
                "sims_per_sec": float(m.group("sims_per_sec")),
                "records_per_sec": float(m.group("rec_per_sec")),
                "completion_rate": float(m.group("comp")) / 100.0,
                "full_goal_rate": float(m.group("full_rate")) / 100.0,
                "mean_utility": float(m.group("util")),
                "mean_steps": float(m.group("steps")),
            }
    return {}


def compute_val_ood_score(
    val_pure_overall: Dict[str, Any],
    val_search_overall: Dict[str, Any],
) -> float:
    """Composite validation gating score on frozen 480-ep `val-ood-v1` (Pure + Search).

    Higher is better: weights 60% Search + 40% Pure across utility (55%), full-goal rate (30%),
    and completion rate (15%), with a mild `-0.05 * avg_u_raw_mae` tiebreaker favoring
    well-calibrated value heads.
    """
    po = val_pure_overall["overall"] if "overall" in val_pure_overall else val_pure_overall
    so = val_search_overall["overall"] if "overall" in val_search_overall else val_search_overall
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
    """Return the round index in `candidate_rounds` with the highest `val_ood_score`.

    Ties are broken in favor of the later round.
    """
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


def select_cooldown_gate_winner(
    candidates: Dict[str, Dict[str, Any]],
) -> Tuple[str, float]:
    """Select the highest-scoring candidate in the 3-way Cooldown Gate
    (`best_stable` vs `cooldown_end` vs `cooldown_swa`).
    """
    if not candidates:
        raise ValueError("select_cooldown_gate_winner received empty candidates")
    best_name: Optional[str] = None
    best_score = float("-inf")
    for name, info in candidates.items():
        sc = float(info["score"])
        if best_name is None or sc > best_score:
            best_name = name
            best_score = sc
    assert best_name is not None
    return best_name, best_score


def evaluate_phase3_gate(
    *,
    pre_pure: Dict[str, Any],
    pre_search: Dict[str, Any],
    post_pure: Dict[str, Any],
    post_search: Dict[str, Any],
    pre_holdout: Optional[Dict[str, float]] = None,
    post_holdout: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Verify Phase 3 value calibration improves/preserves composite score AND does not regress
    `U_MAE`, `E_STEPS MAE`, or `Aux BCE` (P0-3).
    """
    pre_po = pre_pure["overall"] if "overall" in pre_pure else pre_pure
    pre_so = pre_search["overall"] if "overall" in pre_search else pre_search
    post_po = post_pure["overall"] if "overall" in post_pure else post_pure
    post_so = post_search["overall"] if "overall" in post_search else post_search

    pre_score = compute_val_ood_score(pre_po, pre_so)
    post_score = compute_val_ood_score(post_po, post_so)
    pre_u_mae = 0.5 * (float(pre_po.get("u_raw_mae", 0.0)) + float(pre_so.get("u_raw_mae", 0.0)))
    post_u_mae = 0.5 * (
        float(post_po.get("u_raw_mae", 0.0)) + float(post_so.get("u_raw_mae", 0.0))
    )
    pre_s_mae = 0.5 * (
        float(pre_po.get("e_steps_mae", 0.0)) + float(pre_so.get("e_steps_mae", 0.0))
    )
    post_s_mae = 0.5 * (
        float(post_po.get("e_steps_mae", 0.0)) + float(post_so.get("e_steps_mae", 0.0))
    )

    score_ok = post_score >= pre_score
    u_mae_ok = post_u_mae <= pre_u_mae + 0.002
    s_mae_ok = post_s_mae <= pre_s_mae + 0.50
    aux_bce_ok = True
    pre_aux_bce = None
    post_aux_bce = None
    if (
        pre_holdout
        and post_holdout
        and "val_aux_bce" in pre_holdout
        and "val_aux_bce" in post_holdout
    ):
        pre_aux_bce = float(pre_holdout["val_aux_bce"])
        post_aux_bce = float(post_holdout["val_aux_bce"])
        aux_bce_ok = post_aux_bce <= pre_aux_bce + 0.01

    accepted = bool(score_ok and u_mae_ok and s_mae_ok and aux_bce_ok)
    return {
        "accepted": accepted,
        "pre_score": pre_score,
        "post_score": post_score,
        "score_ok": score_ok,
        "pre_u_mae": pre_u_mae,
        "post_u_mae": post_u_mae,
        "u_mae_ok": u_mae_ok,
        "pre_e_steps_mae": pre_s_mae,
        "post_e_steps_mae": post_s_mae,
        "e_steps_mae_ok": s_mae_ok,
        "pre_aux_bce": pre_aux_bce,
        "post_aux_bce": post_aux_bce,
        "aux_bce_ok": aux_bce_ok,
    }


def cooldown_round_lr_bounds(
    cooldown_idx: int,
    cooldown_rounds: int,
    *,
    min_lr_ratio: float = COOLDOWN_MIN_LR_RATIO,
) -> Tuple[float, float]:
    """Return exact `(lr_start, lr_end)` scale bounds for online cooldown round `cooldown_idx`."""
    if cooldown_rounds <= 0:
        return 1.0, 1.0
    span = 1.0 - float(min_lr_ratio)
    start_s = 1.0 - span * (float(cooldown_idx) / float(cooldown_rounds))
    end_s = 1.0 - span * (float(cooldown_idx + 1) / float(cooldown_rounds))
    return max(min_lr_ratio, start_s), max(min_lr_ratio, end_s)


def select_reanalyze_source_rounds(
    current_round: int,
    *,
    reanalyze_rounds: int,
    replay_window: int,
) -> List[int]:
    """Return prior round indices to reanalyze before training `current_round`."""
    if current_round <= 0 or reanalyze_rounds <= 0:
        return []
    k_win = max(1, int(replay_window))
    window_start = max(0, current_round - k_win + 1)
    n_rean = min(int(reanalyze_rounds), current_round - window_start)
    if n_rean <= 0:
        return []
    return list(range(current_round - n_rean, current_round))


def latest_reanalyze_round_for(
    source_round: int,
    current_round: int,
    *,
    reanalyze_rounds: int,
    replay_window: int,
) -> Optional[int]:
    """Return the latest round `k <= current_round` that reanalyzed `source_round`."""
    for k in range(current_round, source_round, -1):
        srcs = select_reanalyze_source_rounds(
            k, reanalyze_rounds=reanalyze_rounds, replay_window=replay_window
        )
        if source_round in srcs:
            return k
    return None


def compute_replay_window_shards(
    run_dir: Path,
    current_round: int,
    *,
    replay_window: int,
    reanalyze_rounds: int = 1,
    reanalyzed_map: Optional[Dict[int, Path]] = None,
) -> List[Path]:
    """Select the sliding replay window of `.azshard` files for `current_round`.

    Keeps the most recent `replay_window` rounds (`[max(0, r - K + 1) .. r]`).
    For every historical round `j < current_round`, ALWAYS selects the latest
    Reanalyze shard produced by `max k <= current_round` (never reverting to a stale
    `selfplay.azshard` once a newer Reanalyze shard exists).
    """
    k_win = max(1, int(replay_window))
    start_r = max(0, current_round - k_win + 1)
    shards: List[Path] = []
    for j in range(start_r, current_round + 1):
        if j == current_round:
            shards.append(run_dir / "rounds" / f"r{j:02d}" / "selfplay.azshard")
            continue
        if reanalyzed_map is not None and j in reanalyzed_map:
            shards.append(reanalyzed_map[j])
            continue
        latest_k = latest_reanalyze_round_for(
            j,
            current_round,
            reanalyze_rounds=reanalyze_rounds,
            replay_window=k_win,
        )
        if latest_k is not None:
            shards.append(
                run_dir / "rounds" / f"r{latest_k:02d}" / f"reanalyzed_from_r{j:02d}.azshard"
            )
        else:
            shards.append(run_dir / "rounds" / f"r{j:02d}" / "selfplay.azshard")
    return shards


def compute_shard_policy_weights(
    shard_full_counts: Sequence[int],
    *,
    latest_target_share: float = 0.45,
    hist_decay: float = 0.7,
) -> Tuple[float, ...]:
    """Compute per-shard policy KL multipliers with recency exponential decay so the
    newest self-play shard keeps at least `latest_target_share` of total policy gradient weight.
    """
    n = len(shard_full_counts)
    if n <= 1:
        return tuple(1.0 for _ in range(n))
    target = float(latest_target_share)
    if not (0.0 < target < 1.0):
        raise ValueError(f"latest_target_share must be in (0, 1), got {target}")
    decay = float(hist_decay)
    if not (0.0 < decay <= 1.0):
        raise ValueError(f"hist_decay must be in (0, 1], got {decay}")

    n_latest = max(0, int(shard_full_counts[-1]))
    hist_counts = [max(0, int(c)) for c in shard_full_counts[:-1]]
    if n_latest == 0 or sum(hist_counts) == 0:
        return tuple(1.0 for _ in range(n))

    decays = [decay ** ((n - 2) - i) for i in range(n - 1)]
    eff_hist = sum(c * d for c, d in zip(hist_counts, decays))
    if eff_hist <= 0.0:
        return tuple(1.0 for _ in range(n))

    raw_share = n_latest / float(n_latest + eff_hist)
    if raw_share >= target:
        scale = 1.0
    else:
        scale = ((1.0 - target) / target) * (float(n_latest) / float(eff_hist))

    hist_weights = [max(1e-4, min(1.0, scale * d)) for d in decays]
    return tuple(hist_weights + [1.0])


def estimate_peak_disk_bytes(cfg: M4Config) -> int:
    """Conservative peak disk estimate (bytes) with active sliding-window pruning."""
    est_steps_per_ep = 40
    shard_bytes = cfg.episodes_per_round * est_steps_per_ep * 720
    # JSONL trajectory averages ~620 B/step; budget 1,200 B/step (~2x headroom)
    traj_bytes = cfg.episodes_per_round * est_steps_per_ep * 1_200
    calib_bytes = max(0, cfg.calib_episodes) * est_steps_per_ep * 720
    if cfg.keep_all_shards:
        peak_shards = cfg.rounds * 2 * shard_bytes + calib_bytes
        peak_trajs = cfg.rounds * traj_bytes
    else:
        peak_shards = (cfg.replay_window + 2) * shard_bytes + calib_bytes
        peak_trajs = (max(1, cfg.reanalyze_rounds) + 1) * traj_bytes
    ckpt_overhead = 512 * 1024 * 1024  # checkpoints + ICXV + logs (512 MiB)
    return int(peak_shards + peak_trajs + ckpt_overhead)


def _pipeline_existing_bytes(run_dir: Path) -> int:
    """Return total bytes of regular files inside M4-owned subdirs."""
    total = 0
    for sub in ("rounds", "cooldown", "phase3_calib", "final"):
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


def check_disk_space(run_dir: Path, cfg: M4Config) -> Tuple[int, int]:
    """Verify sufficient free disk space on `run_dir`'s mount.

    Credits existing M4 artifact bytes ONLY when `cfg.resume` is True.
    Returns `(free_bytes, net_needed_bytes)`.
    """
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
            f"for preset={cfg.preset}. "
            f"Pass --run-dir on a larger mount or reduce --replay-window / --episodes-per-round."
        )
    return free_bytes, net_needed


def prune_expired_round_artifacts(
    run_dir: Path,
    completed_round: int,
    *,
    total_rounds: int,
    replay_window: int,
    reanalyze_rounds: int,
) -> Dict[str, Any]:
    """Safely delete expired out-of-window `.azshard` and `.aztraj` files under `run_dir/rounds`.

    Strictly retains:
      - All shards in `completed_round`'s active replay window
      - All shards and `.aztraj` files needed by any future round `r_fut > completed_round`
      - Every checkpoint (`checkpoint_last.pt`), `.icxv`, `.json`, and `.jsonl` file
    """
    rounds_root = (run_dir / "rounds").resolve()
    if not rounds_root.exists():
        return {"deleted_files": [], "freed_bytes": 0}

    keep: Set[Path] = set()
    for p in compute_replay_window_shards(
        run_dir,
        completed_round,
        replay_window=replay_window,
        reanalyze_rounds=reanalyze_rounds,
    ):
        keep.add(p.resolve())

    for r_fut in range(completed_round + 1, total_rounds):
        for p in compute_replay_window_shards(
            run_dir,
            r_fut,
            replay_window=replay_window,
            reanalyze_rounds=reanalyze_rounds,
        ):
            keep.add(p.resolve())
        for src_r in select_reanalyze_source_rounds(
            r_fut, reanalyze_rounds=reanalyze_rounds, replay_window=replay_window
        ):
            keep.add((run_dir / "rounds" / f"r{src_r:02d}" / "selfplay.aztraj").resolve())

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
                f"refusing to write M4 run artifacts inside forbidden path {fb}: got {resolved}"
            )
    return resolved


def _clean_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    for k in ("NIX_LDFLAGS", "NIX_CFLAGS_LINK", "NIX_CFLAGS_COMPILE", "PKG_CONFIG_PATH"):
        env.pop(k, None)
    return env


def _run_rust(cmd: List[str], *, label: str) -> Tuple[str, float]:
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


def _load_state(state_path: Path) -> Dict[str, Any]:
    if state_path.exists():
        data = json.loads(state_path.read_text(encoding="utf-8"))
        data.setdefault("completed_rounds", [])
        data.setdefault("round_metrics", {})
        data.setdefault("best_stable_round", None)
        data.setdefault("cooldown_gate", None)
        data.setdefault("phase3_done", False)
        data.setdefault("phase3_metrics", None)
        data.setdefault("final_done", False)
        return data
    return {
        "completed_rounds": [],
        "round_metrics": {},
        "best_stable_round": None,
        "cooldown_gate": None,
        "phase3_done": False,
        "phase3_metrics": None,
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
    """Return `(total_records, per_shard_full_search_counts, total_bytes)`."""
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
    if val_holdout_frac > 0.0:
        n_hold = int(round(last_len * float(val_holdout_frac)))
        if 1 <= n_hold < total_recs:
            return total_recs - n_hold
    return total_recs


def _resolve_gpu_preload(cfg: M4Config, window_bytes: int) -> bool:
    if cfg.preload_to_gpu is not None:
        return bool(cfg.preload_to_gpu)
    return window_bytes < AUTO_GPU_PRELOAD_MAX_BYTES


def _run_val_ood_pair(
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

    _run_rust(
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
        label=f"{tag} val-ood-v1 Pure-RL (sims={pure_sims})",
    )
    _run_rust(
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
        label=f"{tag} val-ood-v1 Search (sims={search_sims}, c_scale={c_scale:.2f})",
    )
    return (
        json.loads(pure_json.read_text(encoding="utf-8")),
        json.loads(search_json.read_text(encoding="utf-8")),
    )


def _export_state_dict_to_model_and_icxv(
    model_cfg: CraftV1Config,
    state_dict: Dict[str, torch.Tensor],
    *,
    pt_out: Optional[Path],
    icxv_dtypes: Sequence[Tuple[str, Path]],
    metadata: Dict[str, Any],
) -> Tuple[CraftV1Net, Dict[str, Dict[str, float]], Dict[str, float]]:
    model = CraftV1Net(model_cfg).to("cpu")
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


def _format_round_banner(
    tag: str,
    *,
    actor_stats: Optional[Dict[str, Any]],
    reanalyze_stats: List[Dict[str, Any]],
    train_summary: Optional[Dict[str, Any]],
    val_pure: Dict[str, Any],
    val_search: Dict[str, Any],
    round_wall_secs: float,
) -> str:
    parts = [f"\n================ [{tag}] Summary (wall={round_wall_secs:.2f}s) ================"]
    if actor_stats:
        parts.append(
            f"  Actor 24T   : {actor_stats.get('sims_per_sec', 0.0):.0f} sims/s | "
            f"{actor_stats.get('records', 0)} recs | "
            f"comp={actor_stats.get('completion_rate', 0.0)*100:.2f}% "
            f"full={actor_stats.get('full_goal_rate', 0.0)*100:.2f}% "
            f"util={actor_stats.get('mean_utility', 0.0):.4f}"
        )
    if reanalyze_stats:
        tot_recs = sum(r.get("records", 0) for r in reanalyze_stats)
        mean_sps = sum(r.get("sims_per_sec", 0.0) for r in reanalyze_stats) / len(reanalyze_stats)
        parts.append(
            f"  Reanalyze   : {len(reanalyze_stats)} shard(s), {tot_recs} recs, avg {mean_sps:.0f} sims/s"
        )
    if train_summary:
        h0 = train_summary["history"][0]
        h1 = train_summary["history"][-1]
        v_hold = train_summary.get("final_val_swa") or {}
        parts.append(
            f"  GPU Train   : {train_summary['gpu_name']} ({train_summary['precision']}, "
            f"export={train_summary.get('export_source', 'unknown')}) | "
            f"avg={train_summary['avg_samples_per_sec']:.0f} peak={train_summary['peak_epoch_samples_per_sec']:.0f} sps | "
            f"lr={h0['lr_scale']:.3f}->{h1['lr_scale']:.3f} | "
            f"loss {h0['train_loss']:.4f}->{h1['train_loss']:.4f} | "
            f"holdout_kl={v_hold.get('val_policy_kl', h1.get('val_policy_kl', 0.0)):.4f} "
            f"holdout_ece={v_hold.get('val_value_ece', h1.get('val_value_ece', 0.0)):.4f} | "
            f"blocks_2d_l2={train_summary.get('blocks_2d_l2_norm', 0.0):.2f} "
            f"val_max|W|={train_summary.get('value_max_abs', 0.0):.3f}"
        )
    po = val_pure["overall"]
    so = val_search["overall"]
    score = compute_val_ood_score(po, so)
    parts.append(
        f"  val_ood Pure: Comp={po['completion_rate']*100:.2f}% Full={po['full_goal_rate']*100:.2f}% "
        f"Util={po['mean_utility']:.4f} Steps={po['mean_steps']:.2f} U_MAE={po['u_raw_mae']:.4f} "
        f"({val_pure['wall_secs']:.2f}s)"
    )
    parts.append(
        f"  val_ood Srch: Comp={so['completion_rate']*100:.2f}% Full={so['full_goal_rate']*100:.2f}% "
        f"Util={so['mean_utility']:.4f} Steps={so['mean_steps']:.2f} U_MAE={so['u_raw_mae']:.4f} "
        f"({val_search['wall_secs']:.2f}s, {val_search['sims_per_sec']:.0f} sims/s) | score={score:.4f}"
    )
    parts.append("  8-Bucket Full% (Pure -> Search):")
    for pb, sb in zip(val_pure["buckets"], val_search["buckets"]):
        parts.append(
            f"    {sb['label']:<28} | Pure Comp={pb['completion_rate']*100:5.1f}% Full={pb['full_goal_rate']*100:5.1f}% "
            f"| Srch Comp={sb['completion_rate']*100:5.1f}% Full={sb['full_goal_rate']*100:5.1f}% Util={sb['mean_utility']:.4f}"
        )
    return "\n".join(parts)


def build_execution_plan(cfg: M4Config) -> Dict[str, Any]:
    """Construct a deterministic dry-run plan describing Stable, Online Cooldown, and Phase 3."""
    run_dir = _validate_run_dir(Path(cfg.run_dir))
    stable_rounds = cfg.resolved_stable_rounds()
    cooldown_rounds = cfg.resolved_cooldown_rounds()
    plan_rounds: List[Dict[str, Any]] = []
    for r in range(cfg.rounds):
        r_dir = run_dir / "rounds" / f"r{r:02d}"
        in_cooldown = r >= stable_rounds
        c_idx = r - stable_rounds
        rean_srcs = select_reanalyze_source_rounds(
            r, reanalyze_rounds=cfg.reanalyze_rounds, replay_window=cfg.replay_window
        )
        win_shards = compute_replay_window_shards(
            run_dir,
            r,
            replay_window=cfg.replay_window,
            reanalyze_rounds=cfg.reanalyze_rounds,
        )
        if in_cooldown:
            lr_s, lr_e = cooldown_round_lr_bounds(c_idx, cooldown_rounds)
        else:
            lr_s, lr_e = 1.0, 1.0
        plan_rounds.append(
            {
                "round": r,
                "phase": "online_cooldown" if in_cooldown else "stable",
                "mode": "cold_start" if r == 0 else "self_play_icxv",
                "epochs": cfg.epochs_for_round(r),
                "lr_segment": [round(lr_s, 4), round(lr_e, 4)],
                "cooldown_mode": (
                    "enter_exact_total_decay"
                    if (in_cooldown and c_idx == 0)
                    else ("continue_resumed_decay" if in_cooldown else "stable")
                ),
                "export_source": "ema",
                "disable_swa": not in_cooldown,
                "reset_swa": (not in_cooldown) or (c_idx == 0),
                "selfplay_shard": str(r_dir / "selfplay.azshard"),
                "selfplay_traj": str(r_dir / "selfplay.aztraj"),
                "reanalyze_sources": rean_srcs,
                "reanalyzed_shards": [
                    str(r_dir / f"reanalyzed_from_r{k:02d}.azshard") for k in rean_srcs
                ],
                "replay_window_shards": [str(p) for p in win_shards],
                "train_out_dir": str(r_dir / "train"),
                "exported_fp16_icxv": str(r_dir / "train" / "model_v1_fp16.icxv"),
                "checkpoint": str(r_dir / "train" / "checkpoint_last.pt"),
            }
        )
    return {
        "run_dir": str(run_dir),
        "preset": cfg.preset,
        "stable_rounds": stable_rounds,
        "cooldown_rounds": cooldown_rounds,
        "estimated_peak_disk_gib": round(estimate_peak_disk_bytes(cfg) / (1024**3), 3),
        "config": asdict(cfg),
        "rounds": plan_rounds,
        "cooldown_gate_dir": str(run_dir / "cooldown"),
        "phase3_calib_dir": str(run_dir / "phase3_calib") if cfg.calib_episodes > 0 else None,
        "final_checkpoint": str(run_dir / "final" / "model_final.pt"),
        "final_fp32_icxv": str(run_dir / "final" / "model_v1_fp32.icxv"),
        "final_fp16_icxv": str(run_dir / "final" / "model_v1_fp16.icxv"),
    }


def run_m4_pipeline(cfg: M4Config) -> Dict[str, Any]:
    """Execute the full resumable M4.2 training pipeline."""
    plan = build_execution_plan(cfg)
    if cfg.dry_run:
        print(json.dumps(plan, indent=2))
        return plan

    run_dir = _validate_run_dir(Path(cfg.run_dir))
    bin_path = Path(cfg.bin_path)
    if not bin_path.exists():
        raise FileNotFoundError(
            f"icexiv-craft-rl binary not found at {bin_path}; "
            "build with `cargo build --release -p icexiv-craft-rl`"
        )

    state_path = run_dir / "pipeline_state.json"
    metrics_jsonl = run_dir / "pipeline_metrics.jsonl"
    state = (
        _load_state(state_path)
        if cfg.resume
        else {
            "completed_rounds": [],
            "round_metrics": {},
            "best_stable_round": None,
            "cooldown_gate": None,
            "phase3_done": False,
            "phase3_metrics": None,
            "final_done": False,
        }
    )
    summary_path = run_dir / "pipeline_summary.json"
    if cfg.resume and state.get("final_done") and summary_path.exists():
        print(f"[M4 Resume] Pipeline already complete -> {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    free_bytes, net_needed = check_disk_space(run_dir, cfg)
    est_bytes = estimate_peak_disk_bytes(cfg)
    stable_rounds = cfg.resolved_stable_rounds()
    cooldown_rounds = cfg.resolved_cooldown_rounds()
    print(
        f"[M4 Preflight] run_dir={run_dir} | stable={stable_rounds} + online_cooldown={cooldown_rounds} "
        f"| calib_eps={cfg.calib_episodes} | muon_wd={cfg.muon_weight_decay} | c_scale={cfg.c_scale} "
        f"| free={free_bytes / (1024**3):.2f} GiB | net_needed={net_needed / (1024**3):.2f} GiB "
        f"(est_peak={est_bytes / (1024**3):.2f} GiB) | auto_prune={not cfg.keep_all_shards}",
        flush=True,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.resume and metrics_jsonl.exists():
        metrics_jsonl.unlink()

    pipeline_t0 = time.perf_counter()

    last_ckpt: Optional[Path] = None
    last_fp16_icxv: Optional[Path] = None
    prev_global_step = 0

    for r in range(cfg.rounds):
        in_cooldown = r >= stable_rounds
        c_idx = r - stable_rounds

        # Transition Stable -> Online Cooldown: select BEST Stable checkpoint (not blindly final!)
        if in_cooldown and c_idx == 0:
            best_stable_r = state.get("best_stable_round")
            if best_stable_r is None:
                best_stable_r = select_best_round(state["round_metrics"], range(stable_rounds))
                state["best_stable_round"] = best_stable_r
                _save_state_atomic(state_path, state)
            best_m = state["round_metrics"][str(best_stable_r)]
            last_ckpt = run_dir / "rounds" / f"r{best_stable_r:02d}" / "train" / "checkpoint_last.pt"
            last_fp16_icxv = (
                run_dir / "rounds" / f"r{best_stable_r:02d}" / "train" / "model_v1_fp16.icxv"
            )
            prev_global_step = int(best_m["train"]["global_step"])
            print(
                f"\n[M4 Stable -> Online Cooldown] Selected best Stable checkpoint: Round {best_stable_r:02d} "
                f"(score={best_m.get('val_ood_score', 0.0):.4f}, "
                f"Pure Full={best_m['val_ood_pure']['full_goal_rate']*100:.2f}%, "
                f"Search Full={best_m['val_ood_search']['full_goal_rate']*100:.2f}%)",
                flush=True,
            )

        r_dir = run_dir / "rounds" / f"r{r:02d}"
        train_dir = r_dir / "train"
        sp_shard = r_dir / "selfplay.azshard"
        sp_traj = r_dir / "selfplay.aztraj"
        round_ckpt = train_dir / "checkpoint_last.pt"
        round_fp16 = train_dir / "model_v1_fp16.icxv"

        rean_srcs = select_reanalyze_source_rounds(
            r, reanalyze_rounds=cfg.reanalyze_rounds, replay_window=cfg.replay_window
        )
        replay_shards = compute_replay_window_shards(
            run_dir,
            r,
            replay_window=cfg.replay_window,
            reanalyze_rounds=cfg.reanalyze_rounds,
        )

        if (
            cfg.resume
            and r in state["completed_rounds"]
            and round_ckpt.exists()
            and round_fp16.exists()
        ):
            print(f"\n[M4 Resume] Skipping completed Round {r:02d} ({round_fp16})", flush=True)
            last_ckpt = round_ckpt
            last_fp16_icxv = round_fp16
            rm = state.get("round_metrics", {}).get(str(r), {})
            prev_global_step = int(rm.get("train", {}).get("global_step", prev_global_step))
            continue

        round_t0 = time.perf_counter()
        r_dir.mkdir(parents=True, exist_ok=True)
        phase_label = f"Cooldown c{c_idx:02d}/R{r:02d}" if in_cooldown else f"Round {r:02d}"

        # 1. Self-play (Cold-start on Round 0, latest EMA FP16 ICXV on Round >= 1)
        actor_cmd = [
            str(bin_path),
            "actor-v1",
            "--episodes",
            str(cfg.episodes_per_round),
            "--threads",
            str(cfg.threads),
            "--full-prob",
            f"{cfg.full_prob:.4f}",
            "--full-sims",
            str(cfg.full_sims),
            "--fast-sims",
            str(cfg.fast_sims),
            "--c-scale",
            f"{cfg.c_scale:.4f}",
            "--seed",
            str(cfg.seed + r * 1009),
            "--out-shard",
            str(sp_shard),
            "--save-traj",
            str(sp_traj),
            "--verify",
        ]
        if r == 0:
            actor_cmd.append("--cold-start")
        else:
            assert last_fp16_icxv is not None
            actor_cmd.extend(["--weights", str(last_fp16_icxv)])

        sp_out, _ = _run_rust(actor_cmd, label=f"{phase_label} Self-Play")
        actor_stats = parse_actor_stdout(sp_out)

        # 2. Trajectory Reanalyze on recent prior round(s) (Round >= 1)
        reanalyze_stats: List[Dict[str, Any]] = []
        if r > 0 and rean_srcs:
            assert last_fp16_icxv is not None
            for k in rean_srcs:
                src_traj = run_dir / "rounds" / f"r{k:02d}" / "selfplay.aztraj"
                dst_shard = r_dir / f"reanalyzed_from_r{k:02d}.azshard"
                rean_out, _ = _run_rust(
                    [
                        str(bin_path),
                        "actor-v1",
                        "--weights",
                        str(last_fp16_icxv),
                        "--reanalyze-traj",
                        str(src_traj),
                        "--reanalyze-sims",
                        str(cfg.reanalyze_sims),
                        "--c-scale",
                        f"{cfg.c_scale:.4f}",
                        "--threads",
                        str(cfg.threads),
                        "--seed",
                        str(cfg.seed + r * 1009 + k * 37 + 7),
                        "--out-shard",
                        str(dst_shard),
                        "--verify",
                    ],
                    label=f"{phase_label} Reanalyze r{k:02d}",
                )
                rs = parse_actor_stdout(rean_out)
                rs["source_round"] = k
                reanalyze_stats.append(rs)

        # 3. GPU Training:
        #    - Stable rounds: SWA disabled, export strictly `online_ema`, Round 0 `r0_epochs`,
        #      early rounds `early_epochs`, later rounds `epochs_per_round` at constant peak LR=1.0
        #    - Online Cooldown rounds (P0-4):
        #        * c_idx == 0 (R20): `cooldown_steps = round_steps * cooldown_rounds`,
        #          `wsd_total_steps = 0`, `reset_swa = True`, `swa_start_frac = 0.0`
        #        * c_idx > 0 (R21..R23): `cooldown_steps = 0`, `wsd_total_steps = 0`,
        #          `reset_swa = False`, `swa_start_frac = 0.0` (continues single monotonic
        #          1.0 -> 0.02 linear decay without bounce and accumulates cross-round SWA!)
        total_recs, shard_full_counts, window_bytes = _inspect_shards(replay_shards)
        n_train_eff = _effective_train_records(replay_shards, cfg.val_holdout_frac)
        steps_per_epoch = max(1, (n_train_eff + cfg.batch_size - 1) // cfg.batch_size)
        round_epochs = cfg.epochs_for_round(r)
        round_steps = steps_per_epoch * round_epochs
        shard_pol_weights = compute_shard_policy_weights(
            shard_full_counts, latest_target_share=cfg.latest_policy_share
        )
        use_preload = _resolve_gpu_preload(cfg, window_bytes)

        if in_cooldown:
            lr_seg_start, lr_seg_end = None, None
            warmup_steps = 0
            wsd_horizon = 0
            cd_steps = round_steps * cooldown_rounds if c_idx == 0 else 0
            disable_swa = False
            reset_swa = c_idx == 0
            swa_start_frac: Optional[float] = 0.0
        elif r == 0:
            lr_seg_start, lr_seg_end = None, None
            warmup_steps = min(500, max(1, round_steps // 4))
            wsd_horizon = max(round_steps * 4, 2000)
            cd_steps = 0
            disable_swa = True
            reset_swa = True
            swa_start_frac = None
        else:
            lr_seg_start, lr_seg_end = None, None
            warmup_steps = 0
            wsd_horizon = max(prev_global_step + round_steps * 4, 2000)
            cd_steps = 0
            disable_swa = True
            reset_swa = True
            swa_start_frac = None

        train_cfg = TrainConfig(
            train_shards=tuple(str(p) for p in replay_shards),
            val_shards=(),
            val_holdout_frac=cfg.val_holdout_frac,
            out_dir=str(train_dir),
            backbone=cfg.backbone,
            hidden_dim=cfg.hidden_dim,
            ff_dim=cfg.ff_dim,
            num_blocks=cfg.num_blocks,
            has_film=True,
            has_head_act=True,
            epochs=round_epochs,
            batch_size=cfg.batch_size,
            muon_lr=cfg.muon_lr,
            adamw_lr=cfg.adamw_lr,
            weight_decay=cfg.weight_decay,
            muon_weight_decay=cfg.muon_weight_decay,
            film_weight_decay=cfg.film_weight_decay,
            value_head_weight_decay=cfg.value_head_weight_decay,
            broken_policy_weight=cfg.broken_policy_weight,
            precision=cfg.precision,
            disable_swa=disable_swa,
            swa_start_frac=swa_start_frac,
            export_source="ema",
            export_dtypes=("fp16",),
            verify_exports=True,
            resume_from=str(last_ckpt) if last_ckpt is not None else None,
            cooldown_steps=cd_steps,
            lr_segment_start=lr_seg_start,
            lr_segment_end=lr_seg_end,
            reset_swa=reset_swa,
            warmup_steps=warmup_steps,
            wsd_total_steps=wsd_horizon,
            stable_frac=0.99,
            shard_policy_weights=shard_pol_weights,
            log_every=cfg.log_every,
            preload_to_gpu=use_preload,
            seed=cfg.seed + r * 131,
            device=cfg.device,
        )
        cd_desc = (
            f"enter_cd({cd_steps}st)"
            if (in_cooldown and c_idx == 0)
            else ("continue_cd" if in_cooldown else "stable")
        )
        print(
            f"\n[{phase_label} GPU Train] shards={[p.parent.name + '/' + p.name for p in replay_shards]} "
            f"(recs={total_recs}, size={window_bytes / (1024**2):.1f} MiB, ep={round_epochs}, "
            f"preload_gpu={use_preload}, pol_w={[round(w, 3) for w in shard_pol_weights]}, "
            f"sched={cd_desc}, swa={'on' if not disable_swa else 'off'}, "
            f"muon_wd={cfg.muon_weight_decay}, vh_wd={cfg.value_head_weight_decay}, "
            f"bpw={cfg.broken_policy_weight})",
            flush=True,
        )
        train_summary = run_training(train_cfg)
        prev_global_step = int(train_summary["global_step"])

        # 4. Authoritative 480-episode 8-bucket val-ood-v1 evaluation (Pure-RL + Search)
        val_pure, val_search = _run_val_ood_pair(
            bin_path,
            round_fp16,
            r_dir,
            pure_sims=cfg.val_pure_sims,
            search_sims=cfg.val_search_sims,
            c_scale=cfg.c_scale,
            threads=cfg.threads,
            tag=phase_label,
        )
        val_score = compute_val_ood_score(val_pure["overall"], val_search["overall"])

        round_wall = time.perf_counter() - round_t0
        print(
            _format_round_banner(
                phase_label,
                actor_stats=actor_stats,
                reanalyze_stats=reanalyze_stats,
                train_summary=train_summary,
                val_pure=val_pure,
                val_search=val_search,
                round_wall_secs=round_wall,
            ),
            flush=True,
        )

        round_rec = {
            "stage": f"round_{r:02d}",
            "phase": "online_cooldown" if in_cooldown else "stable",
            "round": r,
            "wall_secs": round_wall,
            "replay_window_shards": [str(p) for p in replay_shards],
            "shard_policy_weights": list(shard_pol_weights),
            "actor": actor_stats,
            "reanalyze": reanalyze_stats,
            "train": {
                "global_step": train_summary["global_step"],
                "n_train": train_summary["n_train"],
                "n_val_holdout": train_summary["n_val"],
                "export_source": train_summary["export_source"],
                "swa_snapshots": train_summary["swa_snapshots"],
                "preload_to_gpu": use_preload,
                "avg_samples_per_sec": train_summary["avg_samples_per_sec"],
                "peak_epoch_samples_per_sec": train_summary["peak_epoch_samples_per_sec"],
                "train_wall_secs": train_summary["train_wall_secs"],
                "val_wall_secs": train_summary["val_wall_secs"],
                "peak_vram_mib": train_summary["peak_vram_mib"],
                "blocks_2d_l2_norm": train_summary["blocks_2d_l2_norm"],
                "value_max_abs": train_summary["value_max_abs"],
                "policy_max_abs": train_summary["policy_max_abs"],
                "lr_start": train_summary["history"][0]["lr_scale"],
                "lr_end": train_summary["history"][-1]["lr_scale"],
                "loss_start": train_summary["history"][0]["train_loss"],
                "loss_end": train_summary["history"][-1]["train_loss"],
                "holdout_val_metrics": train_summary["final_val_swa"],
            },
            "val_ood_score": val_score,
            "val_ood_pure": val_pure["overall"],
            "val_ood_search": val_search["overall"],
            "val_ood_search_buckets": val_search["buckets"],
        }
        _append_metrics_jsonl(metrics_jsonl, round_rec)

        if r not in state["completed_rounds"]:
            state["completed_rounds"].append(r)
        state["round_metrics"][str(r)] = round_rec
        _save_state_atomic(state_path, state)

        # 5. Safe automatic pruning of expired out-of-window shards/trajectories
        if not cfg.keep_all_shards:
            prune_res = prune_expired_round_artifacts(
                run_dir,
                r,
                total_rounds=cfg.rounds,
                replay_window=cfg.replay_window,
                reanalyze_rounds=cfg.reanalyze_rounds,
            )
            if prune_res["deleted_files"]:
                print(
                    f"[M4 Prune r{r:02d}] removed {len(prune_res['deleted_files'])} expired file(s), "
                    f"freed {prune_res['freed_bytes'] / (1024**2):.1f} MiB",
                    flush=True,
                )

        last_ckpt = round_ckpt
        last_fp16_icxv = round_fp16

    assert last_ckpt is not None and last_fp16_icxv is not None

    # Record best_stable_round if cooldown_rounds == 0
    if state.get("best_stable_round") is None:
        state["best_stable_round"] = select_best_round(state["round_metrics"], range(stable_rounds))
        _save_state_atomic(state_path, state)

    # ── Phase 2 Gate: 3-Way Selection (best_stable vs cooldown_end vs cooldown_swa) ──
    cd_gate_dir = run_dir / "cooldown"
    cd_selected_pt = cd_gate_dir / "selected_model.pt"
    cd_selected_fp16 = cd_gate_dir / "selected_model_fp16.icxv"

    if cfg.resume and state.get("cooldown_gate") and cd_selected_pt.exists() and cd_selected_fp16.exists():
        cd_gate = state["cooldown_gate"]
        print(
            f"\n[M4 Resume] Skipping completed Cooldown Gate (winner={cd_gate['winner']}, "
            f"score={cd_gate['winner_score']:.4f})",
            flush=True,
        )
    else:
        cd_gate_dir.mkdir(parents=True, exist_ok=True)
        best_stable_r = int(state["best_stable_round"])
        best_stable_dir = run_dir / "rounds" / f"r{best_stable_r:02d}"
        best_stable_ckpt_path = best_stable_dir / "train" / "checkpoint_last.pt"
        best_stable_ckpt = torch.load(best_stable_ckpt_path, map_location="cpu", weights_only=False)
        model_cfg = CraftV1Config(**best_stable_ckpt["model_config"])
        best_stable_sd = _extract_checkpoint_state_dict(
            best_stable_ckpt, "ema_state_dict", best_stable_ckpt_path
        )
        best_stable_pure = json.loads(
            (best_stable_dir / "val_ood_pure.json").read_text(encoding="utf-8")
        )
        best_stable_search = json.loads(
            (best_stable_dir / "val_ood_search.json").read_text(encoding="utf-8")
        )
        best_stable_score = compute_val_ood_score(best_stable_pure, best_stable_search)

        candidates: Dict[str, Dict[str, Any]] = {
            "best_stable": {
                "round": best_stable_r,
                "score": best_stable_score,
                "val_ood_pure": best_stable_pure,
                "val_ood_search": best_stable_search,
                "state_key": "ema_state_dict",
            }
        }
        candidate_sds: Dict[str, Dict[str, torch.Tensor]] = {
            "best_stable": best_stable_sd,
        }

        if cooldown_rounds > 0:
            end_r = cfg.rounds - 1
            final_r_dir = run_dir / "rounds" / f"r{end_r:02d}"
            end_ckpt_path = final_r_dir / "train" / "checkpoint_last.pt"
            end_ckpt = torch.load(end_ckpt_path, map_location="cpu", weights_only=False)
            end_sd = _extract_checkpoint_state_dict(end_ckpt, "ema_state_dict", end_ckpt_path)
            end_pure = json.loads((final_r_dir / "val_ood_pure.json").read_text(encoding="utf-8"))
            end_search = json.loads(
                (final_r_dir / "val_ood_search.json").read_text(encoding="utf-8")
            )
            end_score = compute_val_ood_score(end_pure, end_search)
            candidates["cooldown_end"] = {
                "round": end_r,
                "score": end_score,
                "val_ood_pure": end_pure,
                "val_ood_search": end_search,
                "state_key": "ema_state_dict",
            }
            candidate_sds["cooldown_end"] = end_sd

            swa_info = end_ckpt.get("swa_state_dict") or {}
            if swa_info.get("num_averaged", 0) > 0 and swa_info.get("avg_state"):
                swa_sd = _extract_checkpoint_state_dict(end_ckpt, "swa_state_dict", end_ckpt_path)
                swa_fp16 = cd_gate_dir / "cooldown_swa_fp16.icxv"
                _, swa_verify, swa_wh = _export_state_dict_to_model_and_icxv(
                    model_cfg,
                    swa_sd,
                    pt_out=None,
                    icxv_dtypes=[("fp16", swa_fp16)],
                    metadata={
                        "source": f"online_cooldown_swa_{swa_info['num_averaged']}",
                        "preset": cfg.preset,
                        "cooldown_rounds": cooldown_rounds,
                    },
                )
                swa_pure, swa_search = _run_val_ood_pair(
                    bin_path,
                    swa_fp16,
                    cd_gate_dir,
                    pure_sims=cfg.val_pure_sims,
                    search_sims=cfg.val_search_sims,
                    c_scale=cfg.c_scale,
                    threads=cfg.threads,
                    tag=f"Cooldown SWA ({swa_info['num_averaged']} snaps)",
                    prefix="val_ood_swa",
                )
                swa_score = compute_val_ood_score(swa_pure, swa_search)
                candidates["cooldown_swa"] = {
                    "score": swa_score,
                    "swa_snapshots": int(swa_info["num_averaged"]),
                    "weight_health": swa_wh,
                    "verify_fp16": swa_verify["fp16"],
                    "val_ood_pure": swa_pure,
                    "val_ood_search": swa_search,
                    "state_key": "swa_state_dict",
                }
                candidate_sds["cooldown_swa"] = swa_sd

        chosen_name, chosen_score = select_cooldown_gate_winner(candidates)
        chosen_sd = candidate_sds[chosen_name]
        chosen_pure = candidates[chosen_name]["val_ood_pure"]
        chosen_search = candidates[chosen_name]["val_ood_search"]

        _, sel_verify, sel_wh = _export_state_dict_to_model_and_icxv(
            model_cfg,
            chosen_sd,
            pt_out=cd_selected_pt,
            icxv_dtypes=[("fp16", cd_selected_fp16)],
            metadata={"source": chosen_name, "preset": cfg.preset},
        )
        print(
            f"\n[Cooldown Gate] winner={chosen_name} (score={chosen_score:.4f}, "
            f"blocks_2d_l2={sel_wh['blocks_2d_l2_norm']:.2f}, val_max|W|={sel_wh['value_max_abs']:.3f}) | "
            f"candidates={ {k: round(v['score'], 4) for k, v in candidates.items()} }",
            flush=True,
        )
        cd_gate = {
            "winner": chosen_name,
            "winner_score": chosen_score,
            "selected_pt": str(cd_selected_pt),
            "selected_fp16": str(cd_selected_fp16),
            "weight_health": sel_wh,
            "verify_fp16": sel_verify["fp16"],
            "val_ood_pure": chosen_pure,
            "val_ood_search": chosen_search,
            "candidates": {
                k: {
                    "score": v["score"],
                    "val_ood_pure": v["val_ood_pure"]["overall"],
                    "val_ood_search": v["val_ood_search"]["overall"],
                }
                for k, v in candidates.items()
            },
        }
        state["cooldown_gate"] = cd_gate
        _save_state_atomic(state_path, state)
        _append_metrics_jsonl(
            metrics_jsonl,
            {
                "stage": "cooldown_gate",
                "winner": chosen_name,
                "winner_score": chosen_score,
                "candidates": cd_gate["candidates"],
            },
        )

    # ── Phase 3: Frozen-Backbone On-Policy Value Head Calibration + Final Gating ──
    pre_calib_pt = Path(cd_gate["selected_pt"])
    pre_calib_pure = cd_gate["val_ood_pure"]
    pre_calib_search = cd_gate["val_ood_search"]
    pre_calib_score = float(cd_gate["winner_score"])

    final_winner_name = cd_gate["winner"]
    final_winner_pt = pre_calib_pt
    final_val_pure = pre_calib_pure
    final_val_search = pre_calib_search
    final_score = pre_calib_score
    phase3_metrics: Optional[Dict[str, Any]] = state.get("phase3_metrics")

    if cfg.calib_episodes > 0:
        p3_dir = run_dir / "phase3_calib"
        p3_shard = p3_dir / "calib.azshard"
        p3_train_dir = p3_dir / "train"
        p3_ckpt = p3_train_dir / "checkpoint_last.pt"
        p3_fp16 = p3_train_dir / "model_v1_fp16.icxv"

        if cfg.resume and state.get("phase3_done") and phase3_metrics is not None and p3_ckpt.exists():
            print(
                f"\n[M4 Resume] Skipping completed Phase 3 Value Calibration "
                f"(post_score={phase3_metrics['post_score']:.4f} vs pre_score={pre_calib_score:.4f})",
                flush=True,
            )
            p3_pure = phase3_metrics["val_ood_pure"]
            p3_search = phase3_metrics["val_ood_search"]
            p3_score = float(phase3_metrics["post_score"])
        else:
            p3_t0 = time.perf_counter()
            p3_dir.mkdir(parents=True, exist_ok=True)
            cal_out, _ = _run_rust(
                [
                    str(bin_path),
                    "actor-v1",
                    "--weights",
                    str(cd_selected_fp16),
                    "--on-policy-calib",
                    "--episodes",
                    str(cfg.calib_episodes),
                    "--full-prob",
                    "0.20",
                    "--full-sims",
                    "16",
                    "--fast-sims",
                    "0",
                    "--c-scale",
                    f"{cfg.c_scale:.4f}",
                    "--threads",
                    str(cfg.threads),
                    "--seed",
                    str(cfg.seed + 777_001),
                    "--out-shard",
                    str(p3_shard),
                    "--verify",
                ],
                label="Phase 3 On-Policy Calibration Rollout",
            )
            cal_actor_stats = parse_actor_stdout(cal_out)
            cal_recs, _, cal_bytes = _inspect_shards([p3_shard])
            cal_preload = _resolve_gpu_preload(cfg, cal_bytes)

            p3_train_cfg = TrainConfig(
                train_shards=(str(p3_shard),),
                val_shards=(),
                val_holdout_frac=cfg.val_holdout_frac,
                out_dir=str(p3_train_dir),
                backbone=cfg.backbone,
                hidden_dim=cfg.hidden_dim,
                ff_dim=cfg.ff_dim,
                num_blocks=cfg.num_blocks,
                has_film=True,
                has_head_act=True,
                epochs=cfg.calib_epochs,
                batch_size=cfg.batch_size,
                weight_decay=cfg.weight_decay,
                mix_alpha=0.0,
                broken_policy_weight=1.0,
                precision=cfg.precision,
                disable_swa=True,
                export_source="model",
                export_dtypes=("fp16",),
                verify_exports=True,
                resume_from=str(pre_calib_pt),
                freeze_backbone_value_only=True,
                value_calib_lr=cfg.value_calib_lr,
                value_calib_weight_decay=cfg.value_calib_weight_decay,
                log_every=cfg.log_every,
                preload_to_gpu=cal_preload,
                seed=cfg.seed + 777_131,
                device=cfg.device,
            )
            print(
                f"\n[Phase 3 GPU Value Calib] recs={cal_recs} ({cal_bytes / (1024**2):.1f} MiB, "
                f"preload_gpu={cal_preload}, lr={cfg.value_calib_lr} -> 0.05x, "
                f"wd={cfg.value_calib_weight_decay}, epochs={cfg.calib_epochs}, mix_alpha=0.0)",
                flush=True,
            )
            p3_train_sum = run_training(p3_train_cfg)

            p3_pure, p3_search = _run_val_ood_pair(
                bin_path,
                p3_fp16,
                p3_dir,
                pure_sims=cfg.val_pure_sims,
                search_sims=cfg.val_search_sims,
                c_scale=cfg.c_scale,
                threads=cfg.threads,
                tag="Phase 3 Value Calib",
            )
            p3_gate = evaluate_phase3_gate(
                pre_pure=pre_calib_pure,
                pre_search=pre_calib_search,
                post_pure=p3_pure,
                post_search=p3_search,
                pre_holdout=p3_train_sum.get("pre_train_val_metrics"),
                post_holdout=p3_train_sum.get("final_val_swa"),
            )
            p3_score = float(p3_gate["post_score"])
            p3_accepted = bool(p3_gate["accepted"])
            p3_wall = time.perf_counter() - p3_t0
            print(
                _format_round_banner(
                    "Phase 3 Value Calibration",
                    actor_stats=cal_actor_stats,
                    reanalyze_stats=[],
                    train_summary=p3_train_sum,
                    val_pure=p3_pure,
                    val_search=p3_search,
                    round_wall_secs=p3_wall,
                ),
                flush=True,
            )
            phase3_metrics = {
                "wall_secs": p3_wall,
                "actor": cal_actor_stats,
                "train": {
                    "n_train": p3_train_sum["n_train"],
                    "n_val_holdout": p3_train_sum["n_val"],
                    "avg_samples_per_sec": p3_train_sum["avg_samples_per_sec"],
                    "blocks_2d_l2_norm": p3_train_sum["blocks_2d_l2_norm"],
                    "value_max_abs": p3_train_sum["value_max_abs"],
                    "lr_start": p3_train_sum["history"][0]["lr_scale"],
                    "lr_end": p3_train_sum["history"][-1]["lr_scale"],
                    "loss_start": p3_train_sum["history"][0]["train_loss"],
                    "loss_end": p3_train_sum["history"][-1]["train_loss"],
                    "pre_holdout_val_metrics": p3_train_sum.get("pre_train_val_metrics", {}),
                    "holdout_val_metrics": p3_train_sum["final_val_swa"],
                },
                "gate": p3_gate,
                "pre_score": pre_calib_score,
                "post_score": p3_score,
                "accepted": p3_accepted,
                "val_ood_pure": p3_pure,
                "val_ood_search": p3_search,
            }
            state["phase3_done"] = True
            state["phase3_metrics"] = phase3_metrics
            _save_state_atomic(state_path, state)
            _append_metrics_jsonl(
                metrics_jsonl,
                {
                    "stage": "phase3_value_calib",
                    "wall_secs": p3_wall,
                    "gate": p3_gate,
                    "pre_score": pre_calib_score,
                    "post_score": p3_score,
                    "accepted": p3_accepted,
                    "val_ood_pure": p3_pure["overall"],
                    "val_ood_search": p3_search["overall"],
                },
            )
            # Clean up large calibration shard if auto-pruning is enabled
            if not cfg.keep_all_shards and p3_shard.exists():
                p3_shard.unlink()

        if bool(phase3_metrics.get("accepted", False)):
            final_winner_name = f"{cd_gate['winner']}+phase3_calib"
            final_winner_pt = p3_ckpt
            final_val_pure = p3_pure
            final_val_search = p3_search
            final_score = p3_score
        print(
            f"\n[Final Gate] selected={final_winner_name} "
            f"(pre_calib={pre_calib_score:.4f} vs post_calib={p3_score:.4f}, "
            f"accepted={bool(phase3_metrics.get('accepted', False))})",
            flush=True,
        )

    # ── Final Verified Export (FP32 + FP16 ICXV abi=1) ──
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_pt = final_dir / "model_final.pt"
    final_fp32 = final_dir / "model_v1_fp32.icxv"
    final_fp16 = final_dir / "model_v1_fp16.icxv"

    win_ckpt = torch.load(final_winner_pt, map_location="cpu", weights_only=False)
    final_model_cfg = CraftV1Config(**win_ckpt["model_config"])
    final_sd = _extract_checkpoint_state_dict(win_ckpt, "model_state_dict", final_winner_pt)
    _, verify_reports, final_wh = _export_state_dict_to_model_and_icxv(
        final_model_cfg,
        final_sd,
        pt_out=final_pt,
        icxv_dtypes=[("fp32", final_fp32), ("fp16", final_fp16)],
        metadata={
            "source": final_winner_name,
            "preset": cfg.preset,
            "rounds": cfg.rounds,
            "stable_rounds": stable_rounds,
            "cooldown_rounds": cooldown_rounds,
            "best_stable_round": state["best_stable_round"],
        },
    )
    for dt, out_path in (("fp32", final_fp32), ("fp16", final_fp16)):
        rep = verify_reports[dt]
        print(
            f"[verify_icxv Final {dt}] size={out_path.stat().st_size}B "
            f"exact_math_err={rep['exact_math_err']:.2e} "
            f"pol_prob_err={rep['policy_prob_max_err']:.2e} "
            f"u_err={rep['u_max_err']:.2e} "
            f"fold_err={rep['root_fold_max_err']:.2e} OK",
            flush=True,
        )

    total_wall = time.perf_counter() - pipeline_t0
    summary: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "preset": cfg.preset,
        "total_wall_secs": total_wall,
        "config": asdict(cfg),
        "stable_rounds": stable_rounds,
        "cooldown_rounds": cooldown_rounds,
        "best_stable_round": state["best_stable_round"],
        "rounds": [
            state["round_metrics"][str(r)]
            for r in range(cfg.rounds)
            if str(r) in state["round_metrics"]
        ],
        "cooldown_gate": {
            "winner": cd_gate["winner"],
            "winner_score": cd_gate["winner_score"],
            "candidates": cd_gate["candidates"],
        },
        "phase3_calib": (
            None
            if phase3_metrics is None
            else {
                "wall_secs": phase3_metrics["wall_secs"],
                "pre_score": phase3_metrics["pre_score"],
                "post_score": phase3_metrics["post_score"],
                "accepted": phase3_metrics["accepted"],
                "train": phase3_metrics["train"],
                "val_ood_pure": phase3_metrics["val_ood_pure"]["overall"],
                "val_ood_search": phase3_metrics["val_ood_search"]["overall"],
            }
        ),
        "final_winner": final_winner_name,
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
            "winner": final_winner_name,
            "score": final_score,
            "weight_health": final_wh,
            "fp32_bytes": final_fp32.stat().st_size,
            "fp16_bytes": final_fp16.stat().st_size,
            "val_ood_pure": final_val_pure["overall"],
            "val_ood_search": final_val_search["overall"],
        },
    )
    state["final_done"] = True
    _save_state_atomic(state_path, state)
    print(
        f"\n=== M4.2 PIPELINE COMPLETE ({total_wall:.2f}s) | winner={final_winner_name} "
        f"| blocks_2d_l2={final_wh['blocks_2d_l2_norm']:.2f} | val_max|W|={final_wh['value_max_abs']:.3f} "
        f"-> {summary_path} ===",
        flush=True,
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> M4Config:
    p = argparse.ArgumentParser(description="Automated M4.2 iterative training orchestrator.")
    p.add_argument("--preset", choices=tuple(PRESETS.keys()), default="smoke")
    p.add_argument("--run-dir", default="/tmp/icexiv_m4_run")
    p.add_argument(
        "--bin",
        dest="bin_path",
        default=str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl"),
    )
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--cooldown-rounds", type=int, default=None)
    p.add_argument("--episodes-per-round", type=int, default=None)
    p.add_argument("--threads", type=int, default=28)
    p.add_argument("--full-prob", type=float, default=None)
    p.add_argument("--full-sims", type=int, default=None)
    p.add_argument("--fast-sims", type=int, default=None)
    p.add_argument("--c-scale", type=float, default=0.20)
    p.add_argument("--replay-window", type=int, default=None)
    p.add_argument("--reanalyze-rounds", type=int, default=None)
    p.add_argument("--reanalyze-sims", type=int, default=None)
    p.add_argument("--backbone", choices=("preln_silu", "preln_swiglu"), default="preln_silu")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--ff-dim", type=int, default=None)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--r0-epochs", type=int, default=None)
    p.add_argument("--early-rounds", type=int, default=None)
    p.add_argument("--early-epochs", type=int, default=None)
    p.add_argument("--epochs-per-round", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--muon-lr", type=float, default=1.2e-2)
    p.add_argument("--adamw-lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=3e-3)
    p.add_argument("--muon-weight-decay", type=float, default=2e-2)
    p.add_argument("--film-weight-decay", type=float, default=1e-2)
    p.add_argument("--value-head-weight-decay", type=float, default=1e-2)
    p.add_argument("--broken-policy-weight", type=float, default=0.50)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--preload-to-gpu", dest="preload_to_gpu", action="store_true", default=None)
    p.add_argument("--no-preload-to-gpu", dest="preload_to_gpu", action="store_false")
    p.add_argument("--val-pure-sims", type=int, default=None)
    p.add_argument("--val-search-sims", type=int, default=None)
    p.add_argument("--val-holdout-frac", type=float, default=0.05)
    p.add_argument("--latest-policy-share", type=float, default=None)
    p.add_argument("--calib-episodes", type=int, default=None)
    p.add_argument("--calib-epochs", type=int, default=None)
    p.add_argument("--value-calib-lr", type=float, default=5e-4)
    p.add_argument("--value-calib-weight-decay", type=float, default=1e-3)
    p.add_argument("--keep-all-shards", action="store_true")
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    pr = PRESETS[args.preset]
    return M4Config(
        run_dir=args.run_dir,
        preset=args.preset,
        bin_path=args.bin_path,
        rounds=pr.rounds if args.rounds is None else args.rounds,
        cooldown_rounds=(
            pr.cooldown_rounds if args.cooldown_rounds is None else args.cooldown_rounds
        ),
        episodes_per_round=(
            pr.episodes_per_round if args.episodes_per_round is None else args.episodes_per_round
        ),
        threads=args.threads,
        full_prob=pr.full_prob if args.full_prob is None else args.full_prob,
        full_sims=pr.full_sims if args.full_sims is None else args.full_sims,
        fast_sims=pr.fast_sims if args.fast_sims is None else args.fast_sims,
        c_scale=args.c_scale,
        replay_window=pr.replay_window if args.replay_window is None else args.replay_window,
        reanalyze_rounds=(
            pr.reanalyze_rounds if args.reanalyze_rounds is None else args.reanalyze_rounds
        ),
        reanalyze_sims=pr.reanalyze_sims if args.reanalyze_sims is None else args.reanalyze_sims,
        backbone=args.backbone,
        hidden_dim=args.hidden_dim,
        ff_dim=args.ff_dim,
        num_blocks=args.num_blocks,
        precision=args.precision,
        r0_epochs=pr.r0_epochs if args.r0_epochs is None else args.r0_epochs,
        early_rounds=pr.early_rounds if args.early_rounds is None else args.early_rounds,
        early_epochs=pr.early_epochs if args.early_epochs is None else args.early_epochs,
        epochs_per_round=(
            pr.epochs_per_round if args.epochs_per_round is None else args.epochs_per_round
        ),
        batch_size=pr.batch_size if args.batch_size is None else args.batch_size,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
        muon_weight_decay=args.muon_weight_decay,
        film_weight_decay=args.film_weight_decay,
        value_head_weight_decay=args.value_head_weight_decay,
        broken_policy_weight=args.broken_policy_weight,
        log_every=args.log_every,
        preload_to_gpu=args.preload_to_gpu,
        val_pure_sims=pr.val_pure_sims if args.val_pure_sims is None else args.val_pure_sims,
        val_search_sims=(
            pr.val_search_sims if args.val_search_sims is None else args.val_search_sims
        ),
        val_holdout_frac=args.val_holdout_frac,
        latest_policy_share=(
            pr.latest_policy_share
            if args.latest_policy_share is None
            else args.latest_policy_share
        ),
        calib_episodes=(
            pr.calib_episodes if args.calib_episodes is None else args.calib_episodes
        ),
        calib_epochs=pr.calib_epochs if args.calib_epochs is None else args.calib_epochs,
        value_calib_lr=args.value_calib_lr,
        value_calib_weight_decay=args.value_calib_weight_decay,
        keep_all_shards=args.keep_all_shards,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
        dry_run=args.dry_run,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    run_m4_pipeline(cfg)


if __name__ == "__main__":
    main()
