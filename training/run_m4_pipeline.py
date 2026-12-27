#!/usr/bin/env python3
"""Automated iterative M4 training orchestrator for icexiv-craft v1.

Chains the complete zero-leakage closed loop end-to-end with resumable state:
  - Round 0 (Cold Start):
      24T Rust `actor-v1 --cold-start` (Playout Cap 25% full / 75% fast)
      -> PyTorch CUDA Muon+AdamW WSD training (explicit warmup, SWA disabled,
         export strictly from `online_ema`) -> FP16 ICXV export
      -> 480-ep 8-bucket `val-ood-v1` (Pure-RL + Search)
  - Round 1..N-1 (Iterative Self-Play + Sliding Replay Window + Reanalyze):
      24T Rust `actor-v1 --weights <prev_ema_fp16.icxv>`
      + 24T `--reanalyze-traj` on the latest prior round(s)
      + Sliding replay window (latest K rounds, preserving the most recent
        Reanalyze shard per historical round and balancing policy gradient
        share so the latest self-play round contributes >=35-50%)
      -> PyTorch CUDA Muon+AdamW WSD stable-plateau continuation (`lr_scale=1.0`,
         SWA disabled, export strictly from `online_ema`)
      -> Safe automatic pruning of expired out-of-window shards/trajectories
      -> 480-ep 8-bucket `val-ood-v1` (Pure-RL + Search)
  - Final Stage (WSD Cooldown + Tail SWA Model Soup + Verified ICXV Export):
      Multiple WSD linear cooldown branches (`exact_cooldown_steps = cooldown_epochs * steps_per_epoch`,
      `reset_swa=True`, `swa_start_frac=0.50`, `export_source="swa"`)
      -> `merge_checkpoint_soup(..., state_key="swa_state_dict")`
      -> Export final FP32 & FP16 `ICXV abi=1` + `verify_icxv` bit-tight parity check
      -> Final 480-ep 8-bucket `val-ood-v1` (Pure-RL + Search) summary table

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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.export_icxv import export_icxv  # noqa: E402
from training.model import CraftV1Config, CraftV1Net  # noqa: E402
from training.optim import merge_checkpoint_soup  # noqa: E402
from training.shard_format import open_shard_mmap  # noqa: E402
from training.train_loop import TrainConfig, run_training  # noqa: E402
from training.verify_icxv import verify_against_pytorch  # noqa: E402

AUTO_GPU_PRELOAD_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB


@dataclass(frozen=True)
class M4Preset:
    name: str
    rounds: int
    episodes_per_round: int
    full_prob: float
    full_sims: int
    fast_sims: int
    replay_window: int
    reanalyze_rounds: int
    reanalyze_sims: int
    epochs_per_round: int
    batch_size: int
    cooldown_branches: int
    cooldown_epochs: int
    cooldown_steps: int  # 0 = auto exact `cooldown_epochs * steps_per_epoch`
    val_pure_sims: int
    val_search_sims: int
    latest_policy_share: float


PRESETS: Dict[str, M4Preset] = {
    "smoke": M4Preset(
        name="smoke",
        rounds=2,
        episodes_per_round=128,
        full_prob=0.25,
        full_sims=192,
        fast_sims=32,
        replay_window=2,
        reanalyze_rounds=1,
        reanalyze_sims=48,
        epochs_per_round=6,
        batch_size=512,
        cooldown_branches=2,
        cooldown_epochs=4,
        cooldown_steps=0,
        val_pure_sims=0,
        val_search_sims=32,
        latest_policy_share=0.45,
    ),
    "medium": M4Preset(
        name="medium",
        rounds=8,
        episodes_per_round=2048,
        full_prob=0.25,
        full_sims=256,
        fast_sims=48,
        replay_window=4,
        reanalyze_rounds=1,
        reanalyze_sims=96,
        epochs_per_round=8,
        batch_size=2048,
        cooldown_branches=3,
        cooldown_epochs=6,
        cooldown_steps=0,
        val_pure_sims=0,
        val_search_sims=64,
        latest_policy_share=0.45,
    ),
    "full": M4Preset(
        name="full",
        rounds=24,
        episodes_per_round=8192,
        full_prob=0.25,
        full_sims=384,
        fast_sims=48,
        replay_window=6,
        reanalyze_rounds=1,
        reanalyze_sims=128,
        epochs_per_round=5,
        batch_size=2048,
        cooldown_branches=4,
        cooldown_epochs=8,
        cooldown_steps=0,
        val_pure_sims=0,
        val_search_sims=64,
        latest_policy_share=0.45,
    ),
}


@dataclass
class M4Config:
    run_dir: str = "/tmp/icexiv_m4_run"
    preset: str = "smoke"
    bin_path: str = str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl")
    rounds: int = 2
    episodes_per_round: int = 128
    threads: int = 24
    full_prob: float = 0.25
    full_sims: int = 192
    fast_sims: int = 32
    replay_window: int = 2
    reanalyze_rounds: int = 1
    reanalyze_sims: int = 48
    backbone: str = "preln_silu"
    hidden_dim: int = 256
    ff_dim: Optional[int] = None
    num_blocks: int = 4
    precision: str = "bf16"
    epochs_per_round: int = 6
    batch_size: int = 512
    muon_lr: float = 1.2e-2
    adamw_lr: float = 1.5e-3
    weight_decay: float = 1e-4
    film_weight_decay: float = 1e-2
    log_every: int = 50
    preload_to_gpu: Optional[bool] = None  # None = auto when active window < 4 GiB
    cooldown_branches: int = 2
    cooldown_epochs: int = 4
    cooldown_steps: int = 0  # 0 = auto exact `cooldown_epochs * steps_per_epoch`
    val_pure_sims: int = 0
    val_search_sims: int = 32
    val_holdout_frac: float = 0.05
    latest_policy_share: float = 0.45
    keep_all_shards: bool = False
    seed: int = 20261227
    device: str = "auto"
    resume: bool = False
    dry_run: bool = False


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
            shards.append(run_dir / "rounds" / f"r{latest_k:02d}" / f"reanalyzed_from_r{j:02d}.azshard")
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

    Shards are ordered oldest (`idx = 0`) to newest (`idx = n - 1`).
    Historical shards (`0 .. n-2`) receive exponential age decay `hist_decay ** (age - 1)`
    (with `age = (n - 1) - idx >= 1`, so `r-1` has decay `1.0`, `r-2` has `0.7`, `r-3` has `0.49`, ...),
    then uniformly rescaled if needed so the newest self-play shard (`idx = n - 1`, weight `1.0`)
    holds at least `latest_target_share` of the total weighted policy gradient.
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

    # Relative age decay: idx = n-2 (age=1) -> 1.0, idx = n-3 (age=2) -> decay, ...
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
    if cfg.keep_all_shards:
        peak_shards = cfg.rounds * 2 * shard_bytes
        peak_trajs = cfg.rounds * traj_bytes
    else:
        peak_shards = (cfg.replay_window + 2) * shard_bytes
        peak_trajs = (max(1, cfg.reanalyze_rounds) + 1) * traj_bytes
    ckpt_overhead = 512 * 1024 * 1024  # checkpoints + ICXV + logs (512 MiB)
    return int(peak_shards + peak_trajs + ckpt_overhead)


def _pipeline_existing_bytes(run_dir: Path) -> int:
    """Return total bytes of regular files inside M4-owned subdirs (`rounds`, `cooldown`, `final`)."""
    total = 0
    for sub in ("rounds", "cooldown", "final"):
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

    Credits existing M4 artifact bytes (`run_dir/{rounds,cooldown,final}`) ONLY when
    `cfg.resume` is True so unrelated files or fresh runs never under-estimate space needed.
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
      - All shards in `completed_round`'s active replay window (needed for Cooldown & resume)
      - All shards needed by any future round `r_fut > completed_round`
      - All `.aztraj` files needed as Reanalyze inputs by any future round `r_fut > completed_round`
      - Every checkpoint (`checkpoint_last.pt`), `.icxv`, `.json`, and `.jsonl` file
    """
    rounds_root = (run_dir / "rounds").resolve()
    if not rounds_root.exists():
        return {"deleted_files": [], "freed_bytes": 0}

    keep: Set[Path] = set()
    # Keep current round's active replay window (used by Cooldown if final round)
    for p in compute_replay_window_shards(
        run_dir,
        completed_round,
        replay_window=replay_window,
        reanalyze_rounds=reanalyze_rounds,
    ):
        keep.add(p.resolve())

    # Keep shards and trajectories needed by all future rounds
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
        data.setdefault("completed_cooldown_branches", [])
        data.setdefault("cooldown_branch_summaries", {})
        return data
    return {
        "completed_rounds": [],
        "round_metrics": {},
        "completed_cooldown_branches": [],
        "cooldown_branch_summaries": {},
        "cooldown_done": False,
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
    threads: int,
    tag: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pure_json = out_dir / "val_ood_pure.json"
    search_json = out_dir / "val_ood_search.json"

    _run_rust(
        [
            str(bin_path),
            "val-ood-v1",
            "--weights",
            str(weights_path),
            "--sims",
            str(pure_sims),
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
            "--threads",
            str(threads),
            "--out-json",
            str(search_json),
        ],
        label=f"{tag} val-ood-v1 Search (sims={search_sims})",
    )
    return (
        json.loads(pure_json.read_text(encoding="utf-8")),
        json.loads(search_json.read_text(encoding="utf-8")),
    )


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
            f"holdout_ece={v_hold.get('val_value_ece', h1.get('val_value_ece', 0.0)):.4f}"
        )
    po = val_pure["overall"]
    so = val_search["overall"]
    parts.append(
        f"  val_ood Pure: Comp={po['completion_rate']*100:.2f}% Full={po['full_goal_rate']*100:.2f}% "
        f"Util={po['mean_utility']:.4f} Steps={po['mean_steps']:.2f} U_MAE={po['u_raw_mae']:.4f} "
        f"({val_pure['wall_secs']:.2f}s)"
    )
    parts.append(
        f"  val_ood Srch: Comp={so['completion_rate']*100:.2f}% Full={so['full_goal_rate']*100:.2f}% "
        f"Util={so['mean_utility']:.4f} Steps={so['mean_steps']:.2f} U_MAE={so['u_raw_mae']:.4f} "
        f"({val_search['wall_secs']:.2f}s, {val_search['sims_per_sec']:.0f} sims/s)"
    )
    parts.append("  8-Bucket Full% (Pure -> Search):")
    for pb, sb in zip(val_pure["buckets"], val_search["buckets"]):
        parts.append(
            f"    {sb['label']:<28} | Pure Comp={pb['completion_rate']*100:5.1f}% Full={pb['full_goal_rate']*100:5.1f}% "
            f"| Srch Comp={sb['completion_rate']*100:5.1f}% Full={sb['full_goal_rate']*100:5.1f}% Util={sb['mean_utility']:.4f}"
        )
    return "\n".join(parts)


def build_execution_plan(cfg: M4Config) -> Dict[str, Any]:
    """Construct a deterministic dry-run plan describing every round, window, and soup stage."""
    run_dir = _validate_run_dir(Path(cfg.run_dir))
    plan_rounds: List[Dict[str, Any]] = []
    for r in range(cfg.rounds):
        r_dir = run_dir / "rounds" / f"r{r:02d}"
        rean_srcs = select_reanalyze_source_rounds(
            r, reanalyze_rounds=cfg.reanalyze_rounds, replay_window=cfg.replay_window
        )
        win_shards = compute_replay_window_shards(
            run_dir,
            r,
            replay_window=cfg.replay_window,
            reanalyze_rounds=cfg.reanalyze_rounds,
        )
        plan_rounds.append(
            {
                "round": r,
                "mode": "cold_start" if r == 0 else "self_play_icxv",
                "export_source": "ema",
                "disable_swa": True,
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
    cooldown_dirs = [
        str(run_dir / "cooldown" / f"branch_{b:02d}") for b in range(cfg.cooldown_branches)
    ]
    return {
        "run_dir": str(run_dir),
        "preset": cfg.preset,
        "estimated_peak_disk_gib": round(estimate_peak_disk_bytes(cfg) / (1024**3), 3),
        "config": asdict(cfg),
        "rounds": plan_rounds,
        "cooldown_branches": cooldown_dirs,
        "cooldown_export_source": "swa",
        "cooldown_swa_start_frac": 0.50,
        "soup_checkpoint": str(run_dir / "final" / "model_soup.pt"),
        "final_fp32_icxv": str(run_dir / "final" / "model_v1_fp32.icxv"),
        "final_fp16_icxv": str(run_dir / "final" / "model_v1_fp16.icxv"),
    }


def run_m4_pipeline(cfg: M4Config) -> Dict[str, Any]:
    """Execute the full resumable M4 training pipeline."""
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
    state = _load_state(state_path) if cfg.resume else {
        "completed_rounds": [],
        "round_metrics": {},
        "completed_cooldown_branches": [],
        "cooldown_branch_summaries": {},
        "cooldown_done": False,
        "final_done": False,
    }
    summary_path = run_dir / "pipeline_summary.json"
    if cfg.resume and state.get("final_done") and summary_path.exists():
        print(f"[M4 Resume] Pipeline already complete -> {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    free_bytes, net_needed = check_disk_space(run_dir, cfg)
    est_bytes = estimate_peak_disk_bytes(cfg)
    print(
        f"[M4 Preflight] run_dir={run_dir} | free={free_bytes / (1024**3):.2f} GiB | "
        f"net_needed={net_needed / (1024**3):.2f} GiB (est_peak={est_bytes / (1024**3):.2f} GiB) | "
        f"auto_prune={not cfg.keep_all_shards}",
        flush=True,
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    if not cfg.resume and metrics_jsonl.exists():
        metrics_jsonl.unlink()

    pipeline_t0 = time.perf_counter()

    last_replay_shards: List[Path] = []
    last_stable_ckpt: Optional[Path] = None
    last_fp16_icxv: Optional[Path] = None
    prev_global_step = 0

    for r in range(cfg.rounds):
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
            and (r < cfg.rounds - 1 or all(p.exists() for p in replay_shards))
        ):
            print(f"\n[M4 Resume] Skipping completed Round {r:02d} ({round_fp16})", flush=True)
            last_replay_shards = replay_shards
            last_stable_ckpt = round_ckpt
            last_fp16_icxv = round_fp16
            rm = state.get("round_metrics", {}).get(str(r), {})
            prev_global_step = int(rm.get("train", {}).get("global_step", prev_global_step))
            continue

        round_t0 = time.perf_counter()
        r_dir.mkdir(parents=True, exist_ok=True)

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

        sp_out, _ = _run_rust(actor_cmd, label=f"Round {r:02d} Self-Play")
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
                        "--threads",
                        str(cfg.threads),
                        "--seed",
                        str(cfg.seed + r * 1009 + k * 37 + 7),
                        "--out-shard",
                        str(dst_shard),
                        "--verify",
                    ],
                    label=f"Round {r:02d} Reanalyze r{k:02d}",
                )
                rs = parse_actor_stdout(rean_out)
                rs["source_round"] = k
                reanalyze_stats.append(rs)

        # 3. GPU Training:
        #    - P0: Stable rounds disable SWA and export strictly from online_ema
        #    - P1-1: Per-shard policy weights keep newest self-play round at latest_policy_share
        #    - P1-2: Explicit Round 0 warmup_steps <= min(500, r0_steps//4); Round >=1 stays at lr=1.0
        #    - P1-3: Auto GPU preload when window < 4 GiB
        #    - P2: Disjoint tail holdout (`val_holdout_frac`) instead of overlapping val_shards
        total_recs, shard_full_counts, window_bytes = _inspect_shards(replay_shards)
        n_train_eff = _effective_train_records(replay_shards, cfg.val_holdout_frac)
        steps_per_epoch = max(1, (n_train_eff + cfg.batch_size - 1) // cfg.batch_size)
        # Round 0 uses at least 8 epochs so cold-start converges cleanly even when full uses 5 ep/round
        round_epochs = max(cfg.epochs_per_round, 8) if r == 0 else cfg.epochs_per_round
        round_steps = steps_per_epoch * round_epochs
        shard_pol_weights = compute_shard_policy_weights(
            shard_full_counts, latest_target_share=cfg.latest_policy_share
        )
        use_preload = _resolve_gpu_preload(cfg, window_bytes)

        if r == 0:
            warmup_steps = min(500, max(1, round_steps // 4))
            wsd_horizon = max(round_steps * 4, 2000)
        else:
            warmup_steps = 0
            wsd_horizon = max(prev_global_step + round_steps * 4, 2000)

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
            film_weight_decay=cfg.film_weight_decay,
            precision=cfg.precision,
            disable_swa=True,
            export_source="ema",
            export_dtypes=("fp16",),
            verify_exports=True,
            resume_from=str(last_stable_ckpt) if last_stable_ckpt is not None else None,
            cooldown_steps=0,
            reset_swa=True,
            warmup_steps=warmup_steps,
            wsd_total_steps=wsd_horizon,
            stable_frac=0.99,
            shard_policy_weights=shard_pol_weights,
            log_every=cfg.log_every,
            preload_to_gpu=use_preload,
            seed=cfg.seed + r * 131,
            device=cfg.device,
        )
        print(
            f"\n[Round {r:02d} GPU Train] shards={[p.parent.name + '/' + p.name for p in replay_shards]} "
            f"(recs={total_recs}, size={window_bytes / (1024**2):.1f} MiB, preload_gpu={use_preload}, "
            f"pol_w={[round(w, 3) for w in shard_pol_weights]}, warmup={warmup_steps}, export=ema)",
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
            threads=cfg.threads,
            tag=f"Round {r:02d}",
        )

        round_wall = time.perf_counter() - round_t0
        print(
            _format_round_banner(
                f"Round {r:02d}",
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
                "lr_start": train_summary["history"][0]["lr_scale"],
                "lr_end": train_summary["history"][-1]["lr_scale"],
                "loss_start": train_summary["history"][0]["train_loss"],
                "loss_end": train_summary["history"][-1]["train_loss"],
                "holdout_val_metrics": train_summary["final_val_swa"],
            },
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

        last_replay_shards = replay_shards
        last_stable_ckpt = round_ckpt
        last_fp16_icxv = round_fp16

    assert last_stable_ckpt is not None and last_replay_shards

    # ── Final Stage: Multi-branch WSD Cooldown + Tail SWA Model Soup ──
    _, cd_full_counts, cd_window_bytes = _inspect_shards(last_replay_shards)
    cd_pol_weights = compute_shard_policy_weights(
        cd_full_counts, latest_target_share=cfg.latest_policy_share
    )
    cd_preload = _resolve_gpu_preload(cfg, cd_window_bytes)
    n_train_cd = _effective_train_records(last_replay_shards, cfg.val_holdout_frac)
    cd_steps_per_epoch = max(1, (n_train_cd + cfg.batch_size - 1) // cfg.batch_size)
    exact_cooldown_steps = (
        int(cfg.cooldown_steps)
        if cfg.cooldown_steps > 0
        else (cfg.cooldown_epochs * cd_steps_per_epoch)
    )

    cooldown_ckpts: List[Path] = []
    cooldown_summaries: List[Dict[str, Any]] = []
    for b in range(max(1, cfg.cooldown_branches)):
        b_dir = run_dir / "cooldown" / f"branch_{b:02d}"
        b_ckpt = b_dir / "checkpoint_last.pt"
        if (
            cfg.resume
            and (state.get("cooldown_done") or b in state.get("completed_cooldown_branches", []))
            and b_ckpt.exists()
        ):
            print(f"\n[M4 Resume] Skipping completed Cooldown branch {b:02d}", flush=True)
            cooldown_ckpts.append(b_ckpt)
            saved_b = state.get("cooldown_branch_summaries", {}).get(str(b))
            if saved_b is None and (b_dir / "train_summary.json").exists():
                ts = json.loads((b_dir / "train_summary.json").read_text(encoding="utf-8"))
                saved_b = {
                    "branch": b,
                    "global_step": ts["global_step"],
                    "cooldown_steps": exact_cooldown_steps,
                    "swa_snapshots": ts["swa_snapshots"],
                    "export_source": ts.get("export_source", "tail_swa"),
                    "avg_samples_per_sec": ts["avg_samples_per_sec"],
                    "lr_end": ts["history"][-1]["lr_scale"],
                    "loss_end": ts["history"][-1]["train_loss"],
                    "holdout_val_metrics": ts.get("final_val_swa", {}),
                }
            if saved_b is not None:
                cooldown_summaries.append(saved_b)
            continue

        cd_cfg = TrainConfig(
            train_shards=tuple(str(p) for p in last_replay_shards),
            val_shards=(),
            val_holdout_frac=cfg.val_holdout_frac,
            out_dir=str(b_dir),
            backbone=cfg.backbone,
            hidden_dim=cfg.hidden_dim,
            ff_dim=cfg.ff_dim,
            num_blocks=cfg.num_blocks,
            has_film=True,
            has_head_act=True,
            epochs=cfg.cooldown_epochs,
            batch_size=cfg.batch_size,
            muon_lr=cfg.muon_lr,
            adamw_lr=cfg.adamw_lr,
            weight_decay=cfg.weight_decay,
            film_weight_decay=cfg.film_weight_decay,
            precision=cfg.precision,
            disable_swa=False,
            swa_start_frac=0.50,
            export_source="swa",
            export_dtypes=("fp16",),
            verify_exports=True,
            resume_from=str(last_stable_ckpt),
            cooldown_steps=exact_cooldown_steps,
            reset_swa=True,
            shard_policy_weights=cd_pol_weights,
            log_every=cfg.log_every,
            preload_to_gpu=cd_preload,
            seed=cfg.seed + 90_000 + b * 97,
            device=cfg.device,
        )
        print(
            f"\n[Cooldown branch {b:02d}] resume={last_stable_ckpt} "
            f"exact_cooldown_steps={exact_cooldown_steps} ({cfg.cooldown_epochs}ep x {cd_steps_per_epoch}spe) "
            f"swa_start_frac=0.50 reset_swa=True export=swa preload_gpu={cd_preload}",
            flush=True,
        )
        cd_sum = run_training(cd_cfg)
        cooldown_ckpts.append(b_ckpt)
        b_rec = {
            "branch": b,
            "global_step": cd_sum["global_step"],
            "cooldown_steps": exact_cooldown_steps,
            "swa_snapshots": cd_sum["swa_snapshots"],
            "export_source": cd_sum["export_source"],
            "avg_samples_per_sec": cd_sum["avg_samples_per_sec"],
            "lr_start": cd_sum["history"][0]["lr_scale"],
            "lr_end": cd_sum["history"][-1]["lr_scale"],
            "loss_end": cd_sum["history"][-1]["train_loss"],
            "holdout_val_metrics": cd_sum["final_val_swa"],
        }
        cooldown_summaries.append(b_rec)
        if b not in state["completed_cooldown_branches"]:
            state["completed_cooldown_branches"].append(b)
        state["cooldown_branch_summaries"][str(b)] = b_rec
        _save_state_atomic(state_path, state)

    state["cooldown_done"] = True
    _save_state_atomic(state_path, state)

    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    soup_pt = final_dir / "model_soup.pt"
    final_fp32 = final_dir / "model_v1_fp32.icxv"
    final_fp16 = final_dir / "model_v1_fp16.icxv"

    final_t0 = time.perf_counter()
    soup_payload = merge_checkpoint_soup(
        cooldown_ckpts,
        soup_pt,
        state_key="swa_state_dict",
    )
    model_cfg = CraftV1Config(**soup_payload["model_config"])
    soup_model = CraftV1Net(model_cfg).to("cpu")
    soup_model.load_state_dict(soup_payload["model_state_dict"])

    verify_reports: Dict[str, Dict[str, float]] = {}
    for dt, out_path in (("fp32", final_fp32), ("fp16", final_fp16)):
        export_icxv(
            soup_model,
            out_path,
            weight_dtype=dt,
            metadata={
                "source": "m4_swa_model_soup",
                "preset": cfg.preset,
                "rounds": cfg.rounds,
                "cooldown_branches": len(cooldown_ckpts),
            },
        )
        verify_reports[dt] = verify_against_pytorch(out_path, soup_model)
        print(
            f"[verify_icxv Soup {dt}] size={out_path.stat().st_size}B "
            f"exact_math_err={verify_reports[dt]['exact_math_err']:.2e} "
            f"pol_prob_err={verify_reports[dt]['policy_prob_max_err']:.2e} "
            f"u_err={verify_reports[dt]['u_max_err']:.2e} "
            f"fold_err={verify_reports[dt]['root_fold_max_err']:.2e} OK",
            flush=True,
        )

    final_val_pure, final_val_search = _run_val_ood_pair(
        bin_path,
        final_fp16,
        final_dir,
        pure_sims=cfg.val_pure_sims,
        search_sims=cfg.val_search_sims,
        threads=cfg.threads,
        tag="Final Soup",
    )
    final_wall = time.perf_counter() - final_t0
    print(
        _format_round_banner(
            "Final SWA Model Soup",
            actor_stats=None,
            reanalyze_stats=[],
            train_summary=None,
            val_pure=final_val_pure,
            val_search=final_val_search,
            round_wall_secs=final_wall,
        ),
        flush=True,
    )

    total_wall = time.perf_counter() - pipeline_t0
    summary: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "preset": cfg.preset,
        "total_wall_secs": total_wall,
        "config": asdict(cfg),
        "rounds": [
            state["round_metrics"][str(r)]
            for r in range(cfg.rounds)
            if str(r) in state["round_metrics"]
        ],
        "cooldown_branches": cooldown_summaries,
        "soup_checkpoint": str(soup_pt),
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
            "stage": "final_soup",
            "wall_secs": final_wall,
            "fp32_bytes": final_fp32.stat().st_size,
            "fp16_bytes": final_fp16.stat().st_size,
            "val_ood_pure": final_val_pure["overall"],
            "val_ood_search": final_val_search["overall"],
        },
    )
    state["final_done"] = True
    _save_state_atomic(state_path, state)
    print(f"\n=== M4 PIPELINE COMPLETE ({total_wall:.2f}s) -> {summary_path} ===", flush=True)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> M4Config:
    p = argparse.ArgumentParser(description="Automated M4 iterative training orchestrator.")
    p.add_argument("--preset", choices=tuple(PRESETS.keys()), default="smoke")
    p.add_argument("--run-dir", default="/tmp/icexiv_m4_run")
    p.add_argument(
        "--bin",
        dest="bin_path",
        default=str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl"),
    )
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--episodes-per-round", type=int, default=None)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--full-prob", type=float, default=None)
    p.add_argument("--full-sims", type=int, default=None)
    p.add_argument("--fast-sims", type=int, default=None)
    p.add_argument("--replay-window", type=int, default=None)
    p.add_argument("--reanalyze-rounds", type=int, default=None)
    p.add_argument("--reanalyze-sims", type=int, default=None)
    p.add_argument("--backbone", choices=("preln_silu", "preln_swiglu"), default="preln_silu")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--ff-dim", type=int, default=None)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--epochs-per-round", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--muon-lr", type=float, default=1.2e-2)
    p.add_argument("--adamw-lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--film-weight-decay", type=float, default=1e-2)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--preload-to-gpu", dest="preload_to_gpu", action="store_true", default=None)
    p.add_argument("--no-preload-to-gpu", dest="preload_to_gpu", action="store_false")
    p.add_argument("--cooldown-branches", type=int, default=None)
    p.add_argument("--cooldown-epochs", type=int, default=None)
    p.add_argument("--cooldown-steps", type=int, default=None)
    p.add_argument("--val-pure-sims", type=int, default=None)
    p.add_argument("--val-search-sims", type=int, default=None)
    p.add_argument("--val-holdout-frac", type=float, default=0.05)
    p.add_argument("--latest-policy-share", type=float, default=None)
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
        episodes_per_round=(
            pr.episodes_per_round if args.episodes_per_round is None else args.episodes_per_round
        ),
        threads=args.threads,
        full_prob=pr.full_prob if args.full_prob is None else args.full_prob,
        full_sims=pr.full_sims if args.full_sims is None else args.full_sims,
        fast_sims=pr.fast_sims if args.fast_sims is None else args.fast_sims,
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
        epochs_per_round=(
            pr.epochs_per_round if args.epochs_per_round is None else args.epochs_per_round
        ),
        batch_size=pr.batch_size if args.batch_size is None else args.batch_size,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
        film_weight_decay=args.film_weight_decay,
        log_every=args.log_every,
        preload_to_gpu=args.preload_to_gpu,
        cooldown_branches=(
            pr.cooldown_branches if args.cooldown_branches is None else args.cooldown_branches
        ),
        cooldown_epochs=(
            pr.cooldown_epochs if args.cooldown_epochs is None else args.cooldown_epochs
        ),
        cooldown_steps=pr.cooldown_steps if args.cooldown_steps is None else args.cooldown_steps,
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
