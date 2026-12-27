#!/usr/bin/env python3
"""Automated iterative M4 training orchestrator for icexiv-craft v1.

Chains the complete zero-leakage closed loop end-to-end with resumable state:
  - Round 0 (Cold Start):
      24T Rust `actor-v1 --cold-start` (Playout Cap 25% full / 75% fast)
      -> PyTorch CUDA Muon+AdamW WSD training -> FP16 ICXV export
      -> 480-ep 8-bucket `val-ood-v1` (Pure-RL + Search)
  - Round 1..N-1 (Iterative Self-Play + Sliding Replay Window + Reanalyze):
      24T Rust `actor-v1 --weights <prev_fp16.icxv>`
      + 24T `--reanalyze-traj` on the latest 1-2 rounds of `.aztraj`
      + Sliding replay window (latest K rounds, replacing stale shards with fresh Reanalyze)
      -> PyTorch CUDA Muon+AdamW WSD continuation -> FP16 ICXV export
      -> 480-ep 8-bucket `val-ood-v1` (Pure-RL + Search)
  - Final Stage (WSD Cooldown + Tail SWA Model Soup + Verified ICXV Export):
      Multiple WSD linear cooldown branches (`--cooldown-steps`, `--reset-swa`)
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
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.export_icxv import export_icxv  # noqa: E402
from training.model import CraftV1Config, CraftV1Net  # noqa: E402
from training.optim import merge_checkpoint_soup  # noqa: E402
from training.shard_format import open_shard_mmap  # noqa: E402
from training.train_loop import TrainConfig, run_training  # noqa: E402
from training.verify_icxv import verify_against_pytorch  # noqa: E402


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
    cooldown_steps: int
    val_pure_sims: int
    val_search_sims: int
    preload_to_gpu: bool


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
        cooldown_epochs=3,
        cooldown_steps=24,
        val_pure_sims=1,
        val_search_sims=32,
        preload_to_gpu=True,
    ),
    "medium": M4Preset(
        name="medium",
        rounds=8,
        episodes_per_round=2048,
        full_prob=0.25,
        full_sims=256,
        fast_sims=48,
        replay_window=4,
        reanalyze_rounds=2,
        reanalyze_sims=96,
        epochs_per_round=10,
        batch_size=2048,
        cooldown_branches=3,
        cooldown_epochs=6,
        cooldown_steps=400,
        val_pure_sims=1,
        val_search_sims=64,
        preload_to_gpu=True,
    ),
    "full": M4Preset(
        name="full",
        rounds=24,
        episodes_per_round=8192,
        full_prob=0.25,
        full_sims=384,
        fast_sims=48,
        replay_window=6,
        reanalyze_rounds=2,
        reanalyze_sims=128,
        epochs_per_round=10,
        batch_size=2048,
        cooldown_branches=4,
        cooldown_epochs=8,
        cooldown_steps=1200,
        val_pure_sims=1,
        val_search_sims=64,
        preload_to_gpu=False,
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
    preload_to_gpu: bool = True
    cooldown_branches: int = 2
    cooldown_epochs: int = 3
    cooldown_steps: int = 24
    val_pure_sims: int = 1
    val_search_sims: int = 32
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


def compute_replay_window_shards(
    run_dir: Path,
    current_round: int,
    *,
    replay_window: int,
    reanalyzed_map: Dict[int, Path],
) -> List[Path]:
    """Select the sliding replay window of `.azshard` files for `current_round`.

    Keeps the most recent `replay_window` rounds (`[max(0, r - K + 1) .. r]`), preferring
    freshly reanalyzed shards (`reanalyzed_map[k]`) over stale original shards for any
    prior round `k < current_round` that was reanalyzed in this round.
    """
    k_win = max(1, int(replay_window))
    start_r = max(0, current_round - k_win + 1)
    shards: List[Path] = []
    for k in range(start_r, current_round + 1):
        if k < current_round and k in reanalyzed_map:
            shards.append(reanalyzed_map[k])
        else:
            shards.append(run_dir / "rounds" / f"r{k:02d}" / "selfplay.azshard")
    return shards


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
        return data
    return {
        "completed_rounds": [],
        "round_metrics": {},
        "completed_cooldown_branches": [],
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


def _count_shard_records(paths: Sequence[Path]) -> int:
    total = 0
    for p in paths:
        hdr, mm = open_shard_mmap(p, mode="r")
        total += int(hdr.num_records)
        if hasattr(mm, "_mmap") and mm._mmap is not None:
            mm._mmap.close()
    return total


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
        parts.append(f"  Reanalyze   : {len(reanalyze_stats)} shard(s), {tot_recs} recs, avg {mean_sps:.0f} sims/s")
    if train_summary:
        h0 = train_summary["history"][0]
        h1 = train_summary["history"][-1]
        v_swa = train_summary.get("final_val_swa") or {}
        parts.append(
            f"  GPU Train   : {train_summary['gpu_name']} ({train_summary['precision']}) | "
            f"avg={train_summary['avg_samples_per_sec']:.0f} peak={train_summary['peak_epoch_samples_per_sec']:.0f} sps | "
            f"loss {h0['train_loss']:.4f}->{h1['train_loss']:.4f} | "
            f"val_kl={v_swa.get('val_policy_kl', h1.get('val_policy_kl', 0.0)):.4f} "
            f"val_ece={v_swa.get('val_value_ece', h1.get('val_value_ece', 0.0)):.4f}"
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
        rean_map = {k: r_dir / f"reanalyzed_from_r{k:02d}.azshard" for k in rean_srcs}
        win_shards = compute_replay_window_shards(
            run_dir, r, replay_window=cfg.replay_window, reanalyzed_map=rean_map
        )
        plan_rounds.append(
            {
                "round": r,
                "mode": "cold_start" if r == 0 else "self_play_icxv",
                "selfplay_shard": str(r_dir / "selfplay.azshard"),
                "selfplay_traj": str(r_dir / "selfplay.aztraj"),
                "reanalyze_sources": rean_srcs,
                "reanalyzed_shards": [str(p) for p in rean_map.values()],
                "replay_window_shards": [str(p) for p in win_shards],
                "train_out_dir": str(r_dir / "train"),
                "exported_fp16_icxv": str(r_dir / "train" / "model_v1_fp16.icxv"),
                "checkpoint": str(r_dir / "train" / "checkpoint_last.pt"),
            }
        )
    cooldown_dirs = [str(run_dir / "cooldown" / f"branch_{b:02d}") for b in range(cfg.cooldown_branches)]
    return {
        "run_dir": str(run_dir),
        "preset": cfg.preset,
        "config": asdict(cfg),
        "rounds": plan_rounds,
        "cooldown_branches": cooldown_dirs,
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

    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "pipeline_state.json"
    metrics_jsonl = run_dir / "pipeline_metrics.jsonl"
    state = _load_state(state_path) if cfg.resume else {
        "completed_rounds": [],
        "round_metrics": {},
        "completed_cooldown_branches": [],
        "cooldown_done": False,
        "final_done": False,
    }
    summary_path = run_dir / "pipeline_summary.json"
    if cfg.resume and state.get("final_done") and summary_path.exists():
        print(f"[M4 Resume] Pipeline already complete -> {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    if not cfg.resume and metrics_jsonl.exists():
        metrics_jsonl.unlink()

    pipeline_t0 = time.perf_counter()

    # Large WSD stable horizon across all iterative rounds (5% warmup, 95% stable -> no premature decay)
    est_records_per_round = max(cfg.episodes_per_round * 32, cfg.batch_size)
    est_steps_per_round = max(
        1,
        ((est_records_per_round * cfg.replay_window) // max(1, cfg.batch_size))
        * cfg.epochs_per_round,
    )
    wsd_stable_total_steps = max(200, est_steps_per_round * max(1, cfg.rounds) * 2)

    last_replay_shards: List[Path] = []
    last_stable_ckpt: Optional[Path] = None
    last_fp16_icxv: Optional[Path] = None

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
        rean_map = {k: r_dir / f"reanalyzed_from_r{k:02d}.azshard" for k in rean_srcs}
        replay_shards = compute_replay_window_shards(
            run_dir, r, replay_window=cfg.replay_window, reanalyzed_map=rean_map
        )

        if (
            cfg.resume
            and r in state["completed_rounds"]
            and round_ckpt.exists()
            and round_fp16.exists()
            and all(p.exists() for p in replay_shards)
        ):
            print(f"\n[M4 Resume] Skipping completed Round {r:02d} ({round_fp16})", flush=True)
            last_replay_shards = replay_shards
            last_stable_ckpt = round_ckpt
            last_fp16_icxv = round_fp16
            continue

        round_t0 = time.perf_counter()
        r_dir.mkdir(parents=True, exist_ok=True)

        # 1. Self-play (Cold-start on Round 0, latest FP16 ICXV on Round >= 1)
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

        # 2. Trajectory Reanalyze on recent prior rounds (Round >= 1)
        reanalyze_stats: List[Dict[str, Any]] = []
        if r > 0 and rean_srcs:
            assert last_fp16_icxv is not None
            for k in rean_srcs:
                src_traj = run_dir / "rounds" / f"r{k:02d}" / "selfplay.aztraj"
                dst_shard = rean_map[k]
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

        # 3. GPU Training (Muon + AdamW + WSD stable plateau) over sliding replay window
        train_cfg = TrainConfig(
            train_shards=tuple(str(p) for p in replay_shards),
            val_shards=(str(sp_shard),),
            out_dir=str(train_dir),
            backbone=cfg.backbone,
            hidden_dim=cfg.hidden_dim,
            ff_dim=cfg.ff_dim,
            num_blocks=cfg.num_blocks,
            has_film=True,
            has_head_act=True,
            epochs=cfg.epochs_per_round,
            batch_size=cfg.batch_size,
            muon_lr=cfg.muon_lr,
            adamw_lr=cfg.adamw_lr,
            weight_decay=cfg.weight_decay,
            film_weight_decay=cfg.film_weight_decay,
            precision=cfg.precision,
            export_dtypes=("fp16",),
            verify_exports=True,
            resume_from=str(last_stable_ckpt) if last_stable_ckpt is not None else None,
            cooldown_steps=0,
            reset_swa=False,
            wsd_total_steps=wsd_stable_total_steps,
            stable_frac=0.95,
            log_every=cfg.log_every,
            preload_to_gpu=cfg.preload_to_gpu,
            seed=cfg.seed + r * 131,
            device=cfg.device,
        )
        print(
            f"\n[Round {r:02d} GPU Train] shards={[p.name for p in replay_shards]} "
            f"(records={_count_shard_records(replay_shards)}, resume={train_cfg.resume_from is not None})",
            flush=True,
        )
        train_summary = run_training(train_cfg)

        # 4. 480-episode 8-bucket val-ood-v1 evaluation (Pure-RL + Search)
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
            "actor": actor_stats,
            "reanalyze": reanalyze_stats,
            "train": {
                "global_step": train_summary["global_step"],
                "n_train": train_summary["n_train"],
                "avg_samples_per_sec": train_summary["avg_samples_per_sec"],
                "peak_epoch_samples_per_sec": train_summary["peak_epoch_samples_per_sec"],
                "train_wall_secs": train_summary["train_wall_secs"],
                "val_wall_secs": train_summary["val_wall_secs"],
                "peak_vram_mib": train_summary["peak_vram_mib"],
                "loss_start": train_summary["history"][0]["train_loss"],
                "loss_end": train_summary["history"][-1]["train_loss"],
                "final_val_swa": train_summary["final_val_swa"],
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

        last_replay_shards = replay_shards
        last_stable_ckpt = round_ckpt
        last_fp16_icxv = round_fp16

    assert last_stable_ckpt is not None and last_replay_shards

    # ── Final Stage: Multi-branch WSD Cooldown + Tail SWA Model Soup ──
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
            continue

        cd_cfg = TrainConfig(
            train_shards=tuple(str(p) for p in last_replay_shards),
            val_shards=(str(last_replay_shards[-1]),),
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
            export_dtypes=("fp16",),
            verify_exports=True,
            resume_from=str(last_stable_ckpt),
            cooldown_steps=max(1, cfg.cooldown_steps),
            reset_swa=True,
            log_every=cfg.log_every,
            preload_to_gpu=cfg.preload_to_gpu,
            seed=cfg.seed + 90_000 + b * 97,
            device=cfg.device,
        )
        print(
            f"\n[Cooldown branch {b:02d}] resume={last_stable_ckpt} "
            f"cooldown_steps={cd_cfg.cooldown_steps} reset_swa=True",
            flush=True,
        )
        cd_sum = run_training(cd_cfg)
        cooldown_ckpts.append(b_ckpt)
        if b not in state["completed_cooldown_branches"]:
            state["completed_cooldown_branches"].append(b)
        _save_state_atomic(state_path, state)
        cooldown_summaries.append(
            {
                "branch": b,
                "global_step": cd_sum["global_step"],
                "swa_snapshots": cd_sum["swa_snapshots"],
                "avg_samples_per_sec": cd_sum["avg_samples_per_sec"],
                "loss_end": cd_sum["history"][-1]["train_loss"],
                "final_val_swa": cd_sum["final_val_swa"],
            }
        )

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
        "rounds": [state["round_metrics"][str(r)] for r in range(cfg.rounds) if str(r) in state["round_metrics"]],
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
    summary_path = run_dir / "pipeline_summary.json"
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
    p.add_argument("--bin", dest="bin_path", default=str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl"))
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
        preload_to_gpu=pr.preload_to_gpu if args.preload_to_gpu is None else args.preload_to_gpu,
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
