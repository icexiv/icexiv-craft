#!/usr/bin/env python3
"""Automated cross-language end-to-end verification for the icexiv-craft v1 pipeline.

Exercises the full Rust Actor <-> PyTorch CUDA GPU <-> ICXV abi=1 closed loop:
  Step A: Rust 24T `actor-v1 --cold-start` -> `.azshard` + `.aztraj` (38 actions, 128d features_v1)
          + Python `ShardReader` binary & semantic verification
  Step B: PyTorch CUDA (BF16+TF32, Muon+AdamW+WSD+SWA, PreLnSilu H=256/4B) training on Step A
          `.azshard` -> exports FP32 & FP16 `ICXV abi=1` checkpoints + `verify_icxv` parity check
  Step C: Rust 24T `actor-v1 --weights <fp16.icxv>` self-play + `--reanalyze-traj` verification
          + full 480-episode 8-bucket `val-ood-v1` (cold-start vs trained FP16 `.icxv`)

All temporary outputs are written strictly under `--work-dir` (default: `/tmp/m35_e2e_smoke`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.shard_format import (  # noqa: E402
    AZSHARD_FEATURE_DIM,
    AZSHARD_NUM_ACTIONS,
    decode_legal_mask,
    open_shard_mmap,
)
from training.train_loop import TrainConfig, run_training  # noqa: E402


def _clean_env() -> Dict[str, str]:
    env = os.environ.copy()
    for k in ("NIX_LDFLAGS", "NIX_CFLAGS_LINK", "NIX_CFLAGS_COMPILE", "PKG_CONFIG_PATH"):
        env.pop(k, None)
    return env


def _run_cmd(cmd: List[str], *, label: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr, flush=True)
        raise RuntimeError(f"[{label}] failed with exit code {proc.returncode}")
    return {"returncode": proc.returncode, "elapsed_secs": elapsed, "stdout": proc.stdout}


def _safe_clean_tmp_dir(path: Path) -> None:
    """Only allow wiping a dedicated subdirectory strictly inside `/tmp`."""
    resolved = path.resolve()
    tmp_root = Path("/tmp").resolve()
    if resolved == tmp_root or tmp_root not in resolved.parents:
        raise ValueError(
            f"refusing to clean non-/tmp work directory: {resolved} (must be strictly under {tmp_root})"
        )
    if resolved.exists():
        shutil.rmtree(resolved)


def verify_shard_python(path: Path, *, require_m1_actions: bool = False) -> Dict[str, Any]:
    """Read a Rust-generated `.azshard` in Python and validate binary + semantic invariants."""
    hdr, mm = open_shard_mmap(path, mode="r")
    assert hdr.feature_dim == AZSHARD_FEATURE_DIM == 128
    assert hdr.num_actions == AZSHARD_NUM_ACTIONS == 38
    assert hdr.num_records > 0, f"empty shard: {path}"
    recs = np.array(mm, copy=True)
    if isinstance(mm, np.memmap) and mm._mmap is not None:
        mm._mmap.close()

    feats = recs["features"]
    pol = recs["policy_target"]
    lmask = decode_legal_mask(recs["legal_mask"])
    full = recs["is_full_search"] > 0

    assert np.all(np.isfinite(feats)), "non-finite features in shard"
    assert np.all(np.isfinite(pol)), "non-finite policy_target in shard"
    assert np.all(lmask.any(axis=1)), "record with empty legal_mask"
    if full.any():
        pol_sums = pol[full].sum(axis=1)
        assert np.all(np.abs(pol_sums - 1.0) < 1e-3), (
            f"policy_target sum out of bounds: [{pol_sums.min()}, {pol_sums.max()}]"
        )
        illegal_mass = (pol[full] * (~lmask[full])).max()
        assert illegal_mass < 1e-5, f"illegal action mass {illegal_mass} in policy_target"

    # Verify M2 features_v1 invariants: Group 6 [70..80) and Group 7 [80..90) sum to 1.0
    g6_sum = feats[:, 70:80].sum(axis=1)
    g7_sum = feats[:, 80:90].sum(axis=1)
    assert np.all(np.abs(g6_sum - 1.0) < 1e-4), (
        f"Group 6 next-orb distribution does not sum to 1: [{g6_sum.min()}, {g6_sum.max()}]"
    )
    assert np.all(np.abs(g7_sum - 1.0) < 1e-4), (
        f"Group 7 marginal orb distribution does not sum to 1: [{g7_sum.min()}, {g7_sum.max()}]"
    )

    fa_legal = int(lmask[:, 35].sum())
    te_legal = int(lmask[:, 36].sum())
    mm_legal = int(lmask[:, 37].sum())
    if require_m1_actions:
        assert fa_legal > 0, "expected FinalAppraisal (action 35) legal in cold-start shard"
        assert mm_legal > 0, "expected MaterialMiracle (action 37) legal in cold-start shard"

    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "num_records": int(len(recs)),
        "full_search_records": int(full.sum()),
        "fast_search_records": int((~full).sum()),
        "final_appraisal_legal_recs": fa_legal,
        "trained_eye_legal_recs": te_legal,
        "material_miracle_legal_recs": mm_legal,
        "group11_nonzero_frac": float((feats[:, 109:121] > 0).any(axis=1).mean()),
    }


def verify_reanalyze_alignment(orig_shard: Path, rean_shard: Path) -> Dict[str, Any]:
    """Verify `--reanalyze-traj` preserved all true terminal targets while refreshing policy/v_mix."""
    _, mm0 = open_shard_mmap(orig_shard, mode="r")
    _, mm1 = open_shard_mmap(rean_shard, mode="r")
    a = np.array(mm0, copy=True)
    b = np.array(mm1, copy=True)
    for mm in (mm0, mm1):
        if isinstance(mm, np.memmap) and mm._mmap is not None:
            mm._mmap.close()

    assert len(a) == len(b), f"reanalyze record count mismatch: {len(a)} vs {len(b)}"
    assert np.all(b["is_full_search"] == 1), "reanalyzed records must all have is_full_search == 1"
    for field in ("z_mc", "steps_rem", "p_comp", "p_full", "q_ratio", "tiers_hit"):
        max_err = float(np.max(np.abs(a[field] - b[field])))
        assert max_err < 1e-6, f"reanalyze mutated terminal field {field} (max_err={max_err})"

    pol_l1 = float(np.mean(np.abs(a["policy_target"] - b["policy_target"]).sum(axis=1)))
    vmix_diff = float(np.mean(np.abs(a["v_mix"] - b["v_mix"])))
    assert pol_l1 > 1e-3, f"reanalyze policy_target did not update (mean L1={pol_l1})"
    return {
        "records": int(len(b)),
        "mean_policy_l1_shift": pol_l1,
        "mean_vmix_abs_shift": vmix_diff,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="icexiv-craft v1 cross-language E2E verification.")
    p.add_argument(
        "--bin",
        default=str(REPO_ROOT / "target" / "release" / "icexiv-craft-rl"),
        help="Path to compiled icexiv-craft-rl binary",
    )
    p.add_argument("--work-dir", default="/tmp/m35_e2e_smoke")
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--cold-episodes", type=int, default=128)
    p.add_argument("--post-episodes", type=int, default=64)
    p.add_argument("--full-sims", type=int, default=192)
    p.add_argument("--fast-sims", type=int, default=32)
    p.add_argument("--reanalyze-sims", type=int, default=64)
    p.add_argument("--val-sims", type=int, default=32)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=20261227)
    args = p.parse_args()

    bin_path = Path(args.bin)
    if not bin_path.exists():
        raise FileNotFoundError(
            f"binary not found: {bin_path} (build with `cargo build --release -p icexiv-craft-rl`)"
        )

    work_dir = Path(args.work_dir)
    _safe_clean_tmp_dir(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cold_shard = work_dir / "cold_selfplay.azshard"
    cold_traj = work_dir / "cold_selfplay.aztraj"
    train_dir = work_dir / "train_out"
    post_shard = work_dir / "icxv_selfplay.azshard"
    rean_shard = work_dir / "icxv_reanalyzed.azshard"
    val_cold_json = work_dir / "val_cold.json"
    val_icxv_json = work_dir / "val_icxv_fp16.json"

    # ── Step A: Cold-start 24T self-play (38 actions, 128d features_v1) ──
    step_a_cmd = [
        str(bin_path),
        "actor-v1",
        "--cold-start",
        "--episodes",
        str(args.cold_episodes),
        "--threads",
        str(args.threads),
        "--full-prob",
        "0.30",
        "--full-sims",
        str(args.full_sims),
        "--fast-sims",
        str(args.fast_sims),
        "--seed",
        str(args.seed),
        "--out-shard",
        str(cold_shard),
        "--save-traj",
        str(cold_traj),
        "--verify",
    ]
    step_a_res = _run_cmd(step_a_cmd, label="Step A: Cold-Start Actor")
    cold_shard_stats = verify_shard_python(cold_shard, require_m1_actions=True)
    print(f"[Python ShardReader] Step A shard OK: {json.dumps(cold_shard_stats)}", flush=True)

    # Cold-start val-ood-v1 baseline (480 episodes)
    val_cold_res = _run_cmd(
        [
            str(bin_path),
            "val-ood-v1",
            "--cold-start",
            "--sims",
            str(args.val_sims),
            "--threads",
            str(args.threads),
            "--out-json",
            str(val_cold_json),
        ],
        label="Baseline: Cold-Start val-ood-v1 (480 eps)",
    )
    val_cold = json.loads(val_cold_json.read_text(encoding="utf-8"))

    # ── Step B: PyTorch CUDA BF16+TF32 training + ICXV abi=1 FP32/FP16 export ──
    print("\n=== [Step B: PyTorch CUDA Training & ICXV Export] ===", flush=True)
    train_cfg = TrainConfig(
        train_shards=(str(cold_shard),),
        val_shards=(str(cold_shard),),
        out_dir=str(train_dir),
        backbone="preln_silu",
        hidden_dim=256,
        num_blocks=4,
        has_film=True,
        has_head_act=True,
        epochs=args.epochs,
        batch_size=args.batch_size,
        precision="bf16",
        export_dtypes=("fp32", "fp16"),
        verify_exports=True,
        preload_to_gpu=True,
        seed=args.seed,
        device="auto",
    )
    train_summary = run_training(train_cfg)

    fp32_src = Path(train_summary["exported_icxv"]["fp32"])
    fp16_src = Path(train_summary["exported_icxv"]["fp16"])
    fp32_dst = work_dir / "model_fp32.icxv"
    fp16_dst = work_dir / "model_fp16.icxv"
    shutil.copy2(fp32_src, fp32_dst)
    shutil.copy2(fp16_src, fp16_dst)

    first_loss = train_summary["history"][0]["train_loss"]
    last_loss = train_summary["history"][-1]["train_loss"]
    assert last_loss < first_loss, (
        f"training loss failed to decrease: {first_loss:.4f} -> {last_loss:.4f}"
    )
    print(
        f"[train_loop] {train_summary['gpu_name']} ({train_summary['precision']}) | "
        f"loss {first_loss:.4f} -> {last_loss:.4f} | "
        f"avg_sps={train_summary['avg_samples_per_sec']:.0f} | "
        f"peak_sps={train_summary['peak_epoch_samples_per_sec']:.0f} | "
        f"fp32={fp32_dst.stat().st_size}B fp16={fp16_dst.stat().st_size}B",
        flush=True,
    )

    # ── Step C: Rust 24T Actor + Reanalyze + 480-ep val-ood-v1 on exported FP16 .icxv ──
    step_c_sp = _run_cmd(
        [
            str(bin_path),
            "actor-v1",
            "--weights",
            str(fp16_dst),
            "--episodes",
            str(args.post_episodes),
            "--threads",
            str(args.threads),
            "--full-prob",
            "0.25",
            "--full-sims",
            str(args.full_sims),
            "--fast-sims",
            str(args.fast_sims),
            "--seed",
            str(args.seed + 1),
            "--out-shard",
            str(post_shard),
            "--verify",
        ],
        label="Step C1: ICXV FP16 24T Self-Play",
    )
    post_shard_stats = verify_shard_python(post_shard, require_m1_actions=False)

    step_c_rean = _run_cmd(
        [
            str(bin_path),
            "actor-v1",
            "--weights",
            str(fp16_dst),
            "--reanalyze-traj",
            str(cold_traj),
            "--reanalyze-sims",
            str(args.reanalyze_sims),
            "--threads",
            str(args.threads),
            "--seed",
            str(args.seed + 2),
            "--out-shard",
            str(rean_shard),
            "--verify",
        ],
        label="Step C2: ICXV FP16 24T Reanalyze-Traj",
    )
    rean_stats = verify_reanalyze_alignment(cold_shard, rean_shard)
    print(f"[Python Reanalyze Check] OK: {json.dumps(rean_stats)}", flush=True)

    val_icxv_res = _run_cmd(
        [
            str(bin_path),
            "val-ood-v1",
            "--weights",
            str(fp16_dst),
            "--sims",
            str(args.val_sims),
            "--threads",
            str(args.threads),
            "--out-json",
            str(val_icxv_json),
        ],
        label="Step C3: ICXV FP16 val-ood-v1 (480 eps)",
    )
    val_icxv = json.loads(val_icxv_json.read_text(encoding="utf-8"))

    summary = {
        "work_dir": str(work_dir),
        "step_a_cold_actor": {
            "elapsed_secs": step_a_res["elapsed_secs"],
            "shard": cold_shard_stats,
        },
        "step_b_gpu_train": {
            "gpu_name": train_summary["gpu_name"],
            "precision": train_summary["precision"],
            "backbone": train_summary["backbone"],
            "hidden_dim": train_summary["hidden_dim"],
            "num_blocks": train_summary["num_blocks"],
            "total_params": train_summary["total_params"],
            "n_train": train_summary["n_train"],
            "epochs": train_summary["epochs"],
            "global_step": train_summary["global_step"],
            "loss_start": first_loss,
            "loss_end": last_loss,
            "avg_samples_per_sec": train_summary["avg_samples_per_sec"],
            "peak_epoch_samples_per_sec": train_summary["peak_epoch_samples_per_sec"],
            "peak_vram_mib": train_summary["peak_vram_mib"],
            "fp32_bytes": fp32_dst.stat().st_size,
            "fp16_bytes": fp16_dst.stat().st_size,
            "verify_reports": train_summary["verify_reports"],
        },
        "step_c_icxv_fp16": {
            "selfplay_elapsed_secs": step_c_sp["elapsed_secs"],
            "selfplay_shard": post_shard_stats,
            "reanalyze_elapsed_secs": step_c_rean["elapsed_secs"],
            "reanalyze_check": rean_stats,
        },
        "val_ood_v1_cold_start": {
            "wall_secs": val_cold["wall_secs"],
            "sims_per_sec": val_cold["sims_per_sec"],
            "overall": val_cold["overall"],
        },
        "val_ood_v1_icxv_fp16": {
            "wall_secs": val_icxv["wall_secs"],
            "sims_per_sec": val_icxv["sims_per_sec"],
            "overall": val_icxv["overall"],
        },
    }
    summary_path = work_dir / "e2e_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL E2E CHECKS PASSED -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
