"""Unit tests for M4 pipeline orchestration, P0 SWA/EMA export, P1 window/LR/pruning, and P2 holdout."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.run_m4_pipeline import (
    AUTO_GPU_PRELOAD_MAX_BYTES,
    M4Config,
    PRESETS,
    _resolve_gpu_preload,
    build_execution_plan,
    compute_replay_window_shards,
    compute_shard_policy_weights,
    latest_reanalyze_round_for,
    parse_actor_stdout,
    parse_args,
    prune_expired_round_artifacts,
    run_m4_pipeline,
    select_reanalyze_source_rounds,
)
from training.shard_format import (
    AZSHARD_FEATURE_DIM,
    AZSHARD_NUM_ACTIONS,
    RECORD_DTYPE,
    encode_legal_mask,
    write_shard,
)
from training.train_loop import TrainConfig, run_training


def _make_synthetic_shard(path: Path, n: int, *, full_frac: float = 0.5, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    recs = np.zeros((n,), dtype=RECORD_DTYPE)
    recs["features"] = rng.normal(0.0, 0.5, size=(n, AZSHARD_FEATURE_DIM)).astype(np.float32)
    legal = np.ones((n, AZSHARD_NUM_ACTIONS), dtype=np.bool_)
    recs["legal_mask"] = encode_legal_mask(legal)
    raw_p = rng.uniform(0.1, 1.0, size=(n, AZSHARD_NUM_ACTIONS)).astype(np.float32)
    recs["policy_target"] = raw_p / raw_p.sum(axis=1, keepdims=True)
    recs["z_mc"] = rng.uniform(0.0, 1.0, size=(n,)).astype(np.float32)
    recs["v_mix"] = rng.uniform(0.0, 1.0, size=(n,)).astype(np.float32)
    recs["steps_rem"] = rng.uniform(1.0, 40.0, size=(n,)).astype(np.float32)
    recs["p_comp"] = (recs["z_mc"] > 0.3).astype(np.float32)
    recs["p_full"] = (recs["z_mc"] > 0.7).astype(np.float32)
    recs["q_ratio"] = recs["z_mc"]
    recs["tiers_hit"] = (recs["z_mc"][:, None] > np.array([[0.3, 0.6, 0.85]])).astype(np.float32)
    recs["sample_weight"] = np.ones((n,), dtype=np.float32)
    recs["is_full_search"] = (rng.uniform(0.0, 1.0, size=(n,)) < full_frac).astype(np.uint8)
    recs["is_full_search"][0] = 1
    write_shard(path, recs)
    return path


class TestM4Pipeline(unittest.TestCase):
    def test_presets_and_cli_overrides(self) -> None:
        for name in ("smoke", "medium", "full"):
            self.assertIn(name, PRESETS)
            cfg = parse_args(["--preset", name, "--run-dir", f"/tmp/test_m4_{name}"])
            self.assertEqual(cfg.preset, name)
            self.assertEqual(cfg.rounds, PRESETS[name].rounds)
            self.assertEqual(cfg.val_pure_sims, 0)
            self.assertEqual(cfg.cooldown_steps, 0)  # auto exact cooldown steps
            self.assertIsNone(cfg.preload_to_gpu)  # auto < 4 GiB
        self.assertEqual(PRESETS["full"].epochs_per_round, 5)

        custom = parse_args(
            [
                "--preset",
                "smoke",
                "--run-dir",
                "/tmp/test_m4_custom",
                "--rounds",
                "5",
                "--replay-window",
                "3",
                "--reanalyze-rounds",
                "2",
                "--no-preload-to-gpu",
                "--keep-all-shards",
                "--resume",
                "--dry-run",
            ]
        )
        self.assertEqual(custom.rounds, 5)
        self.assertEqual(custom.replay_window, 3)
        self.assertEqual(custom.reanalyze_rounds, 2)
        self.assertFalse(custom.preload_to_gpu)
        self.assertTrue(custom.keep_all_shards)
        self.assertTrue(custom.resume)
        self.assertTrue(custom.dry_run)

    def test_p1_1_window_retains_latest_reanalyze_and_balances_policy_share(self) -> None:
        run_dir = Path("/tmp/test_m4_window")
        # Round 0: no reanalyze sources, only r00
        self.assertEqual(select_reanalyze_source_rounds(0, reanalyze_rounds=1, replay_window=4), [])
        self.assertEqual(
            compute_replay_window_shards(run_dir, 0, replay_window=4, reanalyze_rounds=1),
            [run_dir / "rounds" / "r00" / "selfplay.azshard"],
        )

        # Round 5 with replay_window=4, reanalyze_rounds=1 -> window [2, 3, 4, 5]:
        # Every prior round MUST use its latest Reanalyze shard (NEVER reverting to stale selfplay!)
        self.assertEqual(latest_reanalyze_round_for(2, 5, reanalyze_rounds=1, replay_window=4), 3)
        self.assertEqual(latest_reanalyze_round_for(3, 5, reanalyze_rounds=1, replay_window=4), 4)
        self.assertEqual(latest_reanalyze_round_for(4, 5, reanalyze_rounds=1, replay_window=4), 5)
        win1 = compute_replay_window_shards(run_dir, 5, replay_window=4, reanalyze_rounds=1)
        self.assertEqual(
            win1,
            [
                run_dir / "rounds" / "r03" / "reanalyzed_from_r02.azshard",
                run_dir / "rounds" / "r04" / "reanalyzed_from_r03.azshard",
                run_dir / "rounds" / "r05" / "reanalyzed_from_r04.azshard",
                run_dir / "rounds" / "r05" / "selfplay.azshard",
            ],
        )

        # Round 5 with replay_window=4, reanalyze_rounds=2 -> picks max k <= 5 for each historical round!
        win2 = compute_replay_window_shards(run_dir, 5, replay_window=4, reanalyze_rounds=2)
        self.assertEqual(
            win2,
            [
                run_dir / "rounds" / "r04" / "reanalyzed_from_r02.azshard",
                run_dir / "rounds" / "r05" / "reanalyzed_from_r03.azshard",
                run_dir / "rounds" / "r05" / "reanalyzed_from_r04.azshard",
                run_dir / "rounds" / "r05" / "selfplay.azshard",
            ],
        )

        # Policy-gradient balancing with exponential recency decay (0.7 ** age):
        # 4 historical 100%-full Reanalyze shards (4000 each) +
        # 1 newest 25%-full selfplay shard (1000 full) -> exact target share 0.45 AND strict monotonicity!
        counts = [4000, 4000, 4000, 4000, 1000]
        weights = compute_shard_policy_weights(counts, latest_target_share=0.45, hist_decay=0.7)
        self.assertEqual(len(weights), 5)
        self.assertAlmostEqual(weights[-1], 1.0, places=6)
        for i in range(3):
            self.assertLess(weights[i], weights[i + 1])
            self.assertAlmostEqual(weights[i] / weights[i + 1], 0.7, places=5)
        weighted_latest = counts[-1] * weights[-1]
        weighted_total = sum(c * w for c, w in zip(counts, weights))
        self.assertAlmostEqual(weighted_latest / weighted_total, 0.45, places=6)

        # If latest shard already has >= target share, 2-shard weights stay (1.0, 1.0),
        # while multi-historical shards still apply recency decay (0.7, 1.0, 1.0)
        self.assertEqual(compute_shard_policy_weights([500, 1000], latest_target_share=0.45), (1.0, 1.0))
        w_no_scale = compute_shard_policy_weights([200, 200, 2000], latest_target_share=0.45, hist_decay=0.7)
        self.assertAlmostEqual(w_no_scale[0], 0.7, places=6)
        self.assertAlmostEqual(w_no_scale[1], 1.0, places=6)
        self.assertAlmostEqual(w_no_scale[2], 1.0, places=6)

    def test_p0_stable_exports_online_ema_and_cooldown_exports_tail_swa(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m4_p0_test_") as td:
            root = Path(td)
            s0 = _make_synthetic_shard(root / "s0.azshard", 160, full_frac=0.5, seed=1)
            s1 = _make_synthetic_shard(root / "s1.azshard", 160, full_frac=0.5, seed=2)

            # Stable Round 0: SWA disabled, export strictly online_ema, disjoint 5% val holdout
            r0 = run_training(
                TrainConfig(
                    train_shards=(str(s0),),
                    val_shards=(),
                    val_holdout_frac=0.05,
                    out_dir=str(root / "r0"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=4,
                    batch_size=32,
                    precision="fp32",
                    disable_swa=True,
                    export_source="ema",
                    export_dtypes=("fp32",),
                    verify_exports=True,
                    warmup_steps=2,
                    wsd_total_steps=200,
                    stable_frac=0.99,
                    device="cpu",
                    seed=10,
                )
            )
            self.assertEqual(r0["swa_snapshots"], 0)
            self.assertEqual(r0["export_source"], "online_ema")
            self.assertEqual(r0["n_train"] + r0["n_val"], 160)
            self.assertGreater(r0["n_val"], 0)

            # Stable Round 1: resumed with SWA disabled -> still 0 SWA snapshots, online_ema export
            r1 = run_training(
                TrainConfig(
                    train_shards=(str(s0), str(s1)),
                    val_shards=(),
                    val_holdout_frac=0.05,
                    out_dir=str(root / "r1"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=3,
                    batch_size=64,
                    precision="fp32",
                    disable_swa=True,
                    export_source="ema",
                    export_dtypes=("fp32",),
                    verify_exports=True,
                    resume_from=r0["checkpoint_path"],
                    warmup_steps=0,
                    wsd_total_steps=400,
                    stable_frac=0.99,
                    shard_policy_weights=(0.25, 1.0),
                    device="cpu",
                    seed=11,
                )
            )
            self.assertEqual(r1["swa_snapshots"], 0)
            self.assertEqual(r1["export_source"], "online_ema")

            # Cooldown: reset_swa=True, swa_start_frac=0.50 over 4 epochs -> rel_epoch_frac in
            # [0.25, 0.50, 0.75, 1.00] skips high-LR epoch 1 and averages trailing 3 epochs!
            cd_spe = (r1["n_train"] + 64 - 1) // 64
            exact_cd_steps = 4 * cd_spe
            cd = run_training(
                TrainConfig(
                    train_shards=(str(s0), str(s1)),
                    val_shards=(),
                    val_holdout_frac=0.05,
                    out_dir=str(root / "cd"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=4,
                    batch_size=64,
                    precision="fp32",
                    disable_swa=False,
                    swa_start_frac=0.50,
                    export_source="swa",
                    export_dtypes=("fp32",),
                    verify_exports=True,
                    resume_from=r1["checkpoint_path"],
                    cooldown_steps=exact_cd_steps,
                    reset_swa=True,
                    device="cpu",
                    seed=12,
                )
            )
            self.assertEqual(cd["swa_snapshots"], 3)
            self.assertEqual(cd["export_source"], "tail_swa_3")
            ckpt_cd = torch.load(cd["checkpoint_path"], map_location="cpu", weights_only=False)
            self.assertEqual(ckpt_cd["swa_state_dict"]["num_averaged"], 3)

    def test_p1_2_explicit_warmup_stable_peak_lr_and_exact_cooldown_curve(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m4_p1_2_test_") as td:
            root = Path(td)
            s0 = _make_synthetic_shard(root / "s0.azshard", 128, full_frac=0.5, seed=7)

            # Round 0: 4 epochs x 2 steps/ep = 8 steps, explicit warmup_steps = 2
            # -> reaches peak lr_scale == 1.0 by end of epoch 1 and stays 1.0 through epoch 4!
            r0 = run_training(
                TrainConfig(
                    train_shards=(str(s0),),
                    out_dir=str(root / "r0"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=4,
                    batch_size=64,
                    precision="fp32",
                    disable_swa=True,
                    export_source="ema",
                    export_dtypes=(),
                    verify_exports=False,
                    warmup_steps=2,
                    wsd_total_steps=200,
                    stable_frac=0.99,
                    device="cpu",
                    seed=1,
                )
            )
            r0_lrs = [row["lr_scale"] for row in r0["history"]]
            for lr in r0_lrs:
                self.assertAlmostEqual(lr, 1.0, places=6)

            # Round 1 resumed Stable: exact lr_scale == 1.0 across all epochs
            r1 = run_training(
                TrainConfig(
                    train_shards=(str(s0),),
                    out_dir=str(root / "r1"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=3,
                    batch_size=64,
                    precision="fp32",
                    disable_swa=True,
                    export_source="ema",
                    export_dtypes=(),
                    verify_exports=False,
                    resume_from=r0["checkpoint_path"],
                    warmup_steps=0,
                    wsd_total_steps=400,
                    stable_frac=0.99,
                    device="cpu",
                    seed=2,
                )
            )
            for row in r1["history"]:
                self.assertAlmostEqual(row["lr_scale"], 1.0, places=6)

            # Cooldown: 4 epochs x 2 steps/ep = exact 8 cooldown_steps
            # Linear decay from 1.0 -> 0.02 across all 4 epochs (strictly monotone, ends at 0.02!)
            cd = run_training(
                TrainConfig(
                    train_shards=(str(s0),),
                    out_dir=str(root / "cd"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=4,
                    batch_size=64,
                    precision="fp32",
                    disable_swa=False,
                    swa_start_frac=0.50,
                    export_source="swa",
                    export_dtypes=(),
                    verify_exports=False,
                    resume_from=r1["checkpoint_path"],
                    cooldown_steps=8,
                    reset_swa=True,
                    device="cpu",
                    seed=3,
                )
            )
            cd_lrs = [row["lr_scale"] for row in cd["history"]]
            # After ep 1 (2/8): 1.0 - 0.98*0.25 = 0.755; ep 2: 0.51; ep 3: 0.265; ep 4: 0.02
            expected = [0.755, 0.51, 0.265, 0.02]
            for got, exp in zip(cd_lrs, expected):
                self.assertAlmostEqual(got, exp, places=5)

    def test_p1_3_safe_pruning_and_auto_gpu_preload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m4_prune_test_") as td:
            run_dir = Path(td)
            # Populate rounds r00..r03 (total_rounds=5, replay_window=2, reanalyze_rounds=1)
            for r in range(4):
                rd = run_dir / "rounds" / f"r{r:02d}"
                (rd / "train").mkdir(parents=True, exist_ok=True)
                (rd / "selfplay.azshard").write_bytes(b"S" * 1024)
                (rd / "selfplay.aztraj").write_bytes(b"T" * 2048)
                (rd / "train" / "checkpoint_last.pt").write_bytes(b"C" * 512)
                (rd / "train" / "model_v1_fp16.icxv").write_bytes(b"I" * 512)
                (rd / "val_ood_search.json").write_text("{}", encoding="utf-8")
                if r >= 1:
                    (rd / f"reanalyzed_from_r{r - 1:02d}.azshard").write_bytes(b"R" * 1024)

            res = prune_expired_round_artifacts(
                run_dir,
                completed_round=3,
                total_rounds=5,
                replay_window=2,
                reanalyze_rounds=1,
            )
            self.assertGreater(res["freed_bytes"], 0)

            # Expired shards & trajs must be deleted
            for gone in [
                run_dir / "rounds" / "r00" / "selfplay.azshard",
                run_dir / "rounds" / "r00" / "selfplay.aztraj",
                run_dir / "rounds" / "r01" / "selfplay.azshard",
                run_dir / "rounds" / "r01" / "selfplay.aztraj",
                run_dir / "rounds" / "r01" / "reanalyzed_from_r00.azshard",
                run_dir / "rounds" / "r02" / "selfplay.azshard",
                run_dir / "rounds" / "r02" / "selfplay.aztraj",
                run_dir / "rounds" / "r02" / "reanalyzed_from_r01.azshard",
            ]:
                self.assertFalse(gone.exists(), f"expected expired artifact to be pruned: {gone}")

            # Active window (r03/reanalyzed_from_r02 + r03/selfplay) + r03 traj for r04 Reanalyze MUST remain!
            for kept in [
                run_dir / "rounds" / "r03" / "reanalyzed_from_r02.azshard",
                run_dir / "rounds" / "r03" / "selfplay.azshard",
                run_dir / "rounds" / "r03" / "selfplay.aztraj",
            ]:
                self.assertTrue(kept.exists(), f"active artifact was wrongly pruned: {kept}")

            # Checkpoints, ICXV weights, and val JSONs MUST NEVER be pruned
            for r in range(4):
                rd = run_dir / "rounds" / f"r{r:02d}"
                self.assertTrue((rd / "train" / "checkpoint_last.pt").exists())
                self.assertTrue((rd / "train" / "model_v1_fp16.icxv").exists())
                self.assertTrue((rd / "val_ood_search.json").exists())

        # Auto GPU preload threshold (< 4 GiB) + explicit overrides
        cfg_auto = M4Config(preload_to_gpu=None)
        self.assertTrue(_resolve_gpu_preload(cfg_auto, AUTO_GPU_PRELOAD_MAX_BYTES - 1))
        self.assertFalse(_resolve_gpu_preload(cfg_auto, AUTO_GPU_PRELOAD_MAX_BYTES))
        self.assertTrue(_resolve_gpu_preload(M4Config(preload_to_gpu=True), 10 * 1024**3))
        self.assertFalse(_resolve_gpu_preload(M4Config(preload_to_gpu=False), 1024))

    def test_dry_run_plan_and_forbidden_run_dir_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m4_dry_test_") as td:
            cfg = M4Config(
                run_dir=td,
                preset="smoke",
                rounds=4,
                replay_window=3,
                reanalyze_rounds=1,
                dry_run=True,
            )
            plan = run_m4_pipeline(cfg)
            self.assertEqual(len(plan["rounds"]), 4)
            self.assertEqual(plan["rounds"][0]["mode"], "cold_start")
            self.assertEqual(plan["rounds"][0]["export_source"], "ema")
            self.assertTrue(plan["rounds"][0]["disable_swa"])
            self.assertEqual(plan["cooldown_export_source"], "swa")
            self.assertEqual(plan["cooldown_swa_start_frac"], 0.50)
            # Round 3 window [1, 2, 3] must use r02/reanalyzed_from_r01 + r03/reanalyzed_from_r02 + r03/selfplay
            self.assertEqual(
                [Path(p).parent.name + "/" + Path(p).name for p in plan["rounds"][3]["replay_window_shards"]],
                ["r02/reanalyzed_from_r01.azshard", "r03/reanalyzed_from_r02.azshard", "r03/selfplay.azshard"],
            )

        with self.assertRaises(ValueError):
            build_execution_plan(M4Config(run_dir=str(Path.cwd() / "bad_m4_dir")))
        with self.assertRaises(ValueError):
            build_execution_plan(M4Config(run_dir=str(Path.home() / ".config" / "bad_m4_dir")))

    def test_parse_actor_stdout(self) -> None:
        sample = (
            "actor-v1 oracle: ICXV abi=1\n"
            "actor-v1 done -> /tmp/x.azshard (1440032 bytes, 2000 records: full=479, fast=1521) "
            "| eps=64 | sims=140640 | wall=0.76s | 185718 sims/s | 2641.0 rec/s "
            "| comp=54.69% full=32.81% util=0.3392 steps=31.25\n"
        )
        parsed = parse_actor_stdout(sample)
        self.assertEqual(parsed["records"], 2000)
        self.assertEqual(parsed["sims"], 140640)
        self.assertAlmostEqual(parsed["sims_per_sec"], 185718.0, places=1)
        self.assertAlmostEqual(parsed["full_goal_rate"], 0.3281, places=4)

    def test_p2_disk_preflight_after_final_done_and_credits_existing_bytes(self) -> None:
        import json
        from collections import namedtuple
        from unittest import mock
        from training.run_m4_pipeline import check_disk_space, estimate_peak_disk_bytes

        DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])

        with tempfile.TemporaryDirectory(prefix="m4_disk_p2_") as td:
            run_dir = Path(td)
            fake_bin = run_dir / "fake_bin"
            fake_bin.write_bytes(b"bin")
            # 1. Completed resume must short-circuit BEFORE check_disk_space even with 0 free bytes
            (run_dir / "pipeline_state.json").write_text(
                json.dumps({"final_done": True}), encoding="utf-8"
            )
            expected_summary = {"preset": "smoke", "status": "already_done"}
            (run_dir / "pipeline_summary.json").write_text(
                json.dumps(expected_summary), encoding="utf-8"
            )
            cfg = M4Config(
                run_dir=str(run_dir),
                bin_path=str(fake_bin),
                preset="smoke",
                resume=True,
            )
            with mock.patch(
                "training.run_m4_pipeline.shutil.disk_usage",
                return_value=DiskUsage(total=100, used=100, free=0),
            ):
                got = run_m4_pipeline(cfg)
            self.assertEqual(got, expected_summary)

            # 2. Only run_dir/{rounds,cooldown,final} bytes are credited, and ONLY when resume=True
            est = estimate_peak_disk_bytes(cfg)
            unrelated = run_dir / "unrelated.bin"
            unrelated.write_bytes(b"U" * (5 * 1024 * 1024))
            rounds_dir = run_dir / "rounds" / "r00"
            rounds_dir.mkdir(parents=True, exist_ok=True)
            pipeline_blob = rounds_dir / "selfplay.azshard"
            pipeline_blob.write_bytes(b"X" * (2 * 1024 * 1024))
            credited_total = pipeline_blob.stat().st_size
            net_needed_resume = max(0, est - credited_total)

            # With resume=True: credits rounds/r00/selfplay.azshard, ignores unrelated.bin
            with mock.patch(
                "training.run_m4_pipeline.shutil.disk_usage",
                return_value=DiskUsage(total=est * 2, used=est, free=net_needed_resume),
            ):
                free_b, needed_b = check_disk_space(run_dir, cfg)
                self.assertEqual(free_b, net_needed_resume)
                self.assertEqual(needed_b, net_needed_resume)

            with mock.patch(
                "training.run_m4_pipeline.shutil.disk_usage",
                return_value=DiskUsage(total=est * 2, used=est, free=max(0, net_needed_resume - 1)),
            ):
                if net_needed_resume > 0:
                    with self.assertRaises(RuntimeError):
                        check_disk_space(run_dir, cfg)

            # With resume=False: does NOT credit any existing bytes (net_needed == est)
            cfg_fresh = M4Config(
                run_dir=str(run_dir),
                bin_path=str(fake_bin),
                preset="smoke",
                resume=False,
            )
            with mock.patch(
                "training.run_m4_pipeline.shutil.disk_usage",
                return_value=DiskUsage(total=est * 2, used=est, free=net_needed_resume),
            ):
                with self.assertRaises(RuntimeError):
                    check_disk_space(run_dir, cfg_fresh)
            with mock.patch(
                "training.run_m4_pipeline.shutil.disk_usage",
                return_value=DiskUsage(total=est * 2, used=est, free=est),
            ):
                _, needed_fresh = check_disk_space(run_dir, cfg_fresh)
                self.assertEqual(needed_fresh, est)


if __name__ == "__main__":
    unittest.main()
