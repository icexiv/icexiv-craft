"""Unit tests for M4 pipeline orchestration, replay window, safety guards, and train_loop metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from training.run_m4_pipeline import (
    M4Config,
    PRESETS,
    build_execution_plan,
    compute_replay_window_shards,
    parse_actor_stdout,
    parse_args,
    run_m4_pipeline,
    select_reanalyze_source_rounds,
)


class TestM4Pipeline(unittest.TestCase):
    def test_presets_and_cli_overrides(self) -> None:
        for name in ("smoke", "medium", "full"):
            self.assertIn(name, PRESETS)
            cfg = parse_args(["--preset", name, "--run-dir", f"/tmp/test_m4_{name}"])
            self.assertEqual(cfg.preset, name)
            self.assertEqual(cfg.rounds, PRESETS[name].rounds)
            self.assertEqual(cfg.val_pure_sims, 1)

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
                "--resume",
                "--dry-run",
            ]
        )
        self.assertEqual(custom.rounds, 5)
        self.assertEqual(custom.replay_window, 3)
        self.assertEqual(custom.reanalyze_rounds, 2)
        self.assertTrue(custom.resume)
        self.assertTrue(custom.dry_run)

    def test_replay_window_and_reanalyze_selection(self) -> None:
        run_dir = Path("/tmp/test_m4_window")
        # Round 0: no reanalyze sources, only r00
        self.assertEqual(select_reanalyze_source_rounds(0, reanalyze_rounds=2, replay_window=4), [])
        self.assertEqual(
            compute_replay_window_shards(run_dir, 0, replay_window=4, reanalyzed_map={}),
            [run_dir / "rounds" / "r00" / "selfplay.azshard"],
        )

        # Round 5, replay_window=4 -> rounds [2, 3, 4, 5], reanalyze_rounds=2 -> [3, 4]
        srcs = select_reanalyze_source_rounds(5, reanalyze_rounds=2, replay_window=4)
        self.assertEqual(srcs, [3, 4])
        rean_map = {k: run_dir / "rounds" / "r05" / f"reanalyzed_from_r{k:02d}.azshard" for k in srcs}
        win = compute_replay_window_shards(run_dir, 5, replay_window=4, reanalyzed_map=rean_map)
        self.assertEqual(
            win,
            [
                run_dir / "rounds" / "r02" / "selfplay.azshard",
                run_dir / "rounds" / "r05" / "reanalyzed_from_r03.azshard",
                run_dir / "rounds" / "r05" / "reanalyzed_from_r04.azshard",
                run_dir / "rounds" / "r05" / "selfplay.azshard",
            ],
        )

    def test_dry_run_plan_and_forbidden_run_dir_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m4_dry_test_") as td:
            cfg = M4Config(run_dir=td, preset="smoke", rounds=3, replay_window=2, reanalyze_rounds=1, dry_run=True)
            plan = run_m4_pipeline(cfg)
            self.assertEqual(len(plan["rounds"]), 3)
            self.assertEqual(plan["rounds"][0]["mode"], "cold_start")
            self.assertEqual(plan["rounds"][1]["reanalyze_sources"], [0])
            self.assertEqual(plan["rounds"][2]["reanalyze_sources"], [1])
            self.assertEqual(len(plan["cooldown_branches"]), cfg.cooldown_branches)

        # Must reject writing into repository or ~/.config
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


if __name__ == "__main__":
    unittest.main()
