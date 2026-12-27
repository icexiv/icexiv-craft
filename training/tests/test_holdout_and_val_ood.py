"""Unit tests for 0-leakage bench56 holdout blacklist and val_ood_v1 spec."""

from __future__ import annotations

import json
import unittest

from training.holdout import (
    DEFAULT_BENCH_DATASET,
    DEFAULT_HOLDOUT_PATH,
    DEFAULT_VAL_OOD_PATH,
    EQUIVALENT_WATERWAY_IDS,
    HoldoutFilter,
    assert_zero_overlap,
)


class TestHoldoutAndValOod(unittest.TestCase):
    def test_bench56_holdout_matches_source_dataset_and_equivalents(self) -> None:
        holdout = json.loads(DEFAULT_HOLDOUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(holdout["bench_recipe_count"], 56)
        self.assertEqual(
            holdout["tuple_schema"],
            ["rlvl", "max_progress", "max_quality", "max_durability"],
        )

        # Verify all 8 equivalent Waterway IDs 38246..38253 are blacklisted
        excluded_ids = set(holdout["excluded_recipe_ids"])
        self.assertEqual(
            EQUIVALENT_WATERWAY_IDS,
            (38246, 38247, 38248, 38249, 38250, 38251, 38252, 38253),
        )
        for eq_id in EQUIVALENT_WATERWAY_IDS:
            self.assertIn(eq_id, excluded_ids)
        self.assertEqual(len(excluded_ids), 63)

        # Cross-check against read-only craft-solver-bench dataset when present
        if DEFAULT_BENCH_DATASET.exists():
            src = json.loads(DEFAULT_BENCH_DATASET.read_text(encoding="utf-8"))
            self.assertEqual(len(src["recipes"]), 56)
            hf = HoldoutFilter.from_file(DEFAULT_HOLDOUT_PATH)
            for r in src["recipes"]:
                self.assertTrue(hf.is_excluded(recipe_id=r["recipe_id"]))
                self.assertTrue(
                    hf.is_excluded(
                        rlvl=r["rlvl"],
                        max_progress=r["max_progress"],
                        max_quality=r["max_quality"],
                        max_durability=r["durability"],
                    )
                )

    def test_val_ood_v1_has_8_buckets_480_episodes_and_zero_overlap(self) -> None:
        spec = json.loads(DEFAULT_VAL_OOD_PATH.read_text(encoding="utf-8"))
        self.assertEqual(spec["name"], "val_ood_v1")
        self.assertEqual(spec["total_buckets"], 8)
        self.assertEqual(spec["total_episodes"], 480)
        self.assertEqual(len(spec["buckets"]), 8)

        bucket_ids = [b["bucket_id"] for b in spec["buckets"]]
        self.assertEqual(len(set(bucket_ids)), 8)

        # Verify every bucket hits 60 episodes and deterministic seeds are unique
        seeds = []
        for b in spec["buckets"]:
            ep_sum = sum(int(c["episodes"]) for c in b["cases"])
            self.assertEqual(ep_sum, 60)
            for c in b["cases"]:
                self.assertIsInstance(c["seed"], int)
                seeds.append(c["seed"])
        self.assertEqual(len(seeds), len(set(seeds)))

        # Verify specific required OOD domain coverage
        all_cases = [c for b in spec["buckets"] for c in b["cases"]]
        self.assertTrue(any((50 <= c["job_level"] <= 64) and not c["has_manipulation"] for c in all_cases))
        self.assertTrue(any(65 <= c["job_level"] <= 89 for c in all_cases))
        self.assertTrue(any("TrainedEye" in c.get("required_actions_probe", []) for c in all_cases))
        self.assertTrue(any("FinalAppraisal" in c.get("required_actions_probe", []) for c in all_cases))
        self.assertTrue(any(c["condition_model"] == "robust_2turn_hmm" for c in all_cases))
        self.assertTrue(any(c["is_expert"] and "no_hmm" in c["condition_model"] for c in all_cases))
        self.assertTrue(any(20 <= c["max_durability"] <= 45 for c in all_cases))
        self.assertTrue(
            any(
                "StellarSteadyHand" in c.get("duty_actions", [])
                and "MaterialMiracle" in c.get("duty_actions", [])
                for c in all_cases
            )
        )
        self.assertTrue(
            any(
                c["job_level"] == 110
                and 900 <= c["max_cp"] <= 1150
                and 90 <= c["max_durability"] <= 100
                for c in all_cases
            )
        )

        # Strict 0-overlap assertion against bench56_holdout.json
        num_cases, total_eps = assert_zero_overlap(DEFAULT_VAL_OOD_PATH, DEFAULT_HOLDOUT_PATH)
        self.assertEqual(total_eps, 480)
        self.assertGreaterEqual(num_cases, 24)

    def test_holdout_filter_catches_injected_leakage(self) -> None:
        hf = HoldoutFilter.from_file(DEFAULT_HOLDOUT_PATH)
        # WaterWay equivalent ID 38251 must be caught
        self.assertTrue(hf.is_excluded(recipe_id=38251))
        # WaterWay tuple (776, 11250, 31520, 60) with a fake recipe_id must STILL be caught
        self.assertTrue(
            hf.is_excluded(
                recipe_id=999999,
                rlvl=776,
                max_progress=11250,
                max_quality=31520,
                max_durability=60,
            )
        )
        violations = hf.find_overlaps(
            [
                {
                    "case_id": "leaky_waterway",
                    "recipe_id": 999999,
                    "rlvl": 776,
                    "max_progress": 11250,
                    "max_quality": 31520,
                    "max_durability": 60,
                }
            ]
        )
        self.assertEqual(len(violations), 1)


if __name__ == "__main__":
    unittest.main()
