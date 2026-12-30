"""Unit tests for 0-leakage bench56 holdout blacklist and val_ood_v1 spec."""

from __future__ import annotations

import json
import unittest

from training.holdout import (
    DEFAULT_BENCH_DATASET,
    DEFAULT_COSMIC_DATASET,
    DEFAULT_HOLDOUT_PATH,
    DEFAULT_VAL_OOD_PATH,
    EQUIVALENT_WATERWAY_IDS,
    HoldoutFilter,
    assert_zero_overlap,
)


class TestHoldoutAndValOod(unittest.TestCase):
    def test_bench56_holdout_matches_source_dataset_and_equivalents(self) -> None:
        holdout = json.loads(DEFAULT_HOLDOUT_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(holdout["bench_recipe_count"], 45)
        self.assertEqual(
            holdout["tuple_schema"],
            ["rlvl", "max_progress", "max_quality", "max_durability"],
        )

        # Verify all 8 equivalent Waterway IDs 38246..38253 and 57th recipe 37986 (flag=1491) are blacklisted
        excluded_ids = set(holdout["excluded_recipe_ids"])
        self.assertEqual(
            EQUIVALENT_WATERWAY_IDS,
            (38246, 38247, 38248, 38249, 38250, 38251, 38252, 38253),
        )
        for eq_id in EQUIVALENT_WATERWAY_IDS:
            self.assertIn(eq_id, excluded_ids)
        self.assertIn(37986, excluded_ids)
        self.assertEqual(len(excluded_ids), 71)
        self.assertEqual(len(holdout["excluded_param_tuples"]), 63)

        hf = HoldoutFilter.from_file(DEFAULT_HOLDOUT_PATH)
        # 57th recipe (37986, flag=1491) tuple must be excluded even without recipe_id
        self.assertTrue(
            hf.is_excluded(rlvl=772, max_progress=7700, max_quality=26000, max_durability=50)
        )

        # Cross-check against read-only craft-solver-bench datasets when present
        if DEFAULT_BENCH_DATASET.exists():
            src = json.loads(DEFAULT_BENCH_DATASET.read_text(encoding="utf-8"))
            self.assertIn(len(src["recipes"]), (45, 56, 57))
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
        if DEFAULT_COSMIC_DATASET.exists():
            csrc = json.loads(DEFAULT_COSMIC_DATASET.read_text(encoding="utf-8"))
            for m in csrc.get("missions", []):
                for r in m.get("recipes", []):
                    rlvl = r["rlvl"] if "rlvl" in r else r["recipe_level"]
                    dur = r["durability"] if "durability" in r else r["max_durability"]
                    self.assertTrue(hf.is_excluded(recipe_id=r["recipe_id"]))
                    self.assertTrue(
                        hf.is_excluded(
                            rlvl=rlvl,
                            max_progress=r["max_progress"],
                            max_quality=r["max_quality"],
                            max_durability=dur,
                        )
                    )

    def test_val_ood_v1_has_11_buckets_530_episodes_and_zero_overlap(self) -> None:
        spec = json.loads(DEFAULT_VAL_OOD_PATH.read_text(encoding="utf-8"))
        self.assertEqual(spec["name"], "val_ood_v1")
        self.assertEqual(spec["total_buckets"], 11)
        self.assertEqual(spec["total_episodes"], 530)
        self.assertEqual(len(spec["buckets"]), 11)

        bucket_ids = [b["bucket_id"] for b in spec["buckets"]]
        # Must match Rust ValOodBucket::ALL 1:1 ordering and per-bucket episode counts
        self.assertEqual(
            bucket_ids,
            [
                "b1_lv50_64_no_manip",
                "b2_lv65_89_historical",
                "b2_lv90_expert",
                "b3_trained_eye_final_appraisal",
                "b4_robust_plus_sturdy",
                "b4_robust_only_ps0",
                "b4_no_robust",
                "b5_fragile_durability_20_45",
                "b6_cosmic_dual_duty_ssh_mm",
                "b7_multitier_toptier_and_u_elasticity",
                "b8_8x_extrapolation_lv110",
            ],
        )
        self.assertEqual(
            [int(b["target_episodes"]) for b in spec["buckets"]],
            [60, 60, 40, 60, 30, 30, 30, 60, 60, 60, 40],
        )

        # Verify every bucket hits its target_episodes and deterministic seeds are unique
        seeds = []
        for b in spec["buckets"]:
            ep_sum = sum(int(c["episodes"]) for c in b["cases"])
            self.assertEqual(ep_sum, int(b["target_episodes"]))
            for c in b["cases"]:
                self.assertIsInstance(c["seed"], int)
                seeds.append(c["seed"])
        self.assertEqual(len(seeds), len(set(seeds)))

        # Verify specific required OOD domain coverage (and zero legacy HMM labels)
        all_cases = [c for b in spec["buckets"] for c in b["cases"]]
        self.assertTrue(any((50 <= c["job_level"] <= 64) and not c["has_manipulation"] for c in all_cases))
        self.assertTrue(any(65 <= c["job_level"] <= 89 for c in all_cases))
        self.assertTrue(any(c["job_level"] == 90 and c["is_expert"] for c in all_cases))
        self.assertTrue(any("TrainedEye" in c.get("required_actions_probe", []) for c in all_cases))
        self.assertTrue(any("FinalAppraisal" in c.get("required_actions_probe", []) for c in all_cases))
        self.assertTrue(any(c["condition_model"] == "expert_11state_robust_plus_sturdy" for c in all_cases))
        self.assertTrue(any(c["condition_model"] == "expert_11state_robust_only_ps0" for c in all_cases))
        self.assertTrue(any(c["is_expert"] and "no_robust" in c["condition_model"] for c in all_cases))
        self.assertFalse(any("hmm" in c["condition_model"].lower() for c in all_cases))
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
        self.assertEqual(total_eps, 530)
        self.assertGreaterEqual(num_cases, 28)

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
