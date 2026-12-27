import json
import tempfile
import unittest
from pathlib import Path

from scripts import verify_orb_calibration


class VerifyOrbCalibrationTest(unittest.TestCase):
    def test_self_check_matches_published_cn_live_755_constants(self) -> None:
        rc = verify_orb_calibration.run_self_check()
        self.assertEqual(rc, 0)

    def test_analyze_synthetic_jsonl_standard_and_flag1523(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "sample.jsonl"
            records = [
                {
                    "recipe": {"conditions_flag": 15, "is_expert": False},
                    "crafter": {"level": 100},
                    "steps": [
                        {"step": 1, "condition": "Normal", "physics_residual_ok": True},
                        {"step": 2, "condition": "Normal", "physics_residual_ok": True},
                        {"step": 3, "condition": "Good", "physics_residual_ok": True},
                        {"step": 4, "condition": "Normal", "physics_residual_ok": True},
                        {"step": 5, "condition": "Excellent", "physics_residual_ok": True},
                        # Noisy transition must be ignored
                        {"step": 6, "condition": "Poor", "physics_residual_ok": False},
                        {"step": 7, "condition": "Normal", "physics_residual_ok": True},
                    ],
                },
                {
                    "recipe": {"conditions_flag": 1523, "is_expert": True},
                    "crafter": {"level": 100},
                    "steps": [
                        {"step": 1, "condition": "Normal"},
                        {"step": 2, "condition": "Sturdy"},
                        {"step": 3, "condition": "Sturdy"},
                        {"step": 4, "condition": "Pliant"},
                        {"step": 5, "condition": "Sturdy"},
                        {"step": 6, "condition": "Sturdy"},
                        {"step": 7, "condition": "Good"},
                    ],
                },
            ]
            jsonl_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )

            report = verify_orb_calibration.analyze_jsonl_files([jsonl_path])
            self.assertEqual(report["sessions_read"], 2)
            std = report["std_endgame"]
            self.assertEqual(std["counts"], {"Normal": 1, "Good": 1, "Excellent": 1})
            self.assertAlmostEqual(sum(std["shrunk"]), 1.0, places=6)

            f1523 = report["flag1523"]
            self.assertEqual(f1523["n_from_non_sturdy"], 2)
            self.assertEqual(f1523["n_from_sturdy"], 4)
            self.assertAlmostEqual(f1523["p_s_given_s"], 0.5, places=6)
            fresh_total = (
                f1523["shrunk_p_sturdy_fresh"]
                + f1523["shrunk_p_robust_fresh"]
                + sum(f1523["shrunk_non_sturdy"].values())
            )
            self.assertAlmostEqual(fresh_total, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
