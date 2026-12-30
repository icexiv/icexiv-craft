"""Unit tests for pure Stage 2 Top-10 Q_u head, 1.0->0.0 cooldown annealing,
rollback-safe window_floor, 4-Way Gate, row L2 guardrail, and strict exclusion of
InputRSNorm / PPO KataGo 8d / Q_steps / KataGo 10d / 12+6 cooldown.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from training import model as model_mod
from training.export_icxv import export_icxv
from training.model import (
    CraftV1Config,
    CraftV1LossConfig,
    CraftV1Net,
    compute_train_aux_loss,
)
from training.optim import project_linear_row_l2_max_
from training.run_v1_unified import (
    PRESETS,
    UnifiedConfig,
    build_execution_plan,
    compute_az_replay_window_shards,
    cooldown_round_aux_scale_bounds,
    parse_args,
    resolve_cooldown_window_floor,
    select_4way_gate_winner,
)
from training.shard_format import generate_synthetic_shard
from training.train_loop import PpoTrainConfig, TrainConfig, run_training
from training.verify_icxv import verify_against_pytorch


class TestPureTop10QuAndInfra(unittest.TestCase):
    def test_excluded_negative_factors_are_strictly_absent(self) -> None:
        # 1. InputRSNorm must NOT exist in training.model
        self.assertFalse(hasattr(model_mod, "InputRSNorm"))
        self.assertFalse(hasattr(CraftV1Config(), "use_input_rsnorm"))
        self.assertFalse(hasattr(CraftV1Net(CraftV1Config.old_in_icxv()), "input_rsnorm"))
        self.assertFalse(hasattr(UnifiedConfig(), "enable_rsnorm"))

        # 2. Stage 1 PPO KataGo 8d aux must NOT exist
        self.assertFalse(hasattr(PpoTrainConfig(), "w_train_aux_katago"))
        self.assertFalse(hasattr(UnifiedConfig(), "ppo_train_aux_weight"))

        # 3. Stage 2 Q_steps & KataGo 10d aux heads must NOT exist
        loss_cfg = CraftV1LossConfig()
        self.assertFalse(hasattr(loss_cfg, "w_train_aux_q_steps"))
        self.assertFalse(hasattr(loss_cfg, "w_train_aux_katago"))
        self.assertEqual(loss_cfg.w_train_aux_q_u, 0.0)
        m = CraftV1Net(CraftV1Config.old_in_icxv(use_train_aux=True))
        out = m(torch.randn(4, 128))
        self.assertIn("train_aux_q_u_logits", out)
        self.assertEqual(tuple(out["train_aux_q_u_logits"].shape), (4, 38))
        self.assertNotIn("train_aux_q_steps_logits", out)
        self.assertNotIn("train_aux_katago_out", out)

        # 4. No 12+6 cooldown preset; ab_full is strictly 12+4
        self.assertNotIn("v1_hotfix", PRESETS)
        self.assertEqual(PRESETS["ab_full"].az_stable_rounds, 12)
        self.assertEqual(PRESETS["ab_full"].az_cooldown_rounds, 4)

    def test_cooldown_aux_anneal_strictly_linear_1_to_0(self) -> None:
        segs = [cooldown_round_aux_scale_bounds(c, 4, end_scale=0.0) for c in range(4)]
        expected = [(1.0, 0.75), (0.75, 0.50), (0.50, 0.25), (0.25, 0.0)]
        for got, exp in zip(segs, expected):
            self.assertAlmostEqual(got[0], exp[0], places=6)
            self.assertAlmostEqual(got[1], exp[1], places=6)

        # Verify default CLI config uses end_scale=0.0 and disables aux by default (Run 1)
        cfg_r1 = parse_args(["--arch", "old_icxv", "--preset", "ab_full"])
        self.assertEqual(cfg_r1.w_train_aux_q_u, 0.0)
        self.assertFalse(cfg_r1.resolved_stage2_use_train_aux())
        self.assertEqual(cfg_r1.train_aux_cooldown_end, 0.0)

        # Run 2 CLI config
        cfg_r2 = parse_args(
            [
                "--arch",
                "old_icxv",
                "--preset",
                "ab_full",
                "--w-train-aux-q-u",
                "0.04",
                "--weight-row-l2-max",
                "4.0",
            ]
        )
        self.assertAlmostEqual(cfg_r2.w_train_aux_q_u, 0.04, places=6)
        self.assertTrue(cfg_r2.resolved_stage2_use_train_aux())
        self.assertEqual(cfg_r2.train_aux_cooldown_end, 0.0)
        self.assertEqual(cfg_r2.weight_row_l2_max, 4.0)
        plan = build_execution_plan(cfg_r2)
        cd_rounds = [r for r in plan["stage2_az"]["rounds"] if r["phase"] == "online_cooldown"]
        self.assertEqual(len(cd_rounds), 4)
        self.assertEqual(cd_rounds[0]["train_aux_scale_segment"], [1.0, 0.75])
        self.assertEqual(cd_rounds[-1]["train_aux_scale_segment"], [0.25, 0.0])

    def test_rollback_safe_cooldown_window_floor_and_4way_gate(self) -> None:
        # No rollback (best_stable == 11 of 12): floor = 11
        self.assertEqual(resolve_cooldown_window_floor(12, 11), 11)
        self.assertEqual(resolve_cooldown_window_floor(12, None), 11)
        # Rollback (best_stable == 8 < 11): floor = 12 (strictly excludes drifted r11)
        self.assertEqual(resolve_cooldown_window_floor(12, 8), 12)

        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            shards = compute_az_replay_window_shards(
                rd,
                12,
                replay_window=6,
                reanalyze_rounds=1,
                stable_rounds=12,
                cooldown_window_floor=resolve_cooldown_window_floor(12, 8),
            )
            self.assertEqual(len(shards), 1)
            self.assertTrue(str(shards[0]).endswith("r12/selfplay.azshard"))

        winner, score = select_4way_gate_winner(
            {
                "best_stable": {"score": 0.71},
                "best_cooldown": {"score": 0.75},
                "cooldown_end": {"score": 0.73},
                "cooldown_swa": {"score": 0.74},
            }
        )
        self.assertEqual(winner, "best_cooldown")
        self.assertAlmostEqual(score, 0.75, places=6)

    def test_top10_q_u_masking_invariants_and_row_l2_guardrail(self) -> None:
        m = CraftV1Net(CraftV1Config.old_in_icxv(use_train_aux=True))
        x = torch.randn(4, 128)
        out = m(x)

        # Fast-search samples (is_full_search=0) or visits < 2 must yield strictly zero aux loss
        res_zero = compute_train_aux_loss(
            m,
            out,
            is_full_search=torch.tensor([0, 0, 1, 1], dtype=torch.uint8),
            sample_weight=torch.ones(4),
            train_aux_flags=torch.tensor([1, 1, 1, 0], dtype=torch.uint8),
            top_act_idx=torch.zeros(4, 10, dtype=torch.uint8),
            top_visits=torch.tensor([[10] * 10, [10] * 10, [1] * 10, [10] * 10], dtype=torch.int32),
            top_q_u=torch.full((4, 10), 0.7),
            loss_cfg=CraftV1LossConfig(w_train_aux_q_u=0.04, train_aux_scale=1.0),
        )
        self.assertEqual(float(res_zero["loss_train_aux"].item()), 0.0)

        # Valid full-search sample with visits >= 2 yields positive gradient into train_aux_mlp
        res_pos = compute_train_aux_loss(
            m,
            out,
            is_full_search=torch.tensor([1, 0, 0, 0], dtype=torch.uint8),
            sample_weight=torch.ones(4),
            train_aux_flags=torch.tensor([1, 0, 0, 0], dtype=torch.uint8),
            top_act_idx=torch.tensor([[2, 5] + [255] * 8] * 4, dtype=torch.uint8),
            top_visits=torch.tensor([[20, 4] + [0] * 8] * 4, dtype=torch.int32),
            top_q_u=torch.full((4, 10), 0.8),
            loss_cfg=CraftV1LossConfig(w_train_aux_q_u=0.04, train_aux_scale=1.0),
        )
        self.assertGreater(float(res_pos["loss_train_aux"].item()), 0.0)

        # Row L2 guardrail leaves rows <= 4.0 untouched and caps rows > 4.0 cleanly
        with torch.no_grad():
            m.stem.weight[0].fill_(1.0)  # norm = sqrt(128) > 4.0
            before_row1 = m.stem.weight[1].clone()
            before_row1_norm = float(before_row1.norm().item())
            self.assertLess(before_row1_norm, 4.0)
        project_linear_row_l2_max_(m, max_row_l2=4.0)
        self.assertAlmostEqual(float(m.stem.weight[0].norm().item()), 4.0, places=4)
        torch.testing.assert_close(m.stem.weight[1], before_row1)

    def test_run1_and_run2_smoke_export_exact_522032_bytes_icxv_abi1(self) -> None:
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "train_v2.azshard"
            generate_synthetic_shard(shard, 128, seed=123, full_search_ratio=0.5)

            # Run 1 (w_q_u = 0.0, no train_aux_mlp)
            out_r1 = root / "run1"
            sum1 = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(out_r1),
                    arch_preset="old_icxv",
                    hidden_dim=192,
                    num_blocks=3,
                    use_film=False,
                    value_head_mode="scalar",
                    optimizer="adamw",
                    epochs=1,
                    batch_size=64,
                    use_train_aux=False,
                    w_train_aux_q_u=0.0,
                    precision="fp32",
                    device="cpu",
                    export_dtypes=("fp16",),
                    verify_exports=True,
                )
            )
            fp16_r1 = Path(sum1["exported_icxv"]["fp16"])

            # Run 2 (w_q_u = 0.04, initialized from Run 1 checkpoint without train_aux_mlp,
            # annealed 1.0 -> 0.0, weight_row_l2_max = 4.0, exported cleanly with identical bytes)
            out_r2 = root / "run2"
            sum2 = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(out_r2),
                    arch_preset="old_icxv",
                    hidden_dim=192,
                    num_blocks=3,
                    use_film=False,
                    value_head_mode="scalar",
                    optimizer="adamw",
                    epochs=1,
                    batch_size=64,
                    init_from=sum1["checkpoint_path"],
                    use_train_aux=True,
                    w_train_aux_q_u=0.04,
                    train_aux_scale_start=1.0,
                    train_aux_scale_end=0.0,
                    weight_row_l2_max=4.0,
                    precision="fp32",
                    device="cpu",
                    export_dtypes=("fp16",),
                    verify_exports=True,
                )
            )
            fp16_r2 = Path(sum2["exported_icxv"]["fp16"])
            # Exact byte parity between Run 1 (no aux) and Run 2 (discarded Top-10 Q_u aux)
            self.assertEqual(fp16_r1.stat().st_size, fp16_r2.stat().st_size)
            self.assertAlmostEqual(sum2["history"][-1]["train_aux_scale"], 0.0, places=6)

            # Direct export_icxv check with canonical unified final metadata -> exact 522,032 B (tensor_bytes=520,888)
            from training.verify_icxv import parse_icxv_file

            direct_icxv = root / "direct_fp16.icxv"
            m2 = CraftV1Net(CraftV1Config.old_in_icxv(use_train_aux=True))
            export_icxv(
                m2,
                direct_icxv,
                weight_dtype="fp16",
                metadata={
                    "arch": "old_icxv",
                    "preset": "ab_full",
                    "winner": "cooldown_swa",
                    "seed": 20261228,
                },
            )
            parsed = parse_icxv_file(direct_icxv)
            self.assertEqual(parsed.header.tensor_bytes, 520_888)
            self.assertEqual(direct_icxv.stat().st_size, 522_032)
            verify_against_pytorch(direct_icxv, m2)


if __name__ == "__main__":
    unittest.main()
