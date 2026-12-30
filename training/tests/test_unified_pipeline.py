"""Comprehensive unit & integration tests for W3 unified 3-stage trainer:
  - `AZP1` (`.azppo`) 32B header + 608B record byte-exact format & GPU loader
  - Sealion fixes (`evaluate_reader` sample_weight mask + unsmoothed aux BCE + MC ECE,
    5-block stratified `val_holdout_indices`, `freeze_backbone_value_only` `mix_alpha`)
  - Pure `AdamW` parameter grouping (`wd=1e-3`, `val_wd=1.5e-2`, `film_wd=1.2e-2`, `1d=0.0`)
    and cosine/linear WSD annealing
  - Stage 1 GPU Masked Clipped PPO updater (W1 contract `compute_value_heads_loss` /
    `predict_u_mean` / `predict_steps_mean` tested on both HL-Gauss and Scalar mock heads)
  - Unified 3-stage orchestrator (`run_v1_unified.py`) for Model A (`old_icxv`) & Model B (`new_icxv`),
    including end-to-end mock smoke run, pruning, 3-way gate, and `--resume`.
"""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.model import (
    CraftV1Config,
    CraftV1LossConfig,
    CraftV1Net,
    compute_ece,
)
from training.optim import (
    WSDScheduler,
    build_adamw_optimizer,
)
from training.ppo_format import (
    AZPPO_FEATURE_DIM,
    AZPPO_HEADER_SIZE,
    AZPPO_MAGIC,
    AZPPO_NUM_ACTIONS,
    AZPPO_NUM_AUX,
    AZPPO_RECORD_SIZE,
    AZPPO_VERSION,
    PPO_FLAG_BUSTED,
    PPO_FLAG_COMPLETED,
    PPO_FLAG_FULL_GOAL,
    PPO_FLAG_TRUNCATED,
    PPO_RECORD_DTYPE,
    AzPpoHeader,
    AzPpoReader,
    empty_ppo_records,
    generate_synthetic_azppo,
    open_azppo_mmap,
    write_azppo,
)
from training.run_v1_unified import (
    MISSING_BIN_HINT,
    UnifiedConfig,
    build_execution_plan,
    compute_az_replay_window_shards,
    parse_args,
    parse_rust_summary_stdout,
    ppo_round_schedule,
    prune_expired_az_artifacts,
    run_unified_pipeline,
)
from training.shard_format import (
    MultiShardReader,
    empty_records,
    encode_legal_mask,
    generate_synthetic_shard,
    write_shard,
)
from training.train_loop import (
    PpoTrainConfig,
    TrainConfig,
    evaluate_reader,
    run_ppo_training,
    run_training,
    split_train_val_holdout_indices,
)


class _MockW1ScalarNet(CraftV1Net):
    """W1-contract mock implementing `value_head_mode='scalar'` (8 logits) + W1 methods.

    Used to verify pre-merge compatibility with W1's `predict_u_mean`, `predict_steps_mean`,
    and `compute_value_heads_loss` APIs from `v1_ab_contracts.md`.
    """

    def __init__(self, cfg: CraftV1Config):
        super().__init__(cfg)
        # Replace value_head with scalar 8-logit head (1 U_raw + 1 E_steps + 6 Aux)
        self.value_head = nn.Linear(self.hidden_dim, 8, bias=True)
        self.value_heads_loss_calls: int = 0
        self.predict_u_calls: int = 0
        self.predict_steps_calls: int = 0

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = super().forward(features)
        vl = out["value_logits"]
        return {
            "policy_logits": out["policy_logits"],
            "value_logits": vl,
            "u_logits": vl[:, 0:1],
            "steps_logits": vl[:, 1:2],
            "aux_logits": vl[:, 2:8],
        }

    def predict_u_mean(self, u_logits: torch.Tensor) -> torch.Tensor:
        self.predict_u_calls += 1
        return torch.sigmoid(u_logits.float().squeeze(-1)).clamp(0.0, 1.0)

    def predict_steps_mean(self, steps_logits: torch.Tensor) -> torch.Tensor:
        self.predict_steps_calls += 1
        return torch.sigmoid(steps_logits.float().squeeze(-1)) * 160.0

    def compute_value_heads_loss(
        self,
        out: Dict[str, torch.Tensor],
        u_target: torch.Tensor,
        steps_rem: torch.Tensor,
        aux_targets: torch.Tensor,
        sample_weight: torch.Tensor | None,
        loss_cfg: CraftV1LossConfig,
    ) -> Dict[str, torch.Tensor]:
        self.value_heads_loss_calls += 1
        w = (
            torch.ones_like(u_target, dtype=torch.float32)
            if sample_weight is None
            else sample_weight.float().clamp_min(0.0)
        )
        w_sum = w.sum().clamp_min(1e-8)
        loss_u = (
            F.binary_cross_entropy_with_logits(
                out["u_logits"].float().squeeze(-1),
                u_target.float().clamp(0.0, 1.0),
                reduction="none",
            )
            * w
        ).sum() / w_sum
        loss_steps = (
            F.huber_loss(
                torch.sigmoid(out["steps_logits"].float().squeeze(-1)),
                (steps_rem.float() / 160.0).clamp(0.0, 1.0),
                delta=0.10,
                reduction="none",
            )
            * w
        ).sum() / w_sum
        eps = float(getattr(loss_cfg, "aux_label_smoothing", 0.02))
        aux_t = aux_targets.float().clamp(0.0, 1.0).clone()
        if eps > 0.0:
            for col in (0, 1, 3, 4, 5):
                aux_t[:, col] = aux_t[:, col] * (1.0 - eps) + 0.5 * eps
        loss_aux = (
            F.binary_cross_entropy_with_logits(
                out["aux_logits"].float(), aux_t, reduction="none"
            ).mean(dim=-1)
            * w
        ).sum() / w_sum
        total = loss_cfg.w_u * loss_u + loss_cfg.w_s * loss_steps + loss_cfg.w_aux * loss_aux
        return {
            "loss_u": loss_u,
            "loss_steps": loss_steps,
            "loss_aux": loss_aux,
            "loss_value_total": total,
        }


class TestAzPpoFormat(unittest.TestCase):
    def test_exact_32b_header_and_608b_record_offsets(self) -> None:
        self.assertEqual(AZPPO_HEADER_SIZE, 32)
        self.assertEqual(AZPPO_RECORD_SIZE, 608)
        self.assertEqual(PPO_RECORD_DTYPE.itemsize, 608)
        self.assertEqual(PPO_RECORD_DTYPE.itemsize % 16, 0)

        expected_offsets = {
            "features": 0,
            "legal_mask": 512,
            "action_idx": 520,
            "flags": 524,
            "old_logp": 528,
            "old_value": 532,
            "advantage": 536,
            "z_mc": 540,
            "steps_rem": 544,
            "sample_weight": 548,
            "aux_targets": 552,
            "episode_id": 576,
            "step_idx": 580,
            "bucket_id": 582,
            "reserved": 583,
        }
        for name, off in expected_offsets.items():
            self.assertEqual(PPO_RECORD_DTYPE.fields[name][1], off, f"offset mismatch for {name}")

        hdr = AzPpoHeader(flags=3, record_count=987654321)
        raw = hdr.pack()
        self.assertEqual(len(raw), 32)
        magic, ver, rec_b, fdim, nact, flags, cnt = struct.unpack("<4sIIIIIQ", raw)
        self.assertEqual(magic, AZPPO_MAGIC)
        self.assertEqual(ver, AZPPO_VERSION)
        self.assertEqual(rec_b, 608)
        self.assertEqual(fdim, AZPPO_FEATURE_DIM)
        self.assertEqual(nact, AZPPO_NUM_ACTIONS)
        self.assertEqual(flags, 3)
        self.assertEqual(cnt, 987654321)
        self.assertEqual(AzPpoHeader.unpack(raw), hdr)

    def test_all_fields_lossless_roundtrip_and_gpu_sampler(self) -> None:
        with tempfile.TemporaryDirectory(prefix="azppo_rt_") as td:
            p1 = Path(td) / "part1.azppo"
            p2 = Path(td) / "part2.azppo"

            n = 19
            rec = empty_ppo_records(n)
            rng = np.random.default_rng(2026)
            rec["features"] = rng.normal(0.0, 1.0, size=(n, AZPPO_FEATURE_DIM)).astype(np.float32)
            rec["legal_mask"] = np.uint64(0x3F_FFFF_FFFF)
            rec["action_idx"] = np.arange(n, dtype=np.uint32) % AZPPO_NUM_ACTIONS
            rec["flags"] = np.array(
                [
                    PPO_FLAG_BUSTED,
                    PPO_FLAG_TRUNCATED,
                    PPO_FLAG_COMPLETED,
                    PPO_FLAG_COMPLETED | PPO_FLAG_FULL_GOAL,
                ]
                * 4
                + [PPO_FLAG_COMPLETED] * 3,
                dtype=np.uint32,
            )
            rec["old_logp"] = rng.uniform(-3.0, -0.05, size=n).astype(np.float32)
            rec["old_value"] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
            rec["advantage"] = rng.normal(0.0, 0.25, size=n).astype(np.float32)
            rec["z_mc"] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
            rec["steps_rem"] = rng.uniform(1.0, 120.0, size=n).astype(np.float32)
            rec["sample_weight"] = rng.uniform(0.5, 1.5, size=n).astype(np.float32)
            rec["aux_targets"] = rng.uniform(0.0, 1.0, size=(n, AZPPO_NUM_AUX)).astype(np.float32)
            rec["episode_id"] = np.arange(100, 100 + n, dtype=np.uint32)
            rec["step_idx"] = np.arange(n, dtype=np.uint16)
            rec["bucket_id"] = (np.arange(n) % 8).astype(np.uint8)
            rec["reserved"] = 0

            write_azppo(p1, rec)
            generate_synthetic_azppo(p2, 25, seed=77)
            self.assertEqual(p1.stat().st_size, 32 + n * 608)
            self.assertEqual(p2.stat().st_size, 32 + 25 * 608)

            hdr, mm = open_azppo_mmap(p1)
            self.assertEqual(hdr.record_count, n)
            for field in PPO_RECORD_DTYPE.names:
                np.testing.assert_array_equal(mm[field], rec[field])

            with AzPpoReader([p1, p2]) as reader:
                self.assertEqual(len(reader), n + 25)
                subset = reader.take(np.array([0, n - 1, n, n + 24], dtype=np.int64))
                np.testing.assert_array_equal(subset["features"][0], rec["features"][0])
                np.testing.assert_array_equal(subset["advantage"][1], rec["advantage"][n - 1])
                self.assertEqual(int(subset["episode_id"][1]), int(rec["episode_id"][n - 1]))

                sampler = reader.make_gpu_sampler(torch.device("cpu"), batch_size=16, seed=9)
                seen = 0
                for batch in sampler.iter_epoch(shuffle=True):
                    seen += int(batch["features"].shape[0])
                    self.assertEqual(batch["legal_mask"].dtype, torch.bool)
                    self.assertEqual(batch["legal_mask"].shape[1], AZPPO_NUM_ACTIONS)
                self.assertEqual(seen, n + 25)

    def test_rejects_corrupt_header_or_truncated_azppo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="azppo_bad_") as td:
            p = Path(td) / "good.azppo"
            generate_synthetic_azppo(p, 4, seed=1)
            raw = bytearray(p.read_bytes())

            # Bad magic
            b_magic = bytearray(raw)
            b_magic[0:4] = b"AZS1"
            p_magic = Path(td) / "bad_magic.azppo"
            p_magic.write_bytes(b_magic)
            with self.assertRaises(ValueError):
                open_azppo_mmap(p_magic)

            # Wrong record_bytes
            b_rec = bytearray(raw)
            struct.pack_into("<I", b_rec, 8, 720)
            p_rec = Path(td) / "bad_rec.azppo"
            p_rec.write_bytes(b_rec)
            with self.assertRaises(ValueError):
                open_azppo_mmap(p_rec)

            # Truncated file
            p_trunc = Path(td) / "trunc.azppo"
            p_trunc.write_bytes(raw[:-32])
            with self.assertRaises(ValueError):
                open_azppo_mmap(p_trunc)


class TestSealionFixesAndPureAdamW(unittest.TestCase):
    def test_evaluate_reader_sample_weight_mask_unsmoothed_aux_and_mc_ece(self) -> None:
        torch.manual_seed(123)
        with tempfile.TemporaryDirectory(prefix="sealion_eval_") as td:
            p_clean = Path(td) / "clean.azshard"
            p_mixed = Path(td) / "mixed.azshard"

            generate_synthetic_shard(p_clean, 32, seed=5, full_search_ratio=0.5)
            with MultiShardReader([p_clean]) as r_clean:
                clean_recs = r_clean.load_all()
            # Force distinct v_mix vs z_mc and exact binary {0, 1} aux targets
            clean_recs["z_mc"] = np.linspace(0.0, 1.0, 32, dtype=np.float32)
            clean_recs["v_mix"] = np.clip(1.0 - clean_recs["z_mc"], 0.0, 1.0)
            clean_recs["p_comp"] = (clean_recs["z_mc"] > 0.4).astype(np.float32)
            clean_recs["p_full"] = (clean_recs["z_mc"] > 0.7).astype(np.float32)
            clean_recs["sample_weight"] = 1.0
            write_shard(p_clean, clean_recs)

            # Append 16 garbage records with sample_weight == 0.0
            garbage = empty_records(16)
            garbage["features"] = 999.0
            garbage["legal_mask"] = encode_legal_mask(np.ones((16, 38), dtype=np.bool_))
            garbage["policy_target"][:, 0] = 1.0
            garbage["z_mc"] = 0.0
            garbage["v_mix"] = 1.0
            garbage["steps_rem"] = 155.0
            garbage["p_comp"] = 1.0
            garbage["sample_weight"] = 0.0
            garbage["is_full_search"] = 1
            write_shard(p_mixed, np.concatenate([clean_recs, garbage], axis=0))

            for model in (
                CraftV1Net(CraftV1Config(hidden_dim=32, num_blocks=1)),
                _MockW1ScalarNet(CraftV1Config(hidden_dim=32, num_blocks=1, has_film=False)),
            ):
                with MultiShardReader([p_clean]) as rc, MultiShardReader([p_mixed]) as rm:
                    m_clean = evaluate_reader(model, rc, torch.device("cpu"), mix_alpha=0.5)
                    m_mixed = evaluate_reader(model, rm, torch.device("cpu"), mix_alpha=0.5)

                # Zero-weight garbage rows MUST have zero impact on EVERY metric!
                self.assertIn("val_value_ece_mc", m_clean)
                for k in m_clean:
                    self.assertAlmostEqual(m_clean[k], m_mixed[k], places=6, msg=f"drift on {k}")

                # Verify val_value_ece_mc matches exact pure-MC 15-bin ECE
                with torch.no_grad():
                    out = model(torch.from_numpy(clean_recs["features"]))
                    if isinstance(model, _MockW1ScalarNet):
                        self.assertGreater(model.predict_u_calls, 0)
                        self.assertGreater(model.predict_steps_calls, 0)
                        pred_u = model.predict_u_mean(out["u_logits"])
                    else:
                        pred_u = model.hl_u.expected_value(out["u_logits"]).clamp(0.0, 1.0)
                    expected_ece_mc = compute_ece(
                        pred_u, torch.from_numpy(clean_recs["z_mc"]), num_bins=15
                    )
                    self.assertAlmostEqual(m_clean["val_value_ece_mc"], expected_ece_mc, places=6)

                    # Verify val_aux_bce uses strictly unsmoothed ground-truth targets
                    aux_raw = np.concatenate(
                        [
                            clean_recs["p_comp"][:, None],
                            clean_recs["p_full"][:, None],
                            clean_recs["q_ratio"][:, None],
                            clean_recs["tiers_hit"],
                        ],
                        axis=1,
                    )
                    expected_aux_bce = float(
                        F.binary_cross_entropy_with_logits(
                            out["aux_logits"].float(),
                            torch.from_numpy(aux_raw).float().clamp(0.0, 1.0),
                            reduction="none",
                        )
                        .mean(dim=-1)
                        .mean()
                        .item()
                    )
                    self.assertAlmostEqual(m_clean["val_aux_bce"], expected_aux_bce, places=6)

    def test_val_holdout_5block_stratified_and_small_fallback(self) -> None:
        # Case 1: n_hold >= 10 -> 5 equidistant blocks inside the newest shard
        n_total = 1000
        last_len = 400
        train_idx, val_idx = split_train_val_holdout_indices(n_total, last_len, 0.10, num_blocks=5)
        self.assertIsNotNone(val_idx)
        assert val_idx is not None
        self.assertEqual(val_idx.size, 40)
        self.assertEqual(train_idx.size + val_idx.size, n_total)
        self.assertEqual(len(set(train_idx.tolist()) & set(val_idx.tolist())), 0)
        # All val indices lie inside newest shard [600, 1000) and touch all 5 strata of 80
        self.assertGreaterEqual(int(val_idx.min()), 600)
        self.assertLess(int(val_idx.max()), 1000)
        strata_hits = [
            int(((val_idx >= 600 + k * 80) & (val_idx < 600 + (k + 1) * 80)).sum())
            for k in range(5)
        ]
        self.assertEqual(strata_hits, [8, 8, 8, 8, 8])

        # Case 2: n_hold < 10 -> fallback to single tail block, still n_train + n_val == n_total
        tr_s, va_s = split_train_val_holdout_indices(100, 100, 0.05, num_blocks=5)
        assert va_s is not None
        self.assertEqual(va_s.size, 5)
        self.assertEqual(tr_s.size + va_s.size, 100)
        np.testing.assert_array_equal(va_s, np.arange(95, 100, dtype=np.int64))

    def test_freeze_backbone_value_only_respects_cfg_mix_alpha(self) -> None:
        with tempfile.TemporaryDirectory(prefix="freeze_mix_") as td:
            root = Path(td)
            shard = root / "s.azshard"
            generate_synthetic_shard(shard, 64, seed=19)
            with MultiShardReader([shard]) as r:
                recs = r.load_all()
            # Extreme divergence between z_mc (0.0) and v_mix (1.0)
            recs["z_mc"] = 0.0
            recs["v_mix"] = 1.0
            write_shard(shard, recs)

            # Create initial checkpoint
            base = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(root / "base"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=1,
                    batch_size=32,
                    precision="fp32",
                    export_dtypes=(),
                    verify_exports=False,
                    device="cpu",
                    seed=7,
                )
            )

            r_mc = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(root / "alpha0"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=2,
                    batch_size=32,
                    mix_alpha=0.0,
                    freeze_backbone_value_only=True,
                    resume_from=base["checkpoint_path"],
                    precision="fp32",
                    export_dtypes=(),
                    verify_exports=False,
                    device="cpu",
                    seed=7,
                )
            )
            r_mix = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(root / "alpha1"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=2,
                    batch_size=32,
                    mix_alpha=1.0,
                    freeze_backbone_value_only=True,
                    resume_from=base["checkpoint_path"],
                    precision="fp32",
                    export_dtypes=(),
                    verify_exports=False,
                    device="cpu",
                    seed=7,
                )
            )
            sd_mc = torch.load(r_mc["checkpoint_path"], map_location="cpu", weights_only=False)[
                "model_state_dict"
            ]
            sd_mix = torch.load(r_mix["checkpoint_path"], map_location="cpu", weights_only=False)[
                "model_state_dict"
            ]
            # Backbone stays bit-for-bit identical, while value_head diverges per cfg.mix_alpha!
            self.assertTrue(torch.equal(sd_mc["stem.weight"], sd_mix["stem.weight"]))
            self.assertFalse(torch.equal(sd_mc["value_head.weight"], sd_mix["value_head.weight"]))

    def test_pure_adamw_param_groups_and_cosine_scheduler(self) -> None:
        # Model B (with FiLM)
        model_b = CraftV1Net(CraftV1Config(hidden_dim=64, num_blocks=2, has_film=True))
        opt_b = build_adamw_optimizer(
            model_b,
            lr=3.5e-4,
            weight_decay=1e-3,
            value_head_weight_decay=1.5e-2,
            film_weight_decay=1.2e-2,
        )
        by_name = {g["name"]: g for g in opt_b.param_groups}
        self.assertEqual(
            set(by_name.keys()),
            {"adamw_trunk_2d", "adamw_value_head_2d", "adamw_film_2d", "adamw_1d"},
        )
        self.assertAlmostEqual(by_name["adamw_trunk_2d"]["weight_decay"], 1e-3)
        self.assertAlmostEqual(by_name["adamw_value_head_2d"]["weight_decay"], 1.5e-2)
        self.assertAlmostEqual(by_name["adamw_film_2d"]["weight_decay"], 1.2e-2)
        self.assertAlmostEqual(by_name["adamw_1d"]["weight_decay"], 0.0)
        # All trainable params accounted for with no duplicates
        total_opt_params = sum(len(g["params"]) for g in opt_b.param_groups)
        self.assertEqual(total_opt_params, sum(1 for p in model_b.parameters() if p.requires_grad))

        # Model A (no FiLM) cleanly omits adamw_film_2d
        model_a = CraftV1Net(CraftV1Config(hidden_dim=64, num_blocks=2, has_film=False))
        opt_a = build_adamw_optimizer(model_a, lr=3.5e-4)
        self.assertNotIn("adamw_film_2d", {g["name"] for g in opt_a.param_groups})

        # Cosine annealing in WSDScheduler + roundtrip state_dict
        sched = WSDScheduler(
            opt_b, total_steps=100, warmup_steps=0, stable_frac=0.0, min_lr_ratio=0.1, decay_style="cosine"
        )
        self.assertAlmostEqual(sched.lr_scale(0), 1.0, places=6)
        self.assertAlmostEqual(sched.lr_scale(50), 0.55, places=5)
        self.assertAlmostEqual(sched.lr_scale(100), 0.10, places=6)
        sd = sched.state_dict()
        sched2 = WSDScheduler(opt_b, total_steps=10)
        sched2.load_state_dict(sd)
        self.assertEqual(sched2.decay_style, "cosine")
        self.assertAlmostEqual(sched2.lr_scale(50), 0.55, places=5)

        # End-to-end pure AdamW run_training with EMA + SWA
        with tempfile.TemporaryDirectory(prefix="pure_adamw_run_") as td:
            shard = Path(td) / "s.azshard"
            generate_synthetic_shard(shard, 96, seed=31)
            res = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    val_holdout_frac=0.15,
                    out_dir=str(Path(td) / "out"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=4,
                    batch_size=32,
                    optimizer="adamw",
                    decay_style="cosine",
                    adamw_lr=1e-3,
                    weight_decay=1e-3,
                    value_head_weight_decay=1.5e-2,
                    film_weight_decay=1.2e-2,
                    precision="fp32",
                    swa_start_frac=0.5,
                    export_dtypes=("fp16",),
                    verify_exports=True,
                    device="cpu",
                    seed=12,
                )
            )
            self.assertEqual(res["optimizer"], "adamw")
            self.assertGreaterEqual(res["swa_snapshots"], 2)
            self.assertIn("val_value_ece_mc", res["final_val_swa"])
            self.assertTrue(Path(res["exported_icxv"]["fp16"]).exists())


class TestMaskedPpoTraining(unittest.TestCase):
    def test_ppo_warm_start_from_bc_and_unbiased_value_decoupling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ppo_test_") as td:
            root = Path(td)
            bc_shard = root / "bc.azshard"
            ppo_file = root / "iter0.azppo"
            ppo_file_perturbed = root / "iter0_adv_pert.azppo"

            generate_synthetic_shard(bc_shard, 96, seed=11)
            generate_synthetic_azppo(ppo_file, 128, seed=22)

            # Create a second .azppo with IDENTICAL z_mc/steps/aux/features but shifted advantages
            with AzPpoReader(ppo_file) as rd:
                recs = rd.load_all()
            recs_pert = recs.copy()
            recs_pert["advantage"] = recs["advantage"] * 3.0 - 0.5
            write_azppo(ppo_file_perturbed, recs_pert)

            # Stage 0 BC checkpoint
            bc_res = run_training(
                TrainConfig(
                    train_shards=(str(bc_shard),),
                    out_dir=str(root / "bc"),
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=2,
                    batch_size=32,
                    optimizer="adamw",
                    adamw_lr=1e-3,
                    precision="fp32",
                    export_dtypes=("fp16",),
                    verify_exports=True,
                    device="cpu",
                    seed=3,
                )
            )

            # Stage 1 PPO warm-started from Stage 0 BC (HL-Gauss)
            ppo_res = run_ppo_training(
                [ppo_file],
                PpoTrainConfig(
                    out_dir=str(root / "ppo_hl"),
                    hidden_dim=32,
                    num_blocks=1,
                    ppo_epochs=3,
                    batch_size=64,
                    clip_eps=0.20,
                    ent_coef_start=0.005,
                    ent_coef_end=0.001,
                    lr=5e-4,
                    lr_end=3e-4,
                    init_from=bc_res["checkpoint_path"],
                    init_state_key="ema_state_dict",
                    precision="fp32",
                    export_dtypes=("fp16",),
                    verify_exports=True,
                    device="cpu",
                    seed=10,
                ),
            )
            self.assertEqual(ppo_res["ppo_epochs"], 3)
            self.assertTrue(math.isfinite(ppo_res["approx_kl"]))
            self.assertGreaterEqual(ppo_res["clip_frac"], 0.0)
            self.assertLessEqual(ppo_res["clip_frac"], 1.0)
            self.assertGreater(ppo_res["entropy"], 0.0)
            self.assertGreater(ppo_res["val_u_mae"], 0.0)
            self.assertGreater(ppo_res["val_aux_bce"], 0.0)
            self.assertGreater(ppo_res["avg_samples_per_sec"], 0.0)
            self.assertTrue(Path(ppo_res["exported_icxv"]["fp16"]).exists())

            # Verify W1 Scalar mock calls `compute_value_heads_loss` & is decoupled from `advantage`
            created_models: List[_MockW1ScalarNet] = []

            def scalar_factory(c: CraftV1Config) -> _MockW1ScalarNet:
                m = _MockW1ScalarNet(c)
                created_models.append(m)
                return m

            res_a = run_ppo_training(
                [ppo_file],
                PpoTrainConfig(
                    out_dir=str(root / "ppo_scalar_a"),
                    hidden_dim=32,
                    num_blocks=1,
                    use_film=False,
                    value_head_mode="scalar",
                    ppo_epochs=1,
                    batch_size=128,
                    lr=0.0,  # Zero step so epoch-1 value loss reflects pure initial forward
                    export_dtypes=(),
                    verify_exports=False,
                    precision="fp32",
                    device="cpu",
                    seed=99,
                ),
                model_factory=scalar_factory,
            )
            res_b = run_ppo_training(
                [ppo_file_perturbed],
                PpoTrainConfig(
                    out_dir=str(root / "ppo_scalar_b"),
                    hidden_dim=32,
                    num_blocks=1,
                    use_film=False,
                    value_head_mode="scalar",
                    ppo_epochs=1,
                    batch_size=128,
                    lr=0.0,
                    export_dtypes=(),
                    verify_exports=False,
                    precision="fp32",
                    device="cpu",
                    seed=99,
                ),
                model_factory=scalar_factory,
            )
            self.assertGreater(created_models[0].value_heads_loss_calls, 0)
            # Value/steps/aux losses MUST be identical despite 3x-shifted PPO advantages!
            self.assertAlmostEqual(
                res_a["history"][0]["loss_u"], res_b["history"][0]["loss_u"], places=6
            )
            self.assertAlmostEqual(
                res_a["history"][0]["loss_steps"], res_b["history"][0]["loss_steps"], places=6
            )
            self.assertAlmostEqual(
                res_a["history"][0]["loss_aux"], res_b["history"][0]["loss_aux"], places=6
            )

    def test_ppo_illegal_actions_have_zero_effect_on_policy_and_entropy(self) -> None:
        """Perturbing policy_head biases on illegal actions MUST leave PPO policy loss/KL/entropy unchanged."""
        with tempfile.TemporaryDirectory(prefix="ppo_mask_") as td:
            root = Path(td)
            ppo_file = root / "masked.azppo"
            n = 64
            rec = empty_ppo_records(n)
            rng = np.random.default_rng(77)
            rec["features"] = rng.normal(0.0, 0.5, size=(n, AZPPO_FEATURE_DIM)).astype(np.float32)
            # Only actions 0..5 are legal; actions 6..37 are strictly illegal!
            legal_bool = np.zeros((n, AZPPO_NUM_ACTIONS), dtype=np.bool_)
            legal_bool[:, :6] = True
            rec["legal_mask"] = encode_legal_mask(legal_bool)
            rec["action_idx"] = rng.integers(0, 6, size=n, dtype=np.uint32)
            rec["old_logp"] = np.full(n, -math.log(6.0), dtype=np.float32)
            rec["advantage"] = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            rec["z_mc"] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
            rec["steps_rem"] = rng.uniform(1.0, 40.0, size=n).astype(np.float32)
            rec["sample_weight"] = np.ones(n, dtype=np.float32)
            rec["aux_targets"] = rng.uniform(0.0, 1.0, size=(n, AZPPO_NUM_AUX)).astype(np.float32)
            write_azppo(ppo_file, rec)

            def make_perturbed(bias_illegal: float):
                def _factory(c: CraftV1Config) -> CraftV1Net:
                    torch.manual_seed(55)
                    m = CraftV1Net(c)
                    with torch.no_grad():
                        m.policy_head.bias[6:] = bias_illegal
                    return m

                return _factory

            r0 = run_ppo_training(
                [ppo_file],
                PpoTrainConfig(
                    out_dir=str(root / "m0"),
                    hidden_dim=32,
                    num_blocks=1,
                    ppo_epochs=1,
                    batch_size=64,
                    lr=0.0,
                    export_dtypes=(),
                    verify_exports=False,
                    precision="fp32",
                    device="cpu",
                    seed=1,
                ),
                model_factory=make_perturbed(0.0),
            )
            r1 = run_ppo_training(
                [ppo_file],
                PpoTrainConfig(
                    out_dir=str(root / "m1"),
                    hidden_dim=32,
                    num_blocks=1,
                    ppo_epochs=1,
                    batch_size=64,
                    lr=0.0,
                    export_dtypes=(),
                    verify_exports=False,
                    precision="fp32",
                    device="cpu",
                    seed=1,
                ),
                model_factory=make_perturbed(1000.0),
            )
            self.assertAlmostEqual(r0["history"][0]["loss_policy"], r1["history"][0]["loss_policy"], places=6)
            self.assertAlmostEqual(r0["history"][0]["approx_kl"], r1["history"][0]["approx_kl"], places=6)
            self.assertAlmostEqual(r0["history"][0]["entropy"], r1["history"][0]["entropy"], places=6)


class TestUnifiedThreeStageOrchestrator(unittest.TestCase):
    def test_presets_arch_defaults_overrides_and_ab_full_plan(self) -> None:
        # Model A (`old_icxv`) defaults -> 192/3, no FiLM, scalar head
        cfg_a = parse_args(["--arch", "old_icxv", "--preset", "ab_full", "--run-dir", "/tmp/u_a"])
        self.assertEqual(cfg_a.resolved_hidden_dim(), 192)
        self.assertEqual(cfg_a.resolved_num_blocks(), 3)
        self.assertFalse(cfg_a.resolved_use_film())
        self.assertEqual(cfg_a.resolved_value_head_mode(), "scalar")

        # Model B (`new_icxv`) defaults -> 192/4, FiLM, hl_gauss; override 256/4 works
        cfg_b = parse_args(["--arch", "new_icxv", "--preset", "ab_full", "--run-dir", "/tmp/u_b"])
        self.assertEqual(cfg_b.resolved_hidden_dim(), 192)
        self.assertEqual(cfg_b.resolved_num_blocks(), 4)
        self.assertTrue(cfg_b.resolved_use_film())
        self.assertEqual(cfg_b.resolved_value_head_mode(), "hl_gauss")

        cfg_b256 = parse_args(
            [
                "--arch",
                "new_icxv",
                "--preset",
                "ab_full",
                "--hidden-dim",
                "256",
                "--num-blocks",
                "4",
                "--bc-shard",
                "/tmp/shared_bc.azshard",
                "--run-dir",
                "/tmp/u_b256",
            ]
        )
        self.assertEqual(cfg_b256.resolved_hidden_dim(), 256)
        self.assertEqual(cfg_b256.resolved_num_blocks(), 4)

        plan = build_execution_plan(cfg_b256)
        self.assertTrue(plan["stage0_bc"]["shared_bc_shard"])
        self.assertEqual(plan["stage0_bc"]["episodes"], 4096)
        self.assertEqual(plan["stage0_bc"]["epochs"], 6)
        self.assertEqual(plan["stage0_bc"]["lr_range"], [1.5e-3, 3.0e-4])

        # Stage 1: 16 rounds x 12,288 eps = 196,608 eps; shaping_alpha 0.15 -> 0.0 over first 8 rounds
        s1 = plan["stage1_ppo"]
        self.assertEqual(len(s1), 16)
        self.assertEqual(sum(r["episodes"] for r in s1), 196608)
        self.assertAlmostEqual(s1[0]["shaping_alpha"], 0.15, places=5)
        self.assertAlmostEqual(s1[7]["shaping_alpha"], 0.0, places=5)
        self.assertAlmostEqual(s1[8]["shaping_alpha"], 0.0, places=5)
        self.assertAlmostEqual(s1[0]["temp"], 1.0, places=4)
        self.assertAlmostEqual(s1[-1]["temp"], 0.85, places=4)
        self.assertEqual(s1[0]["trunc_penalty"], -0.18)
        self.assertEqual(s1[0]["bust_penalty"], -0.18)
        self.assertEqual([r["round"] for r in s1 if r["run_val_ood"]], [3, 7, 11, 15])

        # Stage 2: 12 Stable + 4 Cooldown, window_floor=11, TailSWA strictly on c_idx >= 2
        s2 = plan["stage2_az"]
        self.assertEqual(s2["stable_rounds"], 12)
        self.assertEqual(s2["cooldown_rounds"], 4)
        self.assertEqual(s2["cooldown_swa_start_idx"], 2)
        rounds = s2["rounds"]
        self.assertEqual(len(rounds), 16)
        # Stable round properties
        self.assertEqual(rounds[0]["full_prob"], 0.45)
        self.assertEqual(rounds[0]["full_sims"], 256)
        self.assertEqual(rounds[0]["fast_sims"], 64)
        self.assertEqual(rounds[0]["reanalyze_sims"], 192)
        self.assertEqual(rounds[0]["c_scale"], 0.30)
        self.assertEqual(rounds[0]["u_search_min"], 0.18)
        for r in range(12):
            self.assertFalse(rounds[r]["swa_enabled"])
            self.assertEqual(rounds[r]["window_floor"], 0)
        # Cooldown rounds (12..15 -> c_idx 0..3)
        for c_idx in range(4):
            rd = rounds[12 + c_idx]
            self.assertEqual(rd["phase"], "online_cooldown")
            self.assertEqual(rd["window_floor"], 11)
            self.assertEqual(rd["reanalyze_sims"], 256)
            self.assertEqual(rd["swa_enabled"], c_idx >= 2)
        # First cooldown round window is strictly clamped at window_floor=11 -> [r12/rean_r11, r12/selfplay]
        self.assertEqual(
            [Path(p).parent.name + "/" + Path(p).name for p in rounds[12]["replay_window_shards"]],
            ["r12/reanalyzed_from_r11.azshard", "r12/selfplay.azshard"],
        )

    def test_missing_binary_error_message_and_stdout_parsers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="u_missing_bin_") as td:
            cfg = UnifiedConfig(
                run_dir=td,
                bin_path=str(Path(td) / "nonexistent_bin"),
            )
            with self.assertRaises(FileNotFoundError) as ctx:
                run_unified_pipeline(cfg)
            self.assertIn(MISSING_BIN_HINT, str(ctx.exception))

        parsed_json = parse_rust_summary_stdout(
            'some log\n{"comp": 96.5, "records": 4096, "elapsed_s": 1.25}\n'
        )
        self.assertEqual(parsed_json["records"], 4096)
        parsed_kv = parse_rust_summary_stdout(
            "ppo-rollout-v1 done | comp=97.25% full=78.50% util=0.8123 breaks=12 timeouts=4 records=50000 eps_per_s=2450.5\n"
        )
        self.assertAlmostEqual(parsed_kv["completion_rate"], 0.9725, places=4)
        self.assertEqual(parsed_kv["breaks"], 12)
        self.assertEqual(parsed_kv["timeouts"], 4)
        self.assertEqual(parsed_kv["records"], 50000)

    def test_end_to_end_smoke_pipeline_with_mock_rust_and_resume(self) -> None:
        """Full Stage 0 BC -> Stage 1 PPO -> Stage 2 AZ (Stable + Cooldown) -> 3-way Gate -> Export + Resume."""
        for arch in ("new_icxv", "old_icxv"):
            with tempfile.TemporaryDirectory(prefix=f"u_e2e_{arch}_") as td:
                run_dir = Path(td) / "run"
                invocations: List[List[str]] = []
                eval_counter = {"n": 0}

                def mock_rust(cmd: List[str], label: str) -> Tuple[str, float]:
                    invocations.append(list(cmd))
                    sub = cmd[1]
                    if sub == "bc-teacher-v1":
                        out_p = Path(cmd[cmd.index("--out") + 1])
                        generate_synthetic_shard(out_p, 64, seed=101, full_search_ratio=1.0)
                        return '{"comp": 96.0, "full": 72.0, "util": 0.78, "records": 64, "elapsed_s": 0.1}\n', 0.1
                    if sub == "ppo-rollout-v1":
                        out_p = Path(cmd[cmd.index("--out") + 1])
                        generate_synthetic_azppo(out_p, 64, seed=200 + len(invocations))
                        return "ppo-rollout-v1 done | comp=97.5% full=75.0% util=0.81 breaks=2 timeouts=0 records=64 eps_per_s=500.0\n", 0.1
                    if sub == "actor-v1":
                        out_p = Path(cmd[cmd.index("--out-shard") + 1])
                        generate_synthetic_shard(out_p, 64, seed=300 + len(invocations), full_search_ratio=0.45)
                        if "--save-traj" in cmd:
                            traj_p = Path(cmd[cmd.index("--save-traj") + 1])
                            traj_p.parent.mkdir(parents=True, exist_ok=True)
                            traj_p.write_text('{"ep": 0}\n', encoding="utf-8")
                        return (
                            f"actor-v1 done -> {out_p} (46112 bytes, 64 records: full=29, fast=35) "
                            "| eps=16 | sims=1024 | wall=0.05s | 20480 sims/s | 1280.0 rec/s "
                            "| comp=98.00% full=80.00% util=0.8400 steps=24.50\n",
                            0.05,
                        )
                    if sub == "val-ood-v1":
                        out_json = Path(cmd[cmd.index("--out-json") + 1])
                        eval_counter["n"] += 1
                        k = eval_counter["n"]
                        # Slightly increasing utility across calls so gate exercises real comparison
                        base_u = min(0.95, 0.70 + 0.01 * k)
                        payload = {
                            "wall_secs": 0.02,
                            "sims_per_sec": 10000.0,
                            "overall": {
                                "completion_rate": 0.98,
                                "full_goal_rate": base_u - 0.05,
                                "mean_utility": base_u,
                                "mean_steps": 25.0,
                                "u_raw_mae": 0.06,
                                "e_steps_mae": 4.0,
                            },
                            "buckets": [],
                        }
                        out_json.parent.mkdir(parents=True, exist_ok=True)
                        out_json.write_text(json.dumps(payload), encoding="utf-8")
                        return "val-ood-v1 ok\n", 0.02
                    raise AssertionError(f"unexpected Rust subcommand: {cmd}")

                cfg = UnifiedConfig(
                    arch=arch,
                    preset="smoke",
                    run_dir=str(run_dir),
                    hidden_dim=32,
                    num_blocks=1,
                    bc_episodes=16,
                    bc_epochs=1,
                    bc_batch_size=32,
                    ppo_rounds=2,
                    ppo_episodes_per_round=16,
                    ppo_epochs=1,
                    ppo_batch_size=32,
                    ppo_val_every=1,
                    az_stable_rounds=2,
                    az_cooldown_rounds=2,
                    az_episodes_per_round=16,
                    az_epochs=1,
                    az_batch_size=32,
                    az_replay_window=2,
                    precision="fp32",
                    device="cpu",
                    seed=20261228,
                )
                summary = run_unified_pipeline(cfg, rust_runner=mock_rust)

                # Verify final artifacts and summary.json
                self.assertEqual(summary["arch"], arch)
                self.assertTrue((run_dir / "summary.json").exists())
                self.assertTrue(Path(summary["final_fp32_icxv"]).exists())
                self.assertTrue(Path(summary["final_fp16_icxv"]).exists())
                self.assertIn("fp32", summary["verify_reports"])
                self.assertIn("fp16", summary["verify_reports"])
                self.assertIn("cooldown_swa", summary["gate"]["candidates"])
                self.assertIn("best_stable", summary["gate"]["candidates"])
                self.assertIn("best_cooldown", summary["gate"]["candidates"])
                self.assertIn("cooldown_end", summary["gate"]["candidates"])

                # Verify Stage 1 .azppo files were auto-pruned while checkpoints remain
                for r in range(2):
                    self.assertFalse((run_dir / "stage1_ppo" / f"r{r:02d}" / "rollout.azppo").exists())
                    self.assertTrue(
                        (run_dir / "stage1_ppo" / f"r{r:02d}" / "train" / "checkpoint_last.pt").exists()
                    )

                # Verify actor-v1 received --u-search-min 0.1800 and --c-scale 0.3000
                actor_cmds = [c for c in invocations if c[1] == "actor-v1"]
                self.assertGreater(len(actor_cmds), 0)
                for ac in actor_cmds:
                    self.assertIn("--u-search-min", ac)
                    self.assertIn("0.1800", ac)
                    self.assertIn("--c-scale", ac)
                    self.assertIn("0.3000", ac)

                # Verify `--resume` short-circuits immediately with zero additional Rust calls
                n_before_resume = len(invocations)
                cfg_resume = UnifiedConfig(**{**cfg.__dict__, "resume": True})
                summary_resumed = run_unified_pipeline(cfg_resume, rust_runner=mock_rust)
                self.assertEqual(len(invocations), n_before_resume)
                self.assertEqual(summary_resumed["final_winner"], summary["final_winner"])

    def test_mid_pipeline_resume_skips_completed_stages(self) -> None:
        """Simulates interruption before Stage 2 R01 and verifies `--resume` skips Stage 0/1/R00."""
        with tempfile.TemporaryDirectory(prefix="u_mid_resume_") as td:
            run_dir = Path(td) / "run"
            calls: List[str] = []
            fail_once = {"triggered": False}

            def mock_rust(cmd: List[str], label: str) -> Tuple[str, float]:
                calls.append(label)
                sub = cmd[1]
                if "Stage 2 Stable R01 Self-Play" in label and not fail_once["triggered"]:
                    fail_once["triggered"] = True
                    raise RuntimeError("simulated interruption at R01")
                if sub == "bc-teacher-v1":
                    generate_synthetic_shard(Path(cmd[cmd.index("--out") + 1]), 64, seed=1, full_search_ratio=1.0)
                    return '{"comp": 96.0, "records": 64}\n', 0.05
                if sub == "ppo-rollout-v1":
                    generate_synthetic_azppo(Path(cmd[cmd.index("--out") + 1]), 64, seed=2 + len(calls))
                    return "comp=97.0% records=64\n", 0.05
                if sub == "actor-v1":
                    out_p = Path(cmd[cmd.index("--out-shard") + 1])
                    generate_synthetic_shard(out_p, 64, seed=3 + len(calls), full_search_ratio=0.45)
                    if "--save-traj" in cmd:
                        tp = Path(cmd[cmd.index("--save-traj") + 1])
                        tp.parent.mkdir(parents=True, exist_ok=True)
                        tp.write_text('{"ep": 0}\n', encoding="utf-8")
                    return (
                        f"actor-v1 done -> {out_p} (46112 bytes, 64 records: full=29, fast=35) "
                        "| eps=16 | sims=1024 | wall=0.05s | 20480 sims/s | 1280.0 rec/s "
                        "| comp=98.00% full=80.00% util=0.8400 steps=24.50\n",
                        0.05,
                    )
                if sub == "val-ood-v1":
                    out_j = Path(cmd[cmd.index("--out-json") + 1])
                    out_j.parent.mkdir(parents=True, exist_ok=True)
                    out_j.write_text(
                        json.dumps(
                            {
                                "wall_secs": 0.01,
                                "sims_per_sec": 1000.0,
                                "overall": {
                                    "completion_rate": 0.98,
                                    "full_goal_rate": 0.80,
                                    "mean_utility": 0.85,
                                    "mean_steps": 24.0,
                                    "u_raw_mae": 0.05,
                                    "e_steps_mae": 3.5,
                                },
                                "buckets": [],
                            }
                        ),
                        encoding="utf-8",
                    )
                    return "ok\n", 0.01
                raise AssertionError(f"unexpected {cmd}")

            base_kwargs = dict(
                arch="new_icxv",
                preset="smoke",
                run_dir=str(run_dir),
                hidden_dim=32,
                num_blocks=1,
                bc_episodes=16,
                bc_epochs=1,
                bc_batch_size=32,
                ppo_rounds=1,
                ppo_episodes_per_round=16,
                ppo_epochs=1,
                ppo_batch_size=32,
                ppo_val_every=1,
                az_stable_rounds=2,
                az_cooldown_rounds=1,
                az_episodes_per_round=16,
                az_epochs=1,
                az_batch_size=32,
                az_replay_window=2,
                precision="fp32",
                device="cpu",
                seed=20261228,
            )
            with self.assertRaises(RuntimeError):
                run_unified_pipeline(UnifiedConfig(**base_kwargs), rust_runner=mock_rust)

            calls_before_resume = len(calls)
            summary = run_unified_pipeline(
                UnifiedConfig(**{**base_kwargs, "resume": True}),
                rust_runner=mock_rust,
            )
            resumed_labels = calls[calls_before_resume:]
            # Stage 0, Stage 1, and Stage 2 R00 MUST NOT re-run on resume!
            for lbl in resumed_labels:
                self.assertNotIn("Stage 0", lbl)
                self.assertNotIn("Stage 1", lbl)
                self.assertNotIn("Stage 2 Stable R00", lbl)
            self.assertTrue(Path(summary["final_fp16_icxv"]).exists())
            self.assertTrue((run_dir / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
