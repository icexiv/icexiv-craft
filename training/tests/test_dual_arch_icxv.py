"""Comprehensive unit tests for dual-architecture ICXV v1 models (Model A & Model B).

Covers:
  - Model A (`CraftV1Config.old_in_icxv(192, 3)`): no FiLM (`use_film=False`), 8-logit scalar head
    (`U_raw [0,1]` Sigmoid, `E_steps [0,160]` Sigmoid, 6 Aux Sigmoid).
  - Model B (`CraftV1Config.new_clean_icxv(192, 4)` / `(256, 4)`): Root-Folded FiLM + unbiased
    16-bin HL-Gauss (`U_raw [-0.08, 1.08], sigma/delta=0.75`, `E_steps [0, 160]`, 38 value logits).
  - Unified `predict_u_mean`, `predict_steps_mean`, `compute_value_heads_loss`, `compute_v1_loss`
    (both kwarg and `batch` dict calling conventions), binary-only `aux_label_smoothing`,
    unsmoothed `broken_policy_weight` gating, Muon+AdamW optimizer compatibility, and FP32/FP16
    ICXV export + verification.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from training.export_icxv import (
    FLAG_HAS_FILM,
    FLAG_HAS_HEAD_ACT,
    ICXV_TRAILER_SIZE,
    export_icxv,
)
from training.model import (
    BINARY_AUX_INDICES,
    CraftV1Config,
    CraftV1LossConfig,
    CraftV1Net,
    compute_v1_loss,
)
from training.optim import build_muon_adamw_optimizer
from training.verify_icxv import (
    TRANSFORM_HLGAUSS_UNIFORM,
    TRANSFORM_SIGMOID,
    parse_icxv_file,
    verify_against_pytorch,
)


def _init_nonzero_film(model: CraftV1Net) -> None:
    if model.film is not None:
        torch.nn.init.normal_(model.film.fc2.weight, mean=0.0, std=0.08)
        torch.nn.init.normal_(model.film.fc2.bias, mean=0.0, std=0.05)


class TestDualArchConfigAndForward(unittest.TestCase):
    def test_config_presets_aliases_and_serialization(self) -> None:
        # Default config: Model B unbiased HL-Gauss [-0.08, 1.08], sigma/delta=0.75, FiLM on
        default_cfg = CraftV1Config()
        self.assertTrue(default_cfg.use_film)
        self.assertTrue(default_cfg.has_film)
        self.assertEqual(default_cfg.value_head_mode, "hl_gauss")
        self.assertEqual(default_cfg.num_value_logits, 38)
        self.assertAlmostEqual(default_cfg.u_min, -0.08, places=6)
        self.assertAlmostEqual(default_cfg.u_max, 1.08, places=6)
        self.assertAlmostEqual(default_cfg.u_sigma_ratio, 0.75, places=6)

        # Model A preset: old-in-ICXV (192/3B, no FiLM, 8-logit scalar head)
        cfg_a = CraftV1Config.old_in_icxv()
        self.assertEqual(cfg_a.hidden_dim, 192)
        self.assertEqual(cfg_a.num_blocks, 3)
        self.assertFalse(cfg_a.use_film)
        self.assertFalse(cfg_a.has_film)
        self.assertEqual(cfg_a.value_head_mode, "scalar")
        self.assertEqual(cfg_a.num_value_logits, 8)

        # Model B preset: new clean ICXV (192/4B and 256/4B)
        cfg_b192 = CraftV1Config.new_clean_icxv(hidden_dim=192, num_blocks=4)
        self.assertEqual(cfg_b192.hidden_dim, 192)
        self.assertEqual(cfg_b192.num_blocks, 4)
        self.assertTrue(cfg_b192.use_film)
        self.assertEqual(cfg_b192.value_head_mode, "hl_gauss")
        self.assertEqual(cfg_b192.num_value_logits, 38)
        self.assertAlmostEqual(cfg_b192.u_min, -0.08, places=6)
        self.assertAlmostEqual(cfg_b192.u_max, 1.08, places=6)
        self.assertAlmostEqual(cfg_b192.u_sigma_ratio, 0.75, places=6)

        cfg_b256 = CraftV1Config.new_clean_icxv(hidden_dim=256, num_blocks=4)
        self.assertEqual(cfg_b256.hidden_dim, 256)
        self.assertEqual(cfg_b256.num_value_logits, 38)

        # Alias support: pre_ln_silu / pre_ln_swiglu and use_film / has_film
        cfg_alias = CraftV1Config(backbone="pre_ln_silu", use_film=False)
        self.assertEqual(cfg_alias.backbone, "preln_silu")
        self.assertFalse(cfg_alias.use_film)
        self.assertFalse(cfg_alias.has_film)

        cfg_alias2 = CraftV1Config(backbone="pre_ln_swiglu", has_film=False)
        self.assertEqual(cfg_alias2.backbone, "preln_swiglu")
        self.assertFalse(cfg_alias2.use_film)
        self.assertFalse(cfg_alias2.has_film)

        # Conflicting use_film / has_film rejected
        with self.assertRaises(ValueError):
            CraftV1Config(use_film=True, has_film=False)

        # asdict -> CraftV1Config round-trip (including JSON list cond_indices)
        d_a = asdict(cfg_a)
        d_a["cond_indices"] = list(d_a["cond_indices"])
        self.assertEqual(CraftV1Config(**d_a), cfg_a)
        d_b = asdict(cfg_b192)
        self.assertEqual(CraftV1Config(**d_b), cfg_b192)

    def test_unbiased_hl_gauss_endpoint_accuracy(self) -> None:
        model_b = CraftV1Net(CraftV1Config.new_clean_icxv(hidden_dim=64, num_blocks=2))
        assert model_b.hl_u is not None
        p = model_b.hl_u.target_probs(torch.tensor([0.0, 0.5, 1.0]))
        e_zero = float((p[0] * model_b.hl_u.centers).sum().item())
        e_mid = float((p[1] * model_b.hl_u.centers).sum().item())
        e_one = float((p[2] * model_b.hl_u.centers).sum().item())
        self.assertLess(abs(e_zero - 0.0), 0.004)
        self.assertAlmostEqual(e_mid, 0.5, places=5)
        self.assertLess(abs(e_one - 1.0), 0.004)

    def test_model_a_and_b_forward_shapes_zero_film_params_and_decode(self) -> None:
        torch.manual_seed(7)
        model_a = CraftV1Net(CraftV1Config.old_in_icxv(hidden_dim=192, num_blocks=3))
        model_b = CraftV1Net(CraftV1Config.new_clean_icxv(hidden_dim=192, num_blocks=4))

        # Model A must have strictly 0 FiLM parameters and no HL-Gauss codecs
        self.assertIsNone(model_a.film)
        self.assertIsNone(model_a.hl_u)
        self.assertIsNone(model_a.hl_steps)
        film_params_a = [n for n, _ in model_a.named_parameters() if "film" in n]
        self.assertEqual(film_params_a, [])
        params_a, _ = model_a.count_params_and_leaf_macs()
        # 192/3B no-FiLM scalar hot FP32 weights fit inside 1 MiB L2 (~0.98 MiB)
        self.assertLess(params_a * 4, 1024 * 1024 + 32 * 1024)

        # Model B has FiLM + HL-Gauss codecs
        self.assertIsNotNone(model_b.film)
        self.assertIsNotNone(model_b.hl_u)
        self.assertIsNotNone(model_b.hl_steps)

        # Verify both B=1 and B=8 forward shapes & unified predict_u_mean / predict_steps_mean
        for bsz in (1, 8):
            x = torch.randn(bsz, 128)
            out_a = model_a(x)
            self.assertEqual(out_a["policy_logits"].shape, (bsz, 38))
            self.assertEqual(out_a["value_logits"].shape, (bsz, 8))
            self.assertEqual(out_a["u_logits"].shape, (bsz, 1))
            self.assertEqual(out_a["steps_logits"].shape, (bsz, 1))
            self.assertEqual(out_a["aux_logits"].shape, (bsz, 6))

            u_a = model_a.predict_u_mean(out_a["u_logits"])
            s_a = model_a.predict_steps_mean(out_a["steps_logits"])
            self.assertEqual(u_a.shape, (bsz,))
            self.assertEqual(s_a.shape, (bsz,))
            self.assertTrue(
                torch.allclose(u_a, torch.sigmoid(out_a["u_logits"].squeeze(-1)), atol=1e-6)
            )
            self.assertTrue(
                torch.allclose(
                    s_a, torch.sigmoid(out_a["steps_logits"].squeeze(-1)) * 160.0, atol=1e-5
                )
            )

            out_b = model_b(x)
            self.assertEqual(out_b["policy_logits"].shape, (bsz, 38))
            self.assertEqual(out_b["value_logits"].shape, (bsz, 38))
            self.assertEqual(out_b["u_logits"].shape, (bsz, 16))
            self.assertEqual(out_b["steps_logits"].shape, (bsz, 16))
            self.assertEqual(out_b["aux_logits"].shape, (bsz, 6))

            u_b = model_b.predict_u_mean(out_b["u_logits"])
            s_b = model_b.predict_steps_mean(out_b["steps_logits"])
            self.assertEqual(u_b.shape, (bsz,))
            self.assertEqual(s_b.shape, (bsz,))
            self.assertTrue(((u_b >= 0.0) & (u_b <= 1.0)).all())
            self.assertTrue(((s_b >= 0.0) & (s_b <= 160.0)).all())


class TestDualArchLossAndSmoothing(unittest.TestCase):
    def test_scalar_value_heads_loss_formulas_and_gradient_scale(self) -> None:
        torch.manual_seed(13)
        model_a = CraftV1Net(CraftV1Config.old_in_icxv(hidden_dim=64, num_blocks=2))
        model_b = CraftV1Net(CraftV1Config.new_clean_icxv(hidden_dim=64, num_blocks=2))

        bsz = 16
        x = torch.randn(bsz, 128)
        u_target = torch.rand(bsz)
        steps_rem = torch.rand(bsz) * 140.0
        aux_targets = torch.randint(0, 2, (bsz, 6)).float()
        aux_targets[:, 2] = torch.rand(bsz)  # continuous q_ratio
        sw = torch.linspace(0.5, 1.5, bsz)
        loss_cfg = CraftV1LossConfig(aux_label_smoothing=0.02)

        out_a = model_a(x)
        res_a = model_a.compute_value_heads_loss(
            out_a, u_target, steps_rem, aux_targets, sample_weight=sw, loss_cfg=loss_cfg
        )
        self.assertEqual(
            set(res_a.keys()), {"loss_u", "loss_steps", "loss_aux", "loss_value_total"}
        )

        # Verify exact BCEWithLogits for scalar U_raw
        exp_u_vec = F.binary_cross_entropy_with_logits(
            out_a["u_logits"].squeeze(-1), u_target, reduction="none"
        )
        exp_loss_u = (exp_u_vec * sw).sum() / sw.sum()
        self.assertAlmostEqual(float(res_a["loss_u"].item()), float(exp_loss_u.item()), places=6)

        # Verify exact scaled Huber(delta=0.10) for scalar E_steps / 160
        exp_s_vec = (
            F.huber_loss(
                torch.sigmoid(out_a["steps_logits"].squeeze(-1)),
                (steps_rem / 160.0).clamp(0.0, 1.0),
                reduction="none",
                delta=0.10,
            )
            * loss_cfg.scalar_steps_loss_scale
        )
        exp_loss_s = (exp_s_vec * sw).sum() / sw.sum()
        self.assertAlmostEqual(
            float(res_a["loss_steps"].item()), float(exp_loss_s.item()), places=6
        )

        # Verify gradient magnitude on shared trunk matches HL-Gauss order of magnitude
        out_a["steps_logits"].retain_grad()
        res_a["loss_steps"].backward()
        grad_a = float(model_a.value_head.weight.grad[1].norm().item())

        out_b = model_b(x)
        res_b = model_b.compute_value_heads_loss(
            out_b, u_target, steps_rem, aux_targets, sample_weight=sw, loss_cfg=loss_cfg
        )
        res_b["loss_steps"].backward()
        grad_b = float(model_b.value_head.weight.grad[16:32].norm().item())

        self.assertGreater(grad_a, 0.0)
        self.assertGreater(grad_b, 0.0)
        # Within 5x gradient norm ratio (same order of magnitude)
        ratio = max(grad_a, grad_b) / min(grad_a, grad_b)
        self.assertLess(ratio, 5.0)

    def test_aux_label_smoothing_binary_only_and_unsmoothed_broken_policy_weight(self) -> None:
        torch.manual_seed(29)
        model = CraftV1Net(CraftV1Config.old_in_icxv(hidden_dim=32, num_blocks=1))
        bsz = 8
        x = torch.randn(bsz, 128)
        out = model(x)

        aux_orig = torch.zeros(bsz, 6)
        aux_orig[:4, 0] = 1.0  # completed
        aux_orig[4:, 0] = 0.0  # broken
        aux_orig[:, 1] = torch.tensor([1, 0, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
        aux_orig[:, 2] = torch.linspace(0.05, 0.95, bsz)  # continuous q_ratio (col 2!)
        aux_orig[:, 3:] = torch.tensor(
            [[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1]] * 2, dtype=torch.float32
        )
        aux_snapshot = aux_orig.clone()

        # Verify exact smoothing formula: binary cols [0,1,3,4,5] smoothed, col 2 untouched
        eps = 0.02
        res_sm = model.compute_value_heads_loss(
            out,
            torch.full((bsz,), 0.5),
            torch.full((bsz,), 40.0),
            aux_orig,
            loss_cfg=CraftV1LossConfig(aux_label_smoothing=eps),
        )
        # Input aux_orig must NOT be mutated in-place
        self.assertTrue(torch.equal(aux_orig, aux_snapshot))

        expected_aux = aux_orig.clone()
        expected_aux[:, BINARY_AUX_INDICES] = aux_orig[:, BINARY_AUX_INDICES] * (1.0 - eps) + 0.5 * eps
        # Column 2 must be strictly identical to original continuous q_ratio
        self.assertTrue(torch.equal(expected_aux[:, 2], aux_orig[:, 2]))
        exp_aux_loss = F.binary_cross_entropy_with_logits(out["aux_logits"], expected_aux)
        self.assertAlmostEqual(
            float(res_sm["loss_aux"].item()), float(exp_aux_loss.item()), places=6
        )

        # Verify changing ONLY col 2 produces exact unsmoothed BCE delta regardless of eps
        aux_mod_q = aux_orig.clone()
        aux_mod_q[:, 2] = 0.5
        res_mod_q_eps0 = model.compute_value_heads_loss(
            out,
            torch.full((bsz,), 0.5),
            torch.full((bsz,), 40.0),
            aux_mod_q,
            loss_cfg=CraftV1LossConfig(aux_label_smoothing=0.0),
        )
        res_orig_eps0 = model.compute_value_heads_loss(
            out,
            torch.full((bsz,), 0.5),
            torch.full((bsz,), 40.0),
            aux_orig,
            loss_cfg=CraftV1LossConfig(aux_label_smoothing=0.0),
        )
        res_mod_q_eps = model.compute_value_heads_loss(
            out,
            torch.full((bsz,), 0.5),
            torch.full((bsz,), 40.0),
            aux_mod_q,
            loss_cfg=CraftV1LossConfig(aux_label_smoothing=0.20),
        )
        res_orig_eps = model.compute_value_heads_loss(
            out,
            torch.full((bsz,), 0.5),
            torch.full((bsz,), 40.0),
            aux_orig,
            loss_cfg=CraftV1LossConfig(aux_label_smoothing=0.20),
        )
        # Since BCE is linear in target, delta from changing col 2 must be invariant to eps!
        delta_eps0 = float((res_mod_q_eps0["loss_aux"] - res_orig_eps0["loss_aux"]).item())
        delta_eps = float((res_mod_q_eps["loss_aux"] - res_orig_eps["loss_aux"]).item())
        self.assertAlmostEqual(delta_eps0, delta_eps, places=6)

        # Verify broken_policy_weight strictly reads unsmoothed aux_targets[:, 0] < 0.5
        # and supports both batch dict and kwarg invocation of compute_v1_loss.
        legal = torch.ones(bsz, 38, dtype=torch.bool)
        pi = torch.zeros(bsz, 38)
        pi[:4, 0] = 1.0
        pi[4:, 1] = 1.0
        batch = {
            "policy_target": pi,
            "legal_mask": legal,
            "z_mc": torch.tensor([0.9, 0.8, 0.7, 0.6, 0.0, 0.0, 0.0, 0.0]),
            "v_mix": torch.tensor([0.85, 0.75, 0.65, 0.55, 0.1, 0.1, 0.1, 0.1]),
            "steps_rem": torch.linspace(10.0, 80.0, bsz),
            "aux_targets": aux_orig,
            "is_full_search": torch.ones(bsz, dtype=torch.uint8),
        }
        tot_batch, m_batch = compute_v1_loss(
            model, out, batch, CraftV1LossConfig(aux_label_smoothing=0.02, broken_policy_weight=0.5)
        )
        tot_kw, m_kw = compute_v1_loss(
            model,
            out,
            policy_target=pi,
            legal_mask=legal,
            z_mc=batch["z_mc"],
            v_mix=batch["v_mix"],
            steps_rem=batch["steps_rem"],
            aux_targets=aux_orig,
            is_full_search=batch["is_full_search"],
            loss_cfg=CraftV1LossConfig(aux_label_smoothing=0.02, broken_policy_weight=0.5),
        )
        self.assertAlmostEqual(float(tot_batch.item()), float(tot_kw.item()), places=6)
        # Policy loss must be strictly invariant to aux_label_smoothing!
        _, m_big_sm = compute_v1_loss(
            model, out, batch, CraftV1LossConfig(aux_label_smoothing=0.40, broken_policy_weight=0.5)
        )
        self.assertAlmostEqual(
            float(m_batch["loss_policy"].item()), float(m_big_sm["loss_policy"].item()), places=6
        )

    def test_optimizer_step_works_for_both_model_a_and_model_b(self) -> None:
        torch.manual_seed(42)
        for cfg in (
            CraftV1Config.old_in_icxv(hidden_dim=64, num_blocks=2),
            CraftV1Config.new_clean_icxv(hidden_dim=64, num_blocks=2),
        ):
            model = CraftV1Net(cfg)
            opt = build_muon_adamw_optimizer(model)
            x = torch.randn(8, 128)
            out = model(x)
            batch = {
                "policy_target": torch.full((8, 38), 1.0 / 38.0),
                "legal_mask": torch.ones(8, 38, dtype=torch.bool),
                "z_mc": torch.rand(8),
                "v_mix": torch.rand(8),
                "steps_rem": torch.rand(8) * 100.0,
                "aux_targets": torch.rand(8, 6),
                "is_full_search": torch.ones(8, dtype=torch.uint8),
            }
            loss, _ = compute_v1_loss(model, out, batch, CraftV1LossConfig())
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.assertTrue(torch.isfinite(loss).item())
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p).all().item())


class TestDualArchExportAndVerify(unittest.TestCase):
    def test_export_and_verify_model_a_no_film_scalar_fp32_and_fp16(self) -> None:
        torch.manual_seed(101)
        model_a = CraftV1Net(CraftV1Config.old_in_icxv(hidden_dim=192, num_blocks=3))
        with tempfile.TemporaryDirectory() as td:
            for dt in ("fp32", "fp16"):
                p = Path(td) / f"model_a_{dt}.icxv"
                export_icxv(model_a, p, weight_dtype=dt, metadata={"arch": "model_a"})
                parsed = parse_icxv_file(p)
                hdr = parsed.header

                # Header & TLV checks for Model A
                self.assertFalse(hdr.has_film)
                self.assertEqual(hdr.flags, FLAG_HAS_HEAD_ACT)
                self.assertIsNone(parsed.film_spec)
                self.assertEqual(hdr.tlv_count, 4)  # ACTION_TABLE, FEATURE_SCHEMA, HEAD_SPEC, METADATA_JSON
                self.assertEqual(hdr.hidden_dim, 192)
                self.assertEqual(hdr.ff_dim, 192)
                self.assertEqual(hdr.num_blocks, 3)
                self.assertEqual(hdr.num_actions, 38)
                self.assertEqual(hdr.num_value_logits, 8)
                self.assertEqual(
                    hdr.tensor_offset + hdr.tensor_bytes + ICXV_TRAILER_SIZE, p.stat().st_size
                )
                self.assertNotIn("film.fc1.weight", parsed.tensors)

                # HEAD_SPEC checks: 8 scalar Sigmoid heads, U_RAW=[0,1], E_STEPS=[0,160]
                self.assertEqual(len(parsed.head_spec), 8)
                u_h, s_h = parsed.head_spec[0], parsed.head_spec[1]
                self.assertEqual((u_h.head_kind, u_h.offset, u_h.dim, u_h.transform), (1, 0, 1, TRANSFORM_SIGMOID))
                self.assertAlmostEqual(u_h.range_min, 0.0, places=6)
                self.assertAlmostEqual(u_h.range_max, 1.0, places=6)
                self.assertEqual((s_h.head_kind, s_h.offset, s_h.dim, s_h.transform), (4, 1, 1, TRANSFORM_SIGMOID))
                self.assertAlmostEqual(s_h.range_min, 0.0, places=6)
                self.assertAlmostEqual(s_h.range_max, 160.0, places=6)
                for idx, entry in enumerate(parsed.head_spec[2:], start=2):
                    self.assertEqual(entry.offset, idx)
                    self.assertEqual(entry.dim, 1)
                    self.assertEqual(entry.transform, TRANSFORM_SIGMOID)

                rep = verify_against_pytorch(p, model_a, num_samples=16, seed=77)
                self.assertLess(rep["exact_math_err"], 1e-4)
                self.assertEqual(rep["root_fold_max_err"], 0.0)
                if dt == "fp32":
                    self.assertLess(rep["policy_max_err"], 1e-5)
                    self.assertLess(rep["value_max_err"], 1e-5)
                    self.assertLess(rep["u_max_err"], 1e-5)
                    self.assertLess(rep["steps_max_err"], 1e-3)
                    self.assertLess(rep["aux_max_err"], 1e-5)

    def test_export_and_verify_model_b_film_hl_gauss_dynamic_bounds_fp32_and_fp16(self) -> None:
        torch.manual_seed(202)
        for cfg, exp_u_min, exp_u_max in (
            (CraftV1Config.new_clean_icxv(hidden_dim=192, num_blocks=4), -0.08, 1.08),
            (
                CraftV1Config.new_clean_icxv(
                    hidden_dim=128, num_blocks=2, u_min=-0.10, u_max=1.10
                ),
                -0.10,
                1.10,
            ),
        ):
            model_b = CraftV1Net(cfg)
            _init_nonzero_film(model_b)
            with tempfile.TemporaryDirectory() as td:
                for dt in ("fp32", "fp16"):
                    p = Path(td) / f"model_b_{cfg.hidden_dim}_{dt}.icxv"
                    export_icxv(model_b, p, weight_dtype=dt, metadata={"arch": "model_b"})
                    parsed = parse_icxv_file(p)
                    hdr = parsed.header

                    self.assertTrue(hdr.has_film)
                    self.assertEqual(hdr.flags, FLAG_HAS_FILM | FLAG_HAS_HEAD_ACT)
                    self.assertIsNotNone(parsed.film_spec)
                    self.assertEqual(hdr.tlv_count, 5)
                    self.assertEqual(hdr.num_value_logits, 38)

                    # Dynamic u_min/u_max written in HEAD_SPEC
                    u_h, s_h = parsed.head_spec[0], parsed.head_spec[1]
                    self.assertEqual(
                        (u_h.head_kind, u_h.offset, u_h.dim, u_h.transform),
                        (1, 0, 16, TRANSFORM_HLGAUSS_UNIFORM),
                    )
                    self.assertAlmostEqual(u_h.range_min, exp_u_min, places=5)
                    self.assertAlmostEqual(u_h.range_max, exp_u_max, places=5)
                    self.assertEqual(
                        (s_h.head_kind, s_h.offset, s_h.dim, s_h.transform),
                        (4, 16, 16, TRANSFORM_HLGAUSS_UNIFORM),
                    )
                    self.assertAlmostEqual(s_h.range_min, 0.0, places=5)
                    self.assertAlmostEqual(s_h.range_max, 160.0, places=5)

                    rep = verify_against_pytorch(p, model_b, num_samples=16, seed=88)
                    self.assertLess(rep["exact_math_err"], 1e-4)
                    self.assertLess(rep["root_fold_max_err"], 1e-5)
                    if dt == "fp32":
                        self.assertLess(rep["policy_max_err"], 1e-5)
                        self.assertLess(rep["value_max_err"], 1e-5)
                        self.assertLess(rep["u_max_err"], 1e-5)
                        self.assertLess(rep["steps_max_err"], 1e-3)
                        self.assertLess(rep["aux_max_err"], 1e-5)

    def test_hl_gauss_ordinal_smooth_and_z_loss_apply_only_to_hl_gauss(self) -> None:
        torch.manual_seed(17)
        x = torch.randn(12, 128)
        u_t = torch.rand(12)
        s_t = torch.rand(12) * 120.0
        aux_t = torch.rand(12, 6)

        cfg_reg = CraftV1LossConfig(hl_ord_smooth_weight=2e-3, hl_z_loss_weight=5e-4)
        cfg_zero = CraftV1LossConfig(hl_ord_smooth_weight=0.0, hl_z_loss_weight=0.0)

        # Model A (scalar): HL-Gauss regularizers must contribute strictly 0.0
        ma = CraftV1Net(CraftV1Config.old_in_icxv(hidden_dim=32, num_blocks=1))
        out_a = ma(x)
        la_reg = ma.compute_value_heads_loss(out_a, u_t, s_t, aux_t, loss_cfg=cfg_reg)
        la_zero = ma.compute_value_heads_loss(out_a, u_t, s_t, aux_t, loss_cfg=cfg_zero)
        self.assertAlmostEqual(
            float(la_reg["loss_value_total"].item()),
            float(la_zero["loss_value_total"].item()),
            places=7,
        )

        # Model B (hl_gauss): HL-Gauss regularizers must add exact positive smooth + Z-loss penalty
        mb = CraftV1Net(CraftV1Config.new_clean_icxv(hidden_dim=32, num_blocks=1))
        out_b = mb(x)
        lb_reg = mb.compute_value_heads_loss(out_b, u_t, s_t, aux_t, loss_cfg=cfg_reg)
        lb_zero = mb.compute_value_heads_loss(out_b, u_t, s_t, aux_t, loss_cfg=cfg_zero)
        w_u = mb.value_head.weight[: mb.u_dim].float()
        exp_smooth = (w_u[1:] - w_u[:-1]).pow(2).mean()
        exp_z = torch.logsumexp(out_b["u_logits"].float(), dim=-1).pow(2).mean()
        exp_delta = 2e-3 * exp_smooth + 5e-4 * exp_z
        actual_delta = lb_reg["loss_value_total"] - lb_zero["loss_value_total"]
        self.assertGreater(float(actual_delta.item()), 0.0)
        self.assertAlmostEqual(float(actual_delta.item()), float(exp_delta.item()), places=6)


if __name__ == "__main__":
    unittest.main()
