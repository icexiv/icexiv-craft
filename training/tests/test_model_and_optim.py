"""Unit tests for v1 model architecture, HL-Gauss boundaries, Playout Cap, and Muon/WSD/SWA/EMA/Soup."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from training.model import (
    CraftV1Config,
    CraftV1LossConfig,
    CraftV1Net,
    HLGaussCodec,
    apply_ln_with_optional_film,
    compute_v1_loss,
    fold_ln_with_film,
)
from training.optim import (
    OnlineEMA,
    TailSWA,
    WSDScheduler,
    average_state_dicts,
    build_muon_adamw_optimizer,
    merge_checkpoint_soup,
    partition_v1_parameters,
    zeropower_via_newtonschulz5,
)


class TestModelAndLoss(unittest.TestCase):
    def test_preln_silu_and_swiglu_forward_and_zero_init_film(self) -> None:
        torch.manual_seed(0)
        for backbone, exp_ff in [("preln_silu", 256), ("preln_swiglu", 176)]:
            cfg = CraftV1Config(backbone=backbone, hidden_dim=256, num_blocks=4)
            model = CraftV1Net(cfg)
            self.assertEqual(model.ff_dim, exp_ff)
            self.assertIsNotNone(model.film)
            # Zero-initialized FiLM fc2 must produce exact zeros at step 0
            x = torch.randn(8, 128)
            cond = x[:, model.film.cond_indices]
            dg, db = model.film(cond)
            self.assertEqual(dg.shape, (8, 5, 256))
            self.assertEqual(db.shape, (8, 5, 256))
            self.assertEqual(float(dg.abs().max().item()), 0.0)
            self.assertEqual(float(db.abs().max().item()), 0.0)

            out = model(x)
            self.assertEqual(out["policy_logits"].shape, (8, 38))
            self.assertEqual(out["value_logits"].shape, (8, 38))
            self.assertEqual(out["u_logits"].shape, (8, 16))
            self.assertEqual(out["steps_logits"].shape, (8, 16))
            self.assertEqual(out["aux_logits"].shape, (8, 6))

            dec = model.predict_decoded(x)
            self.assertTrue(((dec["u_raw"] >= 0.0) & (dec["u_raw"] <= 1.0)).all())
            self.assertTrue(((dec["e_steps"] >= 0.0) & (dec["e_steps"] <= 160.0)).all())

    def test_film_root_folding_algebraic_equivalence(self) -> None:
        torch.manual_seed(42)
        ln = torch.nn.LayerNorm(64, eps=1e-5)
        torch.nn.init.normal_(ln.weight, mean=1.0, std=0.2)
        torch.nn.init.normal_(ln.bias, mean=0.0, std=0.2)
        x = torch.randn(16, 64)
        dg = 0.5 * torch.tanh(torch.randn(64))
        db = 0.5 * torch.tanh(torch.randn(64))

        y_direct = apply_ln_with_optional_film(x, ln, dg.unsqueeze(0), db.unsqueeze(0))
        eff_g, eff_b = fold_ln_with_film(ln, dg, db)
        y_folded = torch.nn.functional.layer_norm(x, (64,), eff_g, eff_b, eps=1e-5)
        max_diff = float((y_direct - y_folded).abs().max().item())
        self.assertLess(max_diff, 1e-6)

    def test_hl_gauss_boundaries_and_decoding(self) -> None:
        hl_u = HLGaussCodec(0.0, 1.0, num_bins=16, sigma_ratio=0.75)
        self.assertAlmostEqual(float(hl_u.centers[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(hl_u.centers[-1].item()), 1.0, places=6)

        y_u = torch.tensor([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
        p_u = hl_u.target_probs(y_u)
        self.assertEqual(p_u.shape, (7, 16))
        self.assertTrue(torch.allclose(p_u.sum(dim=-1), torch.ones(7), atol=1e-6))
        self.assertTrue((p_u > 0).all())
        # Clamped boundary targets match exact boundary distributions
        self.assertTrue(torch.allclose(p_u[0], p_u[1], atol=1e-6))
        self.assertTrue(torch.allclose(p_u[5], p_u[6], atol=1e-6))
        # Interior point 0.5 has exact expectation 0.5
        e_mid = float((p_u[3] * hl_u.centers).sum().item())
        self.assertAlmostEqual(e_mid, 0.5, places=5)
        # Boundary points remain well-calibrated without massive truncation drift
        e_zero = float((p_u[1] * hl_u.centers).sum().item())
        e_one = float((p_u[5] * hl_u.centers).sum().item())
        self.assertLess(e_zero, 0.04)
        self.assertGreater(e_one, 0.96)

        # Model defaults: U_raw uses micro-expanded support [-0.04, 1.04] with sigma_ratio=0.60
        # (cutting {0,1} endpoint bias from ±0.0246 to ~0.002 while keeping smooth interior gradients),
        # while E_steps keeps [0, 160] with sigma_ratio=0.75.
        net = CraftV1Net(CraftV1Config(hidden_dim=32, num_blocks=1))
        self.assertAlmostEqual(net.hl_u.v_min, -0.04, places=6)
        self.assertAlmostEqual(net.hl_u.v_max, 1.04, places=6)
        self.assertAlmostEqual(net.hl_u.sigma_ratio, 0.60, places=6)
        self.assertAlmostEqual(net.hl_steps.sigma_ratio, 0.75, places=6)
        p_net_u = net.hl_u.target_probs(torch.tensor([0.0, 0.5, 1.0]))
        e_net_zero = float((p_net_u[0] * net.hl_u.centers).sum().item())
        e_net_mid = float((p_net_u[1] * net.hl_u.centers).sum().item())
        e_net_one = float((p_net_u[2] * net.hl_u.centers).sum().item())
        self.assertLess(abs(e_net_zero), 0.005)
        self.assertAlmostEqual(e_net_mid, 0.5, places=5)
        self.assertLess(abs(e_net_one - 1.0), 0.005)

        hl_s = HLGaussCodec(0.0, 160.0, num_bins=16, sigma_ratio=0.75)
        self.assertAlmostEqual(float(hl_s.centers[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(hl_s.centers[-1].item()), 160.0, places=5)
        y_s = torch.tensor([0.0, 80.0, 120.0, 160.0, 200.0])
        p_s = hl_s.target_probs(y_s)
        self.assertTrue(torch.allclose(p_s.sum(dim=-1), torch.ones(5), atol=1e-6))
        self.assertAlmostEqual(float((p_s[1] * hl_s.centers).sum().item()), 80.0, places=3)
        self.assertTrue(torch.allclose(p_s[3], p_s[4], atol=1e-6))

    def test_playout_cap_masks_policy_gradient_strictly(self) -> None:
        torch.manual_seed(7)
        model = CraftV1Net(CraftV1Config(backbone="preln_silu", hidden_dim=64, num_blocks=2))
        bsz = 16
        x = torch.randn(bsz, 128)
        legal = torch.ones(bsz, 38, dtype=torch.bool)
        pi = torch.full((bsz, 38), 1.0 / 38.0)
        z_mc = torch.rand(bsz)
        v_mix = torch.rand(bsz)
        steps = torch.rand(bsz) * 150.0
        aux = torch.rand(bsz, 6)

        # Case 1: ALL samples are fast-search (is_full_search == 0)
        # Policy head MUST receive strictly 0 gradient while value head gets non-zero gradient!
        model.zero_grad()
        out = model(x)
        loss0, m0 = compute_v1_loss(
            model,
            out,
            policy_target=pi,
            legal_mask=legal,
            z_mc=z_mc,
            v_mix=v_mix,
            steps_rem=steps,
            aux_targets=aux,
            is_full_search=torch.zeros(bsz, dtype=torch.uint8),
        )
        loss0.backward()
        self.assertEqual(float(m0["loss_policy"].item()), 0.0)
        self.assertEqual(float(model.policy_head.weight.grad.abs().max().item()), 0.0)
        self.assertEqual(float(model.policy_head.bias.grad.abs().max().item()), 0.0)
        self.assertGreater(float(model.value_head.weight.grad.abs().max().item()), 0.0)

        # Case 2: Mixed Playout Cap (half full-search) -> policy head gets non-zero gradient
        model.zero_grad()
        out = model(x)
        full_flags = torch.tensor([1, 0] * (bsz // 2), dtype=torch.uint8)
        loss1, m1 = compute_v1_loss(
            model,
            out,
            policy_target=pi,
            legal_mask=legal,
            z_mc=z_mc,
            v_mix=v_mix,
            steps_rem=steps,
            aux_targets=aux,
            is_full_search=full_flags,
        )
        loss1.backward()
        self.assertGreater(float(m1["loss_policy"].item()), 0.0)
        self.assertGreater(float(model.policy_head.weight.grad.abs().max().item()), 0.0)

    def test_mix_alpha_value_blending(self) -> None:
        torch.manual_seed(9)
        model = CraftV1Net(CraftV1Config(backbone="preln_silu", hidden_dim=64, num_blocks=2))
        x = torch.randn(8, 128)
        out = model(x)
        legal = torch.ones(8, 38, dtype=torch.bool)
        pi = torch.full((8, 38), 1.0 / 38.0)
        z_mc = torch.zeros(8)
        v_mix = torch.ones(8)
        steps = torch.full((8,), 50.0)
        aux = torch.full((8, 6), 0.5)
        flags = torch.ones(8, dtype=torch.uint8)

        _, m_mc = compute_v1_loss(
            model, out, policy_target=pi, legal_mask=legal, z_mc=z_mc, v_mix=v_mix,
            steps_rem=steps, aux_targets=aux, is_full_search=flags,
            loss_cfg=CraftV1LossConfig(mix_alpha=0.0),
        )
        _, m_vmix = compute_v1_loss(
            model, out, policy_target=pi, legal_mask=legal, z_mc=z_mc, v_mix=v_mix,
            steps_rem=steps, aux_targets=aux, is_full_search=flags,
            loss_cfg=CraftV1LossConfig(mix_alpha=1.0),
        )
        # Verify loss_u matches direct HL-Gauss on z_mc (0) vs v_mix (1)
        self.assertAlmostEqual(
            float(m_mc["loss_u"].item()),
            float(model.hl_u.loss(out["u_logits"], z_mc).item()),
            places=5,
        )
        self.assertAlmostEqual(
            float(m_vmix["loss_u"].item()),
            float(model.hl_u.loss(out["u_logits"], v_mix).item()),
            places=5,
        )

    def test_broken_policy_weight_scales_only_policy_loss(self) -> None:
        torch.manual_seed(17)
        model = CraftV1Net(CraftV1Config(backbone="preln_silu", hidden_dim=32, num_blocks=1))
        bsz = 8
        x = torch.randn(bsz, 128)
        out = model(x)
        legal = torch.ones(bsz, 38, dtype=torch.bool)
        # Distinct policy targets on completed (first 4) vs broken (last 4) samples so weighted avg shifts
        pi = torch.zeros(bsz, 38)
        pi[:4, 0] = 1.0
        pi[4:, 1] = 1.0
        z_mc = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.0, 0.0, 0.0, 0.0])
        v_mix = z_mc.clone()
        steps = torch.linspace(5.0, 40.0, bsz)
        aux = torch.zeros(bsz, 6)
        aux[:4, 0] = 1.0  # p_comp = 1.0 (completed)
        aux[4:, 0] = 0.0  # p_comp = 0.0 (broken)
        flags = torch.ones(bsz, dtype=torch.uint8)

        _, m_unw = compute_v1_loss(
            model,
            out,
            policy_target=pi,
            legal_mask=legal,
            z_mc=z_mc,
            v_mix=v_mix,
            steps_rem=steps,
            aux_targets=aux,
            is_full_search=flags,
            loss_cfg=CraftV1LossConfig(broken_policy_weight=1.0),
        )
        _, m_bpw = compute_v1_loss(
            model,
            out,
            policy_target=pi,
            legal_mask=legal,
            z_mc=z_mc,
            v_mix=v_mix,
            steps_rem=steps,
            aux_targets=aux,
            is_full_search=flags,
            loss_cfg=CraftV1LossConfig(broken_policy_weight=0.50),
        )
        # Value, steps, and aux losses MUST remain 100% unbiased (identical!)
        self.assertAlmostEqual(float(m_unw["loss_u"].item()), float(m_bpw["loss_u"].item()), places=6)
        self.assertAlmostEqual(float(m_unw["loss_steps"].item()), float(m_bpw["loss_steps"].item()), places=6)
        self.assertAlmostEqual(float(m_unw["loss_aux"].item()), float(m_bpw["loss_aux"].item()), places=6)
        # Policy loss reflects broken-sample downweighting (distinct targets -> different weighted mean)
        self.assertNotAlmostEqual(
            float(m_unw["loss_policy"].item()), float(m_bpw["loss_policy"].item()), places=5
        )


class TestOptimAndSchedules(unittest.TestCase):
    def test_muon_newton_schulz_orthogonality_and_param_groups(self) -> None:
        torch.manual_seed(123)
        G = torch.randn(176, 256)
        O = zeropower_via_newtonschulz5(G, steps=5)
        self.assertEqual(O.shape, G.shape)
        # Rows of tall/wide matrix should be nearly orthonormal (O @ O^T ≈ I)
        gram = O @ O.T
        eye = torch.eye(176)
        self.assertLess(float((gram - eye).abs().mean().item()), 0.05)

        model = CraftV1Net(CraftV1Config(backbone="preln_swiglu", hidden_dim=256, num_blocks=4))
        parts = partition_v1_parameters(model)
        # 4 SwiGLU blocks x 2 matrices (gate_up, down) = 8 Muon matrices
        self.assertEqual(len(parts["muon_blocks_2d"]), 8)
        # 2 FiLM 2D matrices (fc1, fc2)
        self.assertEqual(len(parts["adamw_film_2d"]), 2)
        # 1 value_head 2D matrix
        self.assertEqual(len(parts["adamw_value_head_2d"]), 1)
        # 2 other 2D matrices (stem, policy_head)
        self.assertEqual(len(parts["adamw_other_2d"]), 2)

        opt = build_muon_adamw_optimizer(model, muon_lr=1.2e-2, adamw_lr=1.5e-3, film_weight_decay=1e-2)
        by_name = {g["name"]: g for g in opt.param_groups}
        self.assertTrue(by_name["muon_blocks_2d"]["is_muon"])
        self.assertAlmostEqual(by_name["muon_blocks_2d"]["lr"], 1.2e-2)
        self.assertAlmostEqual(by_name["muon_blocks_2d"]["weight_decay"], 2e-2)
        self.assertFalse(by_name["adamw_film_2d"]["is_muon"])
        self.assertAlmostEqual(by_name["adamw_film_2d"]["weight_decay"], 1e-2)
        self.assertAlmostEqual(by_name["adamw_value_head_2d"]["weight_decay"], 1e-2)
        self.assertAlmostEqual(by_name["adamw_other_2d"]["weight_decay"], 3e-3)
        self.assertAlmostEqual(by_name["adamw_1d"]["weight_decay"], 0.0)

        opt_custom = build_muon_adamw_optimizer(
            model, muon_weight_decay=2.5e-2, value_head_weight_decay=8e-3, weight_decay=5e-4
        )
        by_custom = {g["name"]: g for g in opt_custom.param_groups}
        self.assertAlmostEqual(by_custom["muon_blocks_2d"]["weight_decay"], 2.5e-2)
        self.assertAlmostEqual(by_custom["adamw_value_head_2d"]["weight_decay"], 8e-3)
        self.assertAlmostEqual(by_custom["adamw_other_2d"]["weight_decay"], 5e-4)

    def test_wsd_resume_and_standalone_decay(self) -> None:
        model = CraftV1Net(CraftV1Config(hidden_dim=64, num_blocks=2))
        opt = build_muon_adamw_optimizer(model)
        sched = WSDScheduler(opt, total_steps=100, warmup_frac=0.05, stable_frac=0.75, min_lr_ratio=0.02)

        # Warmup at step 0 -> 1/5 = 0.2
        self.assertAlmostEqual(sched.lr_scale(0), 0.2, places=6)
        # Stable at step 50 -> 1.0
        self.assertAlmostEqual(sched.lr_scale(50), 1.0, places=6)
        # Mid-decay at step 90 -> 0.51
        self.assertAlmostEqual(sched.lr_scale(90), 0.51, places=6)
        # End at step 100 -> 0.02
        self.assertAlmostEqual(sched.lr_scale(100), 0.02, places=6)

        for _ in range(40):
            sched.step()
        saved = sched.state_dict()
        sched2 = WSDScheduler(opt, total_steps=10)
        sched2.load_state_dict(saved)
        self.assertEqual(sched2.step_count, 40)
        self.assertAlmostEqual(sched2.lr_scale(), 1.0, places=6)

        # Pull standalone cooldown of 20 steps from stable phase
        sched2.enter_decay_phase(20)
        self.assertTrue(sched2.in_decay_phase)
        self.assertAlmostEqual(sched2.lr_scale(), 1.0, places=6)
        for _ in range(10):
            sched2.step()
        self.assertAlmostEqual(sched2.lr_scale(), 0.51, places=6)
        for _ in range(10):
            sched2.step()
        self.assertAlmostEqual(sched2.lr_scale(), 0.02, places=6)

        # Multi-round linear segment annealing + state_dict round-trip
        sched2.enter_linear_segment(1.0, 0.51, 10)
        self.assertAlmostEqual(sched2.lr_scale(), 1.0, places=6)
        for _ in range(5):
            sched2.step()
        self.assertAlmostEqual(sched2.lr_scale(), 0.755, places=6)
        saved_seg = sched2.state_dict()
        sched3 = WSDScheduler(opt, total_steps=10)
        sched3.load_state_dict(saved_seg)
        for _ in range(5):
            sched3.step()
        self.assertAlmostEqual(sched3.lr_scale(), 0.51, places=6)

    def test_tail_swa_online_ema_and_model_soup(self) -> None:
        cfg = CraftV1Config(hidden_dim=32, num_blocks=1)
        m1 = CraftV1Net(cfg)
        m2 = CraftV1Net(cfg)
        with torch.no_grad():
            for p in m1.parameters():
                p.fill_(1.0)
            for p in m2.parameters():
                p.fill_(3.0)

        swa = TailSWA()
        swa.update(m1)
        swa.update(m2)
        self.assertEqual(swa.num_averaged, 2)
        avg = swa.averaged_state_dict()
        self.assertTrue(torch.allclose(avg["stem.weight"], torch.full_like(avg["stem.weight"], 2.0)))

        ema = OnlineEMA(m1, decay=0.9, warmup=False)
        ema.update(m2)
        ema_sd = ema.export_state_dict()
        self.assertTrue(
            torch.allclose(ema_sd["stem.weight"], torch.full_like(ema_sd["stem.weight"], 1.2), atol=1e-6)
        )

        # Model Soup weighted merge via disk checkpoints
        with tempfile.TemporaryDirectory() as td:
            c1 = Path(td) / "c1.pt"
            c2 = Path(td) / "c2.pt"
            out = Path(td) / "soup.pt"
            torch.save({"model_state_dict": m1.state_dict()}, c1)
            torch.save({"model_state_dict": m2.state_dict()}, c2)
            merged = merge_checkpoint_soup([c1, c2], out, weights=[1.0, 3.0])
            self.assertTrue(out.exists())
            expected = 0.25 * 1.0 + 0.75 * 3.0  # 2.5
            self.assertTrue(
                torch.allclose(
                    merged["model_state_dict"]["stem.weight"],
                    torch.full_like(m1.stem.weight, expected),
                    atol=1e-6,
                )
            )
            uniform = average_state_dicts([m1.state_dict(), m2.state_dict()])
            self.assertTrue(torch.allclose(uniform["stem.weight"], torch.full_like(m1.stem.weight, 2.0)))

    def test_average_state_dicts_rejects_negative_or_nonfinite_weights(self) -> None:
        cfg = CraftV1Config(hidden_dim=16, num_blocks=1)
        m1 = CraftV1Net(cfg)
        m2 = CraftV1Net(cfg)
        with self.assertRaises(ValueError):
            average_state_dicts([m1.state_dict(), m2.state_dict()], weights=[-0.5, 1.5])
        with self.assertRaises(ValueError):
            average_state_dicts([m1.state_dict(), m2.state_dict()], weights=[float("nan"), 1.0])
        with self.assertRaises(ValueError):
            average_state_dicts([m1.state_dict(), m2.state_dict()], weights=[0.0, 0.0])

    def test_merge_checkpoint_soup_unwraps_train_loop_swa_and_ema(self) -> None:
        from training.train_loop import TrainConfig, save_training_checkpoint

        cfg = CraftV1Config(hidden_dim=32, num_blocks=1)
        m1, m2 = CraftV1Net(cfg), CraftV1Net(cfg)
        m_swa1, m_swa2 = CraftV1Net(cfg), CraftV1Net(cfg)
        m_ema1, m_ema2 = CraftV1Net(cfg), CraftV1Net(cfg)
        with torch.no_grad():
            for p in m1.parameters():
                p.fill_(10.0)
            for p in m2.parameters():
                p.fill_(20.0)
            for p in m_swa1.parameters():
                p.fill_(2.0)
            for p in m_swa2.parameters():
                p.fill_(6.0)
            for p in m_ema1.parameters():
                p.fill_(1.0)
            for p in m_ema2.parameters():
                p.fill_(5.0)

        swa1, swa2 = TailSWA(), TailSWA()
        swa1.update(m_swa1)
        swa2.update(m_swa2)
        ema1 = OnlineEMA(m_ema1, decay=0.99, warmup=False)
        ema2 = OnlineEMA(m_ema2, decay=0.99, warmup=False)

        opt1 = build_muon_adamw_optimizer(m1)
        opt2 = build_muon_adamw_optimizer(m2)
        sch1 = WSDScheduler(opt1, total_steps=10)
        sch2 = WSDScheduler(opt2, total_steps=10)
        tcfg = TrainConfig(train_shards=("dummy.azshard",))

        with tempfile.TemporaryDirectory() as td:
            c1 = Path(td) / "ckpt1.pt"
            c2 = Path(td) / "ckpt2.pt"
            c_empty = Path(td) / "ckpt_empty_swa.pt"
            save_training_checkpoint(
                c1, model=m1, optimizer=opt1, scheduler=sch1, swa=swa1, ema=ema1,
                epoch=5, global_step=50, cfg=tcfg,
            )
            save_training_checkpoint(
                c2, model=m2, optimizer=opt2, scheduler=sch2, swa=swa2, ema=ema2,
                epoch=6, global_step=60, cfg=tcfg,
            )
            save_training_checkpoint(
                c_empty, model=m1, optimizer=opt1, scheduler=sch1, swa=TailSWA(), ema=ema1,
                epoch=1, global_step=10, cfg=tcfg,
            )

            # Merge swa_state_dict (weights 1:3 -> 0.25*2 + 0.75*6 = 5.0)
            out_swa = Path(td) / "soup_swa.pt"
            res_swa = merge_checkpoint_soup(
                [c1, c2], out_swa, weights=[1.0, 3.0], state_key="swa_state_dict"
            )
            self.assertEqual(res_swa["soup_state_key"], "swa_state_dict")
            self.assertTrue(
                torch.allclose(
                    res_swa["model_state_dict"]["stem.weight"],
                    torch.full_like(m1.stem.weight, 5.0),
                    atol=1e-6,
                )
            )
            self.assertEqual(res_swa["swa_state_dict"]["num_averaged"], 2)
            self.assertTrue(
                torch.allclose(
                    res_swa["swa_state_dict"]["avg_state"]["stem.weight"],
                    torch.full_like(m1.stem.weight, 5.0),
                    atol=1e-6,
                )
            )

            # Merge ema_state_dict (uniform -> (1 + 5)/2 = 3.0)
            out_ema = Path(td) / "soup_ema.pt"
            res_ema = merge_checkpoint_soup([c1, c2], out_ema, state_key="ema_state_dict")
            self.assertEqual(res_ema["soup_state_key"], "ema_state_dict")
            self.assertTrue(
                torch.allclose(
                    res_ema["model_state_dict"]["stem.weight"],
                    torch.full_like(m1.stem.weight, 3.0),
                    atol=1e-6,
                )
            )
            self.assertTrue(
                torch.allclose(
                    res_ema["ema_state_dict"]["shadow"]["stem.weight"],
                    torch.full_like(m1.stem.weight, 3.0),
                    atol=1e-6,
                )
            )

            # Empty/None swa_state_dict['avg_state'] MUST raise ValueError
            with self.assertRaises(ValueError):
                merge_checkpoint_soup(
                    [c_empty, c2], Path(td) / "bad.pt", state_key="swa_state_dict"
                )

    def test_train_loop_cooldown_resets_swa_by_default(self) -> None:
        from training.shard_format import generate_synthetic_shard
        from training.train_loop import TrainConfig, run_training

        with tempfile.TemporaryDirectory() as td:
            shard = Path(td) / "train.azshard"
            generate_synthetic_shard(shard, 64, seed=5)

            run1 = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(Path(td) / "r1"),
                    backbone="preln_silu",
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=4,
                    batch_size=32,
                    precision="fp32",
                    swa_start_frac=0.5,
                    export_dtypes=(),
                    verify_exports=False,
                    device="cpu",
                )
            )
            self.assertGreaterEqual(run1["swa_snapshots"], 2)

            # Resuming with cooldown_steps > 0 automatically resets SWA to only cooldown epochs (2)
            run2 = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(Path(td) / "r2"),
                    backbone="preln_silu",
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=2,
                    batch_size=32,
                    precision="fp32",
                    resume_from=run1["checkpoint_path"],
                    cooldown_steps=4,
                    export_dtypes=(),
                    verify_exports=False,
                    device="cpu",
                )
            )
            self.assertEqual(run2["swa_snapshots"], 2)

            # Explicit reset_swa=False preserves prior SWA snapshots across cooldown
            run3 = run_training(
                TrainConfig(
                    train_shards=(str(shard),),
                    out_dir=str(Path(td) / "r3"),
                    backbone="preln_silu",
                    hidden_dim=32,
                    num_blocks=1,
                    epochs=2,
                    batch_size=32,
                    precision="fp32",
                    resume_from=run1["checkpoint_path"],
                    cooldown_steps=4,
                    reset_swa=False,
                    export_dtypes=(),
                    verify_exports=False,
                    device="cpu",
                )
            )
            self.assertEqual(run3["swa_snapshots"], run1["swa_snapshots"] + 2)


if __name__ == "__main__":
    unittest.main()
