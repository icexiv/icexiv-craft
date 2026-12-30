"""Muon + AdamW hybrid optimizer, WSD scheduler, Tail SWA, Online EMA, and Model Soup.

Implements the Track A optimal optimization recipe:
  - Muon (5-step Newton-Schulz orthogonalization + Moonlight RMS scaling
    `0.2 * sqrt(max(m, n))`, default lr=1.2e-2) applied strictly to 2D hidden
    trunk block matrices (`blocks.*.fc1/fc2/gate_up/down.weight`).
  - AdamW (default lr=1.5e-3) for Stem, FiLM (independent `wd=1e-2`), Heads,
    and all 1D parameters (biases and LayerNorm affine params, `wd=0.0`).
  - WSD (Warmup 5% / Stable 75% / Linear Decay 20%) supporting arbitrary
    checkpoint resume AND standalone cooldown/annealing from a stable checkpoint.
  - Tail SWA (uniform trailing average), Online EMA (for smooth self-play Actor
    exports), and Model Soup checkpoint merging (library + CLI).
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization (Keller Jordan 2024)."""
    if G.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D tensor, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


def partition_v1_parameters(
    model: nn.Module,
) -> Dict[str, List[nn.Parameter]]:
    """Partition model parameters into Muon 2D blocks, AdamW FiLM 2D, AdamW value_head 2D, AdamW other 2D, and AdamW 1D."""
    groups: Dict[str, List[nn.Parameter]] = {
        "muon_blocks_2d": [],
        "adamw_film_2d": [],
        "adamw_value_head_2d": [],
        "adamw_other_2d": [],
        "adamw_1d": [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            groups["adamw_1d"].append(p)
        elif name.startswith("blocks."):
            groups["muon_blocks_2d"].append(p)
        elif name.startswith("film."):
            groups["adamw_film_2d"].append(p)
        elif name.startswith("value_head.") or name.startswith("train_aux_mlp."):
            groups["adamw_value_head_2d"].append(p)
        else:
            groups["adamw_other_2d"].append(p)
    return groups


@torch.no_grad()
def project_linear_row_l2_max_(
    model: nn.Module,
    *,
    max_row_l2: float = 4.0,
    include_heads: bool = False,
    eps: float = 1e-8,
) -> None:
    """Zero-sync upper-bound row L2 norm projection guardrail on 2D linear weight matrices.

    Leaves every row with `||w_o||_2 <= max_row_l2` strictly untouched while capping
    runaway weight norm growth.
    """
    cap = float(max_row_l2)
    if cap <= 0.0:
        return
    for name, p in model.named_parameters():
        if p.ndim != 2 or not p.requires_grad:
            continue
        is_trunk = name.startswith("stem.") or name.startswith("blocks.")
        if not include_heads and not is_trunk:
            continue
        row_norms = p.detach().float().norm(dim=1, keepdim=True).clamp_min(eps)
        scale = (cap / row_norms).clamp_max(1.0)
        p.mul_(scale.to(dtype=p.dtype))


class MuonAdamWHybrid(torch.optim.Optimizer):
    """Hybrid Muon (2D hidden trunk blocks) + AdamW (Stem / FiLM / Heads / 1D).

    Each parameter group stores `is_muon`, `base_lr`, `lr`, and `weight_decay`
    so `WSDScheduler` can scale all learning rates proportionally while preserving
    independent per-group weight decay (e.g., FiLM `wd=1e-2`).
    """

    def __init__(
        self,
        param_groups: Sequence[Dict],
        *,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        defaults = dict(
            lr=1.5e-3,
            base_lr=1.5e-3,
            weight_decay=1e-4,
            is_muon=False,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
        )
        normalized = []
        for g in param_groups:
            if not g.get("params"):
                continue
            item = dict(g)
            item.setdefault("base_lr", item["lr"])
            normalized.append(item)
        super().__init__(normalized, defaults)

    def set_lr_scale(self, scale: float) -> None:
        s = float(scale)
        for group in self.param_groups:
            group["lr"] = float(group["base_lr"]) * s

    def current_lrs(self) -> Dict[str, float]:
        return {
            str(g.get("name", f"group_{i}")): float(g["lr"])
            for i, g in enumerate(self.param_groups)
        }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group["is_muon"]:
                mu = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(mu).add_(g)
                    u = g.add(buf, alpha=mu) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                    # Moonlight RMS alignment scaling: 0.2 * sqrt(max(m, n))
                    rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    st["step"] += 1
                    step_t = st["step"]
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    bc1 = 1.0 - (beta1 ** step_t)
                    bc2 = 1.0 - (beta2 ** step_t)
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-step_size)

        return loss


def build_muon_adamw_optimizer(
    model: nn.Module,
    *,
    muon_lr: float = 1.2e-2,
    adamw_lr: float = 1.5e-3,
    weight_decay: float = 3e-3,
    muon_weight_decay: float = 2e-2,
    film_weight_decay: float = 1e-2,
    value_head_weight_decay: float = 1e-2,
    momentum: float = 0.95,
    ns_steps: int = 5,
) -> MuonAdamWHybrid:
    """Build the canonical v1 Muon + AdamW hybrid optimizer for `CraftV1Net`.

    Per-group weight decay follows the SDE stationary RMS analysis:
      - `muon_blocks_2d`: `2e-2` (holds trunk RMS ~0.44-0.56)
      - `adamw_film_2d`: `1e-2`
      - `adamw_value_head_2d`: `1e-2` (prevents 25x value_head norm blowup)
      - `adamw_other_2d` (stem & policy_head): `3e-3`
      - `adamw_1d` (biases & LayerNorm): `0.0`
    """
    parts = partition_v1_parameters(model)
    param_groups = [
        {
            "name": "muon_blocks_2d",
            "params": parts["muon_blocks_2d"],
            "is_muon": True,
            "lr": muon_lr,
            "base_lr": muon_lr,
            "weight_decay": muon_weight_decay,
        },
        {
            "name": "adamw_film_2d",
            "params": parts["adamw_film_2d"],
            "is_muon": False,
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": film_weight_decay,
        },
        {
            "name": "adamw_value_head_2d",
            "params": parts["adamw_value_head_2d"],
            "is_muon": False,
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": value_head_weight_decay,
        },
        {
            "name": "adamw_other_2d",
            "params": parts["adamw_other_2d"],
            "is_muon": False,
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": weight_decay,
        },
        {
            "name": "adamw_1d",
            "params": parts["adamw_1d"],
            "is_muon": False,
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": 0.0,
        },
    ]
    return MuonAdamWHybrid(param_groups, momentum=momentum, ns_steps=ns_steps)


class GroupScaledAdamW(torch.optim.AdamW):
    """Pure decoupled AdamW with per-group `base_lr`, `set_lr_scale`, and CUDA fused kernels.

    Drop-in compatible with `WSDScheduler`, `OnlineEMA`, `TailSWA`, and checkpoint
    resume across both Model A (`use_film=False`) and Model B (`use_film=True`).
    """

    def __init__(
        self,
        param_groups: Sequence[Dict],
        *,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        use_fused: Optional[bool] = None,
    ):
        normalized: List[Dict] = []
        all_params: List[nn.Parameter] = []
        for g in param_groups:
            params = list(g.get("params") or [])
            if not params:
                continue
            item = dict(g)
            item["params"] = params
            item.setdefault("base_lr", float(item["lr"]))
            normalized.append(item)
            all_params.extend(params)
        if not normalized:
            raise ValueError("GroupScaledAdamW received no trainable parameters")

        fused_flag = False
        if use_fused is True:
            fused_flag = True
        elif use_fused is None:
            fused_flag = bool(all_params) and all(
                p.is_cuda and p.is_floating_point() for p in all_params
            )

        kwargs: Dict = dict(betas=betas, eps=eps)
        if fused_flag:
            try:
                super().__init__(normalized, fused=True, **kwargs)
                return
            except (RuntimeError, TypeError):
                pass
        super().__init__(normalized, **kwargs)

    def set_lr_scale(self, scale: float) -> None:
        s = float(scale)
        for group in self.param_groups:
            group["lr"] = float(group["base_lr"]) * s

    def current_lrs(self) -> Dict[str, float]:
        return {
            str(g.get("name", f"group_{i}")): float(g["lr"])
            for i, g in enumerate(self.param_groups)
        }


def build_adamw_optimizer(
    model: nn.Module,
    *,
    lr: float = 3.5e-4,
    weight_decay: float = 1e-3,
    value_head_weight_decay: float = 1.5e-2,
    film_weight_decay: float = 1.2e-2,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    use_fused: Optional[bool] = None,
) -> GroupScaledAdamW:
    """Build the unified pure AdamW optimizer for `CraftV1Net` (Model A & Model B).

    Parameter groups:
      - `adamw_trunk_2d` (blocks + stem + policy_head 2D): `wd = 1e-3`
      - `adamw_value_head_2d` (`value_head` 2D): `wd = 1.5e-2`
      - `adamw_film_2d` (`film` 2D, omitted automatically if `use_film=False`): `wd = 1.2e-2`
      - `adamw_1d` (all LayerNorm weights/biases and Linear biases): `wd = 0.0`
    """
    parts = partition_v1_parameters(model)
    trunk_2d = parts["muon_blocks_2d"] + parts["adamw_other_2d"]
    param_groups = [
        {
            "name": "adamw_trunk_2d",
            "params": trunk_2d,
            "lr": float(lr),
            "base_lr": float(lr),
            "weight_decay": float(weight_decay),
        },
        {
            "name": "adamw_value_head_2d",
            "params": parts["adamw_value_head_2d"],
            "lr": float(lr),
            "base_lr": float(lr),
            "weight_decay": float(value_head_weight_decay),
        },
        {
            "name": "adamw_film_2d",
            "params": parts["adamw_film_2d"],
            "lr": float(lr),
            "base_lr": float(lr),
            "weight_decay": float(film_weight_decay),
        },
        {
            "name": "adamw_1d",
            "params": parts["adamw_1d"],
            "lr": float(lr),
            "base_lr": float(lr),
            "weight_decay": 0.0,
        },
    ]
    return GroupScaledAdamW(param_groups, betas=betas, eps=eps, use_fused=use_fused)


class WSDScheduler:
    """Warmup (5%) -> Stable (75%) -> Linear/Cosine Decay (20%) learning-rate scheduler.

    Supports:
      - Exact checkpoint resume via `state_dict()` / `load_state_dict()`.
      - Standalone forced decay/cooldown from any stable-phase checkpoint via
        `enter_decay_phase(decay_steps)` or `enter_linear_segment(...)`.
      - Standard `"linear"` (default) and `"cosine"` decay curves.
    """

    def __init__(
        self,
        optimizer: Union[MuonAdamWHybrid, GroupScaledAdamW, torch.optim.Optimizer],
        total_steps: int,
        *,
        warmup_frac: float = 0.05,
        warmup_steps: Optional[int] = None,
        stable_frac: float = 0.75,
        min_lr_ratio: float = 0.02,
        decay_style: str = "linear",
        last_step: int = 0,
    ):
        if total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {total_steps}")
        if decay_style not in ("linear", "cosine"):
            raise ValueError(f"unsupported decay_style={decay_style!r} (expected linear|cosine)")
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.decay_style = str(decay_style)
        if warmup_steps is not None:
            if int(warmup_steps) < 0:
                raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
            if stable_frac < 0.0 or stable_frac > 1.0 + 1e-6:
                raise ValueError(f"invalid stable_frac={stable_frac}")
            self.warmup_steps = int(warmup_steps)
            self.decay_start = min(
                self.total_steps,
                max(self.warmup_steps, int(round(self.total_steps * stable_frac))),
            )
        else:
            if warmup_frac < 0.0 or stable_frac < 0.0 or warmup_frac + stable_frac > 1.0 + 1e-6:
                raise ValueError(
                    f"invalid warmup_frac={warmup_frac}, stable_frac={stable_frac}"
                )
            self.warmup_steps = (
                max(1, int(round(self.total_steps * warmup_frac))) if warmup_frac > 0 else 0
            )
            self.decay_start = min(
                self.total_steps,
                max(self.warmup_steps, int(round(self.total_steps * (warmup_frac + stable_frac)))),
            )
        self.min_lr_ratio = float(min_lr_ratio)
        self.step_count = int(last_step)
        # Optional standalone decay override
        self._standalone_decay_start: Optional[int] = None
        self._standalone_decay_steps: Optional[int] = None
        self._standalone_start_scale: float = 1.0
        self._standalone_end_scale: Optional[float] = None
        self._standalone_decay_style: Optional[str] = None
        self._apply_scale()

    def ensure_stable_horizon(self, min_decay_start: int) -> None:
        """Keep a resumed Stable-phase scheduler on its 1.0 peak LR plateau past `min_decay_start`."""
        target = max(int(min_decay_start), self.step_count + 1)
        self._standalone_decay_start = None
        self._standalone_decay_steps = None
        self._standalone_end_scale = None
        self._standalone_decay_style = None
        if self.decay_start < target:
            self.decay_start = target
        if self.total_steps <= self.decay_start:
            self.total_steps = self.decay_start + 1
        self._apply_scale()

    def enter_decay_phase(self, decay_steps: int, *, decay_style: Optional[str] = None) -> None:
        """Start a standalone cooldown from the current step/scale over `decay_steps`."""
        if decay_steps <= 0:
            raise ValueError(f"decay_steps must be > 0, got {decay_steps}")
        if decay_style is not None and decay_style not in ("linear", "cosine"):
            raise ValueError(f"unsupported decay_style={decay_style!r}")
        self._standalone_start_scale = self.lr_scale(self.step_count)
        self._standalone_end_scale = None
        self._standalone_decay_start = self.step_count
        self._standalone_decay_steps = int(decay_steps)
        self._standalone_decay_style = decay_style
        self._apply_scale()

    def enter_linear_segment(
        self,
        start_scale: float,
        end_scale: float,
        segment_steps: int,
        *,
        decay_style: str = "linear",
    ) -> None:
        """Anneal LR scale from `start_scale` to `end_scale` over `segment_steps`.

        Used by multi-round online Cooldown so each round's exact step count sweeps its
        contiguous slice with zero early saturation or flat tail.
        """
        if segment_steps <= 0:
            raise ValueError(f"segment_steps must be > 0, got {segment_steps}")
        if decay_style not in ("linear", "cosine"):
            raise ValueError(f"unsupported decay_style={decay_style!r}")
        self._standalone_start_scale = float(start_scale)
        self._standalone_end_scale = float(end_scale)
        self._standalone_decay_start = self.step_count
        self._standalone_decay_steps = int(segment_steps)
        self._standalone_decay_style = decay_style
        self._apply_scale()

    @staticmethod
    def _interp(start_s: float, end_s: float, frac: float, style: str) -> float:
        f = max(0.0, min(1.0, float(frac)))
        if style == "cosine":
            w = 0.5 * (1.0 + math.cos(math.pi * f))
            return end_s + (start_s - end_s) * w
        return start_s * (1.0 - f) + end_s * f

    def lr_scale(self, step: Optional[int] = None) -> float:
        s = self.step_count if step is None else int(step)
        if self._standalone_decay_start is not None and self._standalone_decay_steps is not None:
            elapsed = max(0, s - self._standalone_decay_start)
            frac = min(1.0, float(elapsed) / float(self._standalone_decay_steps))
            end_s = (
                self.min_lr_ratio
                if self._standalone_end_scale is None
                else float(self._standalone_end_scale)
            )
            style = self._standalone_decay_style or self.decay_style
            lo = min(self._standalone_start_scale, end_s)
            hi = max(self._standalone_start_scale, end_s)
            val = self._interp(self._standalone_start_scale, end_s, frac, style)
            return max(lo, min(hi, val))

        if self.warmup_steps > 0 and s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps)
        if s < self.decay_start:
            return 1.0
        decay_len = max(1, self.total_steps - self.decay_start)
        frac = min(1.0, float(s - self.decay_start) / float(decay_len))
        return max(
            self.min_lr_ratio,
            self._interp(1.0, self.min_lr_ratio, frac, self.decay_style),
        )

    @property
    def in_decay_phase(self) -> bool:
        if self._standalone_decay_start is not None:
            return True
        return self.step_count >= self.decay_start

    def _apply_scale(self) -> float:
        scale = self.lr_scale(self.step_count)
        if hasattr(self.optimizer, "set_lr_scale"):
            self.optimizer.set_lr_scale(scale)
        else:
            for g in self.optimizer.param_groups:
                base = float(g.get("base_lr", g["lr"]))
                g.setdefault("base_lr", base)
                g["lr"] = base * scale
        return scale

    def step(self) -> float:
        self.step_count += 1
        return self._apply_scale()

    def state_dict(self) -> Dict:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "decay_start": self.decay_start,
            "min_lr_ratio": self.min_lr_ratio,
            "decay_style": self.decay_style,
            "step_count": self.step_count,
            "standalone_decay_start": self._standalone_decay_start,
            "standalone_decay_steps": self._standalone_decay_steps,
            "standalone_start_scale": self._standalone_start_scale,
            "standalone_end_scale": self._standalone_end_scale,
            "standalone_decay_style": self._standalone_decay_style,
        }

    def load_state_dict(self, state: Dict) -> None:
        self.total_steps = int(state["total_steps"])
        self.warmup_steps = int(state["warmup_steps"])
        self.decay_start = int(state["decay_start"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        self.decay_style = str(state.get("decay_style", "linear"))
        self.step_count = int(state["step_count"])
        self._standalone_decay_start = state.get("standalone_decay_start")
        self._standalone_decay_steps = state.get("standalone_decay_steps")
        self._standalone_start_scale = float(state.get("standalone_start_scale", 1.0))
        raw_end = state.get("standalone_end_scale")
        self._standalone_end_scale = None if raw_end is None else float(raw_end)
        self._standalone_decay_style = state.get("standalone_decay_style")
        self._apply_scale()


class TailSWA:
    """Uniform Stochastic Weight Averaging over trailing training snapshots."""

    def __init__(self) -> None:
        self.num_averaged: int = 0
        self._avg_state: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        sd = model.state_dict()
        if self._avg_state is None:
            self._avg_state = {
                k: v.detach().float().cpu().clone() for k, v in sd.items()
            }
            self.num_averaged = 1
            return
        n = self.num_averaged
        for k, v in sd.items():
            cur = v.detach().float().cpu()
            self._avg_state[k].mul_(n / (n + 1)).add_(cur, alpha=1.0 / (n + 1))
        self.num_averaged = n + 1

    def has_weights(self) -> bool:
        return self.num_averaged > 0 and self._avg_state is not None

    def averaged_state_dict(self) -> Dict[str, torch.Tensor]:
        if not self.has_weights():
            raise RuntimeError("TailSWA has not accumulated any snapshots yet")
        return {k: v.clone() for k, v in self._avg_state.items()}

    def apply_to(self, model: nn.Module) -> None:
        sd = self.averaged_state_dict()
        device = next(model.parameters()).device
        model.load_state_dict({k: v.to(device=device) for k, v in sd.items()}, strict=True)

    def state_dict(self) -> Dict:
        return {
            "num_averaged": self.num_averaged,
            "avg_state": None
            if self._avg_state is None
            else {k: v.clone() for k, v in self._avg_state.items()},
        }

    def load_state_dict(self, state: Dict) -> None:
        self.num_averaged = int(state["num_averaged"])
        raw = state.get("avg_state")
        self._avg_state = None if raw is None else {k: v.clone() for k, v in raw.items()}


class OnlineEMA:
    """Online Exponential Moving Average of model weights for self-play Actor export."""

    def __init__(self, model: nn.Module, decay: float = 0.995, warmup: bool = True):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates: int = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }

    def effective_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.effective_decay()
        for k, v in model.state_dict().items():
            src = v.detach().float()
            if self.shadow[k].device != src.device:
                self.shadow[k] = self.shadow[k].to(device=src.device)
            self.shadow[k].mul_(d).add_(src, alpha=1.0 - d)
        self.num_updates += 1

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def apply_to(self, model: nn.Module) -> None:
        device = next(model.parameters()).device
        model.load_state_dict(
            {k: v.to(device=device) for k, v in self.shadow.items()}, strict=True
        )

    def state_dict(self) -> Dict:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "shadow": self.export_state_dict(),
        }

    def load_state_dict(self, state: Dict) -> None:
        self.decay = float(state["decay"])
        self.warmup = bool(state["warmup"])
        self.num_updates = int(state["num_updates"])
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


def average_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Compute a uniform or weighted Model Soup average across compatible state_dicts."""
    if not state_dicts:
        raise ValueError("average_state_dicts requires at least one state_dict")
    k_ref = list(state_dicts[0].keys())
    for i, sd in enumerate(state_dicts[1:], start=1):
        if list(sd.keys()) != k_ref:
            raise ValueError(f"state_dict[{i}] keys do not match state_dict[0]")
    if weights is None:
        w = [1.0 / len(state_dicts)] * len(state_dicts)
    else:
        if len(weights) != len(state_dicts):
            raise ValueError("weights length must match state_dicts length")
        w_raw = [float(x) for x in weights]
        if any((not math.isfinite(x)) or x < 0.0 for x in w_raw):
            raise ValueError(f"soup weights must be finite and non-negative, got {w_raw}")
        w_sum = sum(w_raw)
        if w_sum <= 0.0:
            raise ValueError("sum of soup weights must be > 0")
        w = [x / w_sum for x in w_raw]

    merged: Dict[str, torch.Tensor] = {}
    for key in k_ref:
        acc = state_dicts[0][key].detach().float().cpu() * w[0]
        for sd, wi in zip(state_dicts[1:], w[1:]):
            acc = acc + sd[key].detach().float().cpu() * wi
        merged[key] = acc.to(dtype=state_dicts[0][key].dtype)
    return merged


def _extract_checkpoint_state_dict(
    ckpt: object,
    state_key: str,
    source: Union[str, Path],
) -> Dict[str, torch.Tensor]:
    """Extract a flat `{param_name: Tensor}` dict from a checkpoint for Model Soup.

    Correctly unwraps `train_loop.py` container schemas:
      - `swa_state_dict`: `{"num_averaged": int, "avg_state": {name: Tensor}}`
      - `ema_state_dict`: `{"decay": float, ..., "shadow": {name: Tensor}}`
      - `model_state_dict` or raw `{name: Tensor}` dicts
    """
    if not isinstance(ckpt, dict):
        raise ValueError(f"checkpoint {source} is not a dict")

    if state_key in ckpt:
        val = ckpt[state_key]
        if state_key == "swa_state_dict" and isinstance(val, dict) and "avg_state" in val:
            avg_state = val["avg_state"]
            if avg_state is None or not isinstance(avg_state, dict) or not avg_state:
                raise ValueError(
                    f"checkpoint {source} has empty/None swa_state_dict['avg_state']"
                )
            if not all(isinstance(v, torch.Tensor) for v in avg_state.values()):
                raise ValueError(
                    f"checkpoint {source} swa_state_dict['avg_state'] contains non-tensor values"
                )
            return avg_state

        if state_key == "ema_state_dict" and isinstance(val, dict) and "shadow" in val:
            shadow = val["shadow"]
            if shadow is None or not isinstance(shadow, dict) or not shadow:
                raise ValueError(
                    f"checkpoint {source} has empty/None ema_state_dict['shadow']"
                )
            if not all(isinstance(v, torch.Tensor) for v in shadow.values()):
                raise ValueError(
                    f"checkpoint {source} ema_state_dict['shadow'] contains non-tensor values"
                )
            return shadow

        if isinstance(val, dict) and val and all(isinstance(v, torch.Tensor) for v in val.values()):
            return val
        raise ValueError(
            f"checkpoint {source} key {state_key!r} does not contain a valid tensor state_dict"
        )

    if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    raise KeyError(f"checkpoint {source} does not contain {state_key!r}")


def merge_checkpoint_soup(
    checkpoint_paths: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
    *,
    weights: Optional[Sequence[float]] = None,
    state_key: str = "model_state_dict",
) -> Dict:
    """Load multiple `.pt` checkpoints, merge them via Model Soup, and save to `output_path`.

    Supports `model_state_dict`, `swa_state_dict` (unwrapping `avg_state`),
    `ema_state_dict` (unwrapping `shadow`), and bare tensor state_dicts.
    Always writes the merged weights to `model_state_dict` in the output checkpoint
    and keeps `swa_state_dict` / `ema_state_dict` metadata synchronized when present.
    """
    if not checkpoint_paths:
        raise ValueError("at least one checkpoint path is required")
    ckpts = [torch.load(Path(p), map_location="cpu", weights_only=False) for p in checkpoint_paths]
    sds = [
        _extract_checkpoint_state_dict(ck, state_key, p)
        for ck, p in zip(ckpts, checkpoint_paths)
    ]

    merged_sd = average_state_dicts(sds, weights=weights)
    if weights is None:
        norm_weights = [1.0 / len(ckpts)] * len(ckpts)
    else:
        w_sum = float(sum(weights))
        norm_weights = [float(x) / w_sum for x in weights]

    is_bare_sd = isinstance(ckpts[0], dict) and bool(ckpts[0]) and all(
        isinstance(v, torch.Tensor) for v in ckpts[0].values()
    )
    out: Dict = {} if is_bare_sd or not isinstance(ckpts[0], dict) else copy.deepcopy(ckpts[0])
    out["model_state_dict"] = merged_sd
    if state_key == "swa_state_dict":
        out["swa_state_dict"] = {
            "num_averaged": len(ckpts),
            "avg_state": {k: v.clone() for k, v in merged_sd.items()},
        }
    elif state_key == "ema_state_dict":
        prev_ema = out.get("ema_state_dict") if isinstance(out.get("ema_state_dict"), dict) else {}
        out["ema_state_dict"] = {
            "decay": float(prev_ema.get("decay", 0.995)),
            "warmup": bool(prev_ema.get("warmup", True)),
            "num_updates": int(prev_ema.get("num_updates", len(ckpts))),
            "shadow": {k: v.clone() for k, v in merged_sd.items()},
        }
    out["soup_sources"] = [str(p) for p in checkpoint_paths]
    out["soup_weights"] = norm_weights
    out["soup_state_key"] = state_key

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_p)
    return out


def _main() -> None:
    parser = argparse.ArgumentParser(description="Merge checkpoints via Model Soup.")
    parser.add_argument("checkpoints", nargs="+", help="Input .pt checkpoint files")
    parser.add_argument("-o", "--output", required=True, help="Output merged .pt path")
    parser.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=None,
        help="Optional non-negative soup weights (normalized automatically)",
    )
    parser.add_argument(
        "--state-key",
        default="model_state_dict",
        help="Checkpoint dict key to average (default: model_state_dict)",
    )
    args = parser.parse_args()
    merge_checkpoint_soup(
        args.checkpoints,
        args.output,
        weights=args.weights,
        state_key=args.state_key,
    )
    print(f"Saved Model Soup ({len(args.checkpoints)} checkpoints) -> {args.output}")


if __name__ == "__main__":
    _main()
