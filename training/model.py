"""icexiv-craft v1 PyTorch neural network architecture and balanced loss suite.

Architecture locked to the ICXV v1 ABI:
  - Backbones: `PreLnSilu` (default H=256, 4 blocks, ff_dim=256, 1/sqrt(2B) residual
    last-layer init, Head LN + SiLU) and `PreLnSwiGlu` (default H=256, 4 blocks,
    ff_dim=176, fused gate_up + down).
  - No global ObsNorm (preserves physical dimensionless scaling and rare one-hot flags).
  - Bounded Root-Folded FiLM: cond_dim=5 (`[w_hq, w_1, w_2, w_3, u]` at indices
    `[121, 122, 123, 124, 125]`) -> Linear(5, 64) + SiLU -> Linear(64, N_film*2*H)
    zero-initialized -> `0.5 * tanh(raw)` applied to both `delta_gamma` and `delta_beta`.
    Training applies `(1 + dg) * LN(x) + db`, which is algebraically identical to
    root-folding `eff_gamma = (1 + dg) * gamma`, `eff_beta = (1 + dg) * beta + db`.
  - Dual 16-bin HL-Gauss (`U_raw` with micro-expanded support [-0.04, 1.04] and
    sigma/delta=0.60 so {0,1} endpoint bias drops to +-0.0033 with smooth gradients;
    `E_steps` in [0, 160] with sigma/delta=0.75; linear bin centers inclusive of
    endpoints) + 6 auxiliary heads (`P_comp, P_full, E[Q/Q_max], P_tier_1..3`),
    packed contiguously into a 38-logit value head matching ICXV v1 `HEAD_SPEC`.
  - Balanced loss with KataGo Playout Cap masking (`is_full_search` masks policy KL).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_DIM = 128
NUM_ACTIONS = 38
NUM_VALUE_LOGITS = 38
LAYER_NORM_EPS = 1e-5

BACKBONE_PRELN_SILU = 1
BACKBONE_PRELN_SWIGLU = 2

DEFAULT_COND_INDICES: Tuple[int, ...] = (121, 122, 123, 124, 125)
DEFAULT_FILM_HIDDEN = 64
DEFAULT_FILM_SCALE_BOUND = 0.5

# Exact 38 canonical PascalCase action names:
# 0..34 match crates/craft-sim ExpertAction::ALL at origin/main (9d210fd);
# 35..37 are append-only v1 additions.
DEFAULT_ACTIONS_38: Tuple[str, ...] = (
    "MuscleMemory",
    "Reflect",
    "BasicSynthesis",
    "CarefulSynthesis",
    "Groundwork",
    "RapidSynthesis",
    "IntensiveSynthesis",
    "PrudentSynthesis",
    "BasicTouch",
    "StandardTouch",
    "AdvancedTouch",
    "PrudentTouch",
    "PreparatoryTouch",
    "HastyTouch",
    "DaringTouch",
    "PreciseTouch",
    "RefinedTouch",
    "ByregotsBlessing",
    "TrainedFinesse",
    "DelicateSynthesis",
    "Veneration",
    "Innovation",
    "GreatStrides",
    "Manipulation",
    "WasteNot",
    "WasteNot2",
    "MasterMend",
    "ImmaculateMend",
    "Observe",
    "TricksOfTheTrade",
    "HeartAndSoul",
    "CarefulObservation",
    "TrainedPerfection",
    "QuickInnovation",
    "StellarSteadyHand",
    "FinalAppraisal",
    "TrainedEye",
    "MaterialMiracle",
)
assert len(DEFAULT_ACTIONS_38) == NUM_ACTIONS
assert len(set(DEFAULT_ACTIONS_38)) == NUM_ACTIONS

# Exact 12 permanent feature groups (group_id, offset, dim, flags) summing to 128.
DEFAULT_FEATURE_SCHEMA_12: Tuple[Tuple[int, int, int, int], ...] = (
    (1, 0, 14, 1),
    (2, 14, 12, 1),
    (3, 26, 18, 1),
    (4, 44, 16, 1),
    (5, 60, 10, 1),
    (6, 70, 10, 1),
    (7, 80, 10, 1),
    (8, 90, 7, 1),
    (9, 97, 6, 1),
    (10, 103, 6, 1),
    (11, 109, 12, 1),
    (12, 121, 7, 1),
)
assert sum(g[2] for g in DEFAULT_FEATURE_SCHEMA_12) == FEATURE_DIM

# Exact 8-head ICXV v1 HEAD_SPEC entries:
# (head_kind, offset, dim, transform, flags, range_min, range_max)
# transform: 0=Identity, 1=Sigmoid, 4=HLGaussUniform
DEFAULT_HEAD_SPEC_8: Tuple[Tuple[int, int, int, int, int, float, float], ...] = (
    (1, 0, 16, 4, 1, -0.04, 1.04),   # U_RAW (micro-expanded support eliminates {0,1} endpoint bias)
    (4, 16, 16, 4, 1, 0.0, 160.0),   # E_STEPS
    (2, 32, 1, 1, 1, 0.0, 1.0),      # P_COMP
    (3, 33, 1, 1, 1, 0.0, 1.0),      # P_FULL
    (5, 34, 1, 1, 0, 0.0, 1.0),      # E_QUALITY_RATIO
    (6, 35, 1, 1, 0, 0.0, 1.0),      # P_TIER_1
    (7, 36, 1, 1, 0, 0.0, 1.0),      # P_TIER_2
    (8, 37, 1, 1, 0, 0.0, 1.0),      # P_TIER_3
)
assert sum(h[2] for h in DEFAULT_HEAD_SPEC_8) == NUM_VALUE_LOGITS


def popcount(x: int) -> int:
    return bin(int(x)).count("1")


class HLGaussCodec(nn.Module):
    """Farebrother et al. (ICML 2024) HL-Gauss histogram distribution codec.

    Uses `num_bins` linearly spaced bin centers inclusive of `[v_min, v_max]`
    with half-bin padded integration edges so boundary targets (`v_min` / `v_max`)
    are represented without truncation bias.
    """

    def __init__(
        self,
        v_min: float,
        v_max: float,
        num_bins: int = 16,
        sigma_ratio: float = 0.75,
    ):
        super().__init__()
        if num_bins < 2:
            raise ValueError(f"HLGauss requires num_bins >= 2, got {num_bins}")
        if v_max <= v_min:
            raise ValueError(f"HLGauss requires v_max > v_min, got [{v_min}, {v_max}]")
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.num_bins = int(num_bins)
        self.sigma_ratio = float(sigma_ratio)

        delta = (self.v_max - self.v_min) / float(self.num_bins - 1)
        sigma = self.sigma_ratio * delta
        self.delta = delta
        self.sigma = sigma
        self.inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)

        centers = torch.linspace(self.v_min, self.v_max, self.num_bins, dtype=torch.float32)
        edges = torch.linspace(
            self.v_min - 0.5 * delta,
            self.v_max + 0.5 * delta,
            self.num_bins + 1,
            dtype=torch.float32,
        )
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("edges", edges, persistent=False)

    def target_probs(self, y: torch.Tensor) -> torch.Tensor:
        """Convert scalar targets `[B]` into normalized HL-Gauss bin probabilities `[B, K]`."""
        y_f = y.float().clamp(self.v_min, self.v_max).unsqueeze(-1)
        edges = self.edges.to(device=y_f.device, dtype=torch.float32).unsqueeze(0)
        cdf = 0.5 * (1.0 + torch.erf((edges - y_f) * self.inv_sqrt2_sigma))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
        return probs / probs.sum(dim=-1, keepdim=True)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        """Decode expectation `sum_k softmax(logits)_k * centers_k`."""
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.centers.to(device=probs.device, dtype=torch.float32).unsqueeze(0)
        return (probs * centers).sum(dim=-1)

    def variance(self, logits: torch.Tensor) -> torch.Tensor:
        """Decode predictive variance `E[(Z - E[Z])^2]` from distribution logits."""
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.centers.to(device=probs.device, dtype=torch.float32).unsqueeze(0)
        mean = (probs * centers).sum(dim=-1, keepdim=True)
        return (probs * (centers - mean).pow(2)).sum(dim=-1)

    def per_sample_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return per-sample HL-Gauss cross-entropy `[B]`."""
        target_p = self.target_probs(y)
        log_p = F.log_softmax(logits.float(), dim=-1)
        return -(target_p * log_p).sum(dim=-1)

    def loss(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        per_sample = self.per_sample_loss(logits, y)
        if sample_weight is None:
            return per_sample.mean()
        w = sample_weight.float()
        return (per_sample * w).sum() / w.sum().clamp_min(1e-8)


def apply_ln_with_optional_film(
    x: torch.Tensor,
    ln: nn.LayerNorm,
    delta_gamma: Optional[torch.Tensor] = None,
    delta_beta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply LayerNorm and optional FiLM modulation.

    Computes `(1 + delta_gamma) * LN(x) + delta_beta`, which is algebraically
    identical to root-folded LayerNorm parameters:
      `eff_gamma = (1 + delta_gamma) * ln.weight`
      `eff_beta  = (1 + delta_gamma) * ln.bias + delta_beta`
    """
    y = ln(x)
    if delta_gamma is not None:
        y = y * (1.0 + delta_gamma) + delta_beta
    return y


def fold_ln_with_film(
    ln: nn.LayerNorm,
    delta_gamma: torch.Tensor,
    delta_beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold FiLM `(delta_gamma, delta_beta)` into static LayerNorm affine params."""
    eff_gamma = (1.0 + delta_gamma) * ln.weight
    eff_beta = (1.0 + delta_gamma) * ln.bias + delta_beta
    return eff_gamma, eff_beta


class BoundedRootFoldedFiLM(nn.Module):
    """Bounded Root-Folded FiLM generator matching ICXV v1 `FILM_SPEC`.

    `raw = fc2(SiLU(fc1(cond)))` of shape `[B, N_film * 2 * H]`,
    `mod = scale_bound * tanh(raw)`.
    For ascending set bits `k = 0..N_film-1` of `apply_mask`:
      `delta_gamma_k = mod[:, k*2*H : k*2*H + H]`
      `delta_beta_k  = mod[:, k*2*H + H : (k+1)*2*H]`
    """

    def __init__(
        self,
        cond_dim: int = len(DEFAULT_COND_INDICES),
        film_hidden: int = DEFAULT_FILM_HIDDEN,
        hidden_dim: int = 256,
        apply_mask: int = 0x1F,
        scale_bound: float = DEFAULT_FILM_SCALE_BOUND,
        cond_indices: Sequence[int] = DEFAULT_COND_INDICES,
    ):
        super().__init__()
        n_film = popcount(apply_mask)
        if n_film <= 0:
            raise ValueError(f"apply_mask must have at least one set bit, got {apply_mask:#x}")
        if len(cond_indices) != cond_dim:
            raise ValueError(
                f"cond_indices length {len(cond_indices)} != cond_dim {cond_dim}"
            )
        self.cond_dim = int(cond_dim)
        self.film_hidden = int(film_hidden)
        self.hidden_dim = int(hidden_dim)
        self.apply_mask = int(apply_mask)
        self.n_film = int(n_film)
        self.scale_bound = float(scale_bound)
        self.cond_indices = tuple(int(i) for i in cond_indices)

        self.fc1 = nn.Linear(self.cond_dim, self.film_hidden, bias=True)
        self.fc2 = nn.Linear(self.film_hidden, self.n_film * 2 * self.hidden_dim, bias=True)
        # Zero-init fc2 so FiLM starts as exact identity (delta_gamma=0, delta_beta=0).
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.fc2(F.silu(self.fc1(cond)))
        mod = self.scale_bound * torch.tanh(raw)
        mod = mod.view(-1, self.n_film, 2, self.hidden_dim)
        return mod[:, :, 0, :], mod[:, :, 1, :]


class PreLnSiluBlock(nn.Module):
    """Pre-LN SiLU residual block: `x + fc2(SiLU(fc1(LN(x))))`."""

    def __init__(self, hidden_dim: int, ff_dim: int, num_blocks: int):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.ff_dim = int(ff_dim)
        self.ln = nn.LayerNorm(self.hidden_dim, eps=LAYER_NORM_EPS)
        self.fc1 = nn.Linear(self.hidden_dim, self.ff_dim, bias=True)
        self.fc2 = nn.Linear(self.ff_dim, self.hidden_dim, bias=True)

        # Residual last-layer scaling: 1 / sqrt(2 * B)
        res_scale = 1.0 / math.sqrt(2.0 * max(1, num_blocks))
        nn.init.normal_(self.fc2.weight, mean=0.0, std=res_scale / math.sqrt(self.ff_dim))
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        x: torch.Tensor,
        delta_gamma: Optional[torch.Tensor] = None,
        delta_beta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = apply_ln_with_optional_film(x, self.ln, delta_gamma, delta_beta)
        h = self.fc2(F.silu(self.fc1(h)))
        return x + h


class PreLnSwiGluBlock(nn.Module):
    """Pre-LN SwiGLU residual block: `x + down(SiLU(gate) * up)` with fused `gate_up`."""

    def __init__(self, hidden_dim: int, ff_dim: int, num_blocks: int):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.ff_dim = int(ff_dim)
        self.ln = nn.LayerNorm(self.hidden_dim, eps=LAYER_NORM_EPS)
        # First ff_dim rows = gate, next ff_dim rows = up (exact ICXV v1 layout).
        self.gate_up = nn.Linear(self.hidden_dim, 2 * self.ff_dim, bias=True)
        self.down = nn.Linear(self.ff_dim, self.hidden_dim, bias=True)

        res_scale = 1.0 / math.sqrt(2.0 * max(1, num_blocks))
        nn.init.normal_(self.down.weight, mean=0.0, std=res_scale / math.sqrt(self.ff_dim))
        nn.init.zeros_(self.down.bias)

    def forward(
        self,
        x: torch.Tensor,
        delta_gamma: Optional[torch.Tensor] = None,
        delta_beta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = apply_ln_with_optional_film(x, self.ln, delta_gamma, delta_beta)
        gu = self.gate_up(h)
        gate, up = gu.chunk(2, dim=-1)
        h = self.down(F.silu(gate) * up)
        return x + h


@dataclass
class CraftV1Config:
    backbone: str = "preln_silu"  # "preln_silu" | "preln_swiglu"
    feature_dim: int = FEATURE_DIM
    hidden_dim: int = 256
    ff_dim: Optional[int] = None  # Defaults: 256 for preln_silu, 176 for preln_swiglu
    num_blocks: int = 4
    num_actions: int = NUM_ACTIONS
    num_value_logits: int = NUM_VALUE_LOGITS
    has_film: bool = True
    has_head_act: bool = True
    film_hidden: int = DEFAULT_FILM_HIDDEN
    film_scale_bound: float = DEFAULT_FILM_SCALE_BOUND
    film_apply_mask: Optional[int] = None  # Defaults to (1 << (num_blocks + 1)) - 1 = 0x1F
    cond_indices: Tuple[int, ...] = DEFAULT_COND_INDICES

    def resolved_ff_dim(self) -> int:
        if self.ff_dim is not None:
            return int(self.ff_dim)
        if self.backbone == "preln_silu":
            return int(self.hidden_dim)
        if self.backbone == "preln_swiglu":
            return 176 if self.hidden_dim == 256 else int(round(self.hidden_dim * 2.0 / 3.0 / 16.0)) * 16
        raise ValueError(f"unsupported backbone: {self.backbone!r}")

    def resolved_backbone_id(self) -> int:
        if self.backbone == "preln_silu":
            return BACKBONE_PRELN_SILU
        if self.backbone == "preln_swiglu":
            return BACKBONE_PRELN_SWIGLU
        raise ValueError(f"unsupported backbone: {self.backbone!r}")

    def resolved_apply_mask(self) -> int:
        if self.film_apply_mask is not None:
            return int(self.film_apply_mask)
        return (1 << (self.num_blocks + 1)) - 1


class CraftV1Net(nn.Module):
    """Canonical icexiv-craft v1 policy-value network (no global ObsNorm)."""

    def __init__(self, cfg: Optional[CraftV1Config] = None):
        super().__init__()
        self.cfg = cfg or CraftV1Config()
        self.backbone = self.cfg.backbone
        self.backbone_id = self.cfg.resolved_backbone_id()
        self.feature_dim = int(self.cfg.feature_dim)
        self.hidden_dim = int(self.cfg.hidden_dim)
        self.ff_dim = self.cfg.resolved_ff_dim()
        self.num_blocks = int(self.cfg.num_blocks)
        self.num_actions = int(self.cfg.num_actions)
        self.num_value_logits = int(self.cfg.num_value_logits)
        self.has_film = bool(self.cfg.has_film)
        self.has_head_act = bool(self.cfg.has_head_act)

        if self.num_value_logits != NUM_VALUE_LOGITS:
            raise ValueError(
                f"ICXV v1 requires num_value_logits == {NUM_VALUE_LOGITS}, got {self.num_value_logits}"
            )

        # Stem: linear with bias, NO stem LN and NO stem activation.
        self.stem = nn.Linear(self.feature_dim, self.hidden_dim, bias=True)

        # Bounded Root-Folded FiLM
        if self.has_film:
            apply_mask = self.cfg.resolved_apply_mask()
            max_valid_mask = (1 << (self.num_blocks + 1)) - 1
            if apply_mask == 0 or (apply_mask & ~max_valid_mask) != 0:
                raise ValueError(
                    f"invalid film_apply_mask {apply_mask:#x} for num_blocks={self.num_blocks}"
                )
            self.film: Optional[BoundedRootFoldedFiLM] = BoundedRootFoldedFiLM(
                cond_dim=len(self.cfg.cond_indices),
                film_hidden=self.cfg.film_hidden,
                hidden_dim=self.hidden_dim,
                apply_mask=apply_mask,
                scale_bound=self.cfg.film_scale_bound,
                cond_indices=self.cfg.cond_indices,
            )
            self._film_slot_map = self._build_film_slot_map(apply_mask)
        else:
            self.film = None
            self._film_slot_map = {}

        # Residual trunk blocks
        blocks = []
        for _ in range(self.num_blocks):
            if self.backbone == "preln_silu":
                blocks.append(PreLnSiluBlock(self.hidden_dim, self.ff_dim, self.num_blocks))
            elif self.backbone == "preln_swiglu":
                blocks.append(PreLnSwiGluBlock(self.hidden_dim, self.ff_dim, self.num_blocks))
            else:
                raise ValueError(f"unsupported backbone: {self.backbone!r}")
        self.blocks = nn.ModuleList(blocks)

        # Head LayerNorm + optional SiLU
        self.head_ln = nn.LayerNorm(self.hidden_dim, eps=LAYER_NORM_EPS)

        # Contiguous heads matching ICXV v1 tensor layout
        self.policy_head = nn.Linear(self.hidden_dim, self.num_actions, bias=True)
        self.value_head = nn.Linear(self.hidden_dim, self.num_value_logits, bias=True)

        # HL-Gauss codecs (non-persistent buffers):
        # U_raw uses micro-expanded support [-0.04, 1.04] + sigma_ratio=0.60 so E[0]=+0.0033
        # and E[1]=0.9967 (cutting {0,1} truncation bias ~7.5x vs [0,1]/0.75 with smooth grads).
        self.hl_u = HLGaussCodec(-0.04, 1.04, num_bins=16, sigma_ratio=0.60)
        self.hl_steps = HLGaussCodec(0.0, 160.0, num_bins=16, sigma_ratio=0.75)

    def _build_film_slot_map(self, apply_mask: int) -> Dict[int, int]:
        slot_map: Dict[int, int] = {}
        k = 0
        for bit in range(self.num_blocks + 1):
            if (apply_mask >> bit) & 1:
                slot_map[bit] = k
                k += 1
        return slot_map

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"expected features shape [B, {self.feature_dim}], got {tuple(features.shape)}"
            )

        x = self.stem(features)

        if self.film is not None:
            cond = features[:, self.film.cond_indices]
            film_dg, film_db = self.film(cond)
        else:
            film_dg, film_db = None, None

        for b, blk in enumerate(self.blocks):
            slot = self._film_slot_map.get(b)
            if slot is not None and film_dg is not None:
                x = blk(x, film_dg[:, slot, :], film_db[:, slot, :])
            else:
                x = blk(x)

        head_slot = self._film_slot_map.get(self.num_blocks)
        if head_slot is not None and film_dg is not None:
            h = apply_ln_with_optional_film(
                x, self.head_ln, film_dg[:, head_slot, :], film_db[:, head_slot, :]
            )
        else:
            h = self.head_ln(x)

        if self.has_head_act:
            h = F.silu(h)

        policy_logits = self.policy_head(h)
        value_logits = self.value_head(h)
        return {
            "policy_logits": policy_logits,
            "value_logits": value_logits,
            "u_logits": value_logits[:, 0:16],
            "steps_logits": value_logits[:, 16:32],
            "aux_logits": value_logits[:, 32:38],
        }

    @torch.no_grad()
    def predict_decoded(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run forward pass and decode all 8 ICXV v1 value heads."""
        out = self.forward(features)
        aux_p = torch.sigmoid(out["aux_logits"].float())
        return {
            "policy_logits": out["policy_logits"],
            "value_logits": out["value_logits"],
            "u_raw": self.hl_u.expected_value(out["u_logits"]).clamp(0.0, 1.0),
            "u_var": self.hl_u.variance(out["u_logits"]),
            "e_steps": self.hl_steps.expected_value(out["steps_logits"]),
            "steps_var": self.hl_steps.variance(out["steps_logits"]),
            "p_comp": aux_p[:, 0],
            "p_full": aux_p[:, 1],
            "e_quality_ratio": aux_p[:, 2],
            "p_tiers": aux_p[:, 3:6],
        }

    def count_params_and_leaf_macs(self) -> Tuple[int, int]:
        """Return (total_params, leaf_macs) where Root-Folded FiLM adds 0 leaf MACs."""
        total_params = sum(p.numel() for p in self.parameters())
        h = self.hidden_dim
        b = self.num_blocks
        stem_macs = self.feature_dim * h
        if self.backbone == "preln_silu":
            blk_macs = b * (2 * h * self.ff_dim)
        else:
            blk_macs = b * (3 * h * self.ff_dim)
        head_macs = h * (self.num_actions + self.num_value_logits)
        return total_params, stem_macs + blk_macs + head_macs


@dataclass
class CraftV1LossConfig:
    """Balanced loss weights from Track A 88-run optimal ablation recipe."""

    w_policy: float = 1.0
    w_u: float = 0.18
    w_s: float = 0.12
    w_aux: float = 0.14
    mix_alpha: float = 0.5  # U_target = mix_alpha * v_mix + (1 - mix_alpha) * z_mc
    broken_policy_weight: float = 0.50  # Policy-only multiplier for p_comp < 0.5 (zero value bias)


def masked_policy_kl_per_sample(
    policy_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    target_policy: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sample legal-action masked KL(pi_target || q_model) >= 0."""
    logits_f = policy_logits.float()
    mask_b = legal_mask.bool()
    pi = target_policy.float()
    # Renormalize target over legal actions defensively
    pi = torch.where(mask_b, pi.clamp_min(0.0), torch.zeros_like(pi))
    pi_sum = pi.sum(dim=-1, keepdim=True)
    pi = torch.where(pi_sum > 1e-12, pi / pi_sum.clamp_min(1e-12), torch.zeros_like(pi))

    masked_logits = logits_f.masked_fill(~mask_b, -1e9)
    log_q = F.log_softmax(masked_logits, dim=-1)
    log_q = torch.where(mask_b, log_q, torch.zeros_like(log_q))
    log_pi = torch.where(pi > 1e-12, torch.log(pi.clamp_min(1e-12)), torch.zeros_like(pi))
    kl = (pi * (log_pi - log_q)).sum(dim=-1).clamp_min(0.0)
    return kl


def compute_v1_loss(
    model: CraftV1Net,
    outputs: Dict[str, torch.Tensor],
    *,
    policy_target: torch.Tensor,
    legal_mask: torch.Tensor,
    z_mc: torch.Tensor,
    v_mix: torch.Tensor,
    steps_rem: torch.Tensor,
    aux_targets: torch.Tensor,  # [B, 6] = [p_comp, p_full, q_ratio, t1, t2, t3]
    is_full_search: torch.Tensor,  # [B] bool or uint8 (1=full search, 0=fast search)
    sample_weight: Optional[torch.Tensor] = None,
    policy_weight: Optional[torch.Tensor] = None,
    loss_cfg: Optional[CraftV1LossConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute balanced v1 loss with KataGo Playout Cap policy masking.

    When `is_full_search == 0`, the sample contributes ZERO gradient to the policy head
    while still supervising `U_raw`, `E_steps`, and the 6 auxiliary heads.
    Optional `policy_weight` multiplies per-sample policy KL weight independently of
    value/steps/aux `sample_weight` (e.g. to prevent 100%-full Reanalyze shards from
    diluting fresh self-play policy gradients).
    """
    cfg = loss_cfg or CraftV1LossConfig()
    bsz = z_mc.shape[0]
    w = (
        torch.ones(bsz, device=z_mc.device, dtype=torch.float32)
        if sample_weight is None
        else sample_weight.float().clamp_min(0.0)
    )
    w_sum = w.sum().clamp_min(1e-8)

    # 1. Policy KL masked by KataGo Playout Cap (`is_full_search == 1`), pure-tensor without CUDA-CPU sync.
    #    Apply `broken_policy_weight` strictly to policy KL via `p_comp = aux_targets[:, 0]` so
    #    value/steps/aux heads retain 100% unbiased sample weighting (zero Bayesian value shift).
    full_mask = (is_full_search > 0).float()
    pol_weights = w * full_mask
    bpw = float(cfg.broken_policy_weight)
    if bpw != 1.0:
        p_comp = aux_targets[:, 0].float()
        pol_weights = pol_weights * torch.where(
            p_comp < 0.5,
            torch.full_like(p_comp, bpw),
            torch.ones_like(p_comp),
        )
    if policy_weight is not None:
        pol_weights = pol_weights * policy_weight.float().clamp_min(0.0)
    pol_weight_sum = pol_weights.sum()
    pol_kl_vec = masked_policy_kl_per_sample(
        outputs["policy_logits"], legal_mask, policy_target
    )
    loss_policy = torch.where(
        pol_weight_sum > 0.0,
        (pol_kl_vec * pol_weights).sum() / pol_weight_sum.clamp_min(1e-8),
        outputs["policy_logits"].sum() * 0.0,
    )

    # 2. Mixed value target U_target = mix_alpha * v_mix + (1 - mix_alpha) * z_mc
    alpha = float(cfg.mix_alpha)
    u_target = (alpha * v_mix.float() + (1.0 - alpha) * z_mc.float()).clamp(0.0, 1.0)
    loss_u = model.hl_u.loss(outputs["u_logits"], u_target, sample_weight=w)

    # 3. Remaining steps HL-Gauss [0, 160] (uncapped)
    loss_steps = model.hl_steps.loss(outputs["steps_logits"], steps_rem.float(), sample_weight=w)

    # 4. 6-dim auxiliary heads BCE
    aux_bce_per_sample = F.binary_cross_entropy_with_logits(
        outputs["aux_logits"].float(),
        aux_targets.float().clamp(0.0, 1.0),
        reduction="none",
    ).mean(dim=-1)
    loss_aux = (aux_bce_per_sample * w).sum() / w_sum

    total = (
        cfg.w_policy * loss_policy
        + cfg.w_u * loss_u
        + cfg.w_s * loss_steps
        + cfg.w_aux * loss_aux
    )
    metrics = {
        "loss_total": total.detach(),
        "loss_policy": loss_policy.detach(),
        "loss_u": loss_u.detach(),
        "loss_steps": loss_steps.detach(),
        "loss_aux": loss_aux.detach(),
        "full_search_frac": full_mask.mean().detach(),
    }
    return total, metrics


def compute_ece(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_bins: int = 15,
) -> float:
    """Compute 15-bin Expected Calibration Error (ECE) on probabilities in [0, 1]."""
    p = preds.detach().float().clamp(0.0, 1.0)
    t = targets.detach().float().clamp(0.0, 1.0)
    n = p.numel()
    if n == 0:
        return 0.0
    boundaries = torch.linspace(0.0, 1.0, num_bins + 1, device=p.device)
    ece = 0.0
    for i in range(num_bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        if i == num_bins - 1:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        cnt = int(in_bin.sum().item())
        if cnt > 0:
            ece += (cnt / n) * float((p[in_bin].mean() - t[in_bin].mean()).abs().item())
    return float(ece)
