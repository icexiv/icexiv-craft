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
  - Dual value head modes locked to ICXV v1 `HEAD_SPEC`:
    * `"hl_gauss"` (38 logits, Model B): dual 16-bin HL-Gauss (`U_raw` with unbiased
      expanded support [-0.08, 1.08] and sigma/delta=0.75 so {0,1} endpoint bias drops
      ~7.5x to +-0.0033 with full 0.75*delta gradient smoothness; `E_steps` in [0, 160]
      with sigma/delta=0.75; linear bin centers inclusive of endpoints) + 6 auxiliary
      heads (`P_comp, P_full, E[Q/Q_max], P_tier_1..3`).
    * `"scalar"` (8 logits, Model A): `U_raw [0,1]` Sigmoid, `E_steps [0,160]` Sigmoid,
      and 6 auxiliary Sigmoid heads, with optional `use_film=False` (zero FiLM params).
  - Balanced loss with KataGo Playout Cap masking (`is_full_search` masks policy KL)
    and binary auxiliary label smoothing (`aux_label_smoothing=0.02` on binary cols).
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
NUM_VALUE_LOGITS_SCALAR = 8
LAYER_NORM_EPS = 1e-5
BINARY_AUX_INDICES: Tuple[int, ...] = (0, 1, 3, 4, 5)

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
    (1, 0, 16, 4, 1, -0.08, 1.08),   # U_RAW (unbiased expanded support [-0.08, 1.08])
    (4, 16, 16, 4, 1, 0.0, 160.0),   # E_STEPS
    (2, 32, 1, 1, 1, 0.0, 1.0),      # P_COMP
    (3, 33, 1, 1, 1, 0.0, 1.0),      # P_FULL
    (5, 34, 1, 1, 0, 0.0, 1.0),      # E_QUALITY_RATIO
    (6, 35, 1, 1, 0, 0.0, 1.0),      # P_TIER_1
    (7, 36, 1, 1, 0, 0.0, 1.0),      # P_TIER_2
    (8, 37, 1, 1, 0, 0.0, 1.0),      # P_TIER_3
)
assert sum(h[2] for h in DEFAULT_HEAD_SPEC_8) == NUM_VALUE_LOGITS

DEFAULT_HEAD_SPEC_SCALAR_8: Tuple[Tuple[int, int, int, int, int, float, float], ...] = (
    (1, 0, 1, 1, 1, 0.0, 1.0),       # U_RAW (Sigmoid -> [0, 1])
    (4, 1, 1, 1, 1, 0.0, 160.0),     # E_STEPS (Sigmoid -> [0, 160])
    (2, 2, 1, 1, 1, 0.0, 1.0),       # P_COMP
    (3, 3, 1, 1, 1, 0.0, 1.0),       # P_FULL
    (5, 4, 1, 1, 0, 0.0, 1.0),       # E_QUALITY_RATIO
    (6, 5, 1, 1, 0, 0.0, 1.0),       # P_TIER_1
    (7, 6, 1, 1, 0, 0.0, 1.0),       # P_TIER_2
    (8, 7, 1, 1, 0, 0.0, 1.0),       # P_TIER_3
)
assert sum(h[2] for h in DEFAULT_HEAD_SPEC_SCALAR_8) == NUM_VALUE_LOGITS_SCALAR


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


class TrainAuxHead(nn.Module):
    """Training-only decoupled Top-10 Q_u auxiliary MLP discarded at `.icxv` export (0 ns, 0 B inference cost).

    `h (H) -> Linear(H, aux_hidden) + SiLU -> Linear(aux_hidden, 38)` predicting per-action `Q_u(s, a)`.
    """

    def __init__(
        self,
        hidden_dim: int,
        aux_hidden: int = 128,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.aux_hidden = int(aux_hidden)
        self.num_actions = int(num_actions)
        self.fc1 = nn.Linear(self.hidden_dim, self.aux_hidden, bias=True)
        self.fc2 = nn.Linear(self.aux_hidden, self.num_actions, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(h)))


@dataclass
class CraftV1Config:
    backbone: str = "preln_silu"  # "preln_silu" | "preln_swiglu" (also accepts "pre_ln_silu"/"pre_ln_swiglu")
    feature_dim: int = FEATURE_DIM
    hidden_dim: int = 256
    ff_dim: Optional[int] = None  # Defaults: hidden_dim for preln_silu, 176 (H=256) / aligned_16(2/3*H) for preln_swiglu
    num_blocks: int = 4
    num_actions: int = NUM_ACTIONS
    num_value_logits: Optional[int] = None  # None -> auto (38 for hl_gauss, 8 for scalar)
    use_film: Optional[bool] = None  # Model A: False (ICXV_FLAG_HAS_FILM=0, omits FILM_SPEC TLV)
    has_film: Optional[bool] = None  # Legacy alias synced with use_film
    has_head_act: bool = True
    film_hidden: int = DEFAULT_FILM_HIDDEN
    film_scale_bound: float = DEFAULT_FILM_SCALE_BOUND
    film_apply_mask: Optional[int] = None  # Defaults to (1 << (num_blocks + 1)) - 1 = 0x1F
    cond_indices: Tuple[int, ...] = DEFAULT_COND_INDICES
    value_head_mode: str = "hl_gauss"  # "hl_gauss" (38 logits) | "scalar" (8 logits)
    u_bins: int = 16
    u_min: float = -0.08
    u_max: float = 1.08
    u_sigma_ratio: float = 0.75
    steps_bins: int = 16
    steps_min: float = 0.0
    steps_max: float = 160.0
    steps_sigma_ratio: float = 0.75
    num_aux: int = 6
    # Training-only export-and-discard Top-10 Q_u auxiliary head (strictly omitted by export_icxv.py)
    use_train_aux: bool = False
    train_aux_hidden: int = 128

    def __post_init__(self) -> None:
        # Normalize backbone aliases
        bb_aliases = {
            "pre_ln_silu": "preln_silu",
            "preln_silu": "preln_silu",
            "pre_ln_swiglu": "preln_swiglu",
            "preln_swiglu": "preln_swiglu",
        }
        if self.backbone not in bb_aliases:
            raise ValueError(f"unsupported backbone: {self.backbone!r}")
        self.backbone = bb_aliases[self.backbone]

        # Sync use_film and legacy has_film cleanly
        if self.use_film is None and self.has_film is None:
            self.use_film = True
            self.has_film = True
        elif self.use_film is not None and self.has_film is None:
            self.use_film = bool(self.use_film)
            self.has_film = self.use_film
        elif self.use_film is None and self.has_film is not None:
            self.has_film = bool(self.has_film)
            self.use_film = self.has_film
        else:
            self.use_film = bool(self.use_film)
            self.has_film = bool(self.has_film)
            if self.use_film != self.has_film:
                raise ValueError(
                    f"conflicting use_film={self.use_film} and has_film={self.has_film}"
                )

        if self.value_head_mode not in ("hl_gauss", "scalar"):
            raise ValueError(
                f"unsupported value_head_mode: {self.value_head_mode!r} "
                f"(expected 'hl_gauss' or 'scalar')"
            )
        if int(self.num_aux) != 6:
            raise ValueError(f"ICXV v1 requires num_aux == 6, got {self.num_aux}")
        if self.u_max <= self.u_min:
            raise ValueError(f"u_max ({self.u_max}) must be > u_min ({self.u_min})")
        if self.steps_max <= self.steps_min:
            raise ValueError(
                f"steps_max ({self.steps_max}) must be > steps_min ({self.steps_min})"
            )

        self.cond_indices = tuple(int(i) for i in self.cond_indices)

        expected_val_logits = self.resolved_num_value_logits()
        if self.num_value_logits is None:
            self.num_value_logits = expected_val_logits
        elif int(self.num_value_logits) != expected_val_logits:
            raise ValueError(
                f"num_value_logits={self.num_value_logits} does not match "
                f"value_head_mode={self.value_head_mode!r} (expected {expected_val_logits})"
            )

    @classmethod
    def old_in_icxv(
        cls,
        hidden_dim: int = 192,
        num_blocks: int = 3,
        **kwargs,
    ) -> "CraftV1Config":
        """Model A preset: old-model architecture in ICXV v1 ABI (no FiLM, 8-logit scalar head)."""
        defaults = dict(
            backbone="preln_silu",
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            use_film=False,
            value_head_mode="scalar",
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def new_clean_icxv(
        cls,
        hidden_dim: int = 192,
        num_blocks: int = 4,
        **kwargs,
    ) -> "CraftV1Config":
        """Model B preset: clean new ICXV v1 architecture (FiLM + unbiased HL-Gauss [-0.08, 1.08])."""
        defaults = dict(
            backbone="preln_silu",
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            use_film=True,
            value_head_mode="hl_gauss",
            u_min=-0.08,
            u_max=1.08,
            u_sigma_ratio=0.75,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    def resolved_num_value_logits(self) -> int:
        if self.value_head_mode == "hl_gauss":
            return int(self.u_bins) + int(self.steps_bins) + int(self.num_aux)
        if self.value_head_mode == "scalar":
            return 1 + 1 + int(self.num_aux)
        raise ValueError(f"unsupported value_head_mode: {self.value_head_mode!r}")

    def build_head_spec(self) -> Tuple[Tuple[int, int, int, int, int, float, float], ...]:
        """Build the exact ICXV v1 `HEAD_SPEC` TLV entries matching this config."""
        if self.value_head_mode == "hl_gauss":
            u_bins = int(self.u_bins)
            s_bins = int(self.steps_bins)
            aux_off = u_bins + s_bins
            return (
                (1, 0, u_bins, 4, 1, float(self.u_min), float(self.u_max)),
                (4, u_bins, s_bins, 4, 1, float(self.steps_min), float(self.steps_max)),
                (2, aux_off + 0, 1, 1, 1, 0.0, 1.0),
                (3, aux_off + 1, 1, 1, 1, 0.0, 1.0),
                (5, aux_off + 2, 1, 1, 0, 0.0, 1.0),
                (6, aux_off + 3, 1, 1, 0, 0.0, 1.0),
                (7, aux_off + 4, 1, 1, 0, 0.0, 1.0),
                (8, aux_off + 5, 1, 1, 0, 0.0, 1.0),
            )
        if self.value_head_mode == "scalar":
            return (
                (1, 0, 1, 1, 1, 0.0, 1.0),
                (4, 1, 1, 1, 1, float(self.steps_min), float(self.steps_max)),
                (2, 2, 1, 1, 1, 0.0, 1.0),
                (3, 3, 1, 1, 1, 0.0, 1.0),
                (5, 4, 1, 1, 0, 0.0, 1.0),
                (6, 5, 1, 1, 0, 0.0, 1.0),
                (7, 6, 1, 1, 0, 0.0, 1.0),
                (8, 7, 1, 1, 0, 0.0, 1.0),
            )
        raise ValueError(f"unsupported value_head_mode: {self.value_head_mode!r}")

    def resolved_ff_dim(self) -> int:
        if self.ff_dim is not None:
            return int(self.ff_dim)
        if self.backbone == "preln_silu":
            return int(self.hidden_dim)
        if self.backbone == "preln_swiglu":
            return 176 if self.hidden_dim == 256 else max(16, int(round(self.hidden_dim * 2.0 / 3.0 / 16.0)) * 16)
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
    """Canonical icexiv-craft v1 policy-value network (no global ObsNorm).

    Supports both Model A (`use_film=False, value_head_mode="scalar"`, 8 value logits)
    and Model B (`use_film=True, value_head_mode="hl_gauss"`, 38 value logits).
    """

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
        self.value_head_mode = self.cfg.value_head_mode
        self.num_value_logits = self.cfg.resolved_num_value_logits()
        self.u_dim = int(self.cfg.u_bins) if self.value_head_mode == "hl_gauss" else 1
        self.steps_dim = int(self.cfg.steps_bins) if self.value_head_mode == "hl_gauss" else 1
        self.num_aux = int(self.cfg.num_aux)
        self.use_film = bool(self.cfg.use_film)
        self.has_film = self.use_film
        self.has_head_act = bool(self.cfg.has_head_act)
        self.use_train_aux = bool(self.cfg.use_train_aux)

        # Stem: linear with bias, NO stem LN and NO stem activation.
        self.stem = nn.Linear(self.feature_dim, self.hidden_dim, bias=True)

        # Optional Bounded Root-Folded FiLM (zero FiLM parameters when use_film=False)
        if self.use_film:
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

        # Optional private training-only Top-10 Q_u MLP (strictly omitted by export_icxv.py)
        if self.use_train_aux:
            self.train_aux_mlp: Optional[TrainAuxHead] = TrainAuxHead(
                hidden_dim=self.hidden_dim,
                aux_hidden=self.cfg.train_aux_hidden,
                num_actions=self.num_actions,
            )
        else:
            self.train_aux_mlp = None

        # HL-Gauss codecs (non-persistent buffers) in hl_gauss mode; None in scalar mode.
        if self.value_head_mode == "hl_gauss":
            self.hl_u: Optional[HLGaussCodec] = HLGaussCodec(
                self.cfg.u_min,
                self.cfg.u_max,
                num_bins=self.cfg.u_bins,
                sigma_ratio=self.cfg.u_sigma_ratio,
            )
            self.hl_steps: Optional[HLGaussCodec] = HLGaussCodec(
                self.cfg.steps_min,
                self.cfg.steps_max,
                num_bins=self.cfg.steps_bins,
                sigma_ratio=self.cfg.steps_sigma_ratio,
            )
        else:
            self.hl_u = None
            self.hl_steps = None

    def build_head_spec(self) -> Tuple[Tuple[int, int, int, int, int, float, float], ...]:
        """Return the exact ICXV v1 `HEAD_SPEC` TLV entries for this model."""
        return self.cfg.build_head_spec()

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
        u_end = self.u_dim
        steps_end = u_end + self.steps_dim
        aux_end = steps_end + self.num_aux
        out = {
            "policy_logits": policy_logits,
            "value_logits": value_logits,
            "u_logits": value_logits[:, 0:u_end],
            "steps_logits": value_logits[:, u_end:steps_end],
            "aux_logits": value_logits[:, steps_end:aux_end],
        }
        if self.train_aux_mlp is not None:
            out["train_aux_q_u_logits"] = self.train_aux_mlp(h)
        return out

    def predict_u_mean(self, u_logits: torch.Tensor) -> torch.Tensor:
        """Decode `U_raw` expectation `(B,)` clamped to `[0.0, 1.0]` for both modes."""
        if self.value_head_mode == "hl_gauss":
            assert self.hl_u is not None
            return self.hl_u.expected_value(u_logits).clamp(0.0, 1.0)
        return torch.sigmoid(u_logits.float().squeeze(-1)).clamp(0.0, 1.0)

    def predict_steps_mean(self, steps_logits: torch.Tensor) -> torch.Tensor:
        """Decode `E_steps` expectation `(B,)` for both modes."""
        if self.value_head_mode == "hl_gauss":
            assert self.hl_steps is not None
            return self.hl_steps.expected_value(steps_logits)
        r_min = float(self.cfg.steps_min)
        r_max = float(self.cfg.steps_max)
        return r_min + (r_max - r_min) * torch.sigmoid(steps_logits.float().squeeze(-1))

    def compute_value_heads_loss(
        self,
        out: Dict[str, torch.Tensor],
        u_target: torch.Tensor,
        steps_rem: torch.Tensor,
        aux_targets: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
        loss_cfg: Optional["CraftV1LossConfig"] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute weighted value, steps, and auxiliary head losses for both head modes.

        - `"hl_gauss"`: 16-bin HL-Gauss CE for `U_raw` (`[u_min, u_max]`) and `E_steps` (`[0, 160]`).
        - `"scalar"`: BCEWithLogits for `U_raw` (`[0, 1]`), and normalized Huber (`delta=0.10`,
          scaled by `scalar_steps_loss_scale=10.0` to match HL-Gauss gradient magnitude) for `E_steps / 160`.
        - Aux heads (both modes): applies `loss_cfg.aux_label_smoothing` (default `0.02`) ONLY to
          the 5 binary columns `[0, 1, 3, 4, 5]`; column `2` (`q_ratio`) remains unsmoothed.
          Input `aux_targets` is never modified in-place.
        """
        cfg = loss_cfg or CraftV1LossConfig()
        u_t = u_target.float().clamp(0.0, 1.0)
        bsz = u_t.shape[0]
        w = (
            torch.ones(bsz, device=u_t.device, dtype=torch.float32)
            if sample_weight is None
            else sample_weight.float().clamp_min(0.0)
        )
        w_sum = w.sum().clamp_min(1e-8)

        if self.value_head_mode == "hl_gauss":
            assert self.hl_u is not None and self.hl_steps is not None
            loss_u = self.hl_u.loss(out["u_logits"], u_t, sample_weight=w)
            loss_steps = self.hl_steps.loss(out["steps_logits"], steps_rem.float(), sample_weight=w)
            hl_reg = torch.zeros((), device=u_t.device, dtype=torch.float32)
            if float(cfg.hl_ord_smooth_weight) > 0.0 and self.u_dim >= 2:
                w_u = self.value_head.weight[: self.u_dim].float()
                hl_reg = hl_reg + float(cfg.hl_ord_smooth_weight) * (w_u[1:] - w_u[:-1]).pow(2).mean()
            if float(cfg.hl_z_loss_weight) > 0.0:
                z_per_sample = torch.logsumexp(out["u_logits"].float(), dim=-1).pow(2)
                hl_reg = hl_reg + float(cfg.hl_z_loss_weight) * ((z_per_sample * w).sum() / w_sum)
        else:
            hl_reg = torch.zeros((), device=u_t.device, dtype=torch.float32)
            u_bce = F.binary_cross_entropy_with_logits(
                out["u_logits"].float().squeeze(-1),
                u_t,
                reduction="none",
            )
            loss_u = (u_bce * w).sum() / w_sum

            steps_span = max(float(self.cfg.steps_max - self.cfg.steps_min), 1e-6)
            steps_target_norm = (
                (steps_rem.float() - float(self.cfg.steps_min)) / steps_span
            ).clamp(0.0, 1.0)
            steps_pred_norm = torch.sigmoid(out["steps_logits"].float().squeeze(-1))
            steps_huber = F.huber_loss(
                steps_pred_norm,
                steps_target_norm,
                reduction="none",
                delta=float(cfg.scalar_steps_huber_delta),
            ) * float(cfg.scalar_steps_loss_scale)
            loss_steps = (steps_huber * w).sum() / w_sum

        aux_raw = aux_targets.float().clamp(0.0, 1.0)
        eps = float(cfg.aux_label_smoothing)
        if eps < 0.0 or eps >= 1.0:
            raise ValueError(f"aux_label_smoothing must be in [0, 1), got {eps}")
        if eps > 0.0:
            aux_t = aux_raw.clone()
            aux_t[:, BINARY_AUX_INDICES] = aux_raw[:, BINARY_AUX_INDICES] * (1.0 - eps) + 0.5 * eps
        else:
            aux_t = aux_raw

        aux_bce_per_sample = F.binary_cross_entropy_with_logits(
            out["aux_logits"].float(),
            aux_t,
            reduction="none",
        ).mean(dim=-1)
        loss_aux = (aux_bce_per_sample * w).sum() / w_sum

        loss_value_total = cfg.w_u * loss_u + cfg.w_s * loss_steps + cfg.w_aux * loss_aux + hl_reg
        return {
            "loss_u": loss_u,
            "loss_steps": loss_steps,
            "loss_aux": loss_aux,
            "loss_value_total": loss_value_total,
        }

    @torch.no_grad()
    def predict_decoded(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run forward pass and decode all 8 ICXV v1 value heads."""
        out = self.forward(features)
        aux_p = torch.sigmoid(out["aux_logits"].float())
        u_raw = self.predict_u_mean(out["u_logits"])
        e_steps = self.predict_steps_mean(out["steps_logits"])
        if self.value_head_mode == "hl_gauss":
            assert self.hl_u is not None and self.hl_steps is not None
            u_var = self.hl_u.variance(out["u_logits"])
            steps_var = self.hl_steps.variance(out["steps_logits"])
        else:
            u_var = torch.zeros_like(u_raw)
            steps_var = torch.zeros_like(e_steps)
        return {
            "policy_logits": out["policy_logits"],
            "value_logits": out["value_logits"],
            "u_raw": u_raw,
            "u_var": u_var,
            "e_steps": e_steps,
            "steps_var": steps_var,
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
    aux_label_smoothing: float = 0.02  # Applied only to binary aux cols [0,1,3,4,5]; col 2 untouched
    scalar_steps_huber_delta: float = 0.10
    scalar_steps_loss_scale: float = 10.0  # 1/delta scaling so scalar Huber grad matches HL-Gauss scale
    # R2 zero-inference-cost HL-Gauss stability regularizers (active strictly in value_head_mode=="hl_gauss")
    hl_ord_smooth_weight: float = 2e-3
    hl_z_loss_weight: float = 5e-4
    # Pure Stage 2 export-and-discard Top-10 Q_u auxiliary head weight (default 0.0; Run 2 uses 0.04, annealed 1.0->0.0 in Cooldown)
    w_train_aux_q_u: float = 0.0
    train_aux_scale: float = 1.0
    train_aux_q_visits_prior: float = 4.0


def compute_train_aux_loss(
    model: CraftV1Net,
    outputs: Dict[str, torch.Tensor],
    *,
    is_full_search: torch.Tensor,
    sample_weight: torch.Tensor,
    train_aux_flags: Optional[torch.Tensor] = None,
    top_act_idx: Optional[torch.Tensor] = None,
    top_visits: Optional[torch.Tensor] = None,
    top_q_u: Optional[torch.Tensor] = None,
    loss_cfg: Optional[CraftV1LossConfig] = None,
) -> Dict[str, torch.Tensor]:
    """Compute masked loss for the pure training-only Top-10 `Q_u` auxiliary MLP.

    Anti-pollution invariants:
      - Strictly requires `is_full_search == 1`, `(train_aux_flags & 1) != 0`,
        `0 <= top_act_idx < num_actions`, and `top_visits >= 2`, weighted by
        `w_a = visits / (visits + 4.0)`. Unvisited actions never receive gradient.
    """
    cfg = loss_cfg or CraftV1LossConfig()
    zero = outputs["policy_logits"].sum() * 0.0

    if (
        model.train_aux_mlp is None
        or "train_aux_q_u_logits" not in outputs
        or float(cfg.train_aux_scale) <= 0.0
        or float(cfg.w_train_aux_q_u) <= 0.0
        or train_aux_flags is None
        or top_act_idx is None
        or top_visits is None
        or top_q_u is None
    ):
        return {
            "loss_train_aux": zero,
            "loss_train_q_u": zero,
        }

    w = sample_weight.float().clamp_min(0.0)
    flags_u8 = train_aux_flags.to(dtype=torch.int64)
    has_top_q = ((flags_u8 & 1) > 0) & (is_full_search > 0)
    act_i64 = top_act_idx.long()
    vis_f = top_visits.float()
    valid_slot = (
        has_top_q.unsqueeze(1)
        & (act_i64 >= 0)
        & (act_i64 < model.num_actions)
        & (vis_f >= 2.0)
    )
    safe_idx = act_i64.clamp(0, model.num_actions - 1)
    pred_qu_logits = outputs["train_aux_q_u_logits"].float().gather(1, safe_idx)

    conf_w = vis_f.clamp_min(0.0) / (
        vis_f.clamp_min(0.0) + float(cfg.train_aux_q_visits_prior)
    )
    slot_w = torch.where(valid_slot, conf_w * w.unsqueeze(1), torch.zeros_like(conf_w))
    slot_w_sum = slot_w.sum()

    qu_bce = F.binary_cross_entropy_with_logits(
        pred_qu_logits,
        top_q_u.float().clamp(0.0, 1.0),
        reduction="none",
    )
    loss_q_u = torch.where(
        slot_w_sum > 0.0,
        (qu_bce * slot_w).sum() / slot_w_sum.clamp_min(1e-8),
        pred_qu_logits.sum() * 0.0,
    )
    loss_train_aux = float(cfg.train_aux_scale) * float(cfg.w_train_aux_q_u) * loss_q_u
    return {
        "loss_train_aux": loss_train_aux,
        "loss_train_q_u": loss_q_u,
    }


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
    batch: Optional[Dict[str, torch.Tensor]] = None,
    loss_cfg: Optional[CraftV1LossConfig] = None,
    *,
    policy_target: Optional[torch.Tensor] = None,
    legal_mask: Optional[torch.Tensor] = None,
    z_mc: Optional[torch.Tensor] = None,
    v_mix: Optional[torch.Tensor] = None,
    steps_rem: Optional[torch.Tensor] = None,
    aux_targets: Optional[torch.Tensor] = None,  # [B, 6] = [p_comp, p_full, q_ratio, t1, t2, t3]
    is_full_search: Optional[torch.Tensor] = None,  # [B] bool or uint8 (1=full search, 0=fast search)
    sample_weight: Optional[torch.Tensor] = None,
    policy_weight: Optional[torch.Tensor] = None,
    train_aux_flags: Optional[torch.Tensor] = None,
    top_act_idx: Optional[torch.Tensor] = None,
    top_visits: Optional[torch.Tensor] = None,
    top_q_u: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute balanced v1 loss with KataGo Playout Cap policy masking.

    Supports both keyword arguments (legacy callers) and passing a `batch` dict:
    `compute_v1_loss(model, out, batch, loss_cfg)`.

    When `is_full_search == 0`, the sample contributes ZERO gradient to the policy head
    while still supervising `U_raw`, `E_steps`, and the 6 auxiliary heads.
    Optional `policy_weight` multiplies per-sample policy KL weight independently of
    value/steps/aux `sample_weight` (e.g. to prevent 100%-full Reanalyze shards from
    diluting fresh self-play policy gradients).
    """
    if batch is not None:
        if policy_target is None:
            policy_target = batch["policy_target"]
        if legal_mask is None:
            legal_mask = batch["legal_mask"]
        if z_mc is None:
            z_mc = batch["z_mc"]
        if v_mix is None:
            v_mix = batch.get("v_mix", z_mc)
        if steps_rem is None:
            steps_rem = batch["steps_rem"]
        if aux_targets is None:
            aux_targets = batch["aux_targets"]
        if is_full_search is None:
            is_full_search = batch.get(
                "is_full_search",
                torch.ones(z_mc.shape[0], device=z_mc.device, dtype=torch.uint8),
            )
        if sample_weight is None:
            sample_weight = batch.get("sample_weight")
        if policy_weight is None:
            policy_weight = batch.get("policy_weight")
        if train_aux_flags is None:
            train_aux_flags = batch.get("train_aux_flags")
        if top_act_idx is None:
            top_act_idx = batch.get("top_act_idx")
        if top_visits is None:
            top_visits = batch.get("top_visits")
        if top_q_u is None:
            top_q_u = batch.get("top_q_u")

    if (
        policy_target is None
        or legal_mask is None
        or z_mc is None
        or v_mix is None
        or steps_rem is None
        or aux_targets is None
        or is_full_search is None
    ):
        raise ValueError("compute_v1_loss requires all target tensors via kwargs or batch dict")

    cfg = loss_cfg or CraftV1LossConfig()
    bsz = z_mc.shape[0]
    w = (
        torch.ones(bsz, device=z_mc.device, dtype=torch.float32)
        if sample_weight is None
        else sample_weight.float().clamp_min(0.0)
    )

    # 1. Policy KL masked by KataGo Playout Cap (`is_full_search == 1`), pure-tensor without CUDA-CPU sync.
    #    Apply `broken_policy_weight` strictly to policy KL via UNSMOOTHED `p_comp = aux_targets[:, 0] < 0.5`
    #    so value/steps/aux heads retain 100% unbiased sample weighting (zero Bayesian value shift).
    full_mask = (is_full_search > 0).float()
    pol_weights = w * full_mask
    bpw = float(cfg.broken_policy_weight)
    if bpw != 1.0:
        p_comp_unsmoothed = aux_targets[:, 0].float()
        pol_weights = pol_weights * torch.where(
            p_comp_unsmoothed < 0.5,
            torch.full_like(p_comp_unsmoothed, bpw),
            torch.ones_like(p_comp_unsmoothed),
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
    val_losses = model.compute_value_heads_loss(
        outputs,
        u_target,
        steps_rem,
        aux_targets,
        sample_weight=w,
        loss_cfg=cfg,
    )

    # 3. Optional pure Stage 2 export-and-discard Top-10 Q_u auxiliary loss
    train_aux_losses = compute_train_aux_loss(
        model,
        outputs,
        is_full_search=is_full_search,
        sample_weight=w,
        train_aux_flags=train_aux_flags,
        top_act_idx=top_act_idx,
        top_visits=top_visits,
        top_q_u=top_q_u,
        loss_cfg=cfg,
    )

    total = (
        cfg.w_policy * loss_policy
        + val_losses["loss_value_total"]
        + train_aux_losses["loss_train_aux"]
    )
    metrics = {
        "loss_total": total.detach(),
        "loss_policy": loss_policy.detach(),
        "loss_u": val_losses["loss_u"].detach(),
        "loss_steps": val_losses["loss_steps"].detach(),
        "loss_aux": val_losses["loss_aux"].detach(),
        "loss_train_aux": train_aux_losses["loss_train_aux"].detach(),
        "loss_train_q_u": train_aux_losses["loss_train_q_u"].detach(),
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
