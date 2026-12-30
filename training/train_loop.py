"""PyTorch CUDA mixed-precision (BF16/TF32) training loop for icexiv-craft v1.

Supports:
  - Multi-`.azshard` zero-copy mmap datasets (`MultiShardReader`)
  - `PreLnSilu` (H=256/4B) and `PreLnSwiGlu` (H=256/4B, d_ff=176) backbones
  - Bounded Root-Folded FiLM, Dual 16-bin HL-Gauss + 6 Aux heads, KataGo Playout Cap
  - Muon + AdamW hybrid optimizer (FiLM wd=1e-2) + WSD (5%/75%/20%) + Tail SWA + Online EMA
  - Checkpoint save/resume + standalone cooldown annealing (`--cooldown-steps`)
  - Validation monitoring: Policy KL (full-search masked), Top-1, Value MAE, 15-bin ECE,
    Steps MAE (all / >60 / >80), Aux BCE, GPU throughput (samples/s), peak VRAM (MiB)
  - Periodic and final ICXV abi=1 export (FP32 / FP16) with optional verifier cross-check
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from training.export_icxv import export_icxv
from training.model import (
    CraftV1Config,
    CraftV1LossConfig,
    CraftV1Net,
    compute_ece,
    compute_v1_loss,
    masked_policy_kl_per_sample,
)
from training.optim import (
    GroupScaledAdamW,
    MuonAdamWHybrid,
    OnlineEMA,
    TailSWA,
    WSDScheduler,
    _extract_checkpoint_state_dict,
    build_adamw_optimizer,
    build_muon_adamw_optimizer,
    project_linear_row_l2_max_,
)
from training.ppo_format import (
    AzPpoGpuBatchSampler,
    AzPpoReader,
    discover_azppo,
)
from training.shard_format import (
    MultiShardReader,
    decode_legal_mask,
    discover_shards,
)
from training.verify_icxv import verify_against_pytorch


def build_craft_v1_config(
    *,
    backbone: str = "preln_silu",
    hidden_dim: int = 256,
    ff_dim: Optional[int] = None,
    num_blocks: int = 4,
    use_film: bool = True,
    has_head_act: bool = True,
    value_head_mode: str = "hl_gauss",
    arch_preset: Optional[str] = None,
    use_train_aux: bool = False,
    train_aux_hidden: int = 128,
) -> CraftV1Config:
    """Build `CraftV1Config` compatibly across pre-W1 (`has_film`) and post-W1 (`use_film`/`value_head_mode`)."""
    valid_fields = {f.name for f in fields(CraftV1Config)}
    extra_train_kwargs: Dict[str, Any] = {}
    if "use_train_aux" in valid_fields:
        extra_train_kwargs["use_train_aux"] = bool(use_train_aux)
    if "train_aux_hidden" in valid_fields:
        extra_train_kwargs["train_aux_hidden"] = int(train_aux_hidden)

    if arch_preset == "old_icxv" and hasattr(CraftV1Config, "old_in_icxv"):
        base = CraftV1Config.old_in_icxv(
            hidden_dim=hidden_dim, num_blocks=num_blocks, **extra_train_kwargs
        )
        if ff_dim is not None and "ff_dim" in valid_fields:
            base.ff_dim = ff_dim
        if "has_head_act" in valid_fields:
            base.has_head_act = bool(has_head_act)
        if backbone and "backbone" in valid_fields:
            base.backbone = backbone
        return base
    if arch_preset == "new_icxv" and hasattr(CraftV1Config, "new_clean_icxv"):
        base = CraftV1Config.new_clean_icxv(
            hidden_dim=hidden_dim, num_blocks=num_blocks, **extra_train_kwargs
        )
        if ff_dim is not None and "ff_dim" in valid_fields:
            base.ff_dim = ff_dim
        if "has_head_act" in valid_fields:
            base.has_head_act = bool(has_head_act)
        if backbone and "backbone" in valid_fields:
            base.backbone = backbone
        return base

    kwargs: Dict[str, Any] = dict(extra_train_kwargs)
    if "backbone" in valid_fields:
        kwargs["backbone"] = backbone
    if "hidden_dim" in valid_fields:
        kwargs["hidden_dim"] = int(hidden_dim)
    if "ff_dim" in valid_fields:
        kwargs["ff_dim"] = ff_dim
    if "num_blocks" in valid_fields:
        kwargs["num_blocks"] = int(num_blocks)
    if "use_film" in valid_fields:
        kwargs["use_film"] = bool(use_film)
    if "has_film" in valid_fields:
        kwargs["has_film"] = bool(use_film)
    if "has_head_act" in valid_fields:
        kwargs["has_head_act"] = bool(has_head_act)
    if "value_head_mode" in valid_fields:
        kwargs["value_head_mode"] = str(value_head_mode)
    return CraftV1Config(**kwargs)


def craft_v1_config_from_dict(raw: Dict[str, Any]) -> CraftV1Config:
    """Reconstruct `CraftV1Config` from a serialized checkpoint dict across schema versions."""
    valid_fields = {f.name for f in fields(CraftV1Config)}
    data = dict(raw)
    if "use_film" in valid_fields and "use_film" not in data and "has_film" in data:
        data["use_film"] = bool(data["has_film"])
    if "has_film" in valid_fields and "has_film" not in data and "use_film" in data:
        data["has_film"] = bool(data["use_film"])
    if "cond_indices" in data and isinstance(data["cond_indices"], list):
        data["cond_indices"] = tuple(data["cond_indices"])
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return CraftV1Config(**filtered)


def _make_loss_config(
    *,
    w_policy: float = 1.0,
    w_u: float = 0.18,
    w_s: float = 0.12,
    w_aux: float = 0.14,
    mix_alpha: float = 0.5,
    broken_policy_weight: float = 0.50,
    aux_label_smoothing: float = 0.02,
    w_train_aux_q_u: float = 0.0,
    train_aux_scale: float = 1.0,
) -> CraftV1LossConfig:
    valid_fields = {f.name for f in fields(CraftV1LossConfig)}
    kwargs: Dict[str, Any] = {
        "w_policy": float(w_policy),
        "w_u": float(w_u),
        "w_s": float(w_s),
        "w_aux": float(w_aux),
        "mix_alpha": float(mix_alpha),
        "broken_policy_weight": float(broken_policy_weight),
    }
    if "aux_label_smoothing" in valid_fields:
        kwargs["aux_label_smoothing"] = float(aux_label_smoothing)
    if "w_train_aux_q_u" in valid_fields:
        kwargs["w_train_aux_q_u"] = float(w_train_aux_q_u)
    if "train_aux_scale" in valid_fields:
        kwargs["train_aux_scale"] = float(train_aux_scale)
    cfg = CraftV1LossConfig(**kwargs)
    if "aux_label_smoothing" not in valid_fields:
        setattr(cfg, "aux_label_smoothing", float(aux_label_smoothing))
    return cfg


def _load_model_state_dict_allow_train_aux(
    model: CraftV1Net,
    state_dict: Dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    """Load inference weights strictly while allowing training-only `train_aux_mlp.*` keys to differ."""
    moved = {k: v.to(device) for k, v in state_dict.items()}
    incompat = model.load_state_dict(moved, strict=False)
    bad_missing = [k for k in incompat.missing_keys if not k.startswith("train_aux_mlp.")]
    bad_unexpected = [k for k in incompat.unexpected_keys if not k.startswith("train_aux_mlp.")]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"state_dict mismatch (non-train_aux keys): "
            f"missing={bad_missing}, unexpected={bad_unexpected}"
        )


def _predict_u_mean(model: CraftV1Net, u_logits: torch.Tensor) -> torch.Tensor:
    """Decode expected utility in `[0, 1]` via W1 `model.predict_u_mean` (with pre-merge fallback)."""
    if hasattr(model, "predict_u_mean"):
        return model.predict_u_mean(u_logits)
    if u_logits.shape[-1] == 1:
        return torch.sigmoid(u_logits.float().squeeze(-1)).clamp(0.0, 1.0)
    return model.hl_u.expected_value(u_logits).clamp(0.0, 1.0)


def _predict_steps_mean(model: CraftV1Net, steps_logits: torch.Tensor) -> torch.Tensor:
    """Decode expected remaining steps via W1 `model.predict_steps_mean` (with pre-merge fallback)."""
    if hasattr(model, "predict_steps_mean"):
        return model.predict_steps_mean(steps_logits)
    if steps_logits.shape[-1] == 1:
        steps_max = float(getattr(model.cfg, "steps_max", 160.0))
        return torch.sigmoid(steps_logits.float().squeeze(-1)) * steps_max
    return model.hl_steps.expected_value(steps_logits)


def _compute_value_heads_loss(
    model: CraftV1Net,
    out: Dict[str, torch.Tensor],
    u_target: torch.Tensor,
    steps_rem: torch.Tensor,
    aux_targets: torch.Tensor,
    sample_weight: Optional[torch.Tensor],
    loss_cfg: CraftV1LossConfig,
) -> Dict[str, torch.Tensor]:
    """Compute value/steps/aux losses via W1 `model.compute_value_heads_loss` (with pre-merge fallback)."""
    if hasattr(model, "compute_value_heads_loss"):
        return model.compute_value_heads_loss(
            out, u_target, steps_rem, aux_targets, sample_weight, loss_cfg
        )

    bsz = u_target.shape[0]
    w = (
        torch.ones(bsz, device=u_target.device, dtype=torch.float32)
        if sample_weight is None
        else sample_weight.float().clamp_min(0.0)
    )
    w_sum = w.sum().clamp_min(1e-8)

    u_tgt = u_target.float().clamp(0.0, 1.0)
    if out["u_logits"].shape[-1] == 1:
        u_per = F.binary_cross_entropy_with_logits(
            out["u_logits"].float().squeeze(-1), u_tgt, reduction="none"
        )
        loss_u = (u_per * w).sum() / w_sum
        steps_max = float(getattr(model.cfg, "steps_max", 160.0))
        s_pred = torch.sigmoid(out["steps_logits"].float().squeeze(-1))
        s_tgt = (steps_rem.float() / max(1.0, steps_max)).clamp(0.0, 1.0)
        s_per = F.huber_loss(s_pred, s_tgt, delta=0.10, reduction="none")
        loss_steps = (s_per * w).sum() / w_sum
    else:
        loss_u = model.hl_u.loss(out["u_logits"], u_tgt, sample_weight=w)
        loss_steps = model.hl_steps.loss(out["steps_logits"], steps_rem.float(), sample_weight=w)

    aux_tgt = aux_targets.float().clamp(0.0, 1.0)
    eps = float(getattr(loss_cfg, "aux_label_smoothing", 0.0))
    if eps > 0.0:
        aux_tgt = aux_tgt.clone()
        bin_cols = (0, 1, 3, 4, 5)
        aux_tgt[:, bin_cols] = aux_tgt[:, bin_cols] * (1.0 - eps) + 0.5 * eps
    aux_per = F.binary_cross_entropy_with_logits(
        out["aux_logits"].float(), aux_tgt, reduction="none"
    ).mean(dim=-1)
    loss_aux = (aux_per * w).sum() / w_sum

    loss_value_total = (
        float(loss_cfg.w_u) * loss_u
        + float(loss_cfg.w_s) * loss_steps
        + float(loss_cfg.w_aux) * loss_aux
    )
    return {
        "loss_u": loss_u,
        "loss_steps": loss_steps,
        "loss_aux": loss_aux,
        "loss_value_total": loss_value_total,
    }


def _call_compute_v1_loss(
    model: CraftV1Net,
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    loss_cfg: CraftV1LossConfig,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Invoke `compute_v1_loss` supporting both keyword-arg and batch-dict signatures."""
    sig = inspect.signature(compute_v1_loss)
    if "policy_target" in sig.parameters:
        extra_kw: Dict[str, Any] = {}
        for k in ("train_aux_flags", "top_act_idx", "top_visits", "top_q_u"):
            if k in sig.parameters and k in batch:
                extra_kw[k] = batch[k]
        return compute_v1_loss(
            model,
            out,
            policy_target=batch["policy_target"],
            legal_mask=batch["legal_mask"],
            z_mc=batch["z_mc"],
            v_mix=batch["v_mix"],
            steps_rem=batch["steps_rem"],
            aux_targets=batch["aux_targets"],
            is_full_search=batch["is_full_search"],
            sample_weight=batch["sample_weight"],
            policy_weight=batch.get("policy_weight"),
            loss_cfg=loss_cfg,
            **extra_kw,
        )
    return compute_v1_loss(model, out, batch, loss_cfg)


def split_train_val_holdout_indices(
    n_total: int,
    last_shard_len: int,
    val_holdout_frac: float,
    *,
    num_blocks: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Split `[0, n_total)` into disjoint train/val indices using 5 equidistant blocks on the newest shard.

    Falls back to the original single tail block when `n_hold < 10`, and strictly guarantees
    `len(train_idx) + len(val_idx) == n_total` with zero overlap.
    """
    n_tot = int(n_total)
    l_last = int(last_shard_len)
    if val_holdout_frac <= 0.0 or l_last <= 0 or n_tot <= 1:
        return np.arange(0, n_tot, dtype=np.int64), None

    n_hold = int(round(l_last * float(val_holdout_frac)))
    if not (1 <= n_hold < n_tot):
        return np.arange(0, n_tot, dtype=np.int64), None
    n_hold = min(n_hold, l_last)
    if n_hold >= n_tot:
        return np.arange(0, n_tot, dtype=np.int64), None

    k_blocks = max(1, int(num_blocks))
    if n_hold < 10 or l_last < k_blocks or n_hold >= l_last:
        val_idx = np.arange(n_tot - n_hold, n_tot, dtype=np.int64)
        train_idx = np.arange(0, n_tot - n_hold, dtype=np.int64)
        return train_idx, val_idx

    shard_start = n_tot - l_last
    strata: List[Tuple[int, int]] = []
    for k in range(k_blocks):
        s_lo = shard_start + (k * l_last) // k_blocks
        s_hi = shard_start + ((k + 1) * l_last) // k_blocks
        strata.append((s_lo, s_hi))

    base = n_hold // k_blocks
    rem = n_hold % k_blocks
    counts = [base + (1 if k < rem else 0) for k in range(k_blocks)]
    caps = [s_hi - s_lo for s_lo, s_hi in strata]

    # Clamp to per-stratum capacity and redistribute any overflow deterministically
    overflow = 0
    for k in range(k_blocks):
        if counts[k] > caps[k]:
            overflow += counts[k] - caps[k]
            counts[k] = caps[k]
    for k in range(k_blocks):
        if overflow <= 0:
            break
        spare = caps[k] - counts[k]
        take = min(spare, overflow)
        counts[k] += take
        overflow -= take

    is_val = np.zeros(n_tot, dtype=np.bool_)
    for (s_lo, s_hi), cnt in zip(strata, counts):
        if cnt > 0:
            is_val[s_hi - cnt : s_hi] = True

    val_idx = np.nonzero(is_val)[0].astype(np.int64)
    train_idx = np.nonzero(~is_val)[0].astype(np.int64)
    assert val_idx.size == n_hold
    assert train_idx.size + val_idx.size == n_tot
    return train_idx, val_idx


@dataclass
class TrainConfig:
    train_shards: Tuple[str, ...]
    val_shards: Tuple[str, ...] = ()
    out_dir: str = "/tmp/icexiv_train_run"
    backbone: str = "preln_silu"  # "preln_silu" | "preln_swiglu"
    hidden_dim: int = 256
    ff_dim: Optional[int] = None
    num_blocks: int = 4
    has_film: bool = True
    use_film: Optional[bool] = None  # If set, takes precedence over legacy `has_film`
    has_head_act: bool = True
    value_head_mode: str = "hl_gauss"  # "hl_gauss" | "scalar"
    arch_preset: Optional[str] = None  # Optional "old_icxv" | "new_icxv"
    epochs: int = 10
    batch_size: int = 2048
    optimizer: str = "muon_adamw"  # "muon_adamw" | "adamw"
    decay_style: str = "linear"  # "linear" | "cosine"
    muon_lr: float = 1.2e-2
    adamw_lr: float = 1.5e-3
    weight_decay: float = 3e-3
    muon_weight_decay: float = 2e-2
    film_weight_decay: float = 1e-2
    value_head_weight_decay: float = 1e-2
    grad_clip: float = 1.0
    mix_alpha: float = 0.5
    broken_policy_weight: float = 0.50
    aux_label_smoothing: float = 0.02
    w_policy: float = 1.0
    w_u: float = 0.18
    w_s: float = 0.12
    w_aux: float = 0.14
    # Pure Stage 2 export-and-discard Top-10 Q_u auxiliary head + optional row L2 guardrail
    use_train_aux: bool = False
    train_aux_hidden: int = 128
    w_train_aux_q_u: float = 0.0
    train_aux_scale_start: float = 1.0
    train_aux_scale_end: Optional[float] = None
    weight_row_l2_max: float = 0.0
    weight_row_l2_include_heads: bool = False
    precision: str = "bf16"  # "bf16" | "fp32"
    ema_decay: float = 0.995
    swa_start_frac: Optional[float] = None  # None = default (in_decay_phase or >= 0.80); explicit float strictly gates SWA start
    disable_swa: bool = False
    export_source: str = "auto"  # "auto" | "ema" | "swa" | "model"
    export_every_epochs: int = 0
    export_dtypes: Tuple[str, ...] = ("fp32", "fp16")
    verify_exports: bool = True
    init_from: Optional[str] = None  # Load model weights ONLY (fresh optimizer/scheduler/EMA/SWA)
    init_state_key: str = "model_state_dict"  # Key to unwrap from `init_from`
    resume_from: Optional[str] = None
    cooldown_steps: int = 0
    lr_segment_start: Optional[float] = None  # Optional explicit cooldown linear segment start scale
    lr_segment_end: Optional[float] = None  # Optional explicit cooldown linear segment end scale
    reset_swa: Optional[bool] = None  # Defaults to True when cooldown_steps > 0, False otherwise
    warmup_steps: Optional[int] = None  # Explicit warmup steps (takes priority over warmup_frac)
    wsd_total_steps: int = 0  # 0 = steps_per_epoch * epochs; >0 pins total WSD horizon across rounds
    stable_frac: float = 0.75
    freeze_backbone_value_only: bool = False  # Phase 3 calibration: freeze stem/film/blocks/head_ln/policy_head, calibrate value_head
    value_calib_lr: float = 5e-4
    value_calib_weight_decay: float = 1e-3
    shard_weights: Optional[Tuple[float, ...]] = None  # Optional per-shard sample_weight multipliers
    shard_policy_weights: Optional[Tuple[float, ...]] = None  # Optional per-shard policy KL multipliers
    val_holdout_frac: float = 0.0  # If >0 and val_shards empty, holds out 5-block stratified slice of newest shard
    log_every: int = 50
    preload_to_gpu: bool = False
    seed: int = 42
    device: str = "auto"

    def resolved_use_film(self) -> bool:
        return bool(self.has_film if self.use_film is None else self.use_film)


@dataclass
class PpoTrainConfig:
    """Configuration for Stage 1 GPU Masked Clipped PPO training on `.azppo` (`AZP1`) files."""

    out_dir: str = "/tmp/icexiv_ppo_run"
    backbone: str = "preln_silu"
    hidden_dim: int = 192
    ff_dim: Optional[int] = None
    num_blocks: int = 4
    use_film: bool = True
    has_head_act: bool = True
    value_head_mode: str = "hl_gauss"
    arch_preset: Optional[str] = None
    ppo_epochs: int = 3
    batch_size: int = 2048
    clip_eps: float = 0.20
    ent_coef_start: float = 0.005
    ent_coef_end: float = 0.001
    normalize_advantages: bool = True
    target_kl: Optional[float] = None
    lr: float = 5e-4
    lr_end: Optional[float] = None
    decay_style: str = "linear"  # "linear" | "cosine"
    weight_decay: float = 1e-3
    film_weight_decay: float = 1.2e-2
    value_head_weight_decay: float = 1.5e-2
    grad_clip: float = 1.0
    vf_coef: float = 1.0
    w_u: float = 0.18
    w_s: float = 0.12
    w_aux: float = 0.14
    aux_label_smoothing: float = 0.02
    weight_row_l2_max: float = 0.0
    weight_row_l2_include_heads: bool = False
    ema_decay: float = 0.995
    export_source: str = "model"  # "model" | "ema"
    export_dtypes: Tuple[str, ...] = ("fp16",)
    verify_exports: bool = True
    init_from: Optional[str] = None  # Warm-start weights only (e.g. from Stage 0 BC checkpoint)
    init_state_key: str = "model_state_dict"
    resume_from: Optional[str] = None  # Full PPO checkpoint resume (model + optimizer + ema)
    precision: str = "bf16"  # "bf16" | "fp32"
    val_holdout_frac: float = 0.05
    seed: int = 42
    device: str = "auto"


@torch.no_grad()
def compute_weight_health(model: CraftV1Net) -> Dict[str, float]:
    """Compute trunk/head weight norm health diagnostics (`blocks_2d_l2_norm`, `value_max_abs`)."""
    blocks_sq = 0.0
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and p.ndim >= 2:
            blocks_sq += float(p.detach().float().pow(2).sum().item())
    return {
        "blocks_2d_l2_norm": math.sqrt(blocks_sq),
        "value_max_abs": float(model.value_head.weight.detach().float().abs().max().item()),
        "policy_max_abs": float(model.policy_head.weight.detach().float().abs().max().item()),
    }


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _records_to_tensors(
    batch: np.ndarray,
    device: torch.device,
    *,
    non_blocking: bool = False,
    policy_weight: Optional[np.ndarray] = None,
) -> Dict[str, torch.Tensor]:
    features = torch.from_numpy(np.ascontiguousarray(batch["features"], dtype=np.float32))
    policy_target = torch.from_numpy(
        np.ascontiguousarray(batch["policy_target"], dtype=np.float32)
    )
    legal_mask = torch.from_numpy(decode_legal_mask(batch["legal_mask"]))
    z_mc = torch.from_numpy(np.ascontiguousarray(batch["z_mc"], dtype=np.float32))
    v_mix = torch.from_numpy(np.ascontiguousarray(batch["v_mix"], dtype=np.float32))
    steps_rem = torch.from_numpy(np.ascontiguousarray(batch["steps_rem"], dtype=np.float32))
    aux = np.concatenate(
        [
            batch["p_comp"][:, None],
            batch["p_full"][:, None],
            batch["q_ratio"][:, None],
            batch["tiers_hit"],
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    aux_targets = torch.from_numpy(np.ascontiguousarray(aux))
    sample_weight = torch.from_numpy(
        np.ascontiguousarray(batch["sample_weight"], dtype=np.float32)
    )
    is_full_search = torch.from_numpy(
        np.ascontiguousarray(batch["is_full_search"], dtype=np.uint8)
    )
    pol_w = (
        torch.from_numpy(np.ascontiguousarray(policy_weight, dtype=np.float32))
        if policy_weight is not None
        else None
    )
    field_names = set(batch.dtype.names or ())
    has_v2_top_q = {"train_aux_flags", "top_act_idx", "top_visits", "top_q_u"}.issubset(field_names)
    if has_v2_top_q:
        train_aux_flags_t = torch.from_numpy(
            np.ascontiguousarray(batch["train_aux_flags"], dtype=np.uint8)
        )
        top_act_idx_t = torch.from_numpy(
            np.ascontiguousarray(batch["top_act_idx"], dtype=np.uint8)
        )
        top_visits_t = torch.from_numpy(
            np.ascontiguousarray(batch["top_visits"], dtype=np.int32)
        )
        top_q_u_t = torch.from_numpy(
            np.ascontiguousarray(batch["top_q_u"], dtype=np.float32)
        )
    else:
        train_aux_flags_t = None
        top_act_idx_t = None
        top_visits_t = None
        top_q_u_t = None

    if device.type == "cuda":
        out = {
            "features": features.pin_memory().to(device, non_blocking=non_blocking),
            "policy_target": policy_target.pin_memory().to(device, non_blocking=non_blocking),
            "legal_mask": legal_mask.pin_memory().to(device, non_blocking=non_blocking),
            "z_mc": z_mc.pin_memory().to(device, non_blocking=non_blocking),
            "v_mix": v_mix.pin_memory().to(device, non_blocking=non_blocking),
            "steps_rem": steps_rem.pin_memory().to(device, non_blocking=non_blocking),
            "aux_targets": aux_targets.pin_memory().to(device, non_blocking=non_blocking),
            "sample_weight": sample_weight.pin_memory().to(device, non_blocking=non_blocking),
            "is_full_search": is_full_search.pin_memory().to(device, non_blocking=non_blocking),
        }
        if pol_w is not None:
            out["policy_weight"] = pol_w.pin_memory().to(device, non_blocking=non_blocking)
        if train_aux_flags_t is not None:
            assert top_act_idx_t is not None and top_visits_t is not None and top_q_u_t is not None
            out["train_aux_flags"] = train_aux_flags_t.pin_memory().to(
                device, non_blocking=non_blocking
            )
            out["top_act_idx"] = top_act_idx_t.pin_memory().to(device, non_blocking=non_blocking)
            out["top_visits"] = top_visits_t.pin_memory().to(device, non_blocking=non_blocking)
            out["top_q_u"] = top_q_u_t.pin_memory().to(device, non_blocking=non_blocking)
        return out
    out = {
        "features": features.to(device),
        "policy_target": policy_target.to(device),
        "legal_mask": legal_mask.to(device),
        "z_mc": z_mc.to(device),
        "v_mix": v_mix.to(device),
        "steps_rem": steps_rem.to(device),
        "aux_targets": aux_targets.to(device),
        "sample_weight": sample_weight.to(device),
        "is_full_search": is_full_search.to(device),
    }
    if pol_w is not None:
        out["policy_weight"] = pol_w.to(device)
    if train_aux_flags_t is not None:
        assert top_act_idx_t is not None and top_visits_t is not None and top_q_u_t is not None
        out["train_aux_flags"] = train_aux_flags_t.to(device)
        out["top_act_idx"] = top_act_idx_t.to(device)
        out["top_visits"] = top_visits_t.to(device)
        out["top_q_u"] = top_q_u_t.to(device)
    return out


@torch.no_grad()
def evaluate_reader(
    model: CraftV1Net,
    reader: MultiShardReader,
    device: torch.device,
    *,
    batch_size: int = 4096,
    mix_alpha: float = 0.5,
    use_bf16: bool = False,
    indices: Optional[np.ndarray] = None,
    gpu_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Evaluate Policy KL (full-search masked), Top-1, Value MAE, ECE (mixed & pure MC),
    Steps MAE, and unsmoothed Aux BCE, strictly filtered by `sample_weight > 0`.
    """
    was_training = model.training
    model.eval()
    if gpu_cache is not None:
        n = int(gpu_cache["features"].shape[0])
        eval_idx = None
    else:
        eval_idx = (
            np.arange(0, len(reader), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        n = int(eval_idx.size)
    if n == 0:
        if was_training:
            model.train()
        return {}

    pol_kls: List[torch.Tensor] = []
    pol_top1: List[torch.Tensor] = []
    pred_u_list: List[torch.Tensor] = []
    true_u_list: List[torch.Tensor] = []
    true_z_mc_list: List[torch.Tensor] = []
    pred_s_list: List[torch.Tensor] = []
    true_s_list: List[torch.Tensor] = []
    aux_bce_list: List[torch.Tensor] = []

    amp_enabled = use_bf16 and device.type == "cuda"
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        if gpu_cache is not None:
            batch = {k: v[start:end] for k, v in gpu_cache.items()}
        else:
            assert eval_idx is not None
            idx = eval_idx[start:end]
            batch = _records_to_tensors(reader.take(idx), device, non_blocking=False)

        valid = batch["sample_weight"] > 0.0
        if not valid.any():
            continue

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
        ):
            out = model(batch["features"])

        full = (batch["is_full_search"] > 0) & valid
        if full.any():
            kl_vec = masked_policy_kl_per_sample(
                out["policy_logits"][full],
                batch["legal_mask"][full],
                batch["policy_target"][full],
            )
            pol_kls.append(kl_vec.cpu())
            masked_logits = out["policy_logits"][full].float().masked_fill(
                ~batch["legal_mask"][full], -1e9
            )
            top1 = (
                masked_logits.argmax(dim=-1) == batch["policy_target"][full].argmax(dim=-1)
            ).float()
            pol_top1.append(top1.cpu())

        u_hat = _predict_u_mean(model, out["u_logits"])[valid]
        s_hat = _predict_steps_mean(model, out["steps_logits"])[valid]
        z_mc_v = batch["z_mc"][valid].float().clamp(0.0, 1.0)
        v_mix_v = batch["v_mix"][valid].float().clamp(0.0, 1.0)
        u_tgt = (mix_alpha * v_mix_v + (1.0 - mix_alpha) * z_mc_v).clamp(0.0, 1.0)
        # Always evaluate val_aux_bce strictly against unsmoothed ground-truth {0, 1} targets
        aux_bce = F.binary_cross_entropy_with_logits(
            out["aux_logits"][valid].float(),
            batch["aux_targets"][valid].float().clamp(0.0, 1.0),
            reduction="none",
        ).mean(dim=-1)

        pred_u_list.append(u_hat.cpu())
        true_u_list.append(u_tgt.cpu())
        true_z_mc_list.append(z_mc_v.cpu())
        pred_s_list.append(s_hat.cpu())
        true_s_list.append(batch["steps_rem"][valid].cpu())
        aux_bce_list.append(aux_bce.cpu())

    if was_training:
        model.train()

    if not pred_u_list:
        return {}

    pred_u = torch.cat(pred_u_list)
    true_u = torch.cat(true_u_list)
    true_z_mc = torch.cat(true_z_mc_list)
    pred_s = torch.cat(pred_s_list)
    true_s = torch.cat(true_s_list)
    gt60 = true_s > 60.0
    gt80 = true_s > 80.0

    return {
        "val_policy_kl": float(torch.cat(pol_kls).mean().item()) if pol_kls else 0.0,
        "val_policy_top1": float(torch.cat(pol_top1).mean().item()) if pol_top1 else 0.0,
        "val_value_mae": float((pred_u - true_u).abs().mean().item()),
        "val_value_mae_mc": float((pred_u - true_z_mc).abs().mean().item()),
        "val_value_ece": compute_ece(pred_u, true_u, num_bins=15),
        "val_value_ece_mc": compute_ece(pred_u, true_z_mc, num_bins=15),
        "val_steps_mae_all": float((pred_s - true_s).abs().mean().item()),
        "val_steps_mae_gt60": float((pred_s[gt60] - true_s[gt60]).abs().mean().item())
        if gt60.any()
        else 0.0,
        "val_steps_mae_gt80": float((pred_s[gt80] - true_s[gt80]).abs().mean().item())
        if gt80.any()
        else 0.0,
        "val_aux_bce": float(torch.cat(aux_bce_list).mean().item()),
    }


def save_training_checkpoint(
    path: Path,
    *,
    model: CraftV1Net,
    optimizer: Any,
    scheduler: WSDScheduler,
    swa: TailSWA,
    ema: OnlineEMA,
    epoch: int,
    global_step: int,
    cfg: TrainConfig,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": asdict(model.cfg),
        "train_config": asdict(cfg),
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "swa_state_dict": swa.state_dict(),
        "ema_state_dict": ema.state_dict(),
    }
    torch.save(payload, path)
    return path


def run_training(
    cfg: TrainConfig,
    *,
    model_factory: Optional[Callable[[CraftV1Config], CraftV1Net]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end training, evaluation, and ICXV v1 export."""
    _set_seed(cfg.seed)

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    use_bf16 = cfg.precision.lower() == "bf16" and device.type == "cuda"
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_paths = discover_shards(cfg.train_shards)
    if not train_paths:
        raise FileNotFoundError(f"no training .azshard files matched: {cfg.train_shards}")
    val_paths = discover_shards(cfg.val_shards) if cfg.val_shards else []

    effective_use_train_aux = bool(cfg.use_train_aux and float(cfg.w_train_aux_q_u) > 0.0)
    model_cfg = build_craft_v1_config(
        backbone=cfg.backbone,
        hidden_dim=cfg.hidden_dim,
        ff_dim=cfg.ff_dim,
        num_blocks=cfg.num_blocks,
        use_film=cfg.resolved_use_film(),
        has_head_act=cfg.has_head_act,
        value_head_mode=cfg.value_head_mode,
        arch_preset=cfg.arch_preset,
        use_train_aux=effective_use_train_aux,
        train_aux_hidden=cfg.train_aux_hidden,
    )
    make_model = model_factory or CraftV1Net
    model = make_model(model_cfg).to(device)
    total_params, leaf_macs = model.count_params_and_leaf_macs()

    if cfg.init_from and not cfg.freeze_backbone_value_only:
        init_ckpt = torch.load(Path(cfg.init_from), map_location="cpu", weights_only=False)
        init_sd = _extract_checkpoint_state_dict(
            init_ckpt, cfg.init_state_key, Path(cfg.init_from)
        )
        _load_model_state_dict_allow_train_aux(model, init_sd, device)

    if cfg.freeze_backbone_value_only:
        # Value-head calibration: freeze stem/film/blocks/head_ln/policy_head;
        # strictly skip old optimizer/scheduler/swa/ema state dicts (load ONLY model weights),
        # build fresh AdamW(value_head), and strictly respect float(cfg.mix_alpha).
        src_ckpt_path = cfg.resume_from or cfg.init_from
        if src_ckpt_path:
            ckpt = torch.load(Path(src_ckpt_path), map_location="cpu", weights_only=False)
            src_sd = _extract_checkpoint_state_dict(
                ckpt, "model_state_dict", Path(src_ckpt_path)
            )
            _load_model_state_dict_allow_train_aux(model, src_sd, device)
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("value_head."))
        val_2d = [p for n, p in model.named_parameters() if n.startswith("value_head.") and p.ndim >= 2]
        val_1d = [p for n, p in model.named_parameters() if n.startswith("value_head.") and p.ndim < 2]
        optimizer: Any = GroupScaledAdamW(
            [
                {
                    "name": "adamw_value_2d",
                    "params": val_2d,
                    "lr": cfg.value_calib_lr,
                    "base_lr": cfg.value_calib_lr,
                    "weight_decay": cfg.value_calib_weight_decay,
                },
                {
                    "name": "adamw_value_1d",
                    "params": val_1d,
                    "lr": cfg.value_calib_lr,
                    "base_lr": cfg.value_calib_lr,
                    "weight_decay": 0.0,
                },
            ]
        )
        effective_mix_alpha = float(cfg.mix_alpha)
        loss_cfg = _make_loss_config(
            w_policy=0.0,
            w_u=cfg.w_u,
            w_s=cfg.w_s,
            w_aux=cfg.w_aux,
            mix_alpha=effective_mix_alpha,
            broken_policy_weight=1.0,
            aux_label_smoothing=cfg.aux_label_smoothing,
            w_train_aux_q_u=0.0,
            train_aux_scale=0.0,
        )
    else:
        opt_mode = cfg.optimizer.lower()
        if opt_mode == "adamw":
            optimizer = build_adamw_optimizer(
                model,
                lr=cfg.adamw_lr,
                weight_decay=cfg.weight_decay,
                value_head_weight_decay=cfg.value_head_weight_decay,
                film_weight_decay=cfg.film_weight_decay,
            )
        elif opt_mode == "muon_adamw":
            optimizer = build_muon_adamw_optimizer(
                model,
                muon_lr=cfg.muon_lr,
                adamw_lr=cfg.adamw_lr,
                weight_decay=cfg.weight_decay,
                muon_weight_decay=cfg.muon_weight_decay,
                film_weight_decay=cfg.film_weight_decay,
                value_head_weight_decay=cfg.value_head_weight_decay,
            )
        else:
            raise ValueError(
                f"unsupported optimizer={cfg.optimizer!r} (expected 'adamw' or 'muon_adamw')"
            )
        effective_mix_alpha = float(cfg.mix_alpha)
        loss_cfg = _make_loss_config(
            w_policy=cfg.w_policy,
            w_u=cfg.w_u,
            w_s=cfg.w_s,
            w_aux=cfg.w_aux,
            mix_alpha=effective_mix_alpha,
            broken_policy_weight=cfg.broken_policy_weight,
            aux_label_smoothing=cfg.aux_label_smoothing,
            w_train_aux_q_u=cfg.w_train_aux_q_u if effective_use_train_aux else 0.0,
            train_aux_scale=cfg.train_aux_scale_start,
        )

    with MultiShardReader(train_paths) as train_reader:
        val_reader = MultiShardReader(val_paths) if val_paths else None
        try:
            n_total = len(train_reader)
            if n_total == 0:
                raise ValueError("training shards contain 0 records")

            # Optional 5-block equidistant stratified holdout from the newest shard
            val_holdout_indices: Optional[np.ndarray] = None
            if val_reader is None and cfg.val_holdout_frac > 0.0:
                last_shard_len = int(train_reader.headers[-1].num_records)
                train_indices, val_holdout_indices = split_train_val_holdout_indices(
                    n_total, last_shard_len, cfg.val_holdout_frac, num_blocks=5
                )
            else:
                train_indices = np.arange(0, n_total, dtype=np.int64)

            n_train = int(train_indices.size)
            n_shards = len(train_paths)
            shard_w_arr: Optional[np.ndarray] = None
            if cfg.shard_weights is not None:
                if len(cfg.shard_weights) != n_shards:
                    raise ValueError(
                        f"shard_weights length {len(cfg.shard_weights)} != num train shards {n_shards}"
                    )
                shard_w_arr = np.asarray(cfg.shard_weights, dtype=np.float32)
            shard_pol_w_arr: Optional[np.ndarray] = None
            if cfg.shard_policy_weights is not None:
                if len(cfg.shard_policy_weights) != n_shards:
                    raise ValueError(
                        f"shard_policy_weights length {len(cfg.shard_policy_weights)} != num train shards {n_shards}"
                    )
                shard_pol_w_arr = np.asarray(cfg.shard_policy_weights, dtype=np.float32)

            steps_per_epoch = max(1, (n_train + cfg.batch_size - 1) // cfg.batch_size)
            run_steps = steps_per_epoch * cfg.epochs
            total_steps = max(run_steps, int(cfg.wsd_total_steps))

            scheduler = WSDScheduler(
                optimizer,
                total_steps=total_steps,
                warmup_frac=0.05,
                warmup_steps=cfg.warmup_steps,
                stable_frac=cfg.stable_frac,
                min_lr_ratio=0.02,
                decay_style=cfg.decay_style,
            )
            swa = TailSWA()
            ema = OnlineEMA(model, decay=cfg.ema_decay, warmup=True)

            start_epoch = 0
            global_step = 0
            if cfg.resume_from and not cfg.freeze_backbone_value_only:
                ckpt = torch.load(Path(cfg.resume_from), map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                # Apply current configured weight_decay / base_lr per group on resume
                wd_by_name = {
                    "muon_blocks_2d": cfg.muon_weight_decay,
                    "adamw_trunk_2d": cfg.weight_decay,
                    "adamw_film_2d": cfg.film_weight_decay,
                    "adamw_value_head_2d": cfg.value_head_weight_decay,
                    "adamw_other_2d": cfg.weight_decay,
                    "adamw_1d": 0.0,
                }
                lr_by_name = {
                    "muon_blocks_2d": cfg.muon_lr,
                    "adamw_trunk_2d": cfg.adamw_lr,
                    "adamw_film_2d": cfg.adamw_lr,
                    "adamw_value_head_2d": cfg.adamw_lr,
                    "adamw_other_2d": cfg.adamw_lr,
                    "adamw_1d": cfg.adamw_lr,
                }
                for grp in optimizer.param_groups:
                    gname = str(grp.get("name", ""))
                    if gname in wd_by_name:
                        grp["weight_decay"] = float(wd_by_name[gname])
                    if gname in lr_by_name:
                        grp["base_lr"] = float(lr_by_name[gname])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                should_reset_swa = (
                    cfg.disable_swa
                    or (cfg.reset_swa if cfg.reset_swa is not None else (cfg.cooldown_steps > 0))
                )
                if "swa_state_dict" in ckpt and not should_reset_swa:
                    swa.load_state_dict(ckpt["swa_state_dict"])
                if "ema_state_dict" in ckpt:
                    ema.load_state_dict(ckpt["ema_state_dict"])
                start_epoch = int(ckpt.get("epoch", 0))
                global_step = int(ckpt.get("global_step", scheduler.step_count))
                if (
                    cfg.cooldown_steps > 0
                    and cfg.lr_segment_start is not None
                    and cfg.lr_segment_end is not None
                ):
                    scheduler.enter_linear_segment(
                        cfg.lr_segment_start,
                        cfg.lr_segment_end,
                        cfg.cooldown_steps,
                        decay_style=cfg.decay_style,
                    )
                elif cfg.cooldown_steps > 0:
                    scheduler.enter_decay_phase(cfg.cooldown_steps, decay_style=cfg.decay_style)
                elif cfg.wsd_total_steps > 0:
                    scheduler.ensure_stable_horizon(
                        max(int(cfg.wsd_total_steps), global_step + run_steps + 1)
                    )
                # Note: when cooldown_steps == 0 AND wsd_total_steps == 0 on resume,
                # preserve any active standalone cooldown decay state across rounds (P0-4)!
            elif cfg.freeze_backbone_value_only:
                # Value calibration: fresh linear LR decay 1.0 -> 0.05
                if (
                    cfg.cooldown_steps > 0
                    and cfg.lr_segment_start is not None
                    and cfg.lr_segment_end is not None
                ):
                    scheduler.enter_linear_segment(
                        cfg.lr_segment_start,
                        cfg.lr_segment_end,
                        cfg.cooldown_steps,
                        decay_style=cfg.decay_style,
                    )
                else:
                    scheduler.enter_linear_segment(
                        1.0, 0.05, max(1, run_steps), decay_style=cfg.decay_style
                    )
            elif (
                cfg.cooldown_steps > 0
                and cfg.lr_segment_start is not None
                and cfg.lr_segment_end is not None
            ):
                scheduler.enter_linear_segment(
                    cfg.lr_segment_start,
                    cfg.lr_segment_end,
                    cfg.cooldown_steps,
                    decay_style=cfg.decay_style,
                )

            # Optional GPU preloading for max CUDA throughput (both train and holdout val!)
            gpu_cache: Optional[Dict[str, torch.Tensor]] = None
            gpu_val_cache: Optional[Dict[str, torch.Tensor]] = None
            gpu_perm_gen: Optional[torch.Generator] = None
            if cfg.preload_to_gpu and device.type == "cuda":
                all_train_rec = train_reader.take(train_indices)
                shard_ids_all = np.searchsorted(
                    train_reader._offsets[1:], train_indices, side="right"
                )
                if shard_w_arr is not None:
                    all_train_rec["sample_weight"] = (
                        all_train_rec["sample_weight"] * shard_w_arr[shard_ids_all]
                    )
                pol_w_all = (
                    shard_pol_w_arr[shard_ids_all] if shard_pol_w_arr is not None else None
                )
                gpu_cache = _records_to_tensors(
                    all_train_rec, device, non_blocking=False, policy_weight=pol_w_all
                )
                gpu_perm_gen = torch.Generator(device=device)
                gpu_perm_gen.manual_seed(cfg.seed)
                if val_reader is not None and len(val_reader) > 0:
                    val_all_idx = np.arange(0, len(val_reader), dtype=np.int64)
                    gpu_val_cache = _records_to_tensors(
                        val_reader.take(val_all_idx), device, non_blocking=False
                    )
                elif val_holdout_indices is not None and val_holdout_indices.size > 0:
                    gpu_val_cache = _records_to_tensors(
                        train_reader.take(val_holdout_indices), device, non_blocking=False
                    )

            pre_train_val_metrics: Dict[str, float] = {}
            if (
                cfg.freeze_backbone_value_only
                and (val_reader is not None or val_holdout_indices is not None)
            ):
                pre_train_val_metrics = evaluate_reader(
                    model,
                    val_reader if val_reader is not None else train_reader,
                    device,
                    batch_size=max(cfg.batch_size, 4096),
                    mix_alpha=effective_mix_alpha,
                    use_bf16=use_bf16,
                    indices=None if val_reader is not None else val_holdout_indices,
                    gpu_cache=gpu_val_cache,
                )

            rng = np.random.default_rng(cfg.seed)
            history: List[Dict[str, float]] = []
            exported_files: Dict[str, str] = {}
            verify_reports: Dict[str, Dict[str, float]] = {}

            total_samples_processed = 0
            train_wall_secs = 0.0
            val_wall_secs = 0.0
            total_wall_start = time.perf_counter()

            acc_loss = torch.zeros((), device=device, dtype=torch.float32)
            acc_pol = torch.zeros((), device=device, dtype=torch.float32)
            acc_u = torch.zeros((), device=device, dtype=torch.float32)
            acc_s = torch.zeros((), device=device, dtype=torch.float32)
            acc_aux = torch.zeros((), device=device, dtype=torch.float32)
            acc_train_aux = torch.zeros((), device=device, dtype=torch.float32)
            log_every = max(0, int(cfg.log_every))
            local_step_idx = 0
            aux_scale_start = float(cfg.train_aux_scale_start)
            aux_scale_end = (
                aux_scale_start
                if cfg.train_aux_scale_end is None
                else float(cfg.train_aux_scale_end)
            )

            for epoch in range(start_epoch, start_epoch + cfg.epochs):
                model.train()
                if gpu_cache is not None:
                    perm_gpu = torch.randperm(n_train, device=device, generator=gpu_perm_gen)
                    perm_cpu = None
                else:
                    perm_gpu = None
                    perm_cpu = rng.permutation(n_train)
                ep_loss_sum = 0.0
                ep_pol_sum = 0.0
                ep_u_sum = 0.0
                ep_s_sum = 0.0
                ep_aux_sum = 0.0
                ep_train_aux_sum = 0.0
                ep_batches = 0
                pending_batches = 0
                acc_loss.zero_()
                acc_pol.zero_()
                acc_u.zero_()
                acc_s.zero_()
                acc_aux.zero_()
                acc_train_aux.zero_()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ep_t0 = time.perf_counter()

                for start in range(0, n_train, cfg.batch_size):
                    end = min(n_train, start + cfg.batch_size)
                    if gpu_cache is not None:
                        assert perm_gpu is not None
                        idx_t = perm_gpu[start:end]
                        batch = {k: v.index_select(0, idx_t) for k, v in gpu_cache.items()}
                    else:
                        assert perm_cpu is not None
                        local_idx = perm_cpu[start:end]
                        global_idx = train_indices[local_idx]
                        rec_batch = train_reader.take(global_idx)
                        pol_w_batch: Optional[np.ndarray] = None
                        if shard_w_arr is not None or shard_pol_w_arr is not None:
                            sids = np.searchsorted(
                                train_reader._offsets[1:], global_idx, side="right"
                            )
                            if shard_w_arr is not None:
                                rec_batch["sample_weight"] = (
                                    rec_batch["sample_weight"] * shard_w_arr[sids]
                                )
                            if shard_pol_w_arr is not None:
                                pol_w_batch = shard_pol_w_arr[sids]
                        batch = _records_to_tensors(
                            rec_batch, device, non_blocking=True, policy_weight=pol_w_batch
                        )

                    if not cfg.freeze_backbone_value_only and hasattr(loss_cfg, "train_aux_scale"):
                        if run_steps > 1:
                            frac_aux = min(1.0, float(local_step_idx) / float(run_steps - 1))
                        else:
                            frac_aux = 1.0
                        loss_cfg.train_aux_scale = (
                            aux_scale_start + (aux_scale_end - aux_scale_start) * frac_aux
                        )

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        out = model(batch["features"])
                        loss, metrics = _call_compute_v1_loss(model, out, batch, loss_cfg)

                    loss.backward()
                    if cfg.grad_clip > 0.0:
                        trainable = [p for p in model.parameters() if p.requires_grad]
                        if trainable:
                            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
                    optimizer.step()
                    if cfg.weight_row_l2_max > 0.0:
                        project_linear_row_l2_max_(
                            model,
                            max_row_l2=cfg.weight_row_l2_max,
                            include_heads=cfg.weight_row_l2_include_heads,
                        )
                    scheduler.step()
                    ema.update(model)

                    local_step_idx += 1
                    global_step += 1
                    total_samples_processed += end - start
                    ep_batches += 1
                    pending_batches += 1
                    # Accumulate loss scalars on GPU to avoid per-batch CUDA-CPU syncs
                    acc_loss.add_(metrics["loss_total"].detach())
                    acc_pol.add_(metrics["loss_policy"].detach())
                    acc_u.add_(metrics["loss_u"].detach())
                    acc_s.add_(metrics["loss_steps"].detach())
                    acc_aux.add_(metrics["loss_aux"].detach())
                    if "loss_train_aux" in metrics:
                        acc_train_aux.add_(metrics["loss_train_aux"].detach())

                    if log_every > 0 and (global_step % log_every == 0):
                        vals = (
                            torch.stack(
                                (acc_loss, acc_pol, acc_u, acc_s, acc_aux, acc_train_aux)
                            )
                            .cpu()
                            .tolist()
                        )
                        ep_loss_sum += vals[0]
                        ep_pol_sum += vals[1]
                        ep_u_sum += vals[2]
                        ep_s_sum += vals[3]
                        ep_aux_sum += vals[4]
                        ep_train_aux_sum += vals[5]
                        acc_loss.zero_()
                        acc_pol.zero_()
                        acc_u.zero_()
                        acc_s.zero_()
                        acc_aux.zero_()
                        acc_train_aux.zero_()
                        pending_batches = 0

                if pending_batches > 0:
                    vals = (
                        torch.stack((acc_loss, acc_pol, acc_u, acc_s, acc_aux, acc_train_aux))
                        .cpu()
                        .tolist()
                    )
                    ep_loss_sum += vals[0]
                    ep_pol_sum += vals[1]
                    ep_u_sum += vals[2]
                    ep_s_sum += vals[3]
                    ep_aux_sum += vals[4]
                    ep_train_aux_sum += vals[5]

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ep_dt = max(1e-6, time.perf_counter() - ep_t0)
                train_wall_secs += ep_dt
                ep_sps = n_train / ep_dt

                # Accumulate Tail SWA only when enabled:
                # - Explicit `swa_start_frac` strictly gates accumulation to `rel_epoch_frac >= swa_start_frac`
                #   (so Cooldown with `swa_start_frac=0.50` averages strictly the trailing 50% of annealing).
                # - Default `swa_start_frac=None` accumulates whenever `in_decay_phase` or `rel_epoch_frac >= 0.80`.
                rel_epoch_frac = float(epoch - start_epoch + 1) / float(cfg.epochs)
                if not cfg.disable_swa:
                    if cfg.swa_start_frac is not None:
                        if rel_epoch_frac >= float(cfg.swa_start_frac):
                            swa.update(model)
                    elif scheduler.in_decay_phase or rel_epoch_frac >= 0.80:
                        swa.update(model)

                wh = compute_weight_health(model)
                row: Dict[str, float] = {
                    "epoch": float(epoch + 1),
                    "global_step": float(global_step),
                    "lr_scale": float(scheduler.lr_scale()),
                    "train_loss": ep_loss_sum / max(1, ep_batches),
                    "train_policy_kl": ep_pol_sum / max(1, ep_batches),
                    "train_loss_u": ep_u_sum / max(1, ep_batches),
                    "train_loss_steps": ep_s_sum / max(1, ep_batches),
                    "train_loss_aux": ep_aux_sum / max(1, ep_batches),
                    "train_loss_q_u_aux": ep_train_aux_sum / max(1, ep_batches),
                    "train_aux_scale": float(getattr(loss_cfg, "train_aux_scale", 0.0)),
                    "samples_per_sec": ep_sps,
                    "blocks_2d_l2_norm": wh["blocks_2d_l2_norm"],
                    "value_max_abs": wh["value_max_abs"],
                    "policy_max_abs": wh["policy_max_abs"],
                }
                if val_reader is not None or val_holdout_indices is not None:
                    val_t0 = time.perf_counter()
                    row.update(
                        evaluate_reader(
                            model,
                            val_reader if val_reader is not None else train_reader,
                            device,
                            batch_size=max(cfg.batch_size, 4096),
                            mix_alpha=effective_mix_alpha,
                            use_bf16=use_bf16,
                            indices=None if val_reader is not None else val_holdout_indices,
                            gpu_cache=gpu_val_cache,
                        )
                    )
                    val_wall_secs += max(0.0, time.perf_counter() - val_t0)
                history.append(row)

                if cfg.export_every_epochs > 0 and ((epoch + 1) % cfg.export_every_epochs == 0):
                    ema_model = make_model(model_cfg).to("cpu")
                    ema_model.load_state_dict(ema.export_state_dict())
                    export_icxv(
                        ema_model,
                        out_dir / f"actor_ema_ep{epoch + 1:04d}.icxv",
                        weight_dtype="fp16",
                        metadata={
                            "source": "online_ema",
                            "epoch": epoch + 1,
                            "global_step": global_step,
                        },
                    )

            total_wall_secs = max(1e-6, time.perf_counter() - total_wall_start)
            avg_sps = total_samples_processed / max(1e-6, train_wall_secs)
            peak_vram_mib = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            )

            # Save training checkpoint (raw + SWA + EMA + optimizer + WSD)
            ckpt_path = save_training_checkpoint(
                out_dir / "checkpoint_last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                swa=swa,
                ema=ema,
                epoch=start_epoch + cfg.epochs,
                global_step=global_step,
                cfg=cfg,
            )

            # Select exported weights strictly per cfg.export_source (auto|ema|swa|model)
            export_model = make_model(model_cfg).to("cpu")
            src_mode = cfg.export_source.lower()
            if src_mode == "auto":
                if swa.has_weights() and not cfg.disable_swa:
                    export_model.load_state_dict(swa.averaged_state_dict())
                    export_source = f"tail_swa_{swa.num_averaged}"
                else:
                    export_model.load_state_dict(ema.export_state_dict())
                    export_source = "online_ema"
            elif src_mode == "ema":
                export_model.load_state_dict(ema.export_state_dict())
                export_source = "online_ema"
            elif src_mode == "swa":
                if not swa.has_weights():
                    raise RuntimeError(
                        "export_source='swa' requested, but TailSWA accumulated 0 snapshots "
                        "(check disable_swa / swa_start_frac / epochs)"
                    )
                export_model.load_state_dict(swa.averaged_state_dict())
                export_source = f"tail_swa_{swa.num_averaged}"
            elif src_mode == "model":
                export_model.load_state_dict(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()}
                )
                export_source = "raw_model"
            else:
                raise ValueError(
                    f"unsupported export_source={cfg.export_source!r} (expected auto|ema|swa|model)"
                )

            final_val_swa: Dict[str, float] = {}
            if val_reader is not None or val_holdout_indices is not None:
                export_model_dev = export_model.to(device)
                final_val_swa = evaluate_reader(
                    export_model_dev,
                    val_reader if val_reader is not None else train_reader,
                    device,
                    batch_size=max(cfg.batch_size, 4096),
                    mix_alpha=effective_mix_alpha,
                    use_bf16=use_bf16,
                    indices=None if val_reader is not None else val_holdout_indices,
                    gpu_cache=gpu_val_cache,
                )
                export_model = export_model_dev.to("cpu")

            export_weight_health = compute_weight_health(export_model)

            for dt in cfg.export_dtypes:
                icxv_out = out_dir / f"model_v1_{dt}.icxv"
                export_icxv(
                    export_model,
                    icxv_out,
                    weight_dtype=dt,
                    metadata={
                        "export_source": export_source,
                        "global_step": global_step,
                        "seed": cfg.seed,
                    },
                )
                exported_files[dt] = str(icxv_out)
                if cfg.verify_exports:
                    verify_reports[dt] = verify_against_pytorch(icxv_out, export_model)

            summary: Dict[str, Any] = {
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "precision": "bf16+tf32" if use_bf16 else "fp32",
                "optimizer": cfg.optimizer,
                "backbone": cfg.backbone,
                "hidden_dim": cfg.hidden_dim,
                "ff_dim": model.ff_dim,
                "num_blocks": cfg.num_blocks,
                "use_film": cfg.resolved_use_film(),
                "value_head_mode": cfg.value_head_mode,
                "total_params": total_params,
                "leaf_macs": leaf_macs,
                "n_train": n_train,
                "n_val": (
                    len(val_reader)
                    if val_reader is not None
                    else (int(val_holdout_indices.size) if val_holdout_indices is not None else 0)
                ),
                "batch_size": cfg.batch_size,
                "epochs": cfg.epochs,
                "global_step": global_step,
                "swa_snapshots": swa.num_averaged,
                "ema_updates": ema.num_updates,
                "export_source": export_source,
                "avg_samples_per_sec": avg_sps,
                "peak_epoch_samples_per_sec": max(r["samples_per_sec"] for r in history),
                "train_wall_secs": train_wall_secs,
                "val_wall_secs": val_wall_secs,
                "total_wall_secs": total_wall_secs,
                "peak_vram_mib": peak_vram_mib,
                "freeze_backbone_value_only": cfg.freeze_backbone_value_only,
                "blocks_2d_l2_norm": export_weight_health["blocks_2d_l2_norm"],
                "value_max_abs": export_weight_health["value_max_abs"],
                "policy_max_abs": export_weight_health["policy_max_abs"],
                "weight_health": export_weight_health,
                "checkpoint_path": str(ckpt_path),
                "exported_icxv": exported_files,
                "verify_reports": verify_reports,
                "pre_train_val_metrics": pre_train_val_metrics,
                "final_val_swa": final_val_swa,
                "history": history,
            }
            (out_dir / "train_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            return summary
        finally:
            if val_reader is not None:
                val_reader.close()


@torch.no_grad()
def evaluate_ppo_tensors(
    model: CraftV1Net,
    tensors: Dict[str, torch.Tensor],
    *,
    batch_size: int = 4096,
    use_bf16: bool = False,
) -> Dict[str, float]:
    """Evaluate unbiased value/steps/aux heads on preloaded `.azppo` tensors (filtered by `sample_weight > 0`)."""
    n = int(tensors["features"].shape[0])
    if n == 0:
        return {}
    was_training = model.training
    model.eval()
    device = tensors["features"].device
    amp_enabled = use_bf16 and device.type == "cuda"

    pred_u_list: List[torch.Tensor] = []
    true_u_list: List[torch.Tensor] = []
    pred_s_list: List[torch.Tensor] = []
    true_s_list: List[torch.Tensor] = []
    aux_bce_list: List[torch.Tensor] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch = {k: v[start:end] for k, v in tensors.items()}
        valid = batch["sample_weight"] > 0.0
        if not valid.any():
            continue
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
        ):
            out = model(batch["features"])
        u_hat = _predict_u_mean(model, out["u_logits"])[valid]
        s_hat = _predict_steps_mean(model, out["steps_logits"])[valid]
        z_mc = batch["z_mc"][valid].float().clamp(0.0, 1.0)
        aux_bce = F.binary_cross_entropy_with_logits(
            out["aux_logits"][valid].float(),
            batch["aux_targets"][valid].float().clamp(0.0, 1.0),
            reduction="none",
        ).mean(dim=-1)
        pred_u_list.append(u_hat.cpu())
        true_u_list.append(z_mc.cpu())
        pred_s_list.append(s_hat.cpu())
        true_s_list.append(batch["steps_rem"][valid].cpu())
        aux_bce_list.append(aux_bce.cpu())

    if was_training:
        model.train()
    if not pred_u_list:
        return {}

    pred_u = torch.cat(pred_u_list)
    true_u = torch.cat(true_u_list)
    pred_s = torch.cat(pred_s_list)
    true_s = torch.cat(true_s_list)
    return {
        "val_u_mae": float((pred_u - true_u).abs().mean().item()),
        "val_value_ece_mc": compute_ece(pred_u, true_u, num_bins=15),
        "val_steps_mae_all": float((pred_s - true_s).abs().mean().item()),
        "val_aux_bce": float(torch.cat(aux_bce_list).mean().item()),
    }


def run_ppo_training(
    ppo_paths: Union[str, Path, Sequence[Union[str, Path]]],
    cfg: PpoTrainConfig,
    *,
    model_factory: Optional[Callable[[CraftV1Config], CraftV1Net]] = None,
) -> Dict[str, Any]:
    """Run Stage 1 GPU Masked Clipped PPO training on `.azppo` (`AZP1`) rollout files.

    Policy updates use legal-action-masked clipped PPO surrogate loss with batch advantage
    normalization and linearly annealed entropy bonus, while value/steps/aux heads are
    strictly decoupled and trained on 100% unbiased `z_mc` / `steps_rem` / `aux_targets`
    via `model.compute_value_heads_loss(...)`.
    """
    _set_seed(cfg.seed)

    if isinstance(ppo_paths, (str, Path)):
        resolved_paths = discover_azppo([ppo_paths])
    else:
        resolved_paths = discover_azppo(ppo_paths)
    if not resolved_paths:
        raise FileNotFoundError(f"no .azppo files matched: {ppo_paths}")

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    use_bf16 = cfg.precision.lower() == "bf16" and device.type == "cuda"
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = build_craft_v1_config(
        backbone=cfg.backbone,
        hidden_dim=cfg.hidden_dim,
        ff_dim=cfg.ff_dim,
        num_blocks=cfg.num_blocks,
        use_film=cfg.use_film,
        has_head_act=cfg.has_head_act,
        value_head_mode=cfg.value_head_mode,
        arch_preset=cfg.arch_preset,
    )
    make_model = model_factory or CraftV1Net
    model = make_model(model_cfg).to(device)
    total_params, leaf_macs = model.count_params_and_leaf_macs()

    if cfg.init_from and not cfg.resume_from:
        init_ckpt = torch.load(Path(cfg.init_from), map_location="cpu", weights_only=False)
        init_sd = _extract_checkpoint_state_dict(
            init_ckpt, cfg.init_state_key, Path(cfg.init_from)
        )
        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()}, strict=True)

    optimizer = build_adamw_optimizer(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        value_head_weight_decay=cfg.value_head_weight_decay,
        film_weight_decay=cfg.film_weight_decay,
    )
    loss_cfg = _make_loss_config(
        w_policy=0.0,
        w_u=cfg.w_u,
        w_s=cfg.w_s,
        w_aux=cfg.w_aux,
        mix_alpha=0.0,
        broken_policy_weight=1.0,
        aux_label_smoothing=cfg.aux_label_smoothing,
    )

    with AzPpoReader(resolved_paths) as reader:
        n_total = len(reader)
        if n_total == 0:
            raise ValueError("PPO rollout files contain 0 records")

        last_len = int(reader.headers[-1].record_count)
        train_idx, val_idx = split_train_val_holdout_indices(
            n_total, last_len, cfg.val_holdout_frac, num_blocks=5
        )
        train_sampler = reader.make_gpu_sampler(
            device,
            batch_size=cfg.batch_size,
            indices=train_idx,
            seed=cfg.seed,
        )
        val_tensors = (
            reader.preload_to_device(device, indices=val_idx)
            if val_idx is not None and val_idx.size > 0
            else None
        )

    n_train = len(train_sampler)
    n_val = 0 if val_tensors is None else int(val_tensors["features"].shape[0])
    steps_per_epoch = max(1, train_sampler.steps_per_epoch)
    total_steps = max(1, steps_per_epoch * int(cfg.ppo_epochs))

    lr_end_val = cfg.lr if cfg.lr_end is None else float(cfg.lr_end)
    end_scale = max(1e-6, lr_end_val / max(1e-12, float(cfg.lr)))
    scheduler = WSDScheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=0,
        stable_frac=0.0,
        min_lr_ratio=min(1.0, end_scale),
        decay_style=cfg.decay_style,
    )
    scheduler.enter_linear_segment(1.0, end_scale, total_steps, decay_style=cfg.decay_style)
    ema = OnlineEMA(model, decay=cfg.ema_decay, warmup=True)

    global_step = 0
    if cfg.resume_from:
        ckpt = torch.load(Path(cfg.resume_from), map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.to(device) for k, v in ckpt["model_state_dict"].items()})
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except (ValueError, KeyError):
                pass
        wd_by_name = {
            "adamw_trunk_2d": cfg.weight_decay,
            "adamw_film_2d": cfg.film_weight_decay,
            "adamw_value_head_2d": cfg.value_head_weight_decay,
            "adamw_1d": 0.0,
        }
        for grp in optimizer.param_groups:
            gname = str(grp.get("name", ""))
            if gname in wd_by_name:
                grp["weight_decay"] = float(wd_by_name[gname])
            grp["base_lr"] = float(cfg.lr)
        if "ema_state_dict" in ckpt:
            ema.load_state_dict(ckpt["ema_state_dict"])
        global_step = int(ckpt.get("global_step", 0))
        scheduler._apply_scale()

    history: List[Dict[str, float]] = []
    total_samples_processed = 0
    train_wall_secs = 0.0
    total_wall_start = time.perf_counter()
    step_idx = 0
    stopped_early_kl = False

    # GPU scalar accumulators to avoid per-batch CUDA-CPU syncs (sustains 400k+ sps)
    acc_loss = torch.zeros((), device=device, dtype=torch.float32)
    acc_pol = torch.zeros((), device=device, dtype=torch.float32)
    acc_val = torch.zeros((), device=device, dtype=torch.float32)
    acc_u = torch.zeros((), device=device, dtype=torch.float32)
    acc_s = torch.zeros((), device=device, dtype=torch.float32)
    acc_aux = torch.zeros((), device=device, dtype=torch.float32)
    acc_ent = torch.zeros((), device=device, dtype=torch.float32)
    acc_kl = torch.zeros((), device=device, dtype=torch.float32)
    acc_clip = torch.zeros((), device=device, dtype=torch.float32)

    for ep in range(int(cfg.ppo_epochs)):
        model.train()
        acc_loss.zero_()
        acc_pol.zero_()
        acc_val.zero_()
        acc_u.zero_()
        acc_s.zero_()
        acc_aux.zero_()
        acc_ent.zero_()
        acc_kl.zero_()
        acc_clip.zero_()
        ep_batches = 0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_t0 = time.perf_counter()

        for batch in train_sampler.iter_epoch(shuffle=True):
            frac = float(step_idx) / float(max(1, total_steps - 1)) if total_steps > 1 else 1.0
            ent_coef = float(cfg.ent_coef_start) + (
                float(cfg.ent_coef_end) - float(cfg.ent_coef_start)
            ) * frac

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                out = model(batch["features"])

            # Masked Clipped PPO policy loss in FP32 (zero CUDA-CPU syncs)
            legal_mask = batch["legal_mask"].bool()
            action_idx = batch["action_idx"].long()
            old_logp = batch["old_logp"].float()
            w = batch["sample_weight"].float().clamp_min(0.0)
            w_sum = w.sum().clamp_min(1e-8)

            masked_logits = out["policy_logits"].float().masked_fill(~legal_mask, -1e9)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            probs = torch.exp(log_probs) * legal_mask.float()
            new_logp = log_probs.gather(1, action_idx.unsqueeze(1)).squeeze(1)

            adv = batch["advantage"].float()
            if cfg.normalize_advantages:
                valid_f = (w > 0.0).float()
                v_cnt = valid_f.sum().clamp_min(1.0)
                adv_mean = (adv * valid_f).sum() / v_cnt
                adv_var = (((adv - adv_mean) ** 2) * valid_f).sum() / v_cnt
                adv_std = torch.sqrt(adv_var.clamp_min(0.0))
                adv = torch.where(
                    v_cnt > 1.0, (adv - adv_mean) / (adv_std + 1e-8), adv - adv_mean
                )

            log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - float(cfg.clip_eps), 1.0 + float(cfg.clip_eps)) * adv
            loss_policy = -(torch.minimum(surr1, surr2) * w).sum() / w_sum

            safe_log_probs = torch.where(legal_mask, log_probs, torch.zeros_like(log_probs))
            ent_vec = -(probs * safe_log_probs).sum(dim=-1)
            entropy = (ent_vec * w).sum() / w_sum

            # Strictly unbiased Value / Steps / Aux heads decoupled from PPO shaping/penalties
            val_losses = _compute_value_heads_loss(
                model,
                out,
                batch["z_mc"],
                batch["steps_rem"],
                batch["aux_targets"],
                w,
                loss_cfg,
            )
            loss_value_total = val_losses["loss_value_total"]

            loss = loss_policy - ent_coef * entropy + float(cfg.vf_coef) * loss_value_total
            loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if cfg.weight_row_l2_max > 0.0:
                project_linear_row_l2_max_(
                    model,
                    max_row_l2=cfg.weight_row_l2_max,
                    include_heads=cfg.weight_row_l2_include_heads,
                )
            scheduler.step()
            ema.update(model)

            with torch.no_grad():
                kl_vec = (ratio - 1.0) - log_ratio
                approx_kl_t = (kl_vec * w).sum() / w_sum
                clip_vec = ((ratio - 1.0).abs() > float(cfg.clip_eps)).float()
                clip_frac_t = (clip_vec * w).sum() / w_sum
                acc_loss.add_(loss.detach())
                acc_pol.add_(loss_policy.detach())
                acc_val.add_(loss_value_total.detach())
                acc_u.add_(val_losses["loss_u"].detach())
                acc_s.add_(val_losses["loss_steps"].detach())
                acc_aux.add_(val_losses["loss_aux"].detach())
                acc_ent.add_(entropy.detach())
                acc_kl.add_(approx_kl_t)
                acc_clip.add_(clip_frac_t)

            bsz_cur = int(batch["features"].shape[0])
            total_samples_processed += bsz_cur
            global_step += 1
            step_idx += 1
            ep_batches += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_dt = max(1e-6, time.perf_counter() - ep_t0)
        train_wall_secs += ep_dt
        ep_sps = n_train / ep_dt

        vals = (
            torch.stack(
                (acc_loss, acc_pol, acc_val, acc_u, acc_s, acc_aux, acc_ent, acc_kl, acc_clip)
            )
            .cpu()
            .tolist()
        )
        denom = float(max(1, ep_batches))
        ep_loss_sum, ep_pol_sum, ep_val_sum, ep_u_sum, ep_s_sum, ep_aux_sum, ep_ent_sum, ep_kl_sum, ep_clip_sum = vals

        val_m = (
            evaluate_ppo_tensors(
                model,
                val_tensors,
                batch_size=max(cfg.batch_size, 4096),
                use_bf16=use_bf16,
            )
            if val_tensors is not None
            else {}
        )
        wh = compute_weight_health(model)
        mean_kl = ep_kl_sum / denom
        mean_clip = ep_clip_sum / denom
        mean_ent = ep_ent_sum / denom
        row: Dict[str, float] = {
            "epoch": float(ep + 1),
            "global_step": float(global_step),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": ep_loss_sum / denom,
            "loss_policy": ep_pol_sum / denom,
            "loss_value_total": ep_val_sum / denom,
            "loss_u": ep_u_sum / denom,
            "loss_steps": ep_s_sum / denom,
            "loss_aux": ep_aux_sum / denom,
            "approx_kl": mean_kl,
            "clip_frac": mean_clip,
            "entropy": mean_ent,
            "samples_per_sec": ep_sps,
            "blocks_2d_l2_norm": wh["blocks_2d_l2_norm"],
            "value_max_abs": wh["value_max_abs"],
            "policy_max_abs": wh["policy_max_abs"],
        }
        row.update(val_m)
        history.append(row)

        print(
            f"[ppo] ep={ep + 1}/{cfg.ppo_epochs} | approx_kl={mean_kl:.5f} "
            f"clip_frac={mean_clip:.4f} entropy={mean_ent:.4f} "
            f"val_u_mae={val_m.get('val_u_mae', 0.0):.4f} "
            f"val_aux_bce={val_m.get('val_aux_bce', 0.0):.4f} "
            f"sps={ep_sps:.0f}",
            flush=True,
        )

        if cfg.target_kl is not None and mean_kl > float(cfg.target_kl):
            stopped_early_kl = True
            break

    total_wall_secs = max(1e-6, time.perf_counter() - total_wall_start)
    avg_sps = total_samples_processed / max(1e-6, train_wall_secs)
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    # Save checkpoint compatible with Stage 1 resume & Stage 2 warm-start
    ckpt_path = out_dir / "checkpoint_last.pt"
    torch.save(
        {
            "model_config": asdict(model.cfg),
            "ppo_config": asdict(cfg),
            "epoch": len(history),
            "global_step": global_step,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "ema_state_dict": ema.state_dict(),
        },
        ckpt_path,
    )

    export_model = make_model(model_cfg).to("cpu")
    src_mode = cfg.export_source.lower()
    if src_mode == "ema":
        export_model.load_state_dict(ema.export_state_dict())
        export_source = "online_ema"
    elif src_mode == "model":
        export_model.load_state_dict(
            {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )
        export_source = "raw_model"
    else:
        raise ValueError(
            f"unsupported PPO export_source={cfg.export_source!r} (expected 'model' or 'ema')"
        )

    export_wh = compute_weight_health(export_model)
    exported_files: Dict[str, str] = {}
    verify_reports: Dict[str, Dict[str, float]] = {}
    for dt in cfg.export_dtypes:
        icxv_out = out_dir / f"model_v1_{dt}.icxv"
        export_icxv(
            export_model,
            icxv_out,
            weight_dtype=dt,
            metadata={
                "stage": "stage1_ppo",
                "export_source": export_source,
                "global_step": global_step,
                "seed": cfg.seed,
            },
        )
        exported_files[dt] = str(icxv_out)
        if cfg.verify_exports:
            verify_reports[dt] = verify_against_pytorch(icxv_out, export_model)

    last_row = history[-1]
    summary: Dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "precision": "bf16+tf32" if use_bf16 else "fp32",
        "optimizer": "adamw",
        "backbone": cfg.backbone,
        "hidden_dim": cfg.hidden_dim,
        "ff_dim": model.ff_dim,
        "num_blocks": cfg.num_blocks,
        "use_film": cfg.use_film,
        "value_head_mode": cfg.value_head_mode,
        "total_params": total_params,
        "leaf_macs": leaf_macs,
        "n_train": n_train,
        "n_val": n_val,
        "ppo_epochs": len(history),
        "stopped_early_kl": stopped_early_kl,
        "global_step": global_step,
        "approx_kl": last_row["approx_kl"],
        "clip_frac": last_row["clip_frac"],
        "entropy": last_row["entropy"],
        "val_u_mae": last_row.get("val_u_mae", 0.0),
        "val_value_ece_mc": last_row.get("val_value_ece_mc", 0.0),
        "val_aux_bce": last_row.get("val_aux_bce", 0.0),
        "avg_samples_per_sec": avg_sps,
        "peak_epoch_samples_per_sec": max(r["samples_per_sec"] for r in history),
        "train_wall_secs": train_wall_secs,
        "total_wall_secs": total_wall_secs,
        "peak_vram_mib": peak_vram_mib,
        "export_source": export_source,
        "blocks_2d_l2_norm": export_wh["blocks_2d_l2_norm"],
        "value_max_abs": export_wh["value_max_abs"],
        "policy_max_abs": export_wh["policy_max_abs"],
        "weight_health": export_wh,
        "checkpoint_path": str(ckpt_path),
        "exported_icxv": exported_files,
        "verify_reports": verify_reports,
        "history": history,
    }
    (out_dir / "ppo_train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _parse_args(argv: Optional[Sequence[str]] = None) -> TrainConfig:
    p = argparse.ArgumentParser(description="icexiv-craft v1 PyTorch CUDA trainer.")
    p.add_argument("--train-shards", nargs="+", required=True, help="Train .azshard files/dirs/globs")
    p.add_argument("--val-shards", nargs="*", default=[], help="Optional val .azshard files/dirs/globs")
    p.add_argument("--out-dir", required=True, help="Output directory for checkpoints/ICXV/logs")
    p.add_argument("--backbone", choices=("preln_silu", "preln_swiglu"), default="preln_silu")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--ff-dim", type=int, default=None)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--no-film", action="store_true")
    p.add_argument("--no-head-act", action="store_true")
    p.add_argument("--value-head-mode", choices=("hl_gauss", "scalar"), default="hl_gauss")
    p.add_argument("--optimizer", choices=("muon_adamw", "adamw"), default="muon_adamw")
    p.add_argument("--decay-style", choices=("linear", "cosine"), default="linear")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--muon-lr", type=float, default=1.2e-2)
    p.add_argument("--adamw-lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=3e-3)
    p.add_argument("--muon-weight-decay", type=float, default=2e-2)
    p.add_argument("--film-weight-decay", type=float, default=1e-2)
    p.add_argument("--value-head-weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--mix-alpha", type=float, default=0.5)
    p.add_argument("--broken-policy-weight", type=float, default=0.50)
    p.add_argument("--aux-label-smoothing", type=float, default=0.02)
    p.add_argument("--w-u", type=float, default=0.18)
    p.add_argument("--w-s", type=float, default=0.12)
    p.add_argument("--w-aux", type=float, default=0.14)
    p.add_argument("--enable-train-aux", action="store_true")
    p.add_argument("--train-aux-hidden", type=int, default=128)
    p.add_argument("--w-train-aux-q-u", type=float, default=0.0)
    p.add_argument("--train-aux-scale-start", type=float, default=1.0)
    p.add_argument("--train-aux-scale-end", type=float, default=None)
    p.add_argument("--weight-row-l2-max", type=float, default=0.0)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--swa-start-frac", type=float, default=None)
    p.add_argument("--disable-swa", action="store_true")
    p.add_argument(
        "--export-source",
        choices=("auto", "ema", "swa", "model"),
        default="auto",
    )
    p.add_argument("--export-every-epochs", type=int, default=0)
    p.add_argument("--export-dtypes", nargs="+", default=["fp32", "fp16"])
    p.add_argument("--no-verify-exports", action="store_true")
    p.add_argument("--init-from", default=None)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--cooldown-steps", type=int, default=0)
    p.add_argument("--lr-segment-start", type=float, default=None)
    p.add_argument("--lr-segment-end", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--wsd-total-steps", type=int, default=0)
    p.add_argument("--stable-frac", type=float, default=0.75)
    p.add_argument("--freeze-backbone-value-only", action="store_true")
    p.add_argument("--value-calib-lr", type=float, default=5e-4)
    p.add_argument("--value-calib-weight-decay", type=float, default=1e-3)
    p.add_argument("--shard-weights", type=float, nargs="+", default=None)
    p.add_argument("--shard-policy-weights", type=float, nargs="+", default=None)
    p.add_argument("--val-holdout-frac", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=50)
    swa_reset_group = p.add_mutually_exclusive_group()
    swa_reset_group.add_argument(
        "--reset-swa",
        dest="reset_swa",
        action="store_true",
        default=None,
        help="Reset SWA accumulator when resuming (automatic when --cooldown-steps > 0)",
    )
    swa_reset_group.add_argument(
        "--keep-swa",
        dest="reset_swa",
        action="store_false",
        help="Keep previous SWA accumulator on resume even when --cooldown-steps > 0",
    )
    p.add_argument("--preload-to-gpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    return TrainConfig(
        train_shards=tuple(args.train_shards),
        val_shards=tuple(args.val_shards),
        out_dir=args.out_dir,
        backbone=args.backbone,
        hidden_dim=args.hidden_dim,
        ff_dim=args.ff_dim,
        num_blocks=args.num_blocks,
        has_film=not args.no_film,
        use_film=not args.no_film,
        has_head_act=not args.no_head_act,
        value_head_mode=args.value_head_mode,
        optimizer=args.optimizer,
        decay_style=args.decay_style,
        epochs=args.epochs,
        batch_size=args.batch_size,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
        muon_weight_decay=args.muon_weight_decay,
        film_weight_decay=args.film_weight_decay,
        value_head_weight_decay=args.value_head_weight_decay,
        grad_clip=args.grad_clip,
        mix_alpha=args.mix_alpha,
        broken_policy_weight=args.broken_policy_weight,
        aux_label_smoothing=args.aux_label_smoothing,
        w_u=args.w_u,
        w_s=args.w_s,
        w_aux=args.w_aux,
        use_train_aux=args.enable_train_aux or (float(args.w_train_aux_q_u) > 0.0),
        train_aux_hidden=args.train_aux_hidden,
        w_train_aux_q_u=args.w_train_aux_q_u,
        train_aux_scale_start=args.train_aux_scale_start,
        train_aux_scale_end=args.train_aux_scale_end,
        weight_row_l2_max=args.weight_row_l2_max,
        precision=args.precision,
        ema_decay=args.ema_decay,
        swa_start_frac=args.swa_start_frac,
        disable_swa=args.disable_swa,
        export_source=args.export_source,
        export_every_epochs=args.export_every_epochs,
        export_dtypes=tuple(args.export_dtypes),
        verify_exports=not args.no_verify_exports,
        init_from=args.init_from,
        resume_from=args.resume_from,
        cooldown_steps=args.cooldown_steps,
        lr_segment_start=args.lr_segment_start,
        lr_segment_end=args.lr_segment_end,
        reset_swa=args.reset_swa,
        warmup_steps=args.warmup_steps,
        wsd_total_steps=args.wsd_total_steps,
        stable_frac=args.stable_frac,
        freeze_backbone_value_only=args.freeze_backbone_value_only,
        value_calib_lr=args.value_calib_lr,
        value_calib_weight_decay=args.value_calib_weight_decay,
        shard_weights=tuple(args.shard_weights) if args.shard_weights is not None else None,
        shard_policy_weights=(
            tuple(args.shard_policy_weights) if args.shard_policy_weights is not None else None
        ),
        val_holdout_frac=args.val_holdout_frac,
        log_every=args.log_every,
        preload_to_gpu=args.preload_to_gpu,
        seed=args.seed,
        device=args.device,
    )


def _main() -> None:
    cfg = _parse_args()
    summary = run_training(cfg)
    first = summary["history"][0]
    last = summary["history"][-1]
    print(
        f"[train_loop] {summary['gpu_name']} ({summary['precision']}) | "
        f"{summary['backbone']} H={summary['hidden_dim']} B={summary['num_blocks']} "
        f"params={summary['total_params']} leaf_macs={summary['leaf_macs']}"
    )
    print(
        f"[train_loop] loss: {first['train_loss']:.4f} -> {last['train_loss']:.4f} | "
        f"pol_kl: {first['train_policy_kl']:.4f} -> {last['train_policy_kl']:.4f} | "
        f"blocks_2d_l2={summary['blocks_2d_l2_norm']:.2f} value_max_abs={summary['value_max_abs']:.3f} | "
        f"avg_sps={summary['avg_samples_per_sec']:.0f} peak_sps={summary['peak_epoch_samples_per_sec']:.0f} "
        f"peak_vram={summary['peak_vram_mib']:.1f} MiB"
    )
    if summary["final_val_swa"]:
        v = summary["final_val_swa"]
        print(
            f"[train_loop] SWA val: pol_kl={v['val_policy_kl']:.4f} top1={v['val_policy_top1']*100:.2f}% "
            f"u_mae={v['val_value_mae']:.4f} ece={v['val_value_ece']:.4f} "
            f"steps_mae={v['val_steps_mae_all']:.2f} (>80={v['val_steps_mae_gt80']:.2f})"
        )
    for dt, rep in summary["verify_reports"].items():
        print(
            f"[verify_icxv] {dt}: exact_math_err={rep['exact_math_err']:.2e} "
            f"pol_logit_err={rep['policy_max_err']:.2e} pol_prob_err={rep['policy_prob_max_err']:.2e} "
            f"u_err={rep['u_max_err']:.2e} fold_err={rep['root_fold_max_err']:.2e} "
            f"(tol={rep['tolerance']:.1e}) OK"
        )


if __name__ == "__main__":
    _main()
