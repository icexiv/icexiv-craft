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
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    MuonAdamWHybrid,
    OnlineEMA,
    TailSWA,
    WSDScheduler,
    build_muon_adamw_optimizer,
)
from training.shard_format import (
    MultiShardReader,
    decode_legal_mask,
    discover_shards,
)
from training.verify_icxv import verify_against_pytorch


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
    has_head_act: bool = True
    epochs: int = 10
    batch_size: int = 2048
    muon_lr: float = 1.2e-2
    adamw_lr: float = 1.5e-3
    weight_decay: float = 3e-3
    muon_weight_decay: float = 2e-2
    film_weight_decay: float = 1e-2
    value_head_weight_decay: float = 1e-2
    grad_clip: float = 1.0
    mix_alpha: float = 0.5
    broken_policy_weight: float = 0.50
    w_policy: float = 1.0
    w_u: float = 0.18
    w_s: float = 0.12
    w_aux: float = 0.14
    precision: str = "bf16"  # "bf16" | "fp32"
    ema_decay: float = 0.995
    swa_start_frac: Optional[float] = None  # None = default (in_decay_phase or >= 0.80); explicit float strictly gates SWA start
    disable_swa: bool = False
    export_source: str = "auto"  # "auto" | "ema" | "swa" | "model"
    export_every_epochs: int = 0
    export_dtypes: Tuple[str, ...] = ("fp32", "fp16")
    verify_exports: bool = True
    resume_from: Optional[str] = None
    cooldown_steps: int = 0
    lr_segment_start: Optional[float] = None  # Optional explicit cooldown linear segment start scale
    lr_segment_end: Optional[float] = None  # Optional explicit cooldown linear segment end scale
    reset_swa: Optional[bool] = None  # Defaults to True when cooldown_steps > 0, False otherwise
    warmup_steps: Optional[int] = None  # Explicit warmup steps (takes priority over warmup_frac)
    wsd_total_steps: int = 0  # 0 = steps_per_epoch * epochs; >0 pins total WSD horizon across rounds
    stable_frac: float = 0.75
    freeze_backbone_value_only: bool = False  # Phase 3 calibration: freeze stem/film/blocks/head_ln/policy_head, calibrate value_head on pure z_mc
    value_calib_lr: float = 5e-4
    value_calib_weight_decay: float = 1e-3
    shard_weights: Optional[Tuple[float, ...]] = None  # Optional per-shard sample_weight multipliers
    shard_policy_weights: Optional[Tuple[float, ...]] = None  # Optional per-shard policy KL multipliers
    val_holdout_frac: float = 0.0  # If >0 and val_shards empty, holds out tail fraction of newest shard
    log_every: int = 50
    preload_to_gpu: bool = False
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
    """Evaluate Policy KL (full-search masked), Top-1, Value MAE, ECE, Steps MAE, and Aux BCE."""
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
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
        ):
            out = model(batch["features"])

        full = batch["is_full_search"] > 0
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

        u_hat = model.hl_u.expected_value(out["u_logits"]).clamp(0.0, 1.0)
        s_hat = model.hl_steps.expected_value(out["steps_logits"])
        u_tgt = (
            mix_alpha * batch["v_mix"] + (1.0 - mix_alpha) * batch["z_mc"]
        ).clamp(0.0, 1.0)
        aux_bce = F.binary_cross_entropy_with_logits(
            out["aux_logits"].float(),
            batch["aux_targets"].clamp(0.0, 1.0),
            reduction="none",
        ).mean(dim=-1)

        pred_u_list.append(u_hat.cpu())
        true_u_list.append(u_tgt.cpu())
        pred_s_list.append(s_hat.cpu())
        true_s_list.append(batch["steps_rem"].cpu())
        aux_bce_list.append(aux_bce.cpu())

    if was_training:
        model.train()

    pred_u = torch.cat(pred_u_list)
    true_u = torch.cat(true_u_list)
    pred_s = torch.cat(pred_s_list)
    true_s = torch.cat(true_s_list)
    gt60 = true_s > 60.0
    gt80 = true_s > 80.0

    return {
        "val_policy_kl": float(torch.cat(pol_kls).mean().item()) if pol_kls else 0.0,
        "val_policy_top1": float(torch.cat(pol_top1).mean().item()) if pol_top1 else 0.0,
        "val_value_mae": float((pred_u - true_u).abs().mean().item()),
        "val_value_ece": compute_ece(pred_u, true_u, num_bins=15),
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


def run_training(cfg: TrainConfig) -> Dict[str, Any]:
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

    model_cfg = CraftV1Config(
        backbone=cfg.backbone,
        hidden_dim=cfg.hidden_dim,
        ff_dim=cfg.ff_dim,
        num_blocks=cfg.num_blocks,
        has_film=cfg.has_film,
        has_head_act=cfg.has_head_act,
    )
    model = CraftV1Net(model_cfg).to(device)
    total_params, leaf_macs = model.count_params_and_leaf_macs()

    if cfg.freeze_backbone_value_only:
        # Phase 3 value calibration: freeze stem/film/blocks/head_ln/policy_head;
        # strictly skip old optimizer/scheduler/swa/ema state dicts (load ONLY model_state_dict),
        # build fresh AdamW(value_head, lr=5e-4, wd=1e-3), keep full value/steps/aux losses
        # (`w_u`, `w_s`, `w_aux`) on pure `z_mc` (`mix_alpha=0.0`, `broken_policy_weight=1.0`).
        if cfg.resume_from:
            ckpt = torch.load(Path(cfg.resume_from), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("value_head."))
        val_2d = [p for n, p in model.named_parameters() if n.startswith("value_head.") and p.ndim >= 2]
        val_1d = [p for n, p in model.named_parameters() if n.startswith("value_head.") and p.ndim < 2]
        optimizer = MuonAdamWHybrid(
            [
                {
                    "name": "adamw_value_2d",
                    "params": val_2d,
                    "is_muon": False,
                    "lr": cfg.value_calib_lr,
                    "base_lr": cfg.value_calib_lr,
                    "weight_decay": cfg.value_calib_weight_decay,
                },
                {
                    "name": "adamw_value_1d",
                    "params": val_1d,
                    "is_muon": False,
                    "lr": cfg.value_calib_lr,
                    "base_lr": cfg.value_calib_lr,
                    "weight_decay": 0.0,
                },
            ]
        )
        effective_mix_alpha = 0.0
        loss_cfg = CraftV1LossConfig(
            w_policy=0.0,
            w_u=cfg.w_u,
            w_s=cfg.w_s,
            w_aux=cfg.w_aux,
            mix_alpha=0.0,
            broken_policy_weight=1.0,
        )
    else:
        optimizer = build_muon_adamw_optimizer(
            model,
            muon_lr=cfg.muon_lr,
            adamw_lr=cfg.adamw_lr,
            weight_decay=cfg.weight_decay,
            muon_weight_decay=cfg.muon_weight_decay,
            film_weight_decay=cfg.film_weight_decay,
            value_head_weight_decay=cfg.value_head_weight_decay,
        )
        effective_mix_alpha = cfg.mix_alpha
        loss_cfg = CraftV1LossConfig(
            w_policy=cfg.w_policy,
            w_u=cfg.w_u,
            w_s=cfg.w_s,
            w_aux=cfg.w_aux,
            mix_alpha=cfg.mix_alpha,
            broken_policy_weight=cfg.broken_policy_weight,
        )

    with MultiShardReader(train_paths) as train_reader:
        val_reader = MultiShardReader(val_paths) if val_paths else None
        try:
            n_total = len(train_reader)
            if n_total == 0:
                raise ValueError("training shards contain 0 records")

            # Optional disjoint tail holdout from the newest shard when no separate val_shards exist
            val_holdout_indices: Optional[np.ndarray] = None
            if val_reader is None and cfg.val_holdout_frac > 0.0:
                last_shard_len = int(train_reader.headers[-1].num_records)
                n_hold = int(round(last_shard_len * float(cfg.val_holdout_frac)))
                if 1 <= n_hold < n_total:
                    val_holdout_indices = np.arange(n_total - n_hold, n_total, dtype=np.int64)
                    train_indices = np.arange(0, n_total - n_hold, dtype=np.int64)
                else:
                    train_indices = np.arange(0, n_total, dtype=np.int64)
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
                    "adamw_film_2d": cfg.film_weight_decay,
                    "adamw_value_head_2d": cfg.value_head_weight_decay,
                    "adamw_other_2d": cfg.weight_decay,
                    "adamw_1d": 0.0,
                }
                lr_by_name = {
                    "muon_blocks_2d": cfg.muon_lr,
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
                        cfg.lr_segment_start, cfg.lr_segment_end, cfg.cooldown_steps
                    )
                elif cfg.cooldown_steps > 0:
                    scheduler.enter_decay_phase(cfg.cooldown_steps)
                elif cfg.wsd_total_steps > 0:
                    scheduler.ensure_stable_horizon(
                        max(int(cfg.wsd_total_steps), global_step + run_steps + 1)
                    )
                # Note: when cooldown_steps == 0 AND wsd_total_steps == 0 on resume,
                # preserve any active standalone cooldown decay state across rounds (P0-4)!
            elif cfg.freeze_backbone_value_only:
                # Phase 3 calibration: fresh 4-epoch linear LR decay 1.0 -> 0.05 (5e-4 -> 2.5e-5)
                if (
                    cfg.cooldown_steps > 0
                    and cfg.lr_segment_start is not None
                    and cfg.lr_segment_end is not None
                ):
                    scheduler.enter_linear_segment(
                        cfg.lr_segment_start, cfg.lr_segment_end, cfg.cooldown_steps
                    )
                else:
                    scheduler.enter_linear_segment(1.0, 0.05, max(1, run_steps))
            elif (
                cfg.cooldown_steps > 0
                and cfg.lr_segment_start is not None
                and cfg.lr_segment_end is not None
            ):
                scheduler.enter_linear_segment(
                    cfg.lr_segment_start, cfg.lr_segment_end, cfg.cooldown_steps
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
            log_every = max(0, int(cfg.log_every))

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
                ep_batches = 0
                pending_batches = 0
                acc_loss.zero_()
                acc_pol.zero_()
                acc_u.zero_()
                acc_s.zero_()
                acc_aux.zero_()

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

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        out = model(batch["features"])
                        loss, metrics = compute_v1_loss(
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
                        )

                    loss.backward()
                    if cfg.grad_clip > 0.0:
                        trainable = [p for p in model.parameters() if p.requires_grad]
                        if trainable:
                            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
                    optimizer.step()
                    scheduler.step()
                    ema.update(model)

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

                    if log_every > 0 and (global_step % log_every == 0):
                        vals = (
                            torch.stack((acc_loss, acc_pol, acc_u, acc_s, acc_aux))
                            .cpu()
                            .tolist()
                        )
                        ep_loss_sum += vals[0]
                        ep_pol_sum += vals[1]
                        ep_u_sum += vals[2]
                        ep_s_sum += vals[3]
                        ep_aux_sum += vals[4]
                        acc_loss.zero_()
                        acc_pol.zero_()
                        acc_u.zero_()
                        acc_s.zero_()
                        acc_aux.zero_()
                        pending_batches = 0

                if pending_batches > 0:
                    vals = (
                        torch.stack((acc_loss, acc_pol, acc_u, acc_s, acc_aux)).cpu().tolist()
                    )
                    ep_loss_sum += vals[0]
                    ep_pol_sum += vals[1]
                    ep_u_sum += vals[2]
                    ep_s_sum += vals[3]
                    ep_aux_sum += vals[4]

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
                    ema_model = CraftV1Net(model_cfg).to("cpu")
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
            export_model = CraftV1Net(model_cfg).to("cpu")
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
                "backbone": cfg.backbone,
                "hidden_dim": cfg.hidden_dim,
                "ff_dim": model.ff_dim,
                "num_blocks": cfg.num_blocks,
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
    p.add_argument("--w-u", type=float, default=0.18)
    p.add_argument("--w-s", type=float, default=0.12)
    p.add_argument("--w-aux", type=float, default=0.14)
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
        has_head_act=not args.no_head_act,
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
        w_u=args.w_u,
        w_s=args.w_s,
        w_aux=args.w_aux,
        precision=args.precision,
        ema_decay=args.ema_decay,
        swa_start_frac=args.swa_start_frac,
        disable_swa=args.disable_swa,
        export_source=args.export_source,
        export_every_epochs=args.export_every_epochs,
        export_dtypes=tuple(args.export_dtypes),
        verify_exports=not args.no_verify_exports,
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
