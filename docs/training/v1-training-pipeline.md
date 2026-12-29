# `icexiv-craft` v1 PyTorch CUDA Training Pipeline & Binary ABI Specification

This document defines the end-to-end v1 training pipeline implemented under `training/`, covering:

1. Shared `.azshard` v1 binary sample shard specification (Rust 24T self-play Actor → PyTorch CUDA zero-copy `mmap`)
2. Neural network architecture, Bounded Root-Folded FiLM, Dual 16-bin HL-Gauss + 6 auxiliary heads, and balanced loss with KataGo Playout Cap masking
3. Optimization recipe (Muon + AdamW + WSD + Tail SWA + Online EMA + Model Soup)
4. Byte-exact `ICXV` (`abi_version = 1`) binary export & pure-Python verification specification
5. Zero-leakage `bench56_holdout.json` blacklist and 480-episode `val_ood_v1_spec.json` OOD validation suite
6. RTX 4070 Ti SUPER CUDA smoke benchmark measurements and CLI usage

---

## 1. Shared `.azshard` v1 Binary Sample Format

Implementation: [`training/shard_format.py`](../../training/shard_format.py) (byte-identical to Rust `azshard.rs`).
All multi-byte integers and IEEE-754 floats are **Little-Endian**.

### 1.1 Fixed 32-Byte Header (`<4sIHHIQQ`)

| Byte Offset | Size | Field | Type | Value / Semantics |
| :--- | ---: | :--- | :--- | :--- |
| `0..4` | 4 | `magic` | `[u8; 4]` | `b"AZS1"` |
| `4..8` | 4 | `version` | `u32` | `1` |
| `8..10` | 2 | `feature_dim` | `u16` | `128` |
| `10..12` | 2 | `num_actions` | `u16` | `38` |
| `12..16` | 4 | `flags` | `u32` | `0` (reserved bitfield) |
| `16..24` | 8 | `num_records` | `u64` | Total record count in shard |
| `24..32` | 8 | `reserved` | `u64` | `0` |

Invariant: `file_size == 32 + num_records * 720`.

### 1.2 Fixed-Length 720-Byte Record (16-Byte Aligned, Zero Implicit Padding)

Directly mapped by NumPy structured `dtype` (`align=False`, `itemsize == 720`) via `np.memmap(offset=32)` with zero copy:

| Byte Offset | Size | Field | NumPy Dtype | Semantics |
| :--- | ---: | :--- | :--- | :--- |
| `0..512` | 512 | `features` | `<f4[128]` | 128-D v1 state feature vector (no global ObsNorm) |
| `512..664` | 152 | `policy_target` | `<f4[38]` | Gumbel improved root policy $\pi_{\text{improved}}$ |
| `664..672` | 8 | `legal_mask` | `<u8` | `u64` bitmask (bit `a` = action `a` legal, up to 64 actions) |
| `672..676` | 4 | `z_mc` | `<f4` | True Monte-Carlo terminal utility in `[0, 1]` |
| `676..680` | 4 | `v_mix` | `<f4` | Search root mixed value in `[0, 1]` |
| `680..684` | 4 | `steps_rem` | `<f4` | True remaining steps (uncapped; supports `>80` long crafts) |
| `684..688` | 4 | `p_comp` | `<f4` | Terminal completion indicator / target |
| `688..692` | 4 | `p_full` | `<f4` | Terminal full-quality / top-tier target |
| `692..696` | 4 | `q_ratio` | `<f4` | Terminal `quality / max_quality` ratio in `[0, 1]` |
| `696..708` | 12 | `tiers_hit` | `<f4[3]` | Terminal collectable tier hit indicators `[t1, t2, t3]` |
| `708..712` | 4 | `sample_weight` | `<f4` | Per-sample loss weight (default `1.0`) |
| `712..713` | 1 | `is_full_search` | `u1` | **KataGo Playout Cap**: `1` = policy + value/steps/aux loss; `0` = value/steps/aux only |
| `713..720` | 7 | `pad` | `u1[7]` | Zero padding to 720B (`720 % 16 == 0`) |

---

## 2. Model Architecture & Balanced Loss (`training/model.py`)

### 2.1 Backbones (No Global ObsNorm)

- **`PreLnSilu`** (`backbone_id = 1`, default `H=256, B=4, ff_dim=256`):
  - Stem: `Linear(128, 256, bias=True)` (no stem LayerNorm, no stem activation)
  - Residual block $b \in \{0..B-1\}$: $x \leftarrow x + \text{fc2}(\text{SiLU}(\text{fc1}(\text{LN}_b(x))))$, with residual last-layer init $\mathcal{N}(0, \frac{1}{\sqrt{2B}\sqrt{d_{\text{ff}}}})$, bias $0$
  - Head: `head_ln` (`eps=1e-5`) + `SiLU` (when `FLAG_HAS_HEAD_ACT` set) → `policy_head(256, 38)` and `value_head(256, 38)`
- **`PreLnSwiGlu`** (`backbone_id = 2`, default `H=256, B=4, ff_dim=176`):
  - Residual block $b$: fused `gate_up = Linear(256, 352)` (rows `0..176` = gate, rows `176..352` = up), $x \leftarrow x + \text{down}(\text{SiLU}(\text{gate}) \odot \text{up})$, with `down` initialized by $1/\sqrt{2B}$.

### 2.2 Bounded Root-Folded FiLM

- Condition slice `cond_indices = [121, 122, 123, 124, 125]` ($[w_{\text{hq}}, w_1, w_2, w_3, u]$, `cond_dim = 5`).
- Generator: `Linear(5, 64) -> SiLU -> Linear(64, N_film * 2 * H)` (zero-initialized `fc2`) → `0.5 * tanh(raw)` applied to both $\Delta\gamma$ and $\Delta\beta$.
- `apply_mask = 0x1F` for `B=4` (`N_film = 5`: bits `0..3` = blocks `0..3` Pre-LN, bit `4` = `head_ln`).
- Training applies $(1 + \Delta\gamma_k) \odot \text{LN}(x) + \Delta\beta_k$, which is algebraically identical to search-root folding:
  $$\gamma_{\text{eff}} = (1 + \Delta\gamma_k) \odot \gamma, \qquad \beta_{\text{eff}} = (1 + \Delta\gamma_k) \odot \beta + \Delta\beta_k$$
  yielding **0 extra MACs per tree-search leaf** in Rust inference.

### 2.3 Output Heads & Balanced Loss

The contiguous 38-logit `value_head` matches ICXV v1 `HEAD_SPEC`:

- `[0..16]`: `U_RAW` — 16-bin HL-Gauss over `[0.0, 1.0]`, linear bin centers inclusive of endpoints, $\sigma / \Delta = 0.75$
- `[16..32]`: `E_STEPS` — 16-bin HL-Gauss over `[0.0, 160.0]`, linear bin centers inclusive of endpoints, $\sigma / \Delta = 0.75$
- `[32..38]`: 6 auxiliary Bernoulli/ratio heads (`P_COMP`, `P_FULL`, `E_QUALITY_RATIO`, `P_TIER_1`, `P_TIER_2`, `P_TIER_3`)

Balanced loss (Track A 88-run optimal weights):
$$\mathcal{L} = \underbrace{\text{KL}_{\text{masked}}(\pi_{\text{improved}} \| q_\theta)}_{\text{strictly masked by } \texttt{is\_full\_search}=1} + 0.18\,\mathcal{L}_{\text{HL}}(U_{\text{target}}) + 0.12\,\mathcal{L}_{\text{HL}}(\text{steps}_{\text{rem}}) + 0.14\,\text{BCE}(\text{aux})$$
where $U_{\text{target}} = \alpha\, v_{\text{mix}} + (1 - \alpha)\, z_{\text{mc}}$ (configurable `--mix-alpha`, default `0.5`). Samples with `is_full_search == 0` contribute strictly zero gradient to `policy_head`.

---

## 3. Optimizer, WSD Schedule, SWA, EMA & Model Soup (`training/optim.py`)

- **Muon** (only 2D hidden trunk block matrices `blocks.*`): Nesterov momentum `0.95`, 5-step Newton-Schulz orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`), Moonlight RMS scaling $0.2\sqrt{\max(m, n)}$, default `muon_lr = 1.2e-2`, `wd = 1e-4`.
- **AdamW** (Stem / FiLM / Heads / 1D): default `adamw_lr = 1.5e-3`; FiLM 2D matrices use independent `film_weight_decay = 1e-2`; Stem & Heads 2D use `wd = 1e-4`; all 1D biases and LayerNorm affine params use `wd = 0.0`.
- **WSD Scheduler**: 5% linear warmup / 75% stable plateau / 20% linear decay to `0.02×` peak LR. Supports full checkpoint resume (`--resume-from`) and standalone forced cooldown (`--cooldown-steps`, which automatically resets the SWA accumulator unless `--keep-swa` is passed; `--reset-swa` forces reset on any resume).
- **Tail SWA**: Uniform weight average across trailing decay-window snapshots, exported as the release model.
- **Online EMA**: Exponential moving average (`decay = 0.995` with warmup) for periodic smooth Actor exports during self-play.
- **Model Soup**: Uniform or weighted checkpoint averaging via `python -m training.optim ckpt1.pt ckpt2.pt -o soup.pt`.

---

## 4. Byte-Exact `ICXV` `abi_version = 1` Format (`training/export_icxv.py` & `training/verify_icxv.py`)

Byte-for-byte aligned with Rust `icxv.rs`:

1. **Fixed 64B Header** (`<4sHHHHBBHHHHHHHIQQQQ`):
   - `magic=b"ICXV"`, `abi_version=1`, `header_size=64`, `tlv_count`, `flags` (`0x0001 HAS_FILM`, `0x0002 HAS_HEAD_ACT`), `weight_dtype` (`0=FP32`, `1=FP16`), `backbone_id` (`1=PreLnSilu`, `2=PreLnSwiGlu`), `reserved0=0`, `feature_dim=128`, `hidden_dim=256`, `ff_dim` (`256` / `176`), `num_blocks=4`, `num_actions=38`, `num_value_logits=38`, `reserved1=0`, `feature_mask_lo=0x0FFF`, `feature_mask_hi=0`, `tensor_offset` (16B aligned), `tensor_bytes`.
2. **TLV Stream** (8B header `<HHI` `{tag, flags [bit0=REQ], len}` + payload + zero-pad to 4B; zero-pad to 16B before `tensor_offset`):
   - `0x0001 ACTION_TABLE` (REQ): UTF-8 CSV of 38 canonical PascalCase actions (`0..34` from `ExpertAction::ALL`, plus `35=FinalAppraisal`, `36=TrainedEye`, `37=MaterialMiracle`).
   - `0x0002 FEATURE_SCHEMA` (REQ): `<HH` `(1, 12)` + 12 × `<HHHH` permanent groups `1..=12` summing to 128 dims.
   - `0x0003 HEAD_SPEC` (REQ): `<HH` `(8, 0)` + 8 × `<HHHBBff` (`1=U_RAW[16,HLGauss,0..1]`, `4=E_STEPS[16,HLGauss,0..160]`, `2=P_COMP`, `3=P_FULL`, `5=E_QUALITY_RATIO`, `6..8=P_TIER_1..3`).
   - `0x0004 FILM_SPEC` (REQ when `HAS_FILM`): `<HHIf` `(5, 64, 0x1F, 0.5)` + `<5H` `(121, 122, 123, 124, 125)`.
   - `0x0010 METADATA_JSON` (OPT): UTF-8 JSON provenance.
3. **Tensor Payload** (strict order, no inter-tensor padding; 2D weights row-major `[out, in]` in FP32 or IEEE-754 FP16; all biases and LN `gamma`/`beta` always f32 LE):
   `stem` → `film (fc1, fc2)` → `blocks 0..B (ln, fc1/fc2 or gate_up/down)` → `head_ln` → `policy` → `value`.
4. **40B Dual Checksum Trailer** at `E = tensor_offset + tensor_bytes`:
   `[E..E+8]` FNV-1a-64 (`u64` LE, basis `0xcbf29ce484222325`, prime `0x100000001b3`) + `[E+8..E+40]` SHA-256 (32B raw) over `[0..E)`.
   Exact length invariant: `tensor_offset + tensor_bytes + 40 == file_len`.

---

## 5. Zero-Leakage Holdout & `val_ood_v1` (`training/holdout.py`)

- **`training/bench56_holdout.json`**: Generated read-only from `craft-solver-bench/dataset/recipes_2x_to_7x.json`. Blacklists all 56 benchmark `recipe_id`s, all 8 equivalent same-parameter 7.55 Waterway job IDs (`38246`–`38253` → 63 total IDs), and all 55 unique `(rlvl, max_progress, max_quality, max_durability)` 4-tuples.
- **`training/val_ood_v1_spec.json`**: Deterministic 480-episode validation suite across 8 unseen sub-buckets (60 episodes/bucket):
  1. `b1_lv50_64_no_manip`: Lv50–64 without Manipulation
  2. `b2_lv65_89_historical`: Lv65–89 historical progression
  3. `b3_trained_eye_final_appraisal`: `TrainedEye` and `FinalAppraisal` probes
  4. `b4_diverse_expert_robust_and_no_hmm`: Diverse high-difficulty expert (observable 11-state `Robust -> Sturdy` & non-Robust flags)
  5. `b5_fragile_durability_20_45`: Fragile durability `D20–D45`
  6. `b6_cosmic_dual_duty_ssh_mm`: Cosmic dual duty actions (`StellarSteadyHand` + `MaterialMiracle`)
  7. `b7_multitier_toptier_and_u_elasticity`: Paired `MultiTier ↔ TopTier` switching and `u` speed elasticity
  8. `b8_8x_extrapolation_lv110`: 8.0 extrapolation (`Lv110`, `CP 900–1150`, `D90–100`)

Unit tests assert strictly **0 overlap** on both `recipe_id` and `(rlvl, max_progress, max_quality, max_durability)` against `bench56_holdout.json`.

---

## 6. Usage & RTX 4070 Ti SUPER Smoke Verification

### Commands

```bash
# 1. Verify holdout & val_ood_v1 0-leakage
PYTHONPATH=. python3 -m training.holdout --check-only

# 2. Run PyTorch CUDA training (BF16+TF32, B=2048, Muon+AdamW+WSD+SWA+EMA)
PYTHONPATH=. python3 -m training.train_loop \
  --train-shards /path/to/train_*.azshard \
  --val-shards /path/to/val_*.azshard \
  --out-dir /tmp/icexiv_v1_run \
  --backbone preln_silu --hidden-dim 256 --num-blocks 4 \
  --epochs 40 --batch-size 2048 --precision bf16 \
  --export-dtypes fp32 fp16

# 3. Pure-Python ICXV abi=1 integrity & forward verification
PYTHONPATH=. python3 -m training.verify_icxv /tmp/icexiv_v1_run/model_v1_fp32.icxv --smoke-forward
PYTHONPATH=. python3 -m training.verify_icxv /tmp/icexiv_v1_run/model_v1_fp16.icxv --smoke-forward

# 4. Run full unit test suite (19 tests)
PYTHONPATH=. python3 -m unittest discover -s training/tests -v
```

### Measured RTX 4070 Ti SUPER Smoke Results (`PyTorch 2.10.0+cu130`, BF16+TF32, `B=2048`, 131,072 synthetic train / 16,384 val records, 25% Playout Cap, 12 epochs)

| Run | Params | Leaf MACs | Avg Throughput | Peak Throughput | Peak VRAM | Train Loss | Val Policy KL (SWA) | Val Top-1 | Val ECE | Steps MAE (>80) | ICXV Verify (FP32 / FP16) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PreLnSilu` H=256/4B (mmap stream) | 748,236 | 576,512 | **290.1k / s** | **353.7k / s** | **97.5 MiB** | `1.3478 → 0.4600` | `0.0049` | `96.83%` | `0.0047` | `2.46` (`2.45`) | FP32 `7.6e-6` / FP16 prob `1.7e-4`, `u` `3.1e-5` |
| `PreLnSilu` H=256/4B (GPU-preloaded) | 748,236 | 576,512 | **286.0k / s** | **423.8k / s** | **191.5 MiB** | `1.3478 → 0.4600` | `0.0049` | `96.83%` | `0.0047` | `2.46` (`2.45`) | FP32 `7.6e-6` / FP16 prob `1.7e-4`, `u` `3.1e-5` |
| `PreLnSwiGlu` H=256/4B ff=176 (GPU) | 765,004 | 592,896 | **308.0k / s** | **403.8k / s** | **194.9 MiB** | `1.4424 → 0.4620` | `0.0057` | `96.56%` | `0.0034` | `2.44` (`2.44`) | FP32 `8.1e-6` / FP16 prob `1.7e-4`, `u` `3.2e-5` |
| WSD Resume + 192-step Cooldown | 748,236 | 576,512 | **309.1k / s** | **413.3k / s** | **191.5 MiB** | `0.4574 → 0.4568` | `0.0043` | `96.81%` | `0.0031` | `2.46` (`2.45`) | FP32 `7.6e-6` / FP16 prob `3.4e-4`, `u` `3.5e-5` |
