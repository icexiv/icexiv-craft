#!/usr/bin/env python3
"""Reproducible pure-stdlib verification & fitting script for CalibratedOrbModel::cn_live_755().

Reads exported zero-PII crafting JSONL logs (from `telemetry::HistoryDb` export or
`CraftTelemetryReportV1`), extracts clean step-advancing condition transitions, fits:
  1. Standard Lv90-100 4-condition `Normal -> (Normal, Good, Excellent)` MLE & Dirichlet shrinkage
  2. Expert `ConditionsFlag=1523` 2-turn Robust HMM `(p_sturdy_fresh, p_robust_fresh, non-sturdy)`
and compares them against the published constants in `crates/craft-sim/src/sim.rs`.

Usage:
  python3 scripts/verify_orb_calibration.py --self-check
  python3 scripts/verify_orb_calibration.py --jsonl path/to/exported_history.jsonl [...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

# Published constants in crates/craft-sim/src/sim.rs (CalibratedOrbModel::cn_live_755)
PUBLISHED_STD_ENDGAME = (0.85995, 0.12039, 0.01966)
PUBLISHED_FLAG1523_P_STURDY = 0.1074
PUBLISHED_FLAG1523_P_ROBUST = 0.0924
PUBLISHED_FLAG1523_NON_STURDY = {
    "Normal": 0.1835,
    "Good": 0.1331,
    "Centered": 0.1341,
    "Pliant": 0.1458,
    "Malleable": 0.0945,
    "Primed": 0.1092,
}
NON_STURDY_ORDER = ("Normal", "Good", "Centered", "Pliant", "Malleable", "Primed")

# Dirichlet priors matching sim.rs comments
STD_PRIOR_M = 100.0
STD_PRIOR_WEIGHTS = (0.86, 0.12, 0.02)

FLAG1523_PRIOR_M = 150.0
# Static EXD prior over fresh draws (Sturdy+Robust split equally as neutral prior before live counts)
FLAG1523_EXD_PRIOR = {
    "Sturdy": 0.11,
    "Robust": 0.09,
    "Normal": 0.20,
    "Good": 0.12,
    "Centered": 0.15,
    "Pliant": 0.12,
    "Malleable": 0.11,
    "Primed": 0.10,
}


def normalize_condition(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    mapping = {
        "normal": "Normal",
        "good": "Good",
        "excellent": "Excellent",
        "poor": "Poor",
        "centered": "Centered",
        "sturdy": "Sturdy",
        "pliant": "Pliant",
        "malleable": "Malleable",
        "primed": "Primed",
        "goodomen": "GoodOmen",
    }
    return mapping.get(key)


def iter_jsonl_records(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
        if path.is_dir():
            for child in sorted(path.glob("*.jsonl")):
                yield from iter_jsonl_records([child])
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj, dict):
                    yield obj


def extract_session_meta(rec: dict[str, Any]) -> tuple[int | None, int, bool]:
    recipe = rec.get("recipe") if isinstance(rec.get("recipe"), dict) else {}
    crafter = rec.get("crafter") if isinstance(rec.get("crafter"), dict) else {}

    flag = recipe.get("conditions_flag", rec.get("conditions_flag"))
    if flag is not None:
        flag = int(flag)
    job_level = int(crafter.get("level", rec.get("job_level", 100)))
    is_expert = bool(recipe.get("is_expert", rec.get("is_expert", False)))
    return flag, job_level, is_expert


def extract_clean_transitions(rec: dict[str, Any]) -> list[tuple[str, str]]:
    steps = rec.get("steps")
    if not isinstance(steps, list) or len(steps) < 2:
        return []

    # Collapse duplicate same-step snapshots, keeping the last observation per step.
    by_step: list[tuple[int, str, bool]] = []
    for item in steps:
        if not isinstance(item, dict):
            continue
        step_num = item.get("step")
        cond = normalize_condition(item.get("condition"))
        if step_num is None or cond is None:
            continue
        # If physics_residual_ok is explicitly present and False, treat transition as noisy.
        residual_ok = item.get("physics_residual_ok")
        is_clean = True if residual_ok is None else bool(residual_ok)
        step_i = int(step_num)
        if by_step and by_step[-1][0] == step_i:
            by_step[-1] = (step_i, cond, by_step[-1][2] and is_clean)
        else:
            by_step.append((step_i, cond, is_clean))

    transitions: list[tuple[str, str]] = []
    for (s0, c0, ok0), (s1, c1, _ok1) in zip(by_step, by_step[1:]):
        if s1 == s0 + 1 and ok0:
            transitions.append((c0, c1))
    return transitions


def fit_std_endgame(from_normal_counts: Counter[str]) -> dict[str, Any]:
    n_norm = from_normal_counts["Normal"]
    n_good = from_normal_counts["Good"]
    n_exc = from_normal_counts["Excellent"]
    n_tot = n_norm + n_good + n_exc
    mle = (
        (n_norm / n_tot, n_good / n_tot, n_exc / n_tot)
        if n_tot > 0
        else (0.0, 0.0, 0.0)
    )
    denom = STD_PRIOR_M + n_tot
    shrunk = tuple(
        (STD_PRIOR_M * p0 + cnt) / denom
        for p0, cnt in zip(STD_PRIOR_WEIGHTS, (n_norm, n_good, n_exc))
    )
    return {
        "n_from_normal": n_tot,
        "counts": {"Normal": n_norm, "Good": n_good, "Excellent": n_exc},
        "mle": mle,
        "shrunk": shrunk,
        "published": PUBLISHED_STD_ENDGAME,
    }


def fit_flag1523_hmm(transitions: list[tuple[str, str]]) -> dict[str, Any]:
    """Fit 2-turn Robust HMM from clean transitions on ConditionsFlag=1523 recipes.

    Under the 2-turn Robust HMM (where hidden Robust draws force a second Sturdy turn):
      - After any non-Sturdy, non-GoodOmen turn, the next orb is a fresh draw (h=0):
        P(next = Sturdy | prev != Sturdy) = p_S + p_R = p_fresh_sturdy
        P(next = c      | prev != Sturdy) = p_fresh[c]
      - After a Sturdy turn (stationary mixture of h=0 and h=1):
        b_stat = P(h=1 | Sturdy) = p_R / (p_S + 2 * p_R)
        P(next = Sturdy | prev == Sturdy) = b_stat + (1 - b_stat) * p_fresh_sturdy
      Solving for b_stat gives:
        b_stat = (P(S|S) - p_fresh_sturdy) / (1 - p_fresh_sturdy)
        p_R = b_stat * p_fresh_sturdy / (1 - b_stat)
        p_S = p_fresh_sturdy - p_R
    """
    from_non_sturdy: Counter[str] = Counter()
    s_to_s = 0
    s_total = 0

    for c0, c1 in transitions:
        if c0 == "GoodOmen":
            continue
        if c0 == "Sturdy":
            s_total += 1
            if c1 == "Sturdy":
                s_to_s += 1
        else:
            from_non_sturdy[c1] += 1

    n_fresh_obs = sum(from_non_sturdy.values())
    p_s_given_non_s = (from_non_sturdy["Sturdy"] / n_fresh_obs) if n_fresh_obs > 0 else 0.0
    p_s_given_s = (s_to_s / s_total) if s_total > 0 else 0.0

    # Estimate fresh (p_S, p_R) from persistence gap
    if n_fresh_obs > 0 and s_total > 0 and p_s_given_non_s < 0.999:
        b_stat = max(0.0, min(0.49, (p_s_given_s - p_s_given_non_s) / (1.0 - p_s_given_non_s)))
        p_r_mle = min(p_s_given_non_s, b_stat * p_s_given_non_s / max(1e-6, 1.0 - b_stat))
        p_s_mle = max(0.0, p_s_given_non_s - p_r_mle)
    else:
        p_s_mle = p_s_given_non_s
        p_r_mle = 0.0

    # Shrink against EXD prior (M=150) using observed non-Sturdy fresh counts + inferred S/R split
    eff_s_obs = n_fresh_obs * p_s_mle
    eff_r_obs = n_fresh_obs * p_r_mle
    denom = FLAG1523_PRIOR_M + n_fresh_obs
    p_s_shrunk = (FLAG1523_PRIOR_M * FLAG1523_EXD_PRIOR["Sturdy"] + eff_s_obs) / denom
    p_r_shrunk = (FLAG1523_PRIOR_M * FLAG1523_EXD_PRIOR["Robust"] + eff_r_obs) / denom
    non_sturdy_shrunk = {
        c: (FLAG1523_PRIOR_M * FLAG1523_EXD_PRIOR[c] + from_non_sturdy[c]) / denom
        for c in NON_STURDY_ORDER
    }

    return {
        "n_from_non_sturdy": n_fresh_obs,
        "n_from_sturdy": s_total,
        "p_s_given_non_s": p_s_given_non_s,
        "p_s_given_s": p_s_given_s,
        "mle_p_sturdy_fresh": p_s_mle,
        "mle_p_robust_fresh": p_r_mle,
        "shrunk_p_sturdy_fresh": p_s_shrunk,
        "shrunk_p_robust_fresh": p_r_shrunk,
        "shrunk_non_sturdy": non_sturdy_shrunk,
    }


def run_self_check() -> int:
    # 1. Verify documented Lv100 shrinkage algebra matches published constants within 1e-5.
    std_doc = fit_std_endgame(Counter({"Normal": 264, "Good": 37, "Excellent": 6}))
    for idx, (got, pub) in enumerate(zip(std_doc["shrunk"], PUBLISHED_STD_ENDGAME)):
        if abs(got - pub) > 1e-5:
            print(f"FAIL: std_endgame[{idx}] shrunk={got:.6f} != published={pub:.6f}", file=sys.stderr)
            return 1

    # 2. Verify Flag=1523 published fresh weights sum to 1.0 and compute exact marginal Sturdy.
    fresh_sum = (
        PUBLISHED_FLAG1523_P_STURDY
        + PUBLISHED_FLAG1523_P_ROBUST
        + sum(PUBLISHED_FLAG1523_NON_STURDY.values())
    )
    if abs(fresh_sum - 1.0) > 1e-4:
        print(f"FAIL: flag1523 fresh_sum={fresh_sum:.6f} != 1.0", file=sys.stderr)
        return 1

    marginal_sturdy = (
        PUBLISHED_FLAG1523_P_STURDY + 2.0 * PUBLISHED_FLAG1523_P_ROBUST
    ) / (1.0 + PUBLISHED_FLAG1523_P_ROBUST)
    marginal_pliant = PUBLISHED_FLAG1523_NON_STURDY["Pliant"] / (1.0 + PUBLISHED_FLAG1523_P_ROBUST)

    print("OK: CalibratedOrbModel::cn_live_755() algebraic self-check passed.")
    print(f"  Lv90-100 Normal->(N,G,E) shrunk = {[round(x, 5) for x in std_doc['shrunk']]} (published={list(PUBLISHED_STD_ENDGAME)})")
    print(f"  Flag=1523 fresh sum = {fresh_sum:.6f}, marginal Sturdy = {marginal_sturdy*100:.2f}%, marginal Pliant = {marginal_pliant*100:.2f}%")
    return 0


def analyze_jsonl_files(paths: list[Path]) -> dict[str, Any]:
    std_from_normal: Counter[str] = Counter()
    flag1523_transitions: list[tuple[str, str]] = []
    sessions_read = 0
    total_transitions = 0

    for rec in iter_jsonl_records(paths):
        sessions_read += 1
        flag, job_level, is_expert = extract_session_meta(rec)
        trs = extract_clean_transitions(rec)
        total_transitions += len(trs)
        if flag == 1523:
            flag1523_transitions.extend(trs)
        elif (flag == 15 or not is_expert) and job_level >= 90:
            for c0, c1 in trs:
                if c0 == "Normal" and c1 in ("Normal", "Good", "Excellent"):
                    std_from_normal[c1] += 1

    return {
        "sessions_read": sessions_read,
        "total_clean_transitions": total_transitions,
        "std_endgame": fit_std_endgame(std_from_normal),
        "flag1523": fit_flag1523_hmm(flag1523_transitions),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify or refit CalibratedOrbModel::cn_live_755() against exported zero-PII crafting JSONL logs."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Verify algebraic consistency of published cn_live_755() shrinkage constants.",
    )
    parser.add_argument(
        "--jsonl",
        nargs="+",
        type=Path,
        help="One or more exported crafting JSONL files or directories containing *.jsonl.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    if args.self_check and not args.jsonl:
        return run_self_check()

    if not args.jsonl:
        parser.error("specify --self-check or --jsonl <path...>")

    if args.self_check:
        rc = run_self_check()
        if rc != 0:
            return rc

    report = analyze_jsonl_files(args.jsonl)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    std = report["std_endgame"]
    f1523 = report["flag1523"]
    print(f"Sessions read: {report['sessions_read']}, clean step transitions: {report['total_clean_transitions']}")
    print(
        f"Lv90-100 Normal->(N,G,E) [n={std['n_from_normal']}]: "
        f"MLE={[round(x, 4) for x in std['mle']]} | "
        f"Shrunk={[round(x, 5) for x in std['shrunk']]} | "
        f"Published={list(PUBLISHED_STD_ENDGAME)}"
    )
    print(
        f"Flag=1523 [n_non_sturdy={f1523['n_from_non_sturdy']}, n_sturdy={f1523['n_from_sturdy']}]: "
        f"P(S|!S)={f1523['p_s_given_non_s']:.4f}, P(S|S)={f1523['p_s_given_s']:.4f} | "
        f"Shrunk (p_S={f1523['shrunk_p_sturdy_fresh']:.4f}, p_R={f1523['shrunk_p_robust_fresh']:.4f}) | "
        f"Published (p_S={PUBLISHED_FLAG1523_P_STURDY:.4f}, p_R={PUBLISHED_FLAG1523_P_ROBUST:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
