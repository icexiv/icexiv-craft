"""0-leakage benchmark holdout blacklist and `val_ood_v1` validation spec generator/checker.

Strictly reads `/home/azurice/Files/_ffxiv/craft-solver-bench/dataset/recipes_2x_to_7x.json`
in read-only mode to produce `training/bench56_holdout.json`, including:
  - All 56 benchmark `recipe_id`s
  - Equivalent same-parameter Waterway recipe IDs (`38246`..`38253`, all 8 DoH jobs)
  - All unique `(rlvl, max_progress, max_quality, max_durability)` 4-tuples

Provides `HoldoutFilter` and `assert_zero_overlap` to guarantee zero training or
`val_ood_v1` leakage against the 56-recipe benchmark suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

DEFAULT_BENCH_DATASET = Path(
    "/home/azurice/Files/_ffxiv/craft-solver-bench/dataset/recipes_2x_to_7x.json"
)
TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_HOLDOUT_PATH = TRAINING_DIR / "bench56_holdout.json"
DEFAULT_VAL_OOD_PATH = TRAINING_DIR / "val_ood_v1_spec.json"

# Equivalent same-parameter 7.55 Waterway 5-star expert recipe IDs across all 8 DoH jobs
# sharing (rlvl=776, max_progress=11250, max_quality=31520, max_durability=60).
EQUIVALENT_WATERWAY_IDS: Tuple[int, ...] = (
    38246,
    38247,
    38248,
    38249,
    38250,
    38251,
    38252,
    38253,
)

ParamTuple = Tuple[int, int, int, int]  # (rlvl, max_progress, max_quality, max_durability)


def build_bench56_holdout(
    bench_dataset_path: Union[str, Path] = DEFAULT_BENCH_DATASET,
) -> Dict[str, Any]:
    """Read the 56-recipe benchmark JSON (read-only) and construct the holdout blacklist dict."""
    src = Path(bench_dataset_path)
    raw_bytes = src.read_bytes()
    src_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    recipes = data["recipes"]
    if len(recipes) != 56:
        raise ValueError(f"expected 56 recipes in {src}, found {len(recipes)}")

    bench_ids = sorted(int(r["recipe_id"]) for r in recipes)
    equiv_ids = sorted(EQUIVALENT_WATERWAY_IDS)
    all_excluded_ids = sorted(set(bench_ids) | set(equiv_ids))

    tuples_set: Set[ParamTuple] = set()
    entries: List[Dict[str, Any]] = []
    for r in recipes:
        t: ParamTuple = (
            int(r["rlvl"]),
            int(r["max_progress"]),
            int(r["max_quality"]),
            int(r["durability"]),
        )
        tuples_set.add(t)
        entries.append(
            {
                "recipe_id": int(r["recipe_id"]),
                "id": str(r["id"]),
                "rlvl": t[0],
                "max_progress": t[1],
                "max_quality": t[2],
                "max_durability": t[3],
                "category": str(r.get("category", "")),
                "objective_type": str(r.get("objective_type", "")),
            }
        )

    param_tuples = [list(t) for t in sorted(tuples_set)]
    return {
        "schema_version": 1,
        "description": (
            "Zero-leakage holdout blacklist derived read-only from craft-solver-bench "
            "recipes_2x_to_7x.json (56 benchmark recipes + equivalent same-parameter "
            "Waterway recipe IDs 38246..38253 + all (rlvl, max_progress, "
            "max_quality, max_durability) 4-tuples)."
        ),
        "source_dataset": "craft-solver-bench/dataset/recipes_2x_to_7x.json",
        "source_sha256": src_sha256,
        "bench_recipe_count": len(bench_ids),
        "bench_recipe_ids": bench_ids,
        "equivalent_recipe_ids": equiv_ids,
        "excluded_recipe_ids": all_excluded_ids,
        "tuple_schema": ["rlvl", "max_progress", "max_quality", "max_durability"],
        "excluded_param_tuples": param_tuples,
        "bench_entries": sorted(entries, key=lambda x: x["recipe_id"]),
    }


def write_bench56_holdout(
    output_path: Union[str, Path] = DEFAULT_HOLDOUT_PATH,
    bench_dataset_path: Union[str, Path] = DEFAULT_BENCH_DATASET,
) -> Dict[str, Any]:
    payload = build_bench56_holdout(bench_dataset_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


@dataclass(frozen=True)
class HoldoutFilter:
    excluded_recipe_ids: frozenset[int]
    excluded_param_tuples: frozenset[ParamTuple]

    @classmethod
    def from_file(cls, path: Union[str, Path] = DEFAULT_HOLDOUT_PATH) -> "HoldoutFilter":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ids = frozenset(int(x) for x in data["excluded_recipe_ids"])
        tuples = frozenset(
            (int(t[0]), int(t[1]), int(t[2]), int(t[3]))
            for t in data["excluded_param_tuples"]
        )
        return cls(excluded_recipe_ids=ids, excluded_param_tuples=tuples)

    def is_excluded(
        self,
        *,
        recipe_id: Optional[int] = None,
        rlvl: Optional[int] = None,
        max_progress: Optional[int] = None,
        max_quality: Optional[int] = None,
        max_durability: Optional[int] = None,
    ) -> bool:
        if recipe_id is not None and int(recipe_id) in self.excluded_recipe_ids:
            return True
        if None not in (rlvl, max_progress, max_quality, max_durability):
            t: ParamTuple = (
                int(rlvl),
                int(max_progress),
                int(max_quality),
                int(max_durability),
            )
            if t in self.excluded_param_tuples:
                return True
        return False

    def find_overlaps(self, cases: Iterable[Dict[str, Any]]) -> List[str]:
        """Return list of human-readable overlap violations (empty means 0 leakage)."""
        violations: List[str] = []
        for idx, c in enumerate(cases):
            cid = str(c.get("case_id", f"case_{idx}"))
            rid = c.get("recipe_id")
            if rid is not None and int(rid) in self.excluded_recipe_ids:
                violations.append(f"{cid}: excluded recipe_id={rid}")
            t: ParamTuple = (
                int(c["rlvl"]),
                int(c["max_progress"]),
                int(c["max_quality"]),
                int(c["max_durability"]),
            )
            if t in self.excluded_param_tuples:
                violations.append(f"{cid}: excluded param tuple {t}")
        return violations


def build_val_ood_v1_spec(holdout: Optional[HoldoutFilter] = None) -> Dict[str, Any]:
    """Construct the deterministic 480-episode `val_ood_v1` validation specification.

    8 unseen sub-buckets x 60 episodes = 480 episodes total, strictly disjoint from
    all 56 benchmark recipes and equivalent entries on both `recipe_id` and
    `(rlvl, max_progress, max_quality, max_durability)`.
    """
    hf = holdout or HoldoutFilter.from_file(DEFAULT_HOLDOUT_PATH)

    def _seed(tag: str) -> int:
        digest = hashlib.sha256(f"icexiv-val-ood-v1:{tag}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little")

    buckets: List[Dict[str, Any]] = [
        {
            "bucket_id": "b1_lv50_64_no_manip",
            "title": "Lv50-64 Without Manipulation",
            "description": "Early-game recipes (Lv50-64) with Manipulation locked, testing Master's Mend / Waste Not durability economy.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b1_lv50_no_manip_hq_a",
                    "recipe_id": 910101,
                    "rlvl": 52,
                    "job_level": 52,
                    "max_progress": 205,
                    "max_quality": 2150,
                    "max_durability": 80,
                    "craftsmanship": 410,
                    "control": 385,
                    "max_cp": 345,
                    "has_manipulation": False,
                    "is_expert": False,
                    "condition_model": "standard_arr",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b1_lv58_no_manip_hq_b",
                    "recipe_id": 910102,
                    "rlvl": 139,
                    "job_level": 58,
                    "max_progress": 520,
                    "max_quality": 2650,
                    "max_durability": 70,
                    "craftsmanship": 690,
                    "control": 650,
                    "max_cp": 390,
                    "has_manipulation": False,
                    "is_expert": False,
                    "condition_model": "standard_hw",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.50,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b1_lv64_no_manip_collectable",
                    "recipe_id": 910103,
                    "rlvl": 265,
                    "job_level": 64,
                    "max_progress": 960,
                    "max_quality": 3550,
                    "max_durability": 70,
                    "craftsmanship": 980,
                    "control": 920,
                    "max_cp": 430,
                    "has_manipulation": False,
                    "is_expert": False,
                    "condition_model": "standard_sb_qa",
                    "objective": "collectable_tiers",
                    "quality_tiers": [1800, 2600, 3550],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 20,
                },
            ],
        },
        {
            "bucket_id": "b2_lv65_89_historical",
            "title": "Lv65-89 Historical Progression",
            "description": "Unseen Stormblood/Shadowbringers/Endwalker leveling and master recipes spanning Lv65-89.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b2_lv68_sb_mid",
                    "recipe_id": 910201,
                    "rlvl": 285,
                    "job_level": 68,
                    "max_progress": 1040,
                    "max_quality": 3720,
                    "max_durability": 70,
                    "craftsmanship": 1220,
                    "control": 1160,
                    "max_cp": 460,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_sb_qa",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.50,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b2_lv78_shb_master",
                    "recipe_id": 910202,
                    "rlvl": 418,
                    "job_level": 78,
                    "max_progress": 1920,
                    "max_quality": 6400,
                    "max_durability": 70,
                    "craftsmanship": 2180,
                    "control": 2050,
                    "max_cp": 530,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_shb",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b2_lv88_ew_collectable",
                    "recipe_id": 910203,
                    "rlvl": 545,
                    "job_level": 88,
                    "max_progress": 3420,
                    "max_quality": 8900,
                    "max_durability": 70,
                    "craftsmanship": 3180,
                    "control": 3020,
                    "max_cp": 595,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_ew",
                    "objective": "collectable_tiers",
                    "quality_tiers": [4800, 6800, 8900],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.50,
                    "duty_actions": [],
                    "episodes": 20,
                },
            ],
        },
        {
            "bucket_id": "b3_trained_eye_final_appraisal",
            "title": "TrainedEye and FinalAppraisal Mechanics",
            "description": "Scenarios testing TrainedEye instant quality cap on lower-level recipes and FinalAppraisal progress clamping.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b3_trained_eye_lv100_on_lv80",
                    "recipe_id": 910301,
                    "rlvl": 465,
                    "job_level": 100,
                    "max_progress": 2450,
                    "max_quality": 7600,
                    "max_durability": 70,
                    "craftsmanship": 5100,
                    "control": 4950,
                    "max_cp": 680,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_7x",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.85,
                    "required_actions_probe": ["TrainedEye"],
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b3_final_appraisal_tight_progress",
                    "recipe_id": 910302,
                    "rlvl": 715,
                    "job_level": 100,
                    "max_progress": 5400,
                    "max_quality": 18200,
                    "max_durability": 65,
                    "craftsmanship": 5380,
                    "control": 4980,
                    "max_cp": 710,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_7x",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.25,
                    "required_actions_probe": ["FinalAppraisal"],
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b3_final_appraisal_expert_guard",
                    "recipe_id": 910303,
                    "rlvl": 762,
                    "job_level": 100,
                    "max_progress": 8450,
                    "max_quality": 25800,
                    "max_durability": 60,
                    "craftsmanship": 5560,
                    "control": 5320,
                    "max_cp": 745,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_hmm_malleable_primed",
                    "objective": "hard_threshold",
                    "quality_tiers": [25800, 25800, 25800],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "required_actions_probe": ["FinalAppraisal"],
                    "duty_actions": [],
                    "episodes": 20,
                },
            ],
        },
        {
            "bucket_id": "b4_diverse_expert_robust_and_no_hmm",
            "title": "Diverse High-Difficulty Expert (Robust HMM and Non-HMM)",
            "description": "Unseen expert recipes mixing 2-turn Robust HMM and non-HMM expert orb tables across varied progress/quality ratios.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b4_expert_robust_2turn_hmm_a",
                    "recipe_id": 910401,
                    "rlvl": 778,
                    "job_level": 100,
                    "max_progress": 11800,
                    "max_quality": 32400,
                    "max_durability": 65,
                    "craftsmanship": 5680,
                    "control": 5460,
                    "max_cp": 760,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "robust_2turn_hmm",
                    "objective": "hard_threshold",
                    "quality_tiers": [32400, 32400, 32400],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b4_expert_no_hmm_good_omen",
                    "recipe_id": 910402,
                    "rlvl": 766,
                    "job_level": 100,
                    "max_progress": 10650,
                    "max_quality": 28900,
                    "max_durability": 65,
                    "craftsmanship": 5580,
                    "control": 5380,
                    "max_cp": 745,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_hmm_good_omen",
                    "objective": "hard_threshold",
                    "quality_tiers": [28900, 28900, 28900],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.15,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b4_expert_no_hmm_centered_pliant",
                    "recipe_id": 910403,
                    "rlvl": 734,
                    "job_level": 100,
                    "max_progress": 9450,
                    "max_quality": 24600,
                    "max_durability": 55,
                    "craftsmanship": 5420,
                    "control": 5180,
                    "max_cp": 725,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_hmm_centered_pliant",
                    "objective": "collectable_tiers",
                    "quality_tiers": [14000, 19500, 24600],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 20,
                },
            ],
        },
        {
            "bucket_id": "b5_fragile_durability_20_45",
            "title": "Fragile Durability (D20-D45)",
            "description": "Low-durability stress tests (D=25, D=30, D=40) requiring tight ImmaculateMend / WasteNot / TrainedPerfection sequencing.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b5_fragile_d25_expert",
                    "recipe_id": 910501,
                    "rlvl": 745,
                    "job_level": 100,
                    "max_progress": 5150,
                    "max_quality": 16200,
                    "max_durability": 25,
                    "craftsmanship": 5480,
                    "control": 5240,
                    "max_cp": 735,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_hmm_sturdy_pliant",
                    "objective": "hard_threshold",
                    "quality_tiers": [16200, 16200, 16200],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b5_fragile_d30_hq",
                    "recipe_id": 910502,
                    "rlvl": 758,
                    "job_level": 100,
                    "max_progress": 5950,
                    "max_quality": 17800,
                    "max_durability": 30,
                    "craftsmanship": 5520,
                    "control": 5290,
                    "max_cp": 740,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_7x",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b5_fragile_d40_expert_tiers",
                    "recipe_id": 910503,
                    "rlvl": 772,
                    "job_level": 100,
                    "max_progress": 6750,
                    "max_quality": 21400,
                    "max_durability": 40,
                    "craftsmanship": 5610,
                    "control": 5390,
                    "max_cp": 750,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "robust_2turn_hmm",
                    "objective": "collectable_tiers",
                    "quality_tiers": [12000, 16800, 21400],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 20,
                },
            ],
        },
        {
            "bucket_id": "b6_cosmic_dual_duty_ssh_mm",
            "title": "Cosmic Dual Duty Actions (SSH + MM)",
            "description": "Cosmic exploration missions enabling both StellarSteadyHand (SSH) and MaterialMiracle (MM) duty actions.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b6_cosmic_ssh_mm_collectable",
                    "recipe_id": 910601,
                    "rlvl": 773,
                    "job_level": 100,
                    "max_progress": 8200,
                    "max_quality": 24400,
                    "max_durability": 50,
                    "craftsmanship": 5620,
                    "control": 5400,
                    "max_cp": 750,
                    "has_manipulation": True,
                    "is_expert": True,
                    "is_cosmic": True,
                    "condition_model": "expert_no_hmm_malleable_primed",
                    "objective": "cosmic_collectable",
                    "quality_tiers": [13500, 19000, 24400],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.35,
                    "duty_actions": ["StellarSteadyHand", "MaterialMiracle"],
                    "stellar_steady_hand_charges": 2,
                    "material_miracle_charges": 1,
                    "episodes": 20,
                },
                {
                    "case_id": "b6_cosmic_ssh_mm_hard_d65",
                    "recipe_id": 910602,
                    "rlvl": 777,
                    "job_level": 100,
                    "max_progress": 11600,
                    "max_quality": 30800,
                    "max_durability": 65,
                    "craftsmanship": 5660,
                    "control": 5450,
                    "max_cp": 755,
                    "has_manipulation": True,
                    "is_expert": True,
                    "is_cosmic": True,
                    "condition_model": "robust_2turn_hmm",
                    "objective": "hard_threshold",
                    "quality_tiers": [30800, 30800, 30800],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": ["StellarSteadyHand", "MaterialMiracle"],
                    "stellar_steady_hand_charges": 3,
                    "material_miracle_charges": 2,
                    "episodes": 20,
                },
                {
                    "case_id": "b6_cosmic_ssh_mm_speed_d45",
                    "recipe_id": 910603,
                    "rlvl": 768,
                    "job_level": 100,
                    "max_progress": 7300,
                    "max_quality": 20600,
                    "max_durability": 45,
                    "craftsmanship": 5600,
                    "control": 5380,
                    "max_cp": 748,
                    "has_manipulation": True,
                    "is_expert": False,
                    "is_cosmic": True,
                    "condition_model": "standard_7x",
                    "objective": "cosmic_collectable",
                    "quality_tiers": [11000, 15800, 20600],
                    "utility_weights": [0.0, 0.20, 0.30, 0.50],
                    "speed_pref_u": 0.75,
                    "duty_actions": ["StellarSteadyHand", "MaterialMiracle"],
                    "stellar_steady_hand_charges": 2,
                    "material_miracle_charges": 1,
                    "episodes": 20,
                },
            ],
        },
        {
            "bucket_id": "b7_multitier_toptier_and_u_elasticity",
            "title": "MultiTier <-> TopTier Switching and Speed Elasticity u",
            "description": "Paired identical-recipe probes testing Root-Folded FiLM policy switching between MultiTier/TopTier and u=0.0 vs u=1.0.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b7_paired_multitier_u00",
                    "pair_group": "b7_pair_tiers",
                    "recipe_id": 910701,
                    "rlvl": 764,
                    "job_level": 100,
                    "max_progress": 9850,
                    "max_quality": 26400,
                    "max_durability": 65,
                    "craftsmanship": 5540,
                    "control": 5310,
                    "max_cp": 740,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_hmm_malleable_primed",
                    "objective": "collectable_tiers",
                    "quality_tiers": [14500, 20500, 26400],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 15,
                },
                {
                    "case_id": "b7_paired_toptier_u00",
                    "pair_group": "b7_pair_tiers",
                    "recipe_id": 910701,
                    "rlvl": 764,
                    "job_level": 100,
                    "max_progress": 9850,
                    "max_quality": 26400,
                    "max_durability": 65,
                    "craftsmanship": 5540,
                    "control": 5310,
                    "max_cp": 740,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_hmm_malleable_primed",
                    "objective": "hard_threshold",
                    "quality_tiers": [14500, 20500, 26400],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 15,
                },
                {
                    "case_id": "b7_paired_u_elasticity_slow",
                    "pair_group": "b7_pair_speed",
                    "recipe_id": 910702,
                    "rlvl": 756,
                    "job_level": 100,
                    "max_progress": 8900,
                    "max_quality": 21800,
                    "max_durability": 75,
                    "craftsmanship": 5560,
                    "control": 5340,
                    "max_cp": 745,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_7x",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 15,
                },
                {
                    "case_id": "b7_paired_u_elasticity_fast",
                    "pair_group": "b7_pair_speed",
                    "recipe_id": 910702,
                    "rlvl": 756,
                    "job_level": 100,
                    "max_progress": 8900,
                    "max_quality": 21800,
                    "max_durability": 75,
                    "craftsmanship": 5560,
                    "control": 5340,
                    "max_cp": 745,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_7x",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 1.0,
                    "duty_actions": [],
                    "episodes": 15,
                },
            ],
        },
        {
            "bucket_id": "b8_8x_extrapolation_lv110",
            "title": "8.0 Extrapolation (Lv110, CP 900-1150, D90-100)",
            "description": "Forward-extrapolation recipes simulating 8.x Lv110 crafters with high CP (900-1150), high durability (90-100), and >80-step horizons.",
            "target_episodes": 60,
            "cases": [
                {
                    "case_id": "b8_lv110_cp920_d90_hq",
                    "recipe_id": 910801,
                    "rlvl": 810,
                    "job_level": 110,
                    "max_progress": 14800,
                    "max_quality": 34000,
                    "max_durability": 90,
                    "craftsmanship": 7100,
                    "control": 6850,
                    "max_cp": 920,
                    "has_manipulation": True,
                    "is_expert": False,
                    "condition_model": "standard_8x_extrap",
                    "objective": "hq_max_quality",
                    "utility_weights": [1.0, 0.0, 0.0, 0.0],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b8_lv110_cp1040_d95_expert",
                    "recipe_id": 910802,
                    "rlvl": 835,
                    "job_level": 110,
                    "max_progress": 19500,
                    "max_quality": 49000,
                    "max_durability": 95,
                    "craftsmanship": 7650,
                    "control": 7400,
                    "max_cp": 1040,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "robust_2turn_hmm",
                    "objective": "hard_threshold",
                    "quality_tiers": [49000, 49000, 49000],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 20,
                },
                {
                    "case_id": "b8_lv110_cp1150_d100_long_tiers",
                    "recipe_id": 910803,
                    "rlvl": 850,
                    "job_level": 110,
                    "max_progress": 23200,
                    "max_quality": 58500,
                    "max_durability": 100,
                    "craftsmanship": 8100,
                    "control": 7850,
                    "max_cp": 1150,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_hmm_malleable_primed",
                    "objective": "collectable_tiers",
                    "quality_tiers": [32000, 45000, 58500],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.50,
                    "duty_actions": ["StellarSteadyHand", "MaterialMiracle"],
                    "stellar_steady_hand_charges": 2,
                    "material_miracle_charges": 1,
                    "episodes": 20,
                },
            ],
        },
    ]

    all_cases: List[Dict[str, Any]] = []
    total_episodes = 0
    for b in buckets:
        b_eps = 0
        for c in b["cases"]:
            c["seed"] = _seed(c["case_id"])
            b_eps += int(c["episodes"])
            all_cases.append(c)
        if b_eps != b["target_episodes"]:
            raise ValueError(
                f"bucket {b['bucket_id']} episodes {b_eps} != {b['target_episodes']}"
            )
        total_episodes += b_eps

    if len(buckets) != 8 or total_episodes != 480:
        raise ValueError(
            f"val_ood_v1 must have 8 buckets and 480 episodes, got {len(buckets)} / {total_episodes}"
        )

    violations = hf.find_overlaps(all_cases)
    if violations:
        raise ValueError(f"val_ood_v1 overlaps bench56 holdout: {violations}")

    return {
        "schema_version": 1,
        "name": "val_ood_v1",
        "description": (
            "Deterministic 480-episode OOD validation suite spanning 8 unseen sub-buckets "
            "(60 episodes/bucket) with strictly zero overlap against bench56_holdout.json."
        ),
        "master_seed": 20261227,
        "total_buckets": len(buckets),
        "total_episodes": total_episodes,
        "holdout_reference": "training/bench56_holdout.json",
        "buckets": buckets,
    }


def write_val_ood_v1_spec(
    output_path: Union[str, Path] = DEFAULT_VAL_OOD_PATH,
    holdout_path: Union[str, Path] = DEFAULT_HOLDOUT_PATH,
) -> Dict[str, Any]:
    hf = HoldoutFilter.from_file(holdout_path)
    spec = build_val_ood_v1_spec(hf)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return spec


def assert_zero_overlap(
    val_spec_path: Union[str, Path] = DEFAULT_VAL_OOD_PATH,
    holdout_path: Union[str, Path] = DEFAULT_HOLDOUT_PATH,
) -> Tuple[int, int]:
    """Assert `val_ood_v1_spec.json` has 0 overlap with `bench56_holdout.json`.

    Returns `(num_cases, total_episodes)`.
    """
    hf = HoldoutFilter.from_file(holdout_path)
    spec = json.loads(Path(val_spec_path).read_text(encoding="utf-8"))
    cases = [c for b in spec["buckets"] for c in b["cases"]]
    violations = hf.find_overlaps(cases)
    if violations:
        raise AssertionError(f"Holdout leakage detected ({len(violations)}): {violations}")
    total_eps = sum(int(c["episodes"]) for c in cases)
    return len(cases), total_eps


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate/verify bench56_holdout.json and val_ood_v1_spec.json."
    )
    parser.add_argument(
        "--bench-dataset",
        default=str(DEFAULT_BENCH_DATASET),
        help="Read-only path to craft-solver-bench recipes_2x_to_7x.json",
    )
    parser.add_argument("--holdout-out", default=str(DEFAULT_HOLDOUT_PATH))
    parser.add_argument("--val-ood-out", default=str(DEFAULT_VAL_OOD_PATH))
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files without rewriting them",
    )
    args = parser.parse_args()

    if not args.check_only:
        h = write_bench56_holdout(args.holdout_out, args.bench_dataset)
        v = write_val_ood_v1_spec(args.val_ood_out, args.holdout_out)
        print(
            f"Generated {args.holdout_out} (excluded_ids={len(h['excluded_recipe_ids'])}, "
            f"tuples={len(h['excluded_param_tuples'])})"
        )
        print(
            f"Generated {args.val_ood_out} (buckets={v['total_buckets']}, "
            f"episodes={v['total_episodes']})"
        )
    num_cases, total_eps = assert_zero_overlap(args.val_ood_out, args.holdout_out)
    print(f"Verified 0 leakage: {num_cases} cases, {total_eps} episodes, 0 overlap with bench56.")


if __name__ == "__main__":
    _main()
