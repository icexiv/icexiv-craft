"""0-leakage benchmark holdout blacklist and `val_ood_v1` validation spec generator/checker.

Strictly reads `../craft-solver-bench/dataset/` (or `$CRAFT_SOLVER_BENCH_DIR/dataset/`)
(`recipes_2x_to_7x.json` and `cosmic_missions_7x.json`) in read-only mode to produce
`training/bench56_holdout.json`, including:
  - All legacy 56 benchmark `recipe_id`s + 57th recipe (`37986`, `flag=1491`)
  - All 45 single-craft benchmark recipes (`recipes_2x_to_7x.json`)
  - All 14 cosmic exploration `WKSMissionUnit` recipes (`cosmic_missions_7x.json`)
  - Equivalent same-parameter Waterway recipe IDs (`38246`..`38253`, all 8 DoH jobs)
  - All unique `(rlvl, max_progress, max_quality, max_durability)` 4-tuples

Provides `HoldoutFilter` and `assert_zero_overlap` to guarantee zero training or
`val_ood_v1` leakage against all benchmark suites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_BENCH_DIR = Path(
    os.environ.get("CRAFT_SOLVER_BENCH_DIR", str(TRAINING_DIR.parent.parent / "craft-solver-bench"))
)
DEFAULT_BENCH_DATASET = DEFAULT_BENCH_DIR / "dataset" / "recipes_2x_to_7x.json"
DEFAULT_COSMIC_DATASET = DEFAULT_BENCH_DIR / "dataset" / "cosmic_missions_7x.json"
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

# Historical single-craft recipes (prior 56/57-recipe track) retained in the holdout blacklist
# even after cosmic recipes split out into `cosmic_missions_7x.json`:
# - 57th recipe: 37986 (dt_7_51_cosmic_auxesia_explus_robust, flag=1491, (772, 7700, 26000, 50))
# - Prior cosmic entries in the 56-recipe track (kept for strict backward-compatible zero leakage).
LEGACY_EXTRA_HOLDOUT: Tuple[Tuple[int, str, Tuple[int, int, int, int]], ...] = (
    (36193, "dt_7_21_cosmic_moon_normal", (701, 8500, 14000, 80)),
    (36205, "dt_7_21_cosmic_moon_explus_20d", (742, 4700, 14900, 20)),
    (36227, "dt_7_21_cosmic_moon_explus_iii", (748, 11400, 29800, 70)),
    (36992, "dt_7_31_cosmic_phaenna_normal_995", (751, 7200, 24100, 80)),
    (37002, "dt_7_31_cosmic_phaenna_explus_i", (753, 10200, 27900, 55)),
    (37006, "dt_7_31_cosmic_phaenna_explus_iii", (755, 12000, 32300, 65)),
    (37520, "dt_7_41_cosmic_oizys_ex_ssh1", (728, 9700, 17300, 70)),
    (37531, "dt_7_41_cosmic_oizys_explus_iii", (759, 12500, 33500, 70)),
    (37984, "dt_7_51_cosmic_auxesia_normal_ssh2", (771, 7600, 21100, 55)),
    (37986, "dt_7_51_cosmic_auxesia_explus_robust", (772, 7700, 26000, 50)),
    (38199, "dt_7_51_cosmic_auxesia_master_ii_ssh4", (774, 6900, 22100, 45)),
    (38200, "dt_7_51_cosmic_auxesia_master_iii_mm4", (775, 7400, 26300, 80)),
)

ParamTuple = Tuple[int, int, int, int]  # (rlvl, max_progress, max_quality, max_durability)


def build_bench56_holdout(
    bench_dataset_path: Union[str, Path] = DEFAULT_BENCH_DATASET,
    cosmic_dataset_path: Union[str, Path] = DEFAULT_COSMIC_DATASET,
) -> Dict[str, Any]:
    """Read craft-solver-bench single-craft & cosmic JSONs (read-only) and build holdout blacklist."""
    src = Path(bench_dataset_path)
    raw_bytes = src.read_bytes()
    src_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    recipes = data["recipes"]
    if len(recipes) not in (45, 56, 57):
        raise ValueError(f"unexpected recipe count in {src}: {len(recipes)}")

    entries_by_id: Dict[int, Dict[str, Any]] = {}
    tuples_set: Set[ParamTuple] = set()
    bench_ids_set: Set[int] = set()

    for r in recipes:
        rid = int(r["recipe_id"])
        t: ParamTuple = (
            int(r["rlvl"]),
            int(r["max_progress"]),
            int(r["max_quality"]),
            int(r["durability"]),
        )
        bench_ids_set.add(rid)
        tuples_set.add(t)
        entries_by_id[rid] = {
            "recipe_id": rid,
            "id": str(r["id"]),
            "rlvl": t[0],
            "max_progress": t[1],
            "max_quality": t[2],
            "max_durability": t[3],
            "category": str(r.get("category", "")),
            "objective_type": str(r.get("objective_type", "")),
            "source": "recipes_2x_to_7x",
        }

    cosmic_src = Path(cosmic_dataset_path)
    cosmic_sha256 = ""
    cosmic_ids_set: Set[int] = set()
    if cosmic_src.exists():
        c_raw = cosmic_src.read_bytes()
        cosmic_sha256 = hashlib.sha256(c_raw).hexdigest()
        c_data = json.loads(c_raw.decode("utf-8"))
        for m in c_data.get("missions", []):
            for r in m.get("recipes", []):
                rid = int(r["recipe_id"])
                rlvl = int(r["rlvl"] if "rlvl" in r else r["recipe_level"])
                dur = int(r["durability"] if "durability" in r else r["max_durability"])
                t = (rlvl, int(r["max_progress"]), int(r["max_quality"]), dur)
                cosmic_ids_set.add(rid)
                tuples_set.add(t)
                if rid not in entries_by_id:
                    entries_by_id[rid] = {
                        "recipe_id": rid,
                        "id": str(r.get("id", f"{m.get('id', 'cosmic')}_{rid}")),
                        "rlvl": t[0],
                        "max_progress": t[1],
                        "max_quality": t[2],
                        "max_durability": t[3],
                        "category": str(m.get("category", "cosmic_mission")),
                        "objective_type": str(r.get("objective_type", "cosmic_collectable")),
                        "source": "cosmic_missions_7x",
                    }

    # Always preserve legacy 56/57th recipe holdouts (including 37986 flag=1491)
    for rid, tag, t in LEGACY_EXTRA_HOLDOUT:
        tuples_set.add(t)
        if rid not in entries_by_id:
            entries_by_id[rid] = {
                "recipe_id": rid,
                "id": tag,
                "rlvl": t[0],
                "max_progress": t[1],
                "max_quality": t[2],
                "max_durability": t[3],
                "category": "legacy_cosmic_holdout",
                "objective_type": "cosmic_collectable",
                "source": "legacy_bench57",
            }

    equiv_ids = sorted(EQUIVALENT_WATERWAY_IDS)
    all_excluded_ids = sorted(set(entries_by_id.keys()) | set(equiv_ids))
    param_tuples = [list(t) for t in sorted(tuples_set)]
    entries = sorted(entries_by_id.values(), key=lambda x: x["recipe_id"])

    return {
        "schema_version": 2,
        "description": (
            "Zero-leakage holdout blacklist derived read-only from craft-solver-bench "
            "recipes_2x_to_7x.json (45 single-craft) + cosmic_missions_7x.json (10 WKSMissionUnit "
            "missions / 14 recipes) + legacy 56/57th recipe (37986 flag=1491) + equivalent "
            "Waterway IDs 38246..38253 + all (rlvl, max_progress, max_quality, max_durability) 4-tuples."
        ),
        "source_dataset": "craft-solver-bench/dataset/recipes_2x_to_7x.json",
        "source_sha256": src_sha256,
        "cosmic_dataset": "craft-solver-bench/dataset/cosmic_missions_7x.json",
        "cosmic_sha256": cosmic_sha256,
        "bench_recipe_count": len(bench_ids_set),
        "cosmic_recipe_count": len(cosmic_ids_set),
        "bench_recipe_ids": sorted(bench_ids_set),
        "cosmic_recipe_ids": sorted(cosmic_ids_set),
        "equivalent_recipe_ids": equiv_ids,
        "excluded_recipe_ids": all_excluded_ids,
        "tuple_schema": ["rlvl", "max_progress", "max_quality", "max_durability"],
        "excluded_param_tuples": param_tuples,
        "bench_entries": entries,
    }


def write_bench56_holdout(
    output_path: Union[str, Path] = DEFAULT_HOLDOUT_PATH,
    bench_dataset_path: Union[str, Path] = DEFAULT_BENCH_DATASET,
    cosmic_dataset_path: Union[str, Path] = DEFAULT_COSMIC_DATASET,
) -> Dict[str, Any]:
    payload = build_bench56_holdout(bench_dataset_path, cosmic_dataset_path)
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
    """Construct the deterministic 530-episode `val_ood_v1` validation specification.

    11 unseen sub-buckets totaling 530 episodes (aligned 1:1 with Rust `ValOodBucket::ALL`),
    strictly disjoint from all 71 benchmark holdout recipe IDs and 63 `(rlvl, max_progress,
    max_quality, max_durability)` 4-tuples.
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
            "bucket_id": "b2_lv90_expert",
            "title": "Lv90 Endwalker Expert (Hard Threshold & Collectable)",
            "description": "Unseen Lv90 expert recipes covering 6.x hard-threshold (reqQ > 0) and collectable experts.",
            "target_episodes": 40,
            "cases": [
                {
                    "case_id": "b2_lv90_expert_hard_threshold_a",
                    "recipe_id": 910251,
                    "rlvl": 643,
                    "job_level": 90,
                    "max_progress": 7350,
                    "max_quality": 16850,
                    "max_durability": 60,
                    "craftsmanship": 4040,
                    "control": 4020,
                    "max_cp": 700,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_robust_good_omen",
                    "objective": "hard_threshold",
                    "quality_tiers": [16850, 16850, 16850],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.15,
                    "duty_actions": [],
                    "episodes": 24,
                },
                {
                    "case_id": "b2_lv90_expert_collectable_b",
                    "recipe_id": 910252,
                    "rlvl": 621,
                    "job_level": 90,
                    "max_progress": 7650,
                    "max_quality": 17400,
                    "max_durability": 60,
                    "craftsmanship": 3880,
                    "control": 3820,
                    "max_cp": 685,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_no_robust_centered_pliant",
                    "objective": "collectable_tiers",
                    "quality_tiers": [8800, 13200, 17400],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 16,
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
                    "condition_model": "expert_no_robust_malleable_primed",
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
            "bucket_id": "b4_robust_plus_sturdy",
            "title": "B4_RobustPlusSturdy (1459 / 1523)",
            "description": "Unseen 11-state observable Robust+Sturdy expert recipes (flags 1459/1523, p_S>0, p_R>0).",
            "target_episodes": 30,
            "cases": [
                {
                    "case_id": "b4_expert_robust_plus_sturdy_1523",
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
                    "condition_model": "expert_11state_robust_plus_sturdy",
                    "conditions_flag": 1523,
                    "objective": "hard_threshold",
                    "quality_tiers": [32400, 32400, 32400],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 15,
                },
                {
                    "case_id": "b4_expert_robust_plus_sturdy_1459",
                    "recipe_id": 910404,
                    "rlvl": 769,
                    "job_level": 100,
                    "max_progress": 10400,
                    "max_quality": 29200,
                    "max_durability": 60,
                    "craftsmanship": 5640,
                    "control": 5420,
                    "max_cp": 750,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_11state_robust_plus_sturdy",
                    "conditions_flag": 1459,
                    "objective": "hard_threshold",
                    "quality_tiers": [29200, 29200, 29200],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.15,
                    "duty_actions": [],
                    "episodes": 15,
                },
            ],
        },
        {
            "bucket_id": "b4_robust_only_ps0",
            "title": "B4_RobustOnly_pS0 (1363 / 1491)",
            "description": "Unseen 11-state pure-Robust expert recipes with zero fresh Sturdy (flags 1363/1491, p_S=0, p_R>0).",
            "target_episodes": 30,
            "cases": [
                {
                    "case_id": "b4_expert_robust_only_ps0_1491",
                    "recipe_id": 910405,
                    "rlvl": 772,
                    "job_level": 100,
                    "max_progress": 9650,
                    "max_quality": 27600,
                    "max_durability": 55,
                    "craftsmanship": 5620,
                    "control": 5410,
                    "max_cp": 750,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_11state_robust_only_ps0",
                    "conditions_flag": 1491,
                    "objective": "hard_threshold",
                    "quality_tiers": [27600, 27600, 27600],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.10,
                    "duty_actions": [],
                    "episodes": 15,
                },
                {
                    "case_id": "b4_expert_robust_only_ps0_1363",
                    "recipe_id": 910406,
                    "rlvl": 727,
                    "job_level": 100,
                    "max_progress": 8850,
                    "max_quality": 25200,
                    "max_durability": 60,
                    "craftsmanship": 5560,
                    "control": 5340,
                    "max_cp": 740,
                    "has_manipulation": True,
                    "is_expert": True,
                    "condition_model": "expert_11state_robust_only_ps0",
                    "conditions_flag": 1363,
                    "objective": "hard_threshold",
                    "quality_tiers": [25200, 25200, 25200],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.20,
                    "duty_actions": [],
                    "episodes": 15,
                },
            ],
        },
        {
            "bucket_id": "b4_no_robust",
            "title": "B4_NoRobust",
            "description": "Unseen non-Robust expert recipes across GoodOmen / Centered / Pliant / Malleable / Primed flags.",
            "target_episodes": 30,
            "cases": [
                {
                    "case_id": "b4_expert_no_robust_good_omen",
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
                    "condition_model": "expert_no_robust_good_omen",
                    "objective": "hard_threshold",
                    "quality_tiers": [28900, 28900, 28900],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.15,
                    "duty_actions": [],
                    "episodes": 15,
                },
                {
                    "case_id": "b4_expert_no_robust_centered_pliant",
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
                    "condition_model": "expert_no_robust_centered_pliant",
                    "objective": "collectable_tiers",
                    "quality_tiers": [14000, 19500, 24600],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.25,
                    "duty_actions": [],
                    "episodes": 15,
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
                    "condition_model": "expert_no_robust_sturdy_pliant",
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
                    "condition_model": "expert_11state_robust_plus_sturdy",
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
                    "condition_model": "expert_no_robust_malleable_primed",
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
                    "condition_model": "expert_11state_robust_plus_sturdy",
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
                    "condition_model": "expert_no_robust_malleable_primed",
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
                    "condition_model": "expert_no_robust_malleable_primed",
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
            "target_episodes": 40,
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
                    "episodes": 14,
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
                    "condition_model": "expert_11state_robust_plus_sturdy",
                    "objective": "hard_threshold",
                    "quality_tiers": [49000, 49000, 49000],
                    "utility_weights": [0.0, 0.0, 0.0, 1.0],
                    "speed_pref_u": 0.0,
                    "duty_actions": [],
                    "episodes": 13,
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
                    "condition_model": "expert_no_robust_malleable_primed",
                    "objective": "collectable_tiers",
                    "quality_tiers": [32000, 45000, 58500],
                    "utility_weights": [0.0, 0.25, 0.30, 0.45],
                    "speed_pref_u": 0.50,
                    "duty_actions": ["StellarSteadyHand", "MaterialMiracle"],
                    "stellar_steady_hand_charges": 2,
                    "material_miracle_charges": 1,
                    "episodes": 13,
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

    if len(buckets) != 11 or total_episodes != 530:
        raise ValueError(
            f"val_ood_v1 must have 11 buckets and 530 episodes, got {len(buckets)} / {total_episodes}"
        )

    violations = hf.find_overlaps(all_cases)
    if violations:
        raise ValueError(f"val_ood_v1 overlaps bench56 holdout: {violations}")

    return {
        "schema_version": 2,
        "name": "val_ood_v1",
        "description": (
            "Deterministic 530-episode OOD validation suite spanning 11 unseen sub-buckets "
            "(aligned 1:1 with Rust ValOodBucket::ALL: Lv90 Expert + B4 split into "
            "RobustPlusSturdy / RobustOnly_pS0 / NoRobust, Ext80Lv110 = 40) "
            "with strictly zero overlap against bench56_holdout.json."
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
