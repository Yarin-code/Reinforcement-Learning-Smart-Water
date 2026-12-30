"""Phase 6B: replay export and standalone demo (protocol PHASE6B_INSTRUCTIONS_HE.md v1.0).

Reads the saved Phase 5 evaluation traces and summaries and selects exactly the approved replay episodes:
4 scenarios x (10 frozen models + 6 baselines) x 10 evaluation seeds = 640 episodes, 19,200 daily records.
Every exported value is checked against its source by an independent second pass (all episodes, not a sample).
The offline, self-contained HTML demo is built from the separated interface sources in ``visualisation/``.

Standard library only. It imports nothing else from the ``smartwater`` package and runs no environment, training or
evaluation code; test results are read, never re-run.

Revision 1 (PHASE6B_REVISION1_INSTRUCTIONS_HE.md v1.0) hardens the verification without changing the exported data:
every episode summary is compared directly with episodes.csv (M3), every research value and rank is checked against
the Phase 5 tables (M4), every episode key against its identity (M5), and outputs/phase6b is protected (V1).

    python -m smartwater.replay_export --out outputs/phase6b_revision1
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "1.0"
PHASE = "6B"
PROTOCOL = "PHASE6B_INSTRUCTIONS_HE.md v1.0"
REVISION = {"id": "phase6b-revision1", "protocol": "PHASE6B_REVISION1_INSTRUCTIONS_HE.md v1.0",
            "changes": ["M3", "M4", "M5", "m2", "M2", "m1", "m3", "m4", "m5", "m6", "m7", "m8", "m9", "m10", "V1"]}
COMMAND = "python -m smartwater.replay_export --out outputs/phase6b_revision1"

SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
ALGORITHMS = ("qlearning", "sarsa")
ALGORITHM_LABELS = {"qlearning": "Q-Learning", "sarsa": "SARSA"}
FINAL_CONFIG = {"qlearning": {"alpha": 0.01, "gamma": 0.9}, "sarsa": {"alpha": 0.01, "gamma": 0.97}}
TRAINING_SEEDS = (11, 12, 13, 14, 15)
BASELINES = ("balanced_full", "balanced_conservative", "urban_full", "random_policy", "heuristic_rule", "myopic_greedy")
BASELINE_DESCRIPTIONS = {
    "balanced_full": "Fixed action 10 every day: release 1.00, balanced profile (the SPEC reference baseline).",
    "balanced_conservative": "Fixed action 5 every day: release 0.65, balanced profile.",
    "urban_full": "Fixed action 11 every day: release 1.00, urban_priority profile.",
    "random_policy": "A uniformly random action each day (its own seeded generator).",
    "heuristic_rule": "Release 0.65 if the weather is hot and available water is below 350, otherwise 1.00; "
                      "agriculture_priority if either farm's soil is below 0.40, otherwise balanced.",
    "myopic_greedy": "Best immediate reward among the 15 actions using the one-step model (today's observation only; "
                     "it never sees future weather, inflow or demand).",
}
EVAL_SEEDS = tuple(30000 + 20 * i for i in range(10))
SEED_RULE = ("seed_i = 30000 + 20 * i for i = 0..9; fixed for the demonstration after Phase 5, not based on policy "
             "performance; seeds are never replaced because they look better or more interesting")
DAYS = 30
EXPECTED = {"config_hash": "b5d69a7a56654f39", "phase5_source_hash": "893a51897ad6645f",
            "phase6a_source_hash": "89f955d271bd820a"}
PROTECTED_PHASES = ("phase4a", "phase4b", "phase4c", "phase5", "phase6", "phase6b")  # phase6b: the original export
DISPLAY_TOLERANCE = 1e-6  # configs/default.json numerics.invariant_tolerance: |x| below it is displayed as 0
RECONCILE_TOLERANCE = 1e-9  # for sums whose floating-point order differs from the source computation
SHORTFALL_DAY_THRESHOLD = 1e-6  # smartwater/metrics.py _EPS: a day counts if essential_unmet > 1e-6
RESEARCH_METRICS = ("discounted_return_ref", "undiscounted_return", "final_mean_health", "mean_daily_stress",
                    "essential_shortfall_volume", "avoidable_essential_shortfall_volume",
                    "optional_urban_shortfall_volume", "farm_irrigation_shortfall_volume")
FIGURES = (("F01_final_performance", "F01 · Final performance (test seeds)"),
           ("F04_paired_forest", "F04 · Paired comparisons with 95 % and Bonferroni intervals"),
           ("F05_drought_shortfall_safety", "F05 · Drought shortfall and safety diagnostic"),
           ("F06a_tradeoff_urban_vs_health", "F06a · Trade-off: urban supply vs crop health"),
           ("F06b_tradeoff_stress_vs_avoidable_drought", "F06b · Trade-off: crop stress vs avoidable shortfall (drought)"),
           ("F08a_training_coverage", "F08a · Training coverage of the Q-tables"),
           ("F08b_evaluation_coverage", "F08b · Coverage at test time"))
CONCLUSIONS = (
    "H1 is not supported under the statistical decision rule.",
    "SARSA achieved the highest mean discounted return in the drought scenario.",
    "No significant advantage of SARSA over all six baselines was found.",
    "H2 received limited descriptive support; this is not a non-inferiority result.",
    "H3 is partially supported.",
    "There is a trade-off between urban supply and crop health.",
    "Results vary between training runs (training seeds).",
    "Confidence intervals are conditional on the five trained models per algorithm.",
    "Absence of statistical significance does not prove equivalence.",
    "Final crop health in the heatwave scenario is very close to zero for every policy.",
)
DISCLAIMER = ("This interface replays recorded results of a synthetic simulator. It is not evidence that any policy is safe "
              "or suitable for real-world water management.")

P5 = "outputs/phase5"
DAILY = {sc: f"{P5}/eval/daily_{sc}.csv.gz" for sc in SCENARIOS}
EPISODES = f"{P5}/eval/episodes.csv"
SUMMARY_FILES = {"algorithm_summary": f"{P5}/algorithm_summary.csv", "baselines_summary": f"{P5}/baselines_summary.csv",
                 "paired_comparisons": f"{P5}/paired_comparisons.csv", "coverage": f"{P5}/coverage.csv"}
FROZEN = f"{P5}/frozen_models.json"
INTEGRITY = f"{P5}/integrity.json"
CONFIG = "configs/default.json"
SCENARIO_CONFIG = "configs/scenarios.json"
MANIFEST_6A = "outputs/phase6/visualisation_manifest.json"

STR_COLUMNS = {"policy", "scenario", "weather", "profile", "policy_kind", "run_id", "config_id", "algorithm",
               "model_phase"}
INT_COLUMNS = {"seed", "day", "action_id", "emergency_shortfall", "done", "state_index", "state_seen_in_training",
               "action_tried_in_training", "training_seed"}
RL_ONLY = {"run_id", "config_id", "algorithm", "alpha", "gamma", "training_seed", "model_phase", "state_index",
           "state_seen_in_training", "action_tried_in_training"}
IDENTITY_SOURCE = {"scenario": "scenario", "evaluation_seed": "seed", "policy_name": "policy", "policy_kind": "policy_kind",
                   "algorithm": "algorithm", "training_seed": "training_seed", "model_id": "run_id",
                   "config_id": "config_id", "alpha": "alpha", "training_gamma": "gamma", "model_phase": "model_phase"}
SUMMARY_FIELDS = ("undiscounted_return", "discounted_return_ref", "final_mean_health", "final_health_A",
                  "final_health_B", "final_storage", "mean_daily_stress", "essential_shortfall_volume",
                  "essential_shortfall_days", "emergency_days", "optional_urban_shortfall_volume",
                  "farm_irrigation_shortfall_volume", "avoidable_essential_shortfall_volume", "total_spill",
                  "unseen_state_decisions", "unseen_state_rate", "untried_action_rate")
SUMMARY_RL_ONLY = {"unseen_state_decisions", "unseen_state_rate", "untried_action_rate"}
SUMMARY_INT_FIELDS = ("essential_shortfall_days", "emergency_days", "unseen_state_decisions")

# Logical replay field -> source column or documented derivation (protocol §4.12, §6.2-6.3; the same table as
# outputs/phase6b/preflight/field_mapping.json). timepoint: when within the day the value applies (protocol §7.3).
FIELD_MAPPING: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("scenario", "identity", "source", "scenario", "all", "episode"),
    ("evaluation_seed", "identity", "source", "seed", "all", "episode"),
    ("policy_name", "identity", "source", "policy", "all", "episode"),
    ("policy_kind", "identity", "source", "policy_kind", "all", "episode"),
    ("policy_id", "identity", "derived", "algorithm for RL ('qlearning'/'sarsa'); the policy name for baselines", "all",
     "episode"),
    ("algorithm", "identity", "source", "algorithm", "rl (null for baselines)", "episode"),
    ("training_seed", "identity", "source", "training_seed", "rl (null for baselines)", "episode"),
    ("model_id", "identity", "source", "run_id", "rl (null for baselines)", "episode"),
    ("config_id", "identity", "source", "config_id", "rl (null for baselines)", "episode"),
    ("alpha", "identity", "source", "alpha", "rl (null for baselines)", "episode"),
    ("training_gamma", "identity", "source", "gamma", "rl (null for baselines)", "episode"),
    ("model_phase", "identity", "source", "model_phase", "rl (null for baselines)", "episode"),
    ("day", "environment", "source", "day", "all", "index 0-29; displayed as day + 1 (1-30)"),
    ("weather", "environment", "source", "weather", "all", "today (pre-generated)"),
    ("inflow", "environment", "source", "inflow", "all", "arrives at the start of the day"),
    ("rain", "environment", "derived", "configs/default.json weather.rain[weather] (fixed per weather; not stored in the trace)",
     "all", "today"),
    ("evaporation", "environment", "derived",
     "configs/default.json weather.evaporation[weather] (fixed per weather; not stored in the trace)", "all", "today"),
    ("storage_before_inflow", "environment", "source", "storage_before_inflow", "all", "start of day, before inflow"),
    ("available", "environment", "source", "available", "all",
     "start of day: min(capacity, storage + inflow), before allocation"),
    ("spill", "environment", "source", "spill", "all", "start of day: inflow above capacity"),
    ("storage_after", "environment", "source", "storage_after", "all", "end of day, after allocation"),
    *[(f"{n}_{x}", "town", "source", f"{n}_{x}", "all", "today")
      for x in "AB" for n in ("town_demand", "essential_demand", "optional_demand")],
    *[(f"essential_served_{x}", "town", "source", f"essential_alloc_{x}", "all", "today") for x in "AB"],
    *[(f"optional_served_{x}", "town", "source", f"optional_alloc_{x}", "all", "today") for x in "AB"],
    *[(f"essential_shortfall_{x}", "town", "derived", f"essential_demand_{x} - essential_alloc_{x}", "all", "today")
      for x in "AB"],
    *[(f"optional_shortfall_{x}", "town", "derived", f"optional_demand_{x} - optional_alloc_{x}", "all", "today")
      for x in "AB"],
    *[(f"town_allocation_{x}", "town", "derived", f"essential_alloc_{x} + optional_alloc_{x}", "all", "today")
      for x in "AB"],
    ("essential_unmet", "town", "source", "essential_unmet", "all", "today (A + B)"),
    ("optional_unmet", "town", "source", "optional_unmet", "all", "today (A + B)"),
    ("emergency_shortfall", "town", "source", "emergency_shortfall", "all", "today (1 = essential rationing)"),
    ("avoidable_essential_unmet", "town", "source", "avoidable_essential_unmet", "all",
     "today; max(0, policy - essential-only counterfactual)"),
    ("essential_unmet_counterfactual", "town", "source", "essential_unmet_counterfactual", "all",
     "today; the counterfactual's value on the same seed (diagnostic, not a policy)"),
    *[(f"farm_demand_{x}", "farm", "source", f"farm_demand_{x}", "all", "today (from start-of-day soil)") for x in "AB"],
    *[(f"irrigation_{x}", "farm", "source", f"irrigation_{x}", "all", "today") for x in "AB"],
    *[(f"irrigation_shortfall_{x}", "farm", "derived", f"farm_demand_{x} - irrigation_{x}", "all", "today")
      for x in "AB"],
    *[(f"soil_before_{x}", "farm", "source", f"soil_before_{x}", "all", "start of day") for x in "AB"],
    *[(f"soil_after_{x}", "farm", "source", f"soil_after_{x}", "all", "end of day") for x in "AB"],
    *[(f"health_before_{x}", "farm", "source", f"health_before_{x}", "all", "start of day") for x in "AB"],
    *[(f"health_after_{x}", "farm", "source", f"health_after_{x}", "all", "end of day") for x in "AB"],
    *[(f"stress_{x}", "farm", "source", f"stress_{x}", "all", "end of day (from soil after)") for x in "AB"],
    *[(f"overwet_{x}", "farm", "source", f"overwet_{x}", "all", "end of day (from soil after)") for x in "AB"],
    ("mean_health_after", "farm", "derived", "(health_after_A + health_after_B) / 2 (metrics.final_mean_health on day 30)",
     "all", "end of day"),
    ("state_index", "decision", "source", "state_index", "rl (null for baselines: not recorded)", "start of day"),
    ("state_bins", "decision", "derived",
     "mixed-radix decode of state_index, dims (3,3,3,2,2,3,4,2) in the order available water, soil A, soil B, "
     "health A, health B, weather, day phase, optional urban pressure (smartwater/state_encoding.py, SPEC §6.2)",
     "rl (null for baselines)", "start of day"),
    ("action_id", "decision", "source", "action_id", "all", "chosen at the start of the day"),
    ("release_index", "decision", "derived", "action_id // 5", "all", "today"),
    ("profile_index", "decision", "derived", "action_id % 5", "all", "today"),
    ("release_fraction", "decision", "source", "release_fraction", "all", "today"),
    ("profile", "decision", "source", "profile", "all", "today"),
    ("weights", "decision", "derived", "configs/default.json actions.profiles[profile_index].weights (A, B, farm A, farm B)",
     "all", "today"),
    ("discretionary_budget", "decision", "source", "discretionary_budget", "all", "today"),
    ("discretionary_allocated", "decision", "source", "discretionary_allocated", "all", "today"),
    ("total_allocated", "decision", "source", "total_allocated", "all", "today"),
    ("state_seen_in_training", "decision", "source", "state_seen_in_training", "rl (null for baselines)", "start of day"),
    ("action_tried_in_training", "decision", "source", "action_tried_in_training", "rl (null for baselines)", "today"),
    *[(n, "reward", "source", n, "all", "today") for n in
      ("r_essential", "r_urban", "r_stress", "r_release", "r_spill", "r_terminal", "reward")],
    ("cumulative_undiscounted", "reward", "derived",
     "U_t = sum(reward_0 .. reward_t), Python built-in sum as in metrics.summarize_episode", "all",
     "through the end of day t"),
    ("cumulative_discounted", "reward", "derived",
     "G_t = sum(0.97**i * reward_i for i = 0 .. t), gamma_ref, Python built-in sum as in metrics.summarize_episode", "all",
     "through the end of day t"),
    ("done", "reward", "source", "done", "all", "1 on day index 29 only"),
)
DAILY_FIELDS = tuple(f for f, g, *_ in FIELD_MAPPING if g != "identity")
SOURCE_OF = {f: s for f, _, k, s, _, _ in FIELD_MAPPING if k == "source"}
DERIVED_DAILY = tuple(f for f, g, k, *_ in FIELD_MAPPING if k == "derived" and g != "identity")
STATE_FEATURES = ("available water", "soil A", "soil B", "health A", "health B", "weather", "day phase",
                  "optional urban pressure (A + B)")


class InputError(ValueError):
    """A source file is missing, malformed or inconsistent with the approved selection."""


# ----------------------------------------------------------------------------- small helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(path: Path) -> str:
    """SHA-256 after CRLF -> LF, as Phase 5 recorded source files."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_hash(root: Path) -> str:
    """The project source hash, computed exactly as ``smartwater.evaluate.source_hash``."""
    digest = hashlib.sha256()
    for path in sorted(list((root / "smartwater").glob("*.py")) + list((root / "configs").glob("*.json"))):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def config_hash(raw: dict[str, Any]) -> str:
    """As ``smartwater.train.config_hash``: SHA-256 of the sorted JSON of configs/default.json, first 16 hex digits."""
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def same_number(a: Any, b: Any) -> bool:
    """Exact equality that also distinguishes -0.0 from 0.0 and int from float."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return repr(a) == repr(b)
    return a == b


def parse_cell(column: str, text: str, rl: bool) -> Any:
    """Parse one trace cell. Blank is allowed only for RL-only columns of baseline rows (returned as None)."""
    if text == "":
        if column in RL_ONLY and not rl:
            return None
        raise InputError(f"missing value in column {column!r}")
    if column in RL_ONLY and not rl:
        raise InputError(f"baseline row has a value in RL-only column {column!r}")
    if column in STR_COLUMNS:
        return text
    try:
        value = int(text) if column in INT_COLUMNS else float(text)
    except ValueError as exc:
        raise InputError(f"invalid number {text!r} in column {column!r}") from exc
    if isinstance(value, float) and not math.isfinite(value):
        raise InputError(f"non-finite value {text!r} in column {column!r}")
    return value


def parse_summary(column: str, text: str, rl: bool) -> Any:
    if text == "":
        if column in SUMMARY_RL_ONLY and not rl:
            return None
        raise InputError(f"missing episode summary value {column!r}")
    value = int(text) if column in ("essential_shortfall_days", "emergency_days", "unseen_state_decisions") else float(text)
    if isinstance(value, float) and not math.isfinite(value):
        raise InputError(f"non-finite episode summary value {column!r}")
    return value


def bin_index(value: float, thresholds: Sequence[float], decimals: int = 9) -> int:
    """As smartwater.state_encoding.bin_index: thresholds reached after rounding to 9 decimals."""
    v = round(float(value), decimals)
    return sum(1 for t in thresholds if v >= t)


def state_dims(cfg: dict[str, Any]) -> tuple[int, ...]:
    b = cfg["state_bins"]
    return (len(b["reservoir"]) + 1, len(b["soil"]) + 1, len(b["soil"]) + 1, len(b["health"]) + 1,
            len(b["health"]) + 1, len(cfg["weather"]["states"]), len(b["day_phase_starts"]),
            len(b["urban_optional_pressure"]) + 1)


def decode_state(cfg: dict[str, Any], index: int) -> list[int]:
    """Mixed-radix decode (as smartwater.state_encoding.decode_state)."""
    dims = state_dims(cfg)
    if not 0 <= index < math.prod(dims):
        raise InputError(f"state index {index} out of range")
    values = []
    for size in reversed(dims):
        index, value = divmod(index, size)
        values.append(value)
    return list(reversed(values))


def observed_bins(cfg: dict[str, Any], row: dict[str, Any]) -> list[int]:
    """Bins of the start-of-day observation recorded in the same trace row (for checking the decode only)."""
    b, d = cfg["state_bins"], cfg["numerics"]["rounding_decimals"]
    return [bin_index(row["available"], b["reservoir"], d), bin_index(row["soil_before_A"], b["soil"], d),
            bin_index(row["soil_before_B"], b["soil"], d), bin_index(row["health_before_A"], b["health"], d),
            bin_index(row["health_before_B"], b["health"], d), cfg["weather"]["states"].index(row["weather"]),
            bin_index(row["day"], b["day_phase_starts"][1:], d),
            bin_index(row["optional_demand_A"] + row["optional_demand_B"], b["urban_optional_pressure"], d)]


# ----------------------------------------------------------------------------- reading the sources


def load_json(root: Path, rel: str) -> Any:
    path = root / rel
    if not path.is_file():
        raise InputError(f"missing source file {rel}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(root: Path, rel: str) -> list[dict[str, str]]:
    path = root / rel
    if not path.is_file():
        raise InputError(f"missing source file {rel}")
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_selected_rows(root: Path) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    """All daily rows of the approved selection, parsed, keyed by (scenario, policy name, seed)."""
    selected: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    header_ref: list[str] | None = None
    for sc in SCENARIOS:
        path = root / DAILY[sc]
        if not path.is_file():
            raise InputError(f"missing source file {DAILY[sc]}")
        with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            if header_ref is None:
                header_ref = header
            elif header != header_ref:
                raise InputError(f"{DAILY[sc]} has a different schema")
            missing = sorted(set(SOURCE_OF.values()) - set(header))
            if missing:
                raise InputError(f"{DAILY[sc]} lacks required columns {missing}")
            for raw in reader:
                if raw["policy_kind"] not in ("rl", "baseline") or int(raw["seed"]) not in EVAL_SEEDS:
                    continue
                if raw["scenario"] != sc:
                    raise InputError(f"{DAILY[sc]} holds a row of scenario {raw['scenario']!r}")
                rl = raw["policy_kind"] == "rl"
                row = {c: parse_cell(c, raw[c], rl) for c in header}
                selected.setdefault((sc, row["policy"], row["seed"]), []).append(row)
    return selected


# ----------------------------------------------------------------------------- building the dataset


def expected_policies(frozen: dict[str, Any]) -> list[tuple[str, str, int | None, dict[str, Any] | None]]:
    """(policy_id, policy_name, training_seed, frozen model entry) in the fixed export order."""
    models = {m["run_id"]: m for m in frozen["models"]}
    out = []
    for alg in ALGORITHMS:
        for ts in TRAINING_SEEDS:
            match = [m for m in models.values() if m["algorithm"] == alg and m["training_seed"] == ts]
            if len(match) != 1:
                raise InputError(f"frozen_models.json has {len(match)} models for {alg} seed {ts}")
            m = match[0]
            if (m["alpha"], m["gamma"]) != (FINAL_CONFIG[alg]["alpha"], FINAL_CONFIG[alg]["gamma"]):
                raise InputError(f"frozen model {m['run_id']} is not the approved configuration")
            out.append((alg, m["run_id"], ts, m))
    out += [(b, b, None, None) for b in BASELINES]
    return out


def build_episode(cfg: dict[str, Any], key: tuple[str, str, int], rows: list[dict[str, Any]], policy_id: str,
                  model: dict[str, Any] | None, summary_row: dict[str, str]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda r: r["day"])
    if [r["day"] for r in rows] != list(range(DAYS)):
        raise InputError(f"episode {key} does not have days 0-{DAYS - 1} exactly once")
    first = rows[0]
    rl = first["policy_kind"] == "rl"
    identity = {f: first[s] for f, s in IDENTITY_SOURCE.items()}
    for r in rows:  # identity must be constant over the episode
        if any(not same_number(r[s], identity[f]) for f, s in IDENTITY_SOURCE.items()):
            raise InputError(f"episode {key} changes identity within the episode")
    if rl and (identity["model_id"] != model["run_id"] or identity["algorithm"] != policy_id
               or identity["training_seed"] != model["training_seed"] or identity["alpha"] != model["alpha"]
               or identity["training_gamma"] != model["gamma"] or identity["config_id"] != model["config_id"]
               or identity["model_phase"] != model["model_phase"]):
        raise InputError(f"episode {key} does not match frozen_models.json")
    weather_cfg, profiles = cfg["weather"], cfg["actions"]["profiles"]
    gamma_ref = cfg["evaluation"]["reference_gamma"]
    cols: dict[str, list[Any]] = {f: [] for f in DAILY_FIELDS}
    rewards = [r["reward"] for r in rows]
    for t, r in enumerate(rows):
        for f, s in SOURCE_OF.items():
            if f in cols:
                cols[f].append(r[s])
        aid = r["action_id"]
        if not 0 <= aid < len(cfg["actions"]["release_fractions"]) * len(profiles):
            raise InputError(f"episode {key} day {t}: action id {aid} out of range")
        derived = {
            "rain": weather_cfg["rain"][r["weather"]], "evaporation": weather_cfg["evaporation"][r["weather"]],
            "essential_shortfall_A": r["essential_demand_A"] - r["essential_alloc_A"],
            "essential_shortfall_B": r["essential_demand_B"] - r["essential_alloc_B"],
            "optional_shortfall_A": r["optional_demand_A"] - r["optional_alloc_A"],
            "optional_shortfall_B": r["optional_demand_B"] - r["optional_alloc_B"],
            "town_allocation_A": r["essential_alloc_A"] + r["optional_alloc_A"],
            "town_allocation_B": r["essential_alloc_B"] + r["optional_alloc_B"],
            "irrigation_shortfall_A": r["farm_demand_A"] - r["irrigation_A"],
            "irrigation_shortfall_B": r["farm_demand_B"] - r["irrigation_B"],
            "mean_health_after": (r["health_after_A"] + r["health_after_B"]) / 2,
            "state_bins": decode_state(cfg, r["state_index"]) if rl else None,
            "release_index": aid // len(profiles), "profile_index": aid % len(profiles),
            "weights": list(profiles[aid % len(profiles)]["weights"]),
            # as metrics.summarize_episode: Python's built-in sum (compensated summation since Python 3.12)
            "cumulative_undiscounted": sum(rewards[: t + 1]),
            "cumulative_discounted": sum(gamma_ref ** i * rewards[i] for i in range(t + 1)),
        }
        for f in DERIVED_DAILY:
            cols[f].append(derived[f])
    summary = {c: parse_summary(c, summary_row[c], rl) for c in SUMMARY_FIELDS}
    ep = {"key": f"{key[0]}|{policy_id}|{identity['training_seed'] if rl else '-'}|{key[2]}",
          "scenario": key[0], "evaluation_seed": key[2], "policy_id": policy_id, **{
              f: identity[f] for f in IDENTITY_SOURCE if f not in ("scenario", "evaluation_seed")},
          "summary": summary, "daily": [cols[f] for f in DAILY_FIELDS]}
    return ep


def research_results(root: Path, frozen: dict[str, Any]) -> dict[str, Any]:
    """Aggregated Phase 5 results over all 200 test seeds (values copied from the stored tables)."""
    alg = read_csv(root, SUMMARY_FILES["algorithm_summary"])
    bas = read_csv(root, SUMMARY_FILES["baselines_summary"])
    paired = read_csv(root, SUMMARY_FILES["paired_comparisons"])
    cov = read_csv(root, SUMMARY_FILES["coverage"])
    f = float
    table = []
    for sc in SCENARIOS:
        for metric in RESEARCH_METRICS:
            rows = []
            for a in ALGORITHMS:
                hit = [r for r in alg if r["algorithm"] == a and r["scenario"] == sc and r["metric"] == metric]
                if len(hit) != 1:
                    raise InputError(f"algorithm_summary: {len(hit)} rows for {a} {sc} {metric}")
                r = hit[0]
                rows.append({"policy_id": a, "label": ALGORITHM_LABELS[a], "kind": "rl", "direction": r["direction"],
                             "mean": f(r["mean"]), "se": f(r["se_env"]), "ci95_low": f(r["ci95_low_env"]),
                             "ci95_high": f(r["ci95_high_env"]), "n_env": int(r["n_env"]),
                             "n_training": int(r["n_training"]), "sd_training": f(r["sd_training"]),
                             "interval": "95 % CI over the 200 test seeds of the five-model mean (environment SE; "
                                         "conditional on the five trained models)"})
            for b in BASELINES:
                hit = [r for r in bas if r["policy"] == b and r["scenario"] == sc and r["metric"] == metric]
                if len(hit) != 1:
                    raise InputError(f"baselines_summary: {len(hit)} rows for {b} {sc} {metric}")
                r = hit[0]
                rows.append({"policy_id": b, "label": b, "kind": "baseline", "direction": r["direction"],
                             "mean": f(r["mean"]), "se": f(r["se"]), "ci95_low": f(r["ci95_low"]),
                             "ci95_high": f(r["ci95_high"]), "n_env": int(r["n_episodes"]), "n_training": None,
                             "sd_training": None, "interval": "95 % CI over the 200 test seeds"})
            # derived: rank among the eight policies by mean, 1 = best in the metric's stated direction;
            # tied means share a rank (1 + the number of policies with a strictly better mean)
            directions = {x["direction"] for x in rows}
            if len(directions) != 1 or not directions <= {"higher is better", "lower is better"}:
                raise InputError(f"inconsistent direction for {sc} {metric}: {directions}")
            higher = rows[0]["direction"] == "higher is better"
            for x in rows:
                x["rank"] = 1 + sum(1 for y in rows if (y["mean"] > x["mean"] if higher else y["mean"] < x["mean"]))
            table.append({"scenario": sc, "metric": metric, "direction": rows[0]["direction"], "rows": rows})
    comparisons = []
    for r in paired:
        if r["metric"] != "discounted_return_ref" or r["comparison"] != "algorithm_vs_baseline":
            continue
        comparisons.append({"scenario": r["scenario"], "left": r["left"], "right": r["right"], "D": f(r["D"]),
                            "SE": f(r["SE"]), "ci95_low": f(r["ci95_low"]), "ci95_high": f(r["ci95_high"]),
                            "bonferroni_low": f(r["bonferroni_low"]), "bonferroni_high": f(r["bonferroni_high"]),
                            "z_bonferroni": f(r["z_bonferroni"]), "favours": r["favours"],
                            "sd_training_D": f(r["sd_training_D"]), "n_pairs": int(r["n_pairs"])})
    if len(comparisons) != 48:
        raise InputError(f"paired_comparisons: {len(comparisons)} primary comparisons, expected 48")
    coverage = []
    for r in cov:
        if not r["training_seed"].isdigit():  # the per-algorithm "all five (mean)" rows: kept separately below
            continue
        row = {"algorithm": r["algorithm"], "training_seed": int(r["training_seed"]), "model_id": r["run_id"],
               "states_visited": int(r["training_states_visited"]),
               "share_states_visited": f(r["training_share_states_visited"]),
               "pairs_visited": int(r["training_state_action_pairs_visited"]),
               "share_pairs_visited": f(r["training_share_state_action_pairs_visited"])}
        for sc in SCENARIOS:
            row[f"{sc}_unseen_state_rate"] = f(r[f"{sc}_unseen_state_rate_mean"])
            row[f"{sc}_untried_action_rate"] = f(r[f"{sc}_untried_action_rate_mean"])
        coverage.append(row)
    if sorted(c["model_id"] for c in coverage) != sorted(m["run_id"] for m in frozen["models"]):
        raise InputError("coverage.csv does not list exactly the ten frozen models")
    coverage_mean = []
    for r in cov:
        if r["training_seed"].isdigit():
            continue
        row = {"algorithm": r["algorithm"], "label": r["training_seed"]}  # training columns are blank in these rows
        for sc in SCENARIOS:
            row[f"{sc}_unseen_state_rate"] = f(r[f"{sc}_unseen_state_rate_mean"])
            row[f"{sc}_untried_action_rate"] = f(r[f"{sc}_untried_action_rate_mean"])
        coverage_mean.append(row)
    if sorted(c["algorithm"] for c in coverage_mean) != sorted(ALGORITHMS):
        raise InputError("coverage.csv does not have one mean row per algorithm")
    return {"note": "Aggregated over all 200 test seeds (30000-30199) of Phase 5, not over the 10 replay seeds. RL rows "
                    "are the five-model mean per seed.", "n_test_seeds": 200, "metrics": list(RESEARCH_METRICS),
            "summary": table, "paired_primary": comparisons, "coverage": coverage, "coverage_mean": coverage_mean,
            "conclusions": list(CONCLUSIONS), "disclaimer": DISCLAIMER,
            "sources": {k: v for k, v in SUMMARY_FILES.items()}}


def build_dataset(root: Path = ROOT) -> dict[str, Any]:
    cfg = load_json(root, CONFIG)
    scen = load_json(root, SCENARIO_CONFIG)
    frozen = load_json(root, FROZEN)
    if config_hash(cfg) != EXPECTED["config_hash"] or frozen["config_hash"] != EXPECTED["config_hash"]:
        raise InputError("configuration hash differs from the approved b5d69a7a56654f39")
    if cfg["evaluation"]["reference_gamma"] != 0.97:
        raise InputError("reference gamma is not 0.97")
    selected = read_selected_rows(root)
    summaries = {(r["scenario"], r["policy"], int(r["seed"])): r for r in read_csv(root, EPISODES)
                 if r["policy_kind"] in ("rl", "baseline") and int(r["seed"]) in EVAL_SEEDS}
    episodes = []
    policies = expected_policies(frozen)
    for sc in SCENARIOS:
        for pid, name, _ts, model in policies:
            for seed in EVAL_SEEDS:
                key = (sc, name, seed)
                if key not in selected or key not in summaries:
                    raise InputError(f"approved episode {key} missing from the Phase 5 outputs")
                episodes.append(build_episode(cfg, key, selected.pop(key), pid, model, summaries[key]))
    if selected:
        raise InputError(f"unexpected extra episodes in the selection: {sorted(selected)[:5]}")
    policy_list = [{"id": a, "label": ALGORITHM_LABELS[a], "kind": "rl", "alpha": FINAL_CONFIG[a]["alpha"],
                    "training_gamma": FINAL_CONFIG[a]["gamma"], "training_seeds": list(TRAINING_SEEDS),
                    "model_ids": {str(ts): name for pid, name, ts, _ in policies if pid == a}}
                   for a in ALGORITHMS]
    policy_list += [{"id": b, "label": b, "kind": "baseline", "description": BASELINE_DESCRIPTIONS[b]} for b in BASELINES]
    constants = {
        "capacity": cfg["reservoir"]["capacity"], "initial_storage": cfg["reservoir"]["initial_storage"],
        "episode_days": cfg["episode_days"], "gamma_ref": cfg["evaluation"]["reference_gamma"],
        "essential_demand": cfg["towns"]["essential"], "irrigation_to_moisture": cfg["farms"]["irrigation_to_moisture"],
        "farm_demand_cap": cfg["farms"]["farm_demand_cap"], "soil_target": cfg["farms"]["soil_target"],
        "soil_stress_threshold": cfg["farms"]["soil_stress_threshold"],
        "overwet_threshold": cfg["farms"]["overwet_threshold"], "health_bin_threshold": cfg["state_bins"]["health"][0],
        "release_fractions": cfg["actions"]["release_fractions"], "profiles": cfg["actions"]["profiles"],
        "weather": {k: cfg["weather"][k] for k in ("states", "rain", "evaporation")},
        "state_bins": cfg["state_bins"], "state_dims": list(state_dims(cfg)), "state_feature_order": list(STATE_FEATURES),
        "reward": cfg["reward"], "display_tolerance": DISPLAY_TOLERANCE,
    }
    return {
        "schema_version": SCHEMA_VERSION, "phase": PHASE,
        "description": "Recorded Phase 5 evaluation episodes for replay. No live training, simulation or evaluation.",
        "scenarios": [{"id": sc, "description": scen[sc]["description"]} for sc in SCENARIOS],
        "evaluation_seeds": list(EVAL_SEEDS), "evaluation_seed_rule": SEED_RULE,
        "training_seeds": list(TRAINING_SEEDS), "policies": policy_list, "constants": constants,
        "field_mapping": [{"field": f, "group": g, "kind": k, "source_or_formula": s, "applies_to": a, "timepoint": t}
                          for f, g, k, s, a, t in FIELD_MAPPING],
        "daily_fields": list(DAILY_FIELDS), "summary_fields": list(SUMMARY_FIELDS),
        "counts": {"episodes": len(episodes), "daily_records": len(episodes) * DAYS},
        "episodes": episodes, "research": research_results(root, frozen),
    }


def dataset_json(data: dict[str, Any]) -> str:
    """Deterministic JSON text: fixed key order as built, ASCII only, no NaN or Infinity."""
    return json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def script_safe(text: str) -> str:
    """JSON text that can sit inside a <script type="application/json"> element: '<', '>' and '&' occur only inside
    JSON strings, where the \\u escapes are equivalent."""
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


# ----------------------------------------------------------------------------- verification (independent second pass)


def verify_dataset(data: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Check every exported episode and value against the sources. Raises InputError on the first failure."""
    cfg = load_json(root, CONFIG)
    frozen = load_json(root, FROZEN)
    models = {m["run_id"]: m for m in frozen["models"]}
    eps = data["episodes"]
    fields = data["daily_fields"]
    idx = {f: i for i, f in enumerate(fields)}
    results: dict[str, Any] = {}

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise InputError(msg)

    need(len(eps) == 640, f"{len(eps)} episodes, expected 640")
    need(sum(len(e["daily"][0]) for e in eps) == 19200, "daily records are not 19,200")
    need(all(len(col) == DAYS for e in eps for col in e["daily"]), "an episode field does not have 30 values")
    need(all(e["daily"][idx["day"]] == list(range(DAYS)) for e in eps), "day indices are not 0-29 in order")
    keys = [(e["scenario"], e["policy_name"], e["evaluation_seed"]) for e in eps]
    need(len(set(keys)) == 640 and len({e["key"] for e in eps}) == 640, "duplicate episodes")
    need({e["evaluation_seed"] for e in eps} == set(EVAL_SEEDS), "evaluation seeds differ from the approved list")
    need({e["scenario"] for e in eps} == set(SCENARIOS), "a scenario is missing")
    expected_names = set(models) | set(BASELINES)
    need({e["policy_name"] for e in eps} == expected_names, "policies differ from the ten models and six baselines")
    for sc in SCENARIOS:
        for name in expected_names:
            seeds = sorted(e["evaluation_seed"] for e in eps if e["scenario"] == sc and e["policy_name"] == name)
            need(seeds == list(EVAL_SEEDS), f"{sc} {name}: seeds {seeds}")
    for e in eps:
        need(e["policy_kind"] in ("rl", "baseline"), f"episode {e['key']!r}: policy kind {e['policy_kind']!r}")
        if e["policy_kind"] == "rl":
            need(e["model_id"] in models, f"episode {e['key']!r}: model {e['model_id']!r} is not a frozen model")
            m = models[e["model_id"]]
            need((e["algorithm"], e["training_seed"], e["alpha"], e["training_gamma"], e["config_id"], e["model_phase"])
                 == (m["algorithm"], m["training_seed"], m["alpha"], m["gamma"], m["config_id"], m["model_phase"])
                 and e["policy_id"] == m["algorithm"] and e["policy_name"] == m["run_id"], f"model identity of {e['key']}")
            # M5: the key used by the interface (app.js epKey) must equal the frozen model's identity
            expected_key = f"{e['scenario']}|{m['algorithm']}|{m['training_seed']}|{e['evaluation_seed']}"
        else:
            need(all(e[k] is None for k in ("algorithm", "training_seed", "model_id", "config_id", "alpha",
                                            "training_gamma", "model_phase")) and e["policy_id"] == e["policy_name"]
                 and e["policy_name"] in BASELINES, f"baseline {e['key']} has RL identity fields")
            expected_key = f"{e['scenario']}|{e['policy_name']}|-|{e['evaluation_seed']}"
        need(e["key"] == expected_key, f"episode key {e['key']!r} does not match its identity {expected_key!r}")
    results["selection"] = {"episodes": 640, "daily_records": 19200, "scenarios": list(SCENARIOS),
                            "policies": sorted(expected_names), "evaluation_seeds": list(EVAL_SEEDS),
                            "model_identity_matches_frozen_models": True,
                            "episode_keys_match_identity": len(eps), "episode_keys_unique": True,
                            "key_format": "scenario|policy_id|training_seed or '-'|evaluation_seed (app.js epKey)"}

    # second, independent read of the sources: every exported source value must be identical
    selected = read_selected_rows(root)
    need(len(selected) == 640, "source selection is not 640 episodes")
    compared = 0
    by_key = {(e["scenario"], e["policy_name"], e["evaluation_seed"]): e for e in eps}
    for key, rows in selected.items():
        e = by_key[key]
        rows = sorted(rows, key=lambda r: r["day"])
        for f, s in SOURCE_OF.items():
            if f in idx:
                col = e["daily"][idx[f]]
                for t in range(DAYS):
                    need(same_number(col[t], rows[t][s]), f"{e['key']} day {t}: {f} differs from source {s}")
                    compared += 1
            else:
                need(same_number(e[f], rows[0][s]), f"{e['key']}: identity {f} differs from source {s}")
                compared += 1
    results["source_equality"] = {"values_compared": compared, "mismatches": 0, "comparison": "exact (repr of floats)"}

    # derived fields recomputed with independent code
    prof = cfg["actions"]["profiles"]
    fr = cfg["actions"]["release_fractions"]
    gref = cfg["evaluation"]["reference_gamma"]
    max_comp = 0.0
    decode_checked = 0
    for e in eps:
        c = {f: e["daily"][idx[f]] for f in fields}
        rl = e["policy_kind"] == "rl"
        for t in range(DAYS):
            w = c["weather"][t]
            need(c["rain"][t] == cfg["weather"]["rain"][w] and c["evaporation"][t] == cfg["weather"]["evaporation"][w],
                 f"{e['key']} day {t}: rain/evaporation lookup")
            for x in "AB":
                need(same_number(c[f"essential_shortfall_{x}"][t], c[f"essential_demand_{x}"][t] - c[f"essential_served_{x}"][t])
                     and same_number(c[f"optional_shortfall_{x}"][t], c[f"optional_demand_{x}"][t] - c[f"optional_served_{x}"][t])
                     and same_number(c[f"town_allocation_{x}"][t], c[f"essential_served_{x}"][t] + c[f"optional_served_{x}"][t])
                     and same_number(c[f"irrigation_shortfall_{x}"][t], c[f"farm_demand_{x}"][t] - c[f"irrigation_{x}"][t]),
                     f"{e['key']} day {t}: derived town/farm field {x}")
            need(same_number(c["mean_health_after"][t], (c["health_after_A"][t] + c["health_after_B"][t]) / 2),
                 f"{e['key']} day {t}: mean health")
            a = c["action_id"][t]
            need(c["release_index"][t] == a // 5 and c["profile_index"][t] == a % 5
                 and fr[a // 5] == c["release_fraction"][t] and prof[a % 5]["name"] == c["profile"][t]
                 and c["weights"][t] == prof[a % 5]["weights"], f"{e['key']} day {t}: action decoding")
            if rl:
                obs = {"available": c["available"][t], "soil_before_A": c["soil_before_A"][t],
                       "soil_before_B": c["soil_before_B"][t], "health_before_A": c["health_before_A"][t],
                       "health_before_B": c["health_before_B"][t], "weather": w, "day": t,
                       "optional_demand_A": c["optional_demand_A"][t], "optional_demand_B": c["optional_demand_B"][t]}
                need(c["state_bins"][t] == decode_state(cfg, c["state_index"][t]) == observed_bins(cfg, obs),
                     f"{e['key']} day {t}: state decode inconsistent with the recorded observation")
                decode_checked += 1
            else:
                need(c["state_index"][t] is None and c["state_bins"][t] is None and c["state_seen_in_training"][t] is None
                     and c["action_tried_in_training"][t] is None, f"{e['key']} day {t}: baseline has RL-only fields")
            rw = c["reward"][: t + 1]
            need(same_number(c["cumulative_undiscounted"][t], sum(rw))
                 and same_number(c["cumulative_discounted"][t], sum(gref ** i * r for i, r in enumerate(rw))),
                 f"{e['key']} day {t}: cumulative return")
            comp = sum(c[k][t] for k in ("r_essential", "r_urban", "r_stress", "r_release", "r_spill", "r_terminal"))
            max_comp = max(max_comp, abs(comp - c["reward"][t]))
            need(c["done"][t] == (1 if t == DAYS - 1 else 0), f"{e['key']} day {t}: done flag")
            need(t == DAYS - 1 or c["r_terminal"][t] == 0.0, f"{e['key']} day {t}: terminal reward before the last day")
    need(max_comp <= RECONCILE_TOLERANCE, f"reward components differ from the daily reward by {max_comp}")
    results["derived_fields"] = {"fields": list(DERIVED_DAILY), "all_match_documented_formulas": True,
                                 "state_decodes_checked_against_recorded_observation": decode_checked,
                                 "reward_component_sum_max_abs_diff": max_comp,
                                 "terminal_reward_only_on_day_30": True}

    # episode summaries (M3): direct comparison with a second, independent read of episodes.csv, then recomputation of
    # every applicable field from the daily records (metrics.summarize_episode definitions, same operation order)
    results["episode_summaries_direct"] = compare_summaries_to_source(data, root)
    results["episode_summaries"] = reconcile_summaries(data, cfg)

    # common random numbers: exogenous series identical for every policy on the same scenario and seed
    exo = ("weather", "inflow", "town_demand_A", "town_demand_B", "essential_demand_A", "essential_demand_B",
           "optional_demand_A", "optional_demand_B")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for e in eps:
        groups.setdefault((e["scenario"], e["evaluation_seed"]), []).append(e)
    for k, group in groups.items():
        ref = group[0]
        for e in group[1:]:
            need(all(e["daily"][idx[f]] == ref["daily"][idx[f]] for f in exo), f"exogenous series differ within {k}")
        need(all(e["daily"][idx["storage_before_inflow"]][0] == cfg["reservoir"]["initial_storage"] for e in group),
             f"initial storage differs within {k}")
    results["exogenous_identity"] = {"groups": len(groups), "fields": list(exo), "identical_across_16_policies": True}

    # research results (M4): every exported value and rank against the Phase 5 tables, with a separate mapping
    results["research"] = verify_research(data, root)

    text = dataset_json(data)
    need("NaN" not in text and "Infinity" not in text, "NaN or Infinity in the JSON")
    need(json.loads(text) == data, "JSON round trip changed the data")
    results["json"] = {"valid": True, "nan_or_infinity": False, "round_trip_equal": True}
    return results


# ----------------------------------------------------------------------------- M3: episode summaries


def read_episode_summaries(root: Path) -> dict[tuple[str, str, int], dict[str, str]]:
    """Independent read of episodes.csv (csv.reader, not the build's DictReader) for the approved selection, keyed by
    (scenario, policy name, evaluation seed). A duplicate row within the selection is refused."""
    path = Path(root) / EPISODES
    if not path.is_file():
        raise InputError(f"missing source file {EPISODES}")
    out: dict[tuple[str, str, int], dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        pos = {c: i for i, c in enumerate(header)}
        missing = [c for c in ("scenario", "policy", "seed", "policy_kind", *SUMMARY_FIELDS) if c not in pos]
        if missing:
            raise InputError(f"{EPISODES} lacks columns {missing}")
        for row in reader:
            if row[pos["policy_kind"]] not in ("rl", "baseline") or int(row[pos["seed"]]) not in EVAL_SEEDS:
                continue
            key = (row[pos["scenario"]], row[pos["policy"]], int(row[pos["seed"]]))
            if key in out:
                raise InputError(f"{EPISODES}: duplicate episode {key}")
            out[key] = {c: row[pos[c]] for c in ("policy_kind", *SUMMARY_FIELDS)}
    return out


def _summary_source_value(field: str, text: str) -> Any:
    if text == "":
        return None
    value = int(text) if field in SUMMARY_INT_FIELDS else float(text)
    if isinstance(value, float) and not math.isfinite(value):
        raise InputError(f"non-finite value in episodes.csv field {field}")
    return value


def compare_summaries_to_source(data: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """M3: all 17 summary fields of every exported episode equal episodes.csv exactly (type, repr, sign of zero); the
    three RL-only fields are null for baselines in both, never 0. One-to-one match of the episodes."""
    src = read_episode_summaries(root)
    eps = data["episodes"]
    keys = [(e["scenario"], e["policy_name"], e["evaluation_seed"]) for e in eps]
    if len(set(keys)) != len(keys):
        raise InputError("duplicate episodes in the export")
    if set(keys) != set(src):
        raise InputError(f"episodes.csv selection differs from the export: missing in the export "
                         f"{sorted(set(src) - set(keys))[:3]}, not in episodes.csv {sorted(set(keys) - set(src))[:3]}")
    applicable = na = 0
    for e, key in zip(eps, keys):
        row, rl = src[key], e["policy_kind"] == "rl"
        if row["policy_kind"] != e["policy_kind"]:
            raise InputError(f"{e['key']}: policy kind differs from episodes.csv")
        if list(e["summary"]) != list(SUMMARY_FIELDS):
            raise InputError(f"{e['key']}: summary fields {list(e['summary'])} differ from the 17 approved fields")
        for f in SUMMARY_FIELDS:
            exported, source = e["summary"][f], _summary_source_value(f, row[f])
            if f in SUMMARY_RL_ONLY and not rl:
                if exported is not None or source is not None:
                    raise InputError(f"{e['key']}: summary field {f} must be null (N/A) for a baseline; exported "
                                     f"{exported!r}, episodes.csv {row[f]!r}")
                na += 1
                continue
            if exported is None or source is None or not same_number(exported, source):
                raise InputError(f"{e['key']}: summary field {f} = {exported!r} differs from episodes.csv {row[f]!r}")
            applicable += 1
    n_rl = sum(e["policy_kind"] == "rl" for e in eps)
    if applicable != 17 * n_rl + 14 * (len(eps) - n_rl) or na != 3 * (len(eps) - n_rl):
        raise InputError(f"summary cell count: {applicable} applicable, {na} N/A")
    return {"episodes": len(eps), "cells": applicable + na, "applicable_values_compared": applicable,
            "null_na_values": na, "mismatches": 0, "source": EPISODES, "read": "csv.reader, independent of the build",
            "comparison": "exact: same type and repr of every float (sign of zero kept); integers exact; baseline "
                          "RL-only fields null in both export and source"}


def reconcile_summaries(data: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Recompute every applicable summary field from the exported daily records (metrics.summarize_episode, same
    operation order). Integer counts must match exactly; float sums within RECONCILE_TOLERANCE, bitwise reported."""
    fields = data["daily_fields"]
    idx = {f: i for i, f in enumerate(fields)}
    gref = cfg["evaluation"]["reference_gamma"]
    problems: list[str] = []
    not_bitwise: list[str] = []
    max_diff = 0.0
    counts = {"float_values": 0, "integer_counts": 0}
    for e in data["episodes"]:
        c = {f: e["daily"][idx[f]] for f in fields}
        s = e["summary"]
        rec = {
            "undiscounted_return": sum(c["reward"]),
            "discounted_return_ref": sum(gref ** t * r for t, r in enumerate(c["reward"])),
            "final_mean_health": (c["health_after_A"][-1] + c["health_after_B"][-1]) / 2,
            "final_health_A": c["health_after_A"][-1], "final_health_B": c["health_after_B"][-1],
            "final_storage": c["storage_after"][-1],
            "mean_daily_stress": sum((a + b) / 2 for a, b in zip(c["stress_A"], c["stress_B"])) / DAYS,
            "essential_shortfall_volume": sum(c["essential_unmet"]),
            "essential_shortfall_days": sum(1 for x in c["essential_unmet"] if x > SHORTFALL_DAY_THRESHOLD),
            "emergency_days": sum(c["emergency_shortfall"]),
            "optional_urban_shortfall_volume": sum([sum(c["optional_demand_A"]), sum(c["optional_demand_B"])])
            - sum([sum(c["optional_served_A"]), sum(c["optional_served_B"])]),
            "farm_irrigation_shortfall_volume": sum([sum(c["farm_demand_A"]), sum(c["farm_demand_B"])])
            - sum([sum(c["irrigation_A"]), sum(c["irrigation_B"])]),
            "avoidable_essential_shortfall_volume": sum(c["avoidable_essential_unmet"]),
            "total_spill": sum(c["spill"]),
        }
        if e["policy_kind"] == "rl":
            unseen = sum(1 for x in c["state_seen_in_training"] if x == 0)
            rec["unseen_state_decisions"] = unseen
            rec["unseen_state_rate"] = unseen / DAYS
            rec["untried_action_rate"] = sum(1 for x in c["action_tried_in_training"] if x == 0) / DAYS
        for k, v in rec.items():
            stored = s[k]
            if k in SUMMARY_INT_FIELDS:
                counts["integer_counts"] += 1
                if type(stored) is not int or v != stored:
                    problems.append(f"{e['key']}: summary field {k} recomputed {v!r} differs from stored {stored!r}")
                continue
            counts["float_values"] += 1
            diff = abs(float(v) - float(stored))
            max_diff = max(max_diff, diff)
            if diff > RECONCILE_TOLERANCE:
                problems.append(f"{e['key']}: summary field {k} recomputed {v!r} differs from stored {stored!r}")
            elif not same_number(float(v), float(stored)):
                not_bitwise.append(f"{e['key']}:{k}")
        if not (c["cumulative_undiscounted"][-1] == sum(c["reward"])
                and c["cumulative_discounted"][-1] == rec["discounted_return_ref"]):
            problems.append(f"{e['key']}: day-30 cumulative return differs from the episode return")
    if problems:
        raise InputError(f"episode summaries differ ({len(problems)}): {problems[:5]}")
    n_rl = sum(e["policy_kind"] == "rl" for e in data["episodes"])
    total = counts["float_values"] + counts["integer_counts"]
    if total != 14 * len(data["episodes"]) + 3 * n_rl:
        raise InputError(f"recomputed {total} summary values, expected {14 * len(data['episodes']) + 3 * n_rl}")
    return {"episodes": len(data["episodes"]), "values_reconciled": total, **counts,
            "metrics": list(SUMMARY_FIELDS), "rl_only_metrics": sorted(SUMMARY_RL_ONLY),
            "max_abs_diff": max_diff, "not_bitwise_identical": len(not_bitwise), "not_bitwise_examples": not_bitwise[:5],
            "tolerance": RECONCILE_TOLERANCE, "integer_counts_exact": True,
            "essential_shortfall_day_threshold": SHORTFALL_DAY_THRESHOLD,
            "definitions": {"essential_shortfall_days": "days with essential_unmet > 1e-6 (metrics._EPS)",
                            "unseen_state_decisions": "RL days with state_seen_in_training == 0"},
            "day_30_cumulative_equals_episode_returns": True}


# ----------------------------------------------------------------------------- M4: research results

# A check mapping written separately from research_results(): exported field -> (source column, parser).
_F, _I, _S = float, int, str
CHECK_RL_SUMMARY = {"direction": ("direction", _S), "mean": ("mean", _F), "se": ("se_env", _F),
                    "ci95_low": ("ci95_low_env", _F), "ci95_high": ("ci95_high_env", _F), "n_env": ("n_env", _I),
                    "n_training": ("n_training", _I), "sd_training": ("sd_training", _F)}
CHECK_BASELINE_SUMMARY = {"direction": ("direction", _S), "mean": ("mean", _F), "se": ("se", _F),
                          "ci95_low": ("ci95_low", _F), "ci95_high": ("ci95_high", _F), "n_env": ("n_episodes", _I)}
CHECK_BASELINE_NULL = ("n_training", "sd_training")
CHECK_PAIRED = {"D": ("D", _F), "SE": ("SE", _F), "ci95_low": ("ci95_low", _F), "ci95_high": ("ci95_high", _F),
                "bonferroni_low": ("bonferroni_low", _F), "bonferroni_high": ("bonferroni_high", _F),
                "z_bonferroni": ("z_bonferroni", _F), "favours": ("favours", _S),
                "sd_training_D": ("sd_training_D", _F), "n_pairs": ("n_pairs", _I)}
CHECK_COVERAGE = {"algorithm": ("algorithm", _S), "training_seed": ("training_seed", _I), "model_id": ("run_id", _S),
                  "states_visited": ("training_states_visited", _I),
                  "share_states_visited": ("training_share_states_visited", _F),
                  "pairs_visited": ("training_state_action_pairs_visited", _I),
                  "share_pairs_visited": ("training_share_state_action_pairs_visited", _F),
                  **{f"{sc}_{k}": (f"{sc}_{k}_mean", _F) for sc in SCENARIOS
                     for k in ("unseen_state_rate", "untried_action_rate")}}
CHECK_COVERAGE_MEAN = {"algorithm": ("algorithm", _S), "label": ("training_seed", _S),
                       **{f"{sc}_{k}": (f"{sc}_{k}_mean", _F) for sc in SCENARIOS
                          for k in ("unseen_state_rate", "untried_action_rate")}}


def _csv_rows(root: Path, rel: str) -> list[dict[str, str]]:
    path = Path(root) / rel
    if not path.is_file():
        raise InputError(f"missing source file {rel}")
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        return [dict(zip(header, row)) for row in reader]


def _unique(rows: list[dict[str, str]], key: Callable[[dict[str, str]], tuple], what: str) -> dict[tuple, dict[str, str]]:
    out: dict[tuple, dict[str, str]] = {}
    for r in rows:
        k = key(r)
        if k in out:
            raise InputError(f"{what}: duplicate source row {k}")
        out[k] = r
    return out


def _compare_fields(exported: dict[str, Any], source: dict[str, str], mapping: dict[str, tuple[str, Any]],
                    where: str) -> int:
    n = 0
    for field, (column, parse) in mapping.items():
        if field not in exported:
            raise InputError(f"{where}: field {field} missing in the export")
        text = source.get(column, "")
        if text == "":
            raise InputError(f"{where}: source column {column} is blank")
        value = parse(text)
        if isinstance(value, float) and not math.isfinite(value):
            raise InputError(f"{where}: source column {column} is not finite")
        if not same_number(exported[field], value):
            raise InputError(f"{where}: {field} = {exported[field]!r} differs from source {column} = {text!r}")
        n += 1
    return n


def _keyset(items: list[Any], what: str) -> set:
    if len(set(items)) != len(items):
        raise InputError(f"{what}: duplicate exported rows")
    return set(items)


def verify_research(data: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """M4: every exported research value equals the Phase 5 tables; full key coverage (no missing, duplicate or extra
    rows); ranks recomputed independently from the source means and directions. No statistic is recomputed."""
    res = data["research"]
    counts = {"rl_summary_values": 0, "baseline_summary_values": 0, "baseline_null_values": 0, "paired_values": 0,
              "coverage_values": 0, "coverage_mean_values": 0, "ranks": 0}
    if res.get("n_test_seeds") != 200 or list(res.get("metrics", [])) != list(RESEARCH_METRICS):
        raise InputError("research: n_test_seeds or metric list differs from the approved 200 seeds and 8 metrics")
    alg = _unique([r for r in _csv_rows(root, SUMMARY_FILES["algorithm_summary"])
                   if r["metric"] in RESEARCH_METRICS and r["algorithm"] in ALGORITHMS and r["scenario"] in SCENARIOS],
                  lambda r: (r["scenario"], r["metric"], r["algorithm"]), "algorithm_summary")
    bas = _unique([r for r in _csv_rows(root, SUMMARY_FILES["baselines_summary"])
                   if r["metric"] in RESEARCH_METRICS and r["policy"] in BASELINES and r["scenario"] in SCENARIOS],
                  lambda r: (r["scenario"], r["metric"], r["policy"]), "baselines_summary")
    if len(alg) != 64 or len(bas) != 192:
        raise InputError(f"research sources: {len(alg)} RL and {len(bas)} baseline summary rows, expected 64 and 192")
    blocks = res["summary"]
    block_keys = _keyset([(b["scenario"], b["metric"]) for b in blocks], "research summary blocks")
    if block_keys != {(sc, m) for sc in SCENARIOS for m in RESEARCH_METRICS}:
        raise InputError("research summary blocks: missing or extra (scenario, metric) blocks")
    policies = set(ALGORITHMS) | set(BASELINES)
    for b in blocks:
        where = f"research {b['scenario']} {b['metric']}"
        ids = _keyset([r["policy_id"] for r in b["rows"]], where)
        if ids != policies:
            raise InputError(f"{where}: policies {sorted(ids)} differ from the 8 approved policies")
        src_rows = {}
        for r in b["rows"]:
            pid = r["policy_id"]
            if pid in ALGORITHMS:
                s = alg[(b["scenario"], b["metric"], pid)]
                counts["rl_summary_values"] += _compare_fields(r, s, CHECK_RL_SUMMARY, f"{where} {pid}")
                if (r["kind"], r["label"]) != ("rl", ALGORITHM_LABELS[pid]):
                    raise InputError(f"{where} {pid}: kind or label")
            else:
                s = bas[(b["scenario"], b["metric"], pid)]
                counts["baseline_summary_values"] += _compare_fields(r, s, CHECK_BASELINE_SUMMARY, f"{where} {pid}")
                for f in CHECK_BASELINE_NULL:
                    if r.get(f, "missing") is not None:
                        raise InputError(f"{where} {pid}: {f} must be null for a baseline")
                    counts["baseline_null_values"] += 1
                if (r["kind"], r["label"]) != ("baseline", pid):
                    raise InputError(f"{where} {pid}: kind or label")
            if int(s["n_env" if pid in ALGORITHMS else "n_episodes"]) != 200:
                raise InputError(f"{where} {pid}: not 200 test seeds")
            src_rows[pid] = (float(s["mean"]), s["direction"])
        directions = {d for _, d in src_rows.values()}
        if len(directions) != 1 or b["direction"] not in directions:
            raise InputError(f"{where}: direction")
        higher = b["direction"] == "higher is better"
        if not higher and b["direction"] != "lower is better":
            raise InputError(f"{where}: unknown direction {b['direction']!r}")
        for r in b["rows"]:  # rank = 1 + number of policies with a strictly better source mean; ties share a rank
            m = src_rows[r["policy_id"]][0]
            rank = 1 + sum(1 for x, _ in src_rows.values() if (x > m if higher else x < m))
            if r["rank"] != rank:
                raise InputError(f"{where} {r['policy_id']}: rank {r['rank']} differs from the recomputed rank {rank}")
            counts["ranks"] += 1
    paired_src = _unique([r for r in _csv_rows(root, SUMMARY_FILES["paired_comparisons"])
                          if r["metric"] == "discounted_return_ref" and r["comparison"] == "algorithm_vs_baseline"],
                         lambda r: (r["scenario"], r["left"], r["right"]), "paired_comparisons")
    expected_pairs = {(sc, a, b) for sc in SCENARIOS for a in ALGORITHMS for b in BASELINES}
    if set(paired_src) != expected_pairs:
        raise InputError("paired_comparisons: the primary family is not 4 scenarios x 2 algorithms x 6 baselines")
    exported_pairs = _keyset([(p["scenario"], p["left"], p["right"]) for p in res["paired_primary"]], "paired_primary")
    if exported_pairs != expected_pairs:
        raise InputError(f"paired_primary: missing {sorted(expected_pairs - exported_pairs)[:3]}, "
                         f"extra {sorted(exported_pairs - expected_pairs)[:3]}")
    for p in res["paired_primary"]:
        k = (p["scenario"], p["left"], p["right"])
        counts["paired_values"] += _compare_fields(p, paired_src[k], CHECK_PAIRED, f"paired {k}")
        if int(paired_src[k]["n_pairs"]) != 200:
            raise InputError(f"paired {k}: not 200 pairs")
    cov_rows = _csv_rows(root, SUMMARY_FILES["coverage"])
    cov_src = _unique([r for r in cov_rows if r["training_seed"].isdigit()], lambda r: (r["run_id"],), "coverage")
    mean_src = _unique([r for r in cov_rows if not r["training_seed"].isdigit()], lambda r: (r["algorithm"],),
                       "coverage mean")
    frozen = load_json(root, FROZEN)
    if set(k[0] for k in cov_src) != {m["run_id"] for m in frozen["models"]} or set(k[0] for k in mean_src) != set(ALGORITHMS):
        raise InputError("coverage.csv does not hold the ten frozen models and one mean row per algorithm")
    if _keyset([c["model_id"] for c in res["coverage"]], "coverage") != {k[0] for k in cov_src}:
        raise InputError("coverage: exported models differ from coverage.csv")
    for c in res["coverage"]:
        counts["coverage_values"] += _compare_fields(c, cov_src[(c["model_id"],)], CHECK_COVERAGE, f"coverage {c['model_id']}")
    if _keyset([c["algorithm"] for c in res["coverage_mean"]], "coverage_mean") != set(ALGORITHMS):
        raise InputError("coverage_mean: one row per algorithm expected")
    for c in res["coverage_mean"]:
        counts["coverage_mean_values"] += _compare_fields(c, mean_src[(c["algorithm"],)], CHECK_COVERAGE_MEAN,
                                                          f"coverage_mean {c['algorithm']}")
    if list(res["conclusions"]) != list(CONCLUSIONS) or len(res["conclusions"]) != 10 or res["disclaimer"] != DISCLAIMER:
        raise InputError("research: conclusions or disclaimer differ from the approved wording")
    rows = {"rl_summaries": 64, "baseline_summaries": 192, "paired_primary": 48, "coverage_models": 10,
            "coverage_algorithm_means": 2}
    copied = sum(v for k, v in counts.items() if k not in ("ranks", "baseline_null_values"))
    return {"source_rows": rows, "source_rows_total": sum(rows.values()), "values_compared": counts,
            "copied_values_compared_total": copied, "ranks_recomputed": counts["ranks"], "mismatches": 0,
            "test_seeds": 200, "metrics": len(RESEARCH_METRICS), "scenarios": len(SCENARIOS), "policies": 8,
            "conclusions": 10, "disclaimer": True,
            "comparison": "exact (type and repr of floats); separate check mapping; key coverage complete with no "
                          "missing, duplicate or extra rows; ranks from the stored source means and directions"}


# ----------------------------------------------------------------------------- figures and HTML


def figure_assets(root: Path = ROOT) -> list[dict[str, Any]]:
    """The approved Phase 6A figures shown in Research Results: SVG bytes unchanged, hash-checked against the
    Phase 6A manifest, embedded as base64 data URIs."""
    manifest = load_json(root, MANIFEST_6A)
    entries = {f["id"]: f for f in manifest["figures"]}
    out = []
    for fid, title in FIGURES:
        entry = entries.get(fid)
        if entry is None:
            raise InputError(f"figure {fid} missing from the Phase 6A manifest")
        path = root / "outputs" / "phase6" / entry["svg"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["svg_sha256"]:
            raise InputError(f"figure {fid} differs from the Phase 6A manifest")
        out.append({"id": fid, "title": title, "description": entry["description"], "file": f"outputs/phase6/{entry['svg']}",
                    "sha256": entry["svg_sha256"],
                    "src": "data:image/svg+xml;base64," + base64.b64encode(raw).decode("ascii")})
    return out


TEMPLATE_TAGS = {
    "css": '<link rel="stylesheet" href="styles.css">',
    "js": '<script src="app.js"></script>',
    "data": '<script id="replay-data" type="application/json"></script>',
    "figures": '<script id="figure-data" type="application/json"></script>',
}


def build_html(template_dir: Path, data_text: str, figures: list[dict[str, Any]]) -> str:
    """Inline styles.css, app.js, the replay data and the figures into index.html (one standalone file)."""
    html = (template_dir / "index.html").read_text(encoding="utf-8")
    css = (template_dir / "styles.css").read_text(encoding="utf-8")
    js = (template_dir / "app.js").read_text(encoding="utf-8")
    if "</style" in css.lower() or "</script" in js.lower():
        raise InputError("interface source contains a closing style/script tag")
    for tag in TEMPLATE_TAGS.values():
        if html.count(tag) != 1:
            raise InputError(f"index.html must contain {tag!r} exactly once")
    fig_text = script_safe(json.dumps(figures, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
    parts = {
        "css": f"<style>\n{css}\n</style>",
        "js": f"<script>\n{js}\n</script>",
        "data": f'<script id="replay-data" type="application/json">{script_safe(data_text)}</script>',
        "figures": f'<script id="figure-data" type="application/json">{fig_text}</script>',
    }
    for name, tag in TEMPLATE_TAGS.items():
        html = html.replace(tag, parts[name])
    return html.replace("\r\n", "\n")


XML_NAMESPACES = ("http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink")  # names, never fetched
NETWORK_MARKERS = ("http://", "https://", "ftp://", "//cdn", "fetch(", "XMLHttpRequest", "WebSocket", "EventSource",
                   "sendBeacon", "@import", "<link ", "<iframe", "src=\"//", "url(//")


def external_references(html: str) -> list[str]:
    """Network or external-resource markers in the standalone HTML (XML namespace names excluded)."""
    scan = html
    for ns in XML_NAMESPACES:
        scan = scan.replace(ns, "")
    return [m for m in NETWORK_MARKERS if m in scan]


def check_output_dir(out: Path, root: Path = ROOT) -> Path:
    """Refuse the outputs of earlier phases (inside or above them), the repository root and an earlier export."""
    out = Path(out)
    if out.is_symlink() or (hasattr(out, "is_junction") and out.is_junction()):
        raise ValueError(f"refusing a symbolic link or junction as output: {out}")
    resolved = out.resolve()
    if resolved == Path(root).resolve():
        raise ValueError("refusing to write into the repository root")
    for phase in PROTECTED_PHASES:
        protected = (Path(root) / "outputs" / phase).resolve()
        if resolved == protected or protected in resolved.parents or resolved in protected.parents:
            raise ValueError(f"refusing to write into or above the outputs of an earlier phase: {protected}")
    for name in ("replay_data.json", "replay_manifest.json", "SmartWater_Demo.html", "verification.json"):
        if (resolved / name).exists() or (resolved / name).is_symlink():
            raise FileExistsError(f"{resolved / name} exists: refusing to overwrite an earlier export")
    return resolved


def write_new(path: Path, text: str) -> None:
    """Exclusive creation (mode 'x'): an existing file is never overwritten, even if it appeared after the checks."""
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def hash_protected(root: Path) -> dict[str, dict[str, str]]:
    out = {}
    for phase in PROTECTED_PHASES:
        base = Path(root) / "outputs" / phase
        if base.is_dir():
            out[phase] = {p.relative_to(base).as_posix(): sha256_file(p) for p in sorted(base.rglob("*")) if p.is_file()}
    return out


def export(out: Path, root: Path = ROOT, template_dir: Path | None = None) -> dict[str, Any]:
    """Build, verify and write the replay dataset, the standalone demo, the verification record and the manifest."""
    out = check_output_dir(out, root)
    template_dir = Path(template_dir) if template_dir else Path(root) / "visualisation"
    before = hash_protected(root)
    data = build_dataset(root)
    data_text = dataset_json(data)
    verification = verify_dataset(json.loads(data_text), root)
    figures = figure_assets(root)
    html = build_html(template_dir, data_text, figures)
    problems = external_references(html)
    if problems:
        raise InputError(f"standalone HTML contains external or network references: {problems}")
    out.mkdir(parents=True, exist_ok=True)
    write_new(out / "replay_data.json", data_text)
    write_new(out / "SmartWater_Demo.html", html)
    after = hash_protected(root)
    if before != after:
        raise RuntimeError("the outputs of an earlier phase changed during the export")
    verification["earlier_outputs_unchanged_during_run"] = {k: len(v) for k, v in after.items()}
    verification["figures"] = [{"id": f["id"], "sha256": f["sha256"], "matches_phase6a_manifest": True} for f in figures]
    verification["standalone_html"] = {"external_references": False, "embedded": ["styles.css", "app.js",
                                                                                  "replay data", "figures"]}
    verification["passed"] = True
    write_new(out / "verification.json", json.dumps(verification, indent=1, ensure_ascii=False))
    frozen = load_json(root, FROZEN)
    cfg = load_json(root, CONFIG)
    sources = sorted({*DAILY.values(), EPISODES, *SUMMARY_FILES.values(), FROZEN, INTEGRITY, CONFIG, SCENARIO_CONFIG,
                      MANIFEST_6A})
    manifest = {
        "schema_version": SCHEMA_VERSION, "phase": PHASE, "protocol": PROTOCOL,
        "revision": {**REVISION, "replay_data_unchanged": "replay_data.json must equal the original Phase 6B export "
                     "byte for byte (SHA-256 368621329632ee2cded23e9ec4a115c3a495a173edc3edfd9a554cf4d48785dd); revision "
                     "metadata is kept here, never in the replay data",
                     "original_export": {"directory": "outputs/phase6b", "html_sha256":
                                         "c245d67d699ffb1238681a2a1df5fa890a9fde0198a3b2fb48c661417a66201b",
                                         "source_hash": "837ddf2d6d56f5f1"},
                     "replay_data_equals_original": sha256_file(out / "replay_data.json")
                     == "368621329632ee2cded23e9ec4a115c3a495a173edc3edfd9a554cf4d48785dd"},
        "config_hash": config_hash(cfg), "phase5_source_hash": frozen["source_hash"],
        "phase6a_source_hash": EXPECTED["phase6a_source_hash"], "phase6b_original_source_hash": "837ddf2d6d56f5f1",
        "current_source_hash": source_hash(root),
        "sources": [{"path": p, "sha256": sha256_file(root / p)} for p in sources],
        "interface_sources": [{"path": f"visualisation/{n}", "sha256": sha256_file(template_dir / n)}
                              for n in ("index.html", "styles.css", "app.js")],
        "exporter": {"path": "smartwater/replay_export.py", "sha256": sha256_file(Path(__file__))},
        "scenarios": list(SCENARIOS), "policies": [p["id"] for p in data["policies"]],
        "model_ids": [m["run_id"] for m in sorted(frozen["models"], key=lambda m: (m["algorithm"], m["training_seed"]))],
        "training_seeds": list(TRAINING_SEEDS), "evaluation_seeds": list(EVAL_SEEDS), "episode_selection_rule": SEED_RULE,
        "counterfactual": "the essential-only counterfactual is not exported as a policy; only its per-day essential "
                          "shortfall and the derived avoidable shortfall of each policy (source columns) are included",
        "episodes": len(data["episodes"]), "daily_records": len(data["episodes"]) * DAYS,
        "field_mapping": data["field_mapping"],
        "derived_formulas": {f: s for f, _, k, s, _, _ in FIELD_MAPPING if k == "derived"},
        "display_formulas": {
            "day_number": "displayed day = day index + 1 (1-30)",
            "supply_rate": "served / demand; when demand is 0 the rate is shown as 'no demand' (no division by zero)",
            "reservoir_fill": "storage / capacity (1,200)",
            "delta": "Delta = left policy - right policy (same scenario, evaluation seed and day)",
            "rounding": "display only; exported values keep full precision",
        },
        "missing_data": {"baseline_rl_fields": "null in the data, 'N/A' in the interface (state index, state bins, "
                                               "coverage flags, training seed, model identity)",
                         "rain_evaporation": "not stored in the trace; looked up from configs/default.json by weather "
                                             "(labelled derived)",
                         "nan_infinity": "none in the sources (checked); JSON written with allow_nan=False",
                         "zero_values": "never substituted for missing values"},
        "numeric_precision": {"export": "full precision (shortest round-trip repr of every double)",
                              "display_tolerance": DISPLAY_TOLERANCE, "reconcile_tolerance": RECONCILE_TOLERANCE},
        "files": {"replay_data.json": {"sha256": sha256_file(out / "replay_data.json"),
                                       "bytes": (out / "replay_data.json").stat().st_size},
                  "SmartWater_Demo.html": {"sha256": sha256_file(out / "SmartWater_Demo.html"),
                                           "bytes": (out / "SmartWater_Demo.html").stat().st_size},
                  "verification.json": {"sha256": sha256_file(out / "verification.json")}},
        "research_figures": [{"id": f["id"], "file": f["file"], "sha256": f["sha256"]} for f in figures],
        "versions": {"python": platform.python_version(), "platform": platform.platform()},
        "reproduce": COMMAND,
        "limitations": [
            "Replay of recorded episodes only: no live simulation, training, evaluation or what-if analysis.",
            "Ten evaluation seeds of the 200 test seeds; aggregated results (Research Results) use all 200.",
            "A single episode illustrates; it is not evidence of algorithmic superiority.",
            "Baselines have no state index or coverage flags in the trace (shown as N/A).",
            "Rain and evaporation are configuration lookups by weather, not trace values.",
            "No greedy evaluation during training exists for the final models (Phase 6A limitation).",
        ],
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_new(out / "replay_manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase 6B replay export and standalone demo (no simulation)")
    ap.add_argument("--out", required=True,
                    help="new output directory (outputs/phase4a-phase6b are refused; an earlier export is never overwritten)")
    ap.add_argument("--template", default=None, help="interface source directory (default visualisation/)")
    args = ap.parse_args(argv)
    manifest = export(Path(args.out), ROOT, Path(args.template) if args.template else None)
    print(f"{manifest['episodes']} episodes, {manifest['daily_records']} daily records exported and verified; "
          f"replay_data.json {manifest['files']['replay_data.json']['bytes']:,} bytes, "
          f"SmartWater_Demo.html {manifest['files']['SmartWater_Demo.html']['bytes']:,} bytes")


if __name__ == "__main__":
    main()
