"""Episode metrics (SPEC §10).

Every metric is a function of the daily trace rows only (the ``info`` dicts plus
the ``policy``/``scenario``/``seed`` columns), so all summaries can be recomputed
from the raw ``daily*.csv.gz`` files.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .config import Config
from .rewards import REWARD_COMPONENTS

_EPS = 1e-6


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else float("nan")


def summarize_episode(rows: Sequence[dict[str, Any]], cfg: Config) -> dict[str, Any]:
    if not rows:
        raise ValueError("empty trace")
    days = len(rows)
    first, last = rows[0], rows[-1]
    rewards = [float(r["reward"]) for r in rows]

    ess_demand = sum(float(r["essential_demand_A"]) + float(r["essential_demand_B"]) for r in rows)
    ess_served = sum(float(r["essential_alloc_A"]) + float(r["essential_alloc_B"]) for r in rows)
    opt_demand = [sum(float(r[f"optional_demand_{t}"]) for r in rows) for t in "AB"]
    opt_served = [sum(float(r[f"optional_alloc_{t}"]) for r in rows) for t in "AB"]
    farm_demand = [sum(float(r[f"farm_demand_{f}"]) for r in rows) for f in "AB"]
    irrigation = [sum(float(r[f"irrigation_{f}"]) for r in rows) for f in "AB"]
    frac_a, frac_b = _ratio(opt_served[0], opt_demand[0]), _ratio(opt_served[1], opt_demand[1])

    def count(predicate) -> int:
        return sum(1 for r in rows if predicate(r))

    def disc_demand(r: dict[str, Any]) -> float:
        return sum(float(r[k]) for k in ("optional_demand_A", "optional_demand_B", "farm_demand_A", "farm_demand_B"))

    def post_essential_water(r: dict[str, Any]) -> float:
        return float(r["available"]) - float(r["essential_alloc_A"]) - float(r["essential_alloc_B"])

    health_weak = cfg.bins.health[0]
    summary: dict[str, Any] = {
        "policy": first.get("policy", ""),
        "scenario": first.get("scenario", ""),
        "seed": first.get("seed", -1),
        "days": days,
        "undiscounted_return": sum(rewards),
        # Primary comparison metric (SPEC §10): fixed reference discount for every policy,
        # independent of the gamma an agent was trained with.
        "discounted_return_ref": sum(cfg.reference_gamma**t * r for t, r in enumerate(rewards)),
        "final_mean_health": (float(last["health_after_A"]) + float(last["health_after_B"])) / 2,
        "final_health_A": float(last["health_after_A"]),
        "final_health_B": float(last["health_after_B"]),
        "mean_daily_stress": sum((float(r["stress_A"]) + float(r["stress_B"])) / 2 for r in rows) / days,
        "essential_demand_total": ess_demand,
        "essential_served_total": ess_served,
        "essential_shortfall_volume": sum(float(r["essential_unmet"]) for r in rows),
        "essential_shortfall_days": count(lambda r: float(r["essential_unmet"]) > _EPS),
        "emergency_days": sum(int(r["emergency_shortfall"]) for r in rows),
        "pct_days_below_essential": 100.0
        * count(lambda r: float(r["available"]) < float(r["essential_demand_A"]) + float(r["essential_demand_B"]) - _EPS)
        / days,
        "optional_served_frac_A": frac_a,
        "optional_served_frac_B": frac_b,
        "optional_served_frac": _ratio(sum(opt_served), sum(opt_demand)),
        "fairness_gap": abs(frac_a - frac_b),
        "optional_demand_total": sum(opt_demand),
        # Water shortages for every recipient (SPEC §10.2, v1.3); essential shortfall is above.
        "optional_urban_shortfall_volume": sum(opt_demand) - sum(opt_served),
        "farm_irrigation_shortfall_volume": sum(farm_demand) - sum(irrigation),
        "farm_demand_total": sum(farm_demand),
        "agri_share_of_discretionary_demand": _ratio(sum(farm_demand), sum(farm_demand) + sum(opt_demand)),
        "irrigation_A_total": irrigation[0],
        "irrigation_B_total": irrigation[1],
        "irrigation_total": sum(irrigation),
        "total_released": sum(float(r["total_allocated"]) for r in rows),
        "discretionary_released": sum(float(r["discretionary_allocated"]) for r in rows),
        "total_spill": sum(float(r["spill"]) for r in rows),
        "spill_days": count(lambda r: float(r["spill"]) > _EPS),
        "final_storage": float(last["storage_after"]),
        "mean_available": sum(float(r["available"]) for r in rows) / days,
        "scarcity_days": count(lambda r: post_essential_water(r) < disc_demand(r) - _EPS),
        "stress_days": count(lambda r: max(float(r["stress_A"]), float(r["stress_B"])) > 0),
        "overwet_days": count(lambda r: max(float(r["overwet_A"]), float(r["overwet_B"])) > 0),
        "health_weak_days": count(lambda r: min(float(r["health_before_A"]), float(r["health_before_B"])) < health_weak),
    }
    for c in REWARD_COMPONENTS:
        values = [float(r[f"r_{c}"]) for r in rows]
        summary[f"sum_r_{c}"] = sum(values)
        summary[f"days_nonzero_r_{c}"] = sum(1 for v in values if abs(v) > 1e-12)
    if first.get("state_seen_in_training") not in (None, ""):  # RL policies: coverage diagnostics (SPEC §7)
        unseen = count(lambda r: int(float(r["state_seen_in_training"])) == 0)
        untried = count(lambda r: int(float(r["action_tried_in_training"])) == 0)
        summary["unseen_state_decisions"] = unseen
        summary["unseen_state_rate"] = unseen / days
        summary["untried_action_rate"] = untried / days
    if "avoidable_essential_unmet" in first:
        summary["avoidable_essential_shortfall_volume"] = sum(float(r["avoidable_essential_unmet"]) for r in rows)
        summary["avoidable_essential_shortfall_days"] = count(lambda r: float(r["avoidable_essential_unmet"]) > _EPS)
    return summary


def aggregate(
    summaries: Iterable[dict[str, Any]],
    metrics: Sequence[str],
    keys: Sequence[str] = ("scenario", "policy"),
) -> list[dict[str, Any]]:
    """Mean and standard deviation (across episodes, ddof=1) of each metric per group."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for s in summaries:
        groups.setdefault(tuple(s[k] for k in keys), []).append(s)
    table = []
    for group_key, items in groups.items():
        row: dict[str, Any] = dict(zip(keys, group_key))
        row["n_episodes"] = len(items)
        for m in metrics:
            values = [float(i[m]) for i in items if m in i and not math.isnan(float(i[m]))]
            n = len(values)
            mean = sum(values) / n if n else float("nan")
            var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else float("nan")
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = math.sqrt(var) if n > 1 else float("nan")
        table.append(row)
    return table
