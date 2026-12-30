"""One-parameter calibration sweep of ``farms.irrigation_to_moisture`` (docs/CALIBRATION.md, decision rule 2).

For each candidate K the farm demand cap is set equal to K (as in the original
design, cap = K = 250). Evidence comes from baselines, constant actions and the
essential-only counterfactual on calibration seeds only; no RL agent is used and
``configs/default.json`` is not modified.

Example::

    python -m smartwater.sensitivity --values 250 400 550 700 800 --out outputs/diagnostics/sensitivity_K
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .cli import add_config_args
from .config import load_config
from .diagnostics import CRITERIA, run_diagnostics
from .evaluate import run_metadata, write_csv

KEY_POLICIES = ("balanced_full", "balanced_conservative", "heuristic_rule", "myopic_greedy", "random_policy", "urban_full")


def sweep_row(k: float, result: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"K": k}
    crit = result["criteria"]
    for key in CRITERIA:
        row[f"{key}_value"] = crit[key]["value"]
        row[f"{key}_pass"] = crit[key]["pass"]
    row["all_pass"] = crit["all_pass"]
    agg = {(r["scenario"], r["policy"]): r for r in result["aggregate"]}
    paired = {(r["scenario"], r["policy"]): r for r in result["paired_vs_balanced_full"]}
    for scenario in ("normal", "drought", "heatwave", "urban_demand_spike"):
        for policy in KEY_POLICIES:
            a = agg[(scenario, policy)]
            row[f"{scenario}:{policy}:return"] = a["undiscounted_return_mean"]
        bf = agg[(scenario, "balanced_full")]
        row[f"{scenario}:balanced_full:avoidable_essential"] = bf["avoidable_essential_shortfall_volume_mean"]
        row[f"{scenario}:balanced_full:agri_share"] = bf["agri_share_of_discretionary_demand_mean"]
        row[f"{scenario}:balanced_full:final_health"] = bf["final_mean_health_mean"]
        row[f"{scenario}:balanced_full:spill_days"] = bf["spill_days_mean"]
        row[f"{scenario}:balanced_full:scarcity_days"] = bf["scarcity_days_mean"]
        # Best fixed rule among the 15 constant actions and the gap to myopic_greedy.
        consts = [r for (sc, pol), r in paired.items() if sc == scenario and pol.startswith("const_")]
        best = max(consts, key=lambda r: r["mean_diff_vs_reference"])
        row[f"{scenario}:best_constant"] = best["policy"]
        row[f"{scenario}:best_constant_gain_vs_balanced_full"] = best["mean_diff_vs_reference"]
        row[f"{scenario}:myopic_gain_vs_balanced_full"] = paired[(scenario, "myopic_greedy")]["mean_diff_vs_reference"]
        row[f"{scenario}:withholding_best_gain"] = max(
            r["mean_diff_vs_reference"] for r in consts if r["policy"].split("_")[2] in ("35%", "65%")
        )
        row[f"{scenario}:days_ge2_distinct"] = result["action_diversity"][scenario]["share_days_ge2_distinct_outcomes"]
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--values", type=float, nargs="+", default=[250, 400, 550, 700, 800])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", default="outputs/diagnostics/sensitivity_K")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    results = {}
    for k in args.values:
        k_json = int(k) if float(k).is_integer() else k
        overrides = list(args.override) + [f"farms.irrigation_to_moisture={k_json}", f"farms.farm_demand_cap={k_json}"]
        cfg = load_config(args.config, overrides)
        seeds = cfg.seeds.episode_seeds("calibration", args.episodes)
        result = run_diagnostics(cfg, seeds, include_constants=True)
        results[k] = result
        rows.append(sweep_row(k, result))
        c = result["criteria"]
        print(f"K={k_json:>4}: " + " ".join(f"{key}={c[key]['value']:.3f}{'' if c[key]['pass'] else '!'}" for key in CRITERIA)
              + f"  all_pass={c['all_pass']}")
    write_csv(out / "sensitivity.csv", rows)
    passing = [r["K"] for r in rows if r["all_pass"]]
    recommendation = min(passing) if passing else None
    (out / "sensitivity.json").write_text(json.dumps({
        "values": args.values,
        "smallest_K_passing_all_criteria": recommendation,
        "rows": rows,
    }, indent=2), encoding="utf-8")
    base_cfg = load_config(args.config, args.override)
    (out / "run_metadata.json").write_text(json.dumps(run_metadata(
        base_cfg, swept_parameter="farms.irrigation_to_moisture (farm_demand_cap = K)", values=args.values,
        episode_seeds=base_cfg.seeds.calibration, episodes=args.episodes,
        note="Calibration evidence from baselines only; default.json not modified"), indent=2), encoding="utf-8")
    if not args.no_figures:
        from .plots import sensitivity_figure

        sensitivity_figure(rows, out)
    print(f"smallest K passing all pre-registered criteria: {recommendation}")


if __name__ == "__main__":
    main()
