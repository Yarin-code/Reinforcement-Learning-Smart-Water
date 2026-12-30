"""Study 2 analysis (docs/STUDY2_PROTOCOL.md): validation selection table and the confirmatory test summary.

Reads ``episodes.csv`` files written by ``python -m smartwater.evaluate`` and compares every RL configuration
(its models averaged per seed) with the six baselines on the same seeds (paired differences).

A *configuration* is a policy name with its training seed removed, so the five (or ten) runs of one setting are
grouped. Names carry the evaluation mode after ``|`` (e.g. ``…|mask_heuristic``); no ``|`` means Study 1 behaviour.

Examples::

    python -m smartwater.study2 select  --inputs outputs/study2/validation/*/episodes.csv --out outputs/study2/validation
    python -m smartwater.study2 confirm --inputs outputs/study2/test/episodes.csv --oracle outputs/study2/oracle/summary.csv --out outputs/study2/test
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from .baselines import BASELINE_NAMES

PRIMARY = "discounted_return_ref"
SHORTFALL = "avoidable_essential_shortfall_volume"
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
TARGET = "drought"
DELTA = 10.0  # non-inferiority margin for avoidable essential shortfall, units per episode (protocol)
Z_BONFERRONI_12 = 2.865  # two-sided 0.05 / 12
SEED_RE = re.compile(r"_s(\d+)(?=_|\||$)")


def config_of(policy: str) -> tuple[str, int | None]:
    """(configuration id, training seed) of an RL policy name; (name, None) for baselines."""
    if policy in BASELINE_NAMES or policy == "essential_only_counterfactual":
        return policy, None
    m = SEED_RE.search(policy)
    if not m:
        return policy, None
    return policy[:m.start()] + policy[m.end():], int(m.group(1))


def changes_from_study1(config: str) -> int:
    """Number of changes from the Study 1 setting, for the protocol's simplicity tie-break."""
    n = 0
    n += "mixed" in config
    m = re.search(r"_e(\d+)", config)
    n += bool(m and int(m.group(1)) != 8000)
    m = re.search(r"_a([0-9.e-]+)_", config)
    n += bool(m and float(m.group(1)) != 0.01)
    m = re.search(r"_eps([0-9.]+)", config)
    n += bool(m and float(m.group(1)) != 0.5)
    n += "|mask" in config
    return n


def read_episodes(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with open(path, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                rows.append(r)
    return rows


def _mean(x: Sequence[float]) -> float:
    return sum(x) / len(x)


def _sd(x: Sequence[float]) -> float:
    m = _mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")


def tables(rows: Sequence[dict[str, Any]]) -> tuple[dict, dict]:
    """per[scenario][config][seed] = list of per-run values (dict metric->value), plus run ids per config."""
    per: dict[str, dict[str, dict[int, list[dict[str, float]]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    runs: dict[str, set] = defaultdict(set)
    seen = set()
    for r in rows:
        key = (r["policy"], r["scenario"], r["seed"])
        if key in seen:  # the same baseline may appear in several files
            continue
        seen.add(key)
        cfg, tseed = config_of(r["policy"])
        if tseed is not None:
            runs[cfg].add(tseed)
        vals = {PRIMARY: float(r[PRIMARY]), SHORTFALL: float(r[SHORTFALL]), "_t": tseed}
        for k in ("untried_action_rate", "unseen_state_rate", "optional_urban_shortfall_volume",
                  "farm_irrigation_shortfall_volume", "mean_daily_stress", "final_mean_health"):
            if r.get(k) not in (None, ""):
                vals[k] = float(r[k])
        per[r["scenario"]][cfg][int(r["seed"])].append(vals)
    return per, runs


def seed_means(per_cfg: dict[int, list[dict[str, float]]], metric: str) -> dict[int, float]:
    return {s: _mean([v[metric] for v in vs]) for s, vs in per_cfg.items() if all(metric in v for v in vs)}


def paired(a: dict[int, float], b: dict[int, float]) -> dict[str, float]:
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    m, sd = _mean(d), _sd(d)
    se = sd / math.sqrt(len(d))
    return {"n": len(d), "D": m, "SE": se, "ci95_low": m - 1.96 * se, "ci95_high": m + 1.96 * se,
            "bonf_low": m - Z_BONFERRONI_12 * se, "bonf_high": m + Z_BONFERRONI_12 * se}


def best_baseline(per_sc: dict) -> str:
    return max(BASELINE_NAMES, key=lambda b: _mean(list(seed_means(per_sc[b], PRIMARY).values())))


def selection_table(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    per, runs = tables(rows)
    out = []
    for cfg in sorted(runs):
        row: dict[str, Any] = {"config": cfg, "algorithm": cfg.split("_")[0], "runs": len(runs[cfg]),
                               "training_seeds": " ".join(str(t) for t in sorted(runs[cfg])),
                               "changes_from_study1": changes_from_study1(cfg)}
        for sc in SCENARIOS:
            if cfg not in per[sc]:
                continue
            bb = best_baseline(per[sc])
            mine = seed_means(per[sc][cfg], PRIMARY)
            p = paired(mine, seed_means(per[sc][bb], PRIMARY))
            row[f"{sc}_mean"] = _mean(list(mine.values()))
            row[f"{sc}_best_baseline"] = bb
            row[f"{sc}_D_vs_best"] = p["D"]
            row[f"{sc}_SE"] = p["SE"]
            row[f"{sc}_beats_all_baselines_mean"] = all(
                paired(mine, seed_means(per[sc][b], PRIMARY))["D"] > 0 for b in BASELINE_NAMES)
            sf = _mean(list(seed_means(per[sc][cfg], SHORTFALL).values()))
            row[f"{sc}_avoidable_shortfall"] = sf
            row[f"{sc}_avoidable_shortfall_best_baseline"] = _mean(list(seed_means(per[sc][bb], SHORTFALL).values()))
            ut = seed_means(per[sc][cfg], "untried_action_rate")
            row[f"{sc}_untried_rate"] = _mean(list(ut.values())) if ut else float("nan")
        row["drought_gate_pass"] = (row.get("drought_avoidable_shortfall", math.inf)
                                    <= row.get("drought_avoidable_shortfall_best_baseline", -math.inf) + DELTA)
        out.append(row)
    return out


def select(table: Sequence[dict[str, Any]], eligible: callable = lambda r: True) -> dict[str, dict[str, Any]]:
    """The protocol's rule: per algorithm, highest drought D among gate-passing eligible variants; within one SE of
    the best, the variant with the fewest changes from Study 1 (then the higher D)."""
    chosen = {}
    for alg in sorted({r["algorithm"] for r in table}):
        cand = [r for r in table if r["algorithm"] == alg and r["drought_gate_pass"] and eligible(r)]
        if not cand:
            continue
        top = max(cand, key=lambda r: r["drought_D_vs_best"])
        near = [r for r in cand if r["drought_D_vs_best"] >= top["drought_D_vs_best"] - top["drought_SE"]]
        chosen[alg] = min(near, key=lambda r: (r["changes_from_study1"], -r["drought_D_vs_best"]))
    return chosen


def write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def confirm(rows: Sequence[dict[str, Any]], e4_threshold: float | None) -> dict[str, Any]:
    """Evaluate the success criteria E1-E4 on the test episodes (E5 is the procedure itself)."""
    per, runs = tables(rows)
    result: dict[str, Any] = {"scenarios": {}, "criteria": {}}
    for sc in SCENARIOS:
        bb = best_baseline(per[sc])
        sc_out = {"best_baseline": bb, "comparisons": []}
        for cfg in sorted(runs):
            mine = seed_means(per[sc][cfg], PRIMARY)
            for b in BASELINE_NAMES:
                p = paired(mine, seed_means(per[sc][b], PRIMARY))
                sc_out["comparisons"].append({"config": cfg, "baseline": b, **p})
        result["scenarios"][sc] = sc_out
    dr = per[TARGET]
    bb = result["scenarios"][TARGET]["best_baseline"]
    bb_seed = seed_means(dr[bb], PRIMARY)
    for cfg in sorted(runs):
        comps = [c for c in result["scenarios"][TARGET]["comparisons"] if c["config"] == cfg]
        e1 = all(c["D"] > 0 and c["bonf_low"] > 0 for c in comps)
        sf = _mean(list(seed_means(dr[cfg], SHORTFALL).values()))
        sf_bb = _mean(list(seed_means(dr[bb], SHORTFALL).values()))
        e2 = sf <= sf_bb + DELTA
        per_model = []
        for t in sorted(runs[cfg]):
            one = {s: next(v[PRIMARY] for v in vs if v["_t"] == t) for s, vs in dr[cfg].items()}
            per_model.append(paired(one, bb_seed)["D"])
        e3 = sum(d > 0 for d in per_model) >= math.ceil(0.8 * len(per_model))
        d_best = next(c["D"] for c in comps if c["baseline"] == bb)
        e4 = e4_threshold is not None and d_best >= e4_threshold
        result["criteria"][cfg] = {
            "E1_beats_all_six_bonferroni": e1, "E2_avoidable_shortfall": {"agent": sf, "best_baseline": sf_bb,
                                                                          "delta": DELTA, "pass": e2},
            "E3_models_beating_best": {"per_model_D": per_model, "pass": e3},
            "E4_meaningful": {"D_vs_best": d_best, "threshold": e4_threshold, "pass": e4},
            "effective": e1 and e2 and e3 and e4,
        }
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("select", "confirm"))
    ap.add_argument("--inputs", nargs="+", required=True, help="episodes.csv files (wildcards allowed)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--e4-threshold", type=float, default=None, help="confirm: recorded E4 threshold")
    args = ap.parse_args(argv)
    paths = [p for pat in args.inputs for p in (sorted(glob.glob(pat)) or [pat])]
    rows = read_episodes(paths)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "select":
        table = selection_table(rows)
        write_rows(args.out / "selection_table.csv", table)
        # Protocol: selectable are the Stage B and D screening runs (training seeds 16-20) at gamma 0.97.
        screening = {str(t) for t in range(16, 21)}
        chosen = select(table, eligible=lambda r: "_g0.97_" in r["config"]
                        and set(r["training_seeds"].split()) <= screening)
        (args.out / "selection.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
        for r in sorted(table, key=lambda r: (r["algorithm"], -r.get("drought_D_vs_best", -9))):
            print(f"{r['config']:<58} runs={r['runs']} drought D={r.get('drought_D_vs_best', float('nan')):+.3f}"
                  f" (SE {r.get('drought_SE', float('nan')):.3f}) gate={'ok' if r['drought_gate_pass'] else 'FAIL'}"
                  f" | normal {r.get('normal_D_vs_best', float('nan')):+.3f} heat {r.get('heatwave_D_vs_best', float('nan')):+.3f}"
                  f" spike {r.get('urban_demand_spike_D_vs_best', float('nan')):+.3f}")
        print("selected:", {a: c["config"] for a, c in chosen.items()})
    else:
        res = confirm(rows, args.e4_threshold)
        (args.out / "confirmatory_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        for cfg, c in res["criteria"].items():
            print(cfg, {k: (v["pass"] if isinstance(v, dict) else v) for k, v in c.items()})


if __name__ == "__main__":
    main()
