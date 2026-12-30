"""Robustness re-check of the calibration criteria on unused calibration seeds (docs/CALIBRATION.md, Part C).

Evaluates the pre-registered criteria C1-C5 on consecutive blocks of calibration
seeds and on all blocks pooled. Baselines and the essential-only counterfactual only;
no RL agent is used. Thresholds come from ``smartwater.diagnostics.CRITERIA``.

Example::

    python -m smartwater.robustness --start 40100 --blocks 9 --block-size 100 --out outputs/diagnostics/robustness_K700
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .cli import add_config_args, config_from_args
from .diagnostics import CRITERIA, run_diagnostics
from .evaluate import run_metadata, write_csv


def _passes(key: str, value: float) -> bool:
    spec = CRITERIA[key]
    return value <= spec["threshold"] if spec["op"] == "<=" else value >= spec["threshold"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--start", type=int, default=40100)
    parser.add_argument("--blocks", type=int, default=9)
    parser.add_argument("--block-size", type=int, default=100)
    parser.add_argument("--out", default="outputs/diagnostics/robustness")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    lo, hi = cfg.seeds.calibration
    last = args.start + args.blocks * args.block_size - 1
    if not (lo <= args.start and last <= hi):
        raise SystemExit(f"robustness seeds {args.start}-{last} must lie inside the calibration range {lo}-{hi}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    stress_shares: dict[str, list[float]] = {}
    for b in range(args.blocks):
        seeds = list(range(args.start + b * args.block_size, args.start + (b + 1) * args.block_size))
        result = run_diagnostics(cfg, seeds, include_constants=False)
        crit = result["criteria"]
        row: dict[str, Any] = {"block": b + 1, "seeds": f"{seeds[0]}-{seeds[-1]}"}
        for key in CRITERIA:
            row[key] = crit[key]["value"]
            row[f"{key}_pass"] = crit[key]["pass"]
        row["all_pass"] = crit["all_pass"]
        rows.append(row)
        for scenario, share in crit["stress_scenario_emergency_shares"].items():
            stress_shares.setdefault(scenario, []).append(share)
        print(f"block {b + 1} ({row['seeds']}): " + " ".join(
            f"{k}={row[k]:.3f}{'' if row[f'{k}_pass'] else '!'}" for k in CRITERIA))

    # Every criterion is a share of days over equally sized blocks, so the pooled value
    # is the mean of block values; C2 is the max over stress scenarios of pooled shares.
    pooled: dict[str, Any] = {"block": "pooled", "seeds": f"{args.start}-{last}"}
    for key in CRITERIA:
        if key == "C2":
            value = max(sum(v) / len(v) for v in stress_shares.values())
        else:
            value = sum(r[key] for r in rows) / len(rows)
        pooled[key] = value
        pooled[f"{key}_pass"] = _passes(key, value)
    pooled["all_pass"] = all(pooled[f"{k}_pass"] for k in CRITERIA)
    rows.append(pooled)
    c4 = [r["C4"] for r in rows[:-1]]
    summary = {
        "pooled": pooled,
        "blocks_all_pass": sum(1 for r in rows[:-1] if r["all_pass"]),
        "n_blocks": args.blocks,
        "C4_block_min": min(c4),
        "C4_block_max": max(c4),
        "robustness_confirmed": pooled["all_pass"],
    }
    write_csv(out / "robustness.csv", rows)
    (out / "robustness.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")
    (out / "run_metadata.json").write_text(json.dumps(run_metadata(
        cfg, episode_seeds=[args.start, last], blocks=args.blocks, block_size=args.block_size,
        note="Robustness re-check of pre-registered criteria; baselines only"), indent=2), encoding="utf-8")
    print("pooled: " + " ".join(f"{k}={pooled[k]:.3f}{'' if pooled[f'{k}_pass'] else '!'}" for k in CRITERIA))
    print(f"robustness confirmed (pooled passes all): {pooled['all_pass']}; "
          f"blocks passing all: {summary['blocks_all_pass']}/{args.blocks}; C4 range {min(c4):.3f}-{max(c4):.3f}")


if __name__ == "__main__":
    main()
