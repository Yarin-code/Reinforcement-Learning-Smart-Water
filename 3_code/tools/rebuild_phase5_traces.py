"""Rebuild the per-day Phase 5 test traces that are not shipped with the submission (about 42 MB).

The six F09 timeline figures, the replay export and the per-day numbers in report Section 4.6 are
computed from outputs/phase5/eval/daily_<scenario>.csv.gz. Those files were left out of the
submission because of their size. This script regenerates them from the shipped frozen models:

  1. it runs the documented final-evaluation command (python -m smartwater.evaluate) once per
     scenario on the 200 test seeds 30000-30199, writing into a temporary folder, and
  2. it adds the eight bookkeeping columns that the Phase 5 pipeline writes into its traces
     (policy_kind, run_id, config_id, algorithm, alpha, gamma, training_seed, model_phase),
     taken from outputs/phase5/frozen_models.json, exactly as
     smartwater.final_experiments.build_policies sets them.

Only the frozen models are re-evaluated: nothing is trained, tuned or selected, so this repeats the
single test evaluation instead of extending it. Existing trace files are never overwritten.

Usage, from 3_code/:
    python tools/rebuild_phase5_traces.py
"""
from __future__ import annotations

import csv
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
EVAL_DIR = CODE / "outputs" / "phase5" / "eval"
FROZEN = CODE / "outputs" / "phase5" / "frozen_models.json"
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
MODELS = ("outputs/phase4c/runs/*_s1[123]_*.npz", "outputs/phase5/runs/*.npz")
BASELINES = ("balanced_full", "balanced_conservative", "urban_full", "random_policy", "heuristic_rule",
             "myopic_greedy")
COUNTERFACTUAL = "essential_only_counterfactual"
TAG_FIELDS = ("policy_kind", "run_id", "config_id", "algorithm", "alpha", "gamma", "training_seed", "model_phase")


def policy_tags() -> dict[str, dict[str, object]]:
    """Trace tags for every policy name: six baselines, the counterfactual and the ten frozen models."""
    empty = dict.fromkeys(TAG_FIELDS, "")
    tags: dict[str, dict[str, object]] = {name: {**empty, "policy_kind": "baseline"} for name in BASELINES}
    tags[COUNTERFACTUAL] = {**empty, "policy_kind": "counterfactual"}
    for rec in json.loads(FROZEN.read_text(encoding="utf-8"))["models"]:
        tags[rec["run_id"]] = {"policy_kind": "rl", "run_id": rec["run_id"], "config_id": rec["config_id"],
                               "algorithm": rec["algorithm"], "alpha": rec["alpha"], "gamma": rec["gamma"],
                               "training_seed": rec["training_seed"], "model_phase": rec["model_phase"]}
    return tags


def add_tags(src: Path, dst: Path, tags: dict[str, dict[str, object]]) -> int:
    """Copy one gzip-compressed trace to dst, appending the tag columns; returns the number of rows."""
    rows = 0
    with gzip.open(src, "rt", encoding="utf-8", newline="") as fin, \
            gzip.open(dst, "wt", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        fields = list(reader.fieldnames or [])
        writer = csv.DictWriter(fout, fieldnames=fields + [f for f in TAG_FIELDS if f not in fields])
        writer.writeheader()
        for row in reader:
            if row["policy"] not in tags:
                raise SystemExit(f"{src}: unexpected policy {row['policy']!r} (not a baseline or a frozen model)")
            writer.writerow({**row, **tags[row["policy"]]})
            rows += 1
    return rows


def main() -> None:
    targets = [EVAL_DIR / f"daily_{scenario}.csv.gz" for scenario in SCENARIOS]
    existing = [t.name for t in targets if t.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite {', '.join(existing)}: delete them first to rebuild")
    tags = policy_tags()
    with tempfile.TemporaryDirectory() as tmp:
        for scenario, target in zip(SCENARIOS, targets):
            out = Path(tmp) / scenario
            cmd = [sys.executable, "-m", "smartwater.evaluate", "--scenario", scenario, "--episodes", "200",
                   "--seed-start", "30000", "--allow-test-seeds", "--include-baselines",
                   "--models", *MODELS, "--out", str(out)]
            print(f"{scenario}: evaluating the frozen models and baselines on the 200 test seeds", flush=True)
            subprocess.run(cmd, cwd=CODE, check=True)
            rows = add_tags(out / "daily.csv.gz", target, tags)
            print(f"{scenario}: wrote {target.relative_to(CODE).as_posix()} ({rows} rows)", flush=True)


if __name__ == "__main__":
    main()
