"""Evaluate policies on shared episode seeds and write CSV results (SPEC §8, §10).

Every policy in a call is evaluated on the *same* list of episode seeds; because the
environment pre-generates all exogenous conditions from the seed, weather, inflow
and town demand are identical across policies. The essential-only counterfactual
(SPEC §8.3) is replayed on the same seeds and used to compute avoidable essential
shortfall for each policy.

Examples::

    python -m smartwater.evaluate --scenario normal --episodes 100 --seed-start 40000 --include-baselines
    python -m smartwater.evaluate --scenario all --episodes 100 --seed-start 50000 --include-baselines \
        --models outputs/models/qlearning_a0.1_g0.97_s11_e500_normal
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .baselines import Policy, make_baselines
from .cli import add_config_args, config_from_args, guard_seeds
from .config import Config
from .environment import Observation, WaterEnv
from .metrics import aggregate, summarize_episode

ESSENTIAL_ONLY = "essential_only_counterfactual"
ROOT = Path(__file__).resolve().parents[1]

DayHook = Callable[[Observation, dict[str, Any]], None]

HEADLINE_METRICS: tuple[str, ...] = (
    "discounted_return_ref",
    "undiscounted_return",
    "final_mean_health",
    "mean_daily_stress",
    "essential_shortfall_volume",
    "emergency_days",
    "avoidable_essential_shortfall_volume",
    "optional_served_frac",
    "fairness_gap",
    "irrigation_total",
    "discretionary_released",
    "total_spill",
    "spill_days",
    "final_storage",
    "scarcity_days",
)


def run_episode(env: WaterEnv, policy: Policy, seed: int, scenario: str, on_day: DayHook | None = None) -> list[dict[str, Any]]:
    obs = env.reset(seed, scenario)
    policy.reset(seed)
    rows: list[dict[str, Any]] = []
    done = False
    while not done:
        action = policy.act(obs)
        extra = policy.decision_info()
        before = obs
        obs, _, done, info = env.step(action)
        if on_day is not None:
            on_day(before, info)
        rows.append({"policy": policy.name, "scenario": scenario, "seed": seed, **info, **extra})
    return rows


def run_essential_only(env: WaterEnv, seed: int, scenario: str) -> list[dict[str, Any]]:
    """Counterfactual replay: essential water only, zero discretionary release (diagnostic)."""
    env.reset(seed, scenario)
    rows: list[dict[str, Any]] = []
    done = False
    while not done:
        _, _, done, info = env.step_diagnostic(0.0, label="essential_only")
        rows.append({"policy": ESSENTIAL_ONLY, "scenario": scenario, "seed": seed, **info})
    return rows


def attach_counterfactual(rows: list[dict[str, Any]], essential_only_rows: list[dict[str, Any]]) -> None:
    """Add the essential-only shortfall and the avoidable part to each day (in place)."""
    for r, cf in zip(rows, essential_only_rows, strict=True):
        if r["day"] != cf["day"]:
            raise ValueError("misaligned counterfactual trace")
        r["essential_unmet_counterfactual"] = cf["essential_unmet"]
        r["avoidable_essential_unmet"] = max(0.0, float(r["essential_unmet"]) - float(cf["essential_unmet"]))


@dataclass
class EvaluationResult:
    summaries: list[dict[str, Any]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)


def evaluate_policies(
    cfg: Config,
    policies: dict[str, Policy],
    scenario: str,
    seeds: Sequence[int],
    keep_traces_for: Iterable[str] | None = None,
    include_essential_only: bool = True,
    trace_sink: Callable[[list[dict[str, Any]]], None] | None = None,
    hooks: dict[str, DayHook] | None = None,
) -> EvaluationResult:
    """Run every policy on every seed of one scenario.

    ``keep_traces_for``: policy names whose daily rows are kept/streamed
    (None = all). Rows are passed to ``trace_sink`` if given, otherwise kept in memory.
    """
    env = WaterEnv(cfg)
    keep = None if keep_traces_for is None else set(keep_traces_for)
    hooks = hooks or {}
    result = EvaluationResult()

    def emit(rows: list[dict[str, Any]], name: str) -> None:
        if keep is not None and name not in keep:
            return
        if trace_sink is not None:
            trace_sink(rows)
        else:
            result.traces.extend(rows)

    counterfactual: dict[int, list[dict[str, Any]]] = {}
    for seed in seeds:
        cf_rows = run_essential_only(env, seed, scenario)
        counterfactual[seed] = cf_rows
        if include_essential_only:
            attach_counterfactual(cf_rows, cf_rows)
            result.summaries.append(summarize_episode(cf_rows, cfg))
            emit(cf_rows, ESSENTIAL_ONLY)
    for name, policy in policies.items():
        for seed in seeds:
            rows = run_episode(env, policy, seed, scenario, hooks.get(name))
            attach_counterfactual(rows, counterfactual[seed])
            result.summaries.append(summarize_episode(rows, cfg))
            emit(rows, name)
    return result


# --------------------------------------------------------------------------- output


def git_commit() -> str:
    """Current commit id (with '-dirty' if the tree has changes), or 'unknown'."""
    try:
        base = ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT)]
        commit = subprocess.run(base + ["rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(base + ["status", "--porcelain"], capture_output=True, text=True, timeout=10).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def source_hash() -> str:
    """SHA-256 (first 16 hex digits) over the package sources and config files.

    Identifies the exact code that produced a result even when the working tree is not
    committed (``git_commit`` then ends in ``-dirty``).
    """
    import hashlib

    digest = hashlib.sha256()
    for path in sorted(list((ROOT / "smartwater").glob("*.py")) + list((ROOT / "configs").glob("*.json"))):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def run_metadata(cfg: Config, **extra: Any) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "source_hash": source_hash(),
        "python": sys.version.split()[0],
        "config_source": cfg.source,
        "config_overrides": list(cfg.overrides),
        "config": cfg.raw,
        "scenarios": {name: vars(sc) for name, sc in cfg.scenarios.items()},
        **extra,
    }


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as fh:  # type: ignore[operator]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


#: Per-decision columns only RL policies produce; baselines leave them empty in mixed traces.
RL_DECISION_FIELDS: tuple[str, ...] = ("state_index", "state_seen_in_training", "action_tried_in_training")


class GzipCsvSink:
    """Streams trace rows into a gzip-compressed CSV.

    The header is fixed by the first batch plus :data:`RL_DECISION_FIELDS`, so traces that
    mix baselines and RL agents share one schema (missing values are written empty).
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = gzip.open(path, "wt", newline="", encoding="utf-8")
        self._writer: csv.DictWriter | None = None

    def __call__(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        if self._writer is None:
            fields = list(rows[0].keys()) + [f for f in RL_DECISION_FIELDS if f not in rows[0]]
            self._writer = csv.DictWriter(self._fh, fieldnames=fields, restval="")
            self._writer.writeheader()
        self._writer.writerows(rows)

    def close(self) -> None:
        self._fh.close()


def read_trace_csv(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as fh:  # type: ignore[operator]
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--scenario", default="normal", help="scenario name or 'all'")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--include-baselines", action="store_true", help="evaluate the six rule-based baselines")
    parser.add_argument("--models", nargs="*", default=[], help="saved RL models (available from Phase 3)")
    parser.add_argument("--allow-test-seeds", action="store_true", help="permit held-out test seeds (Phase 5 only)")
    parser.add_argument("--allow-study2-test-seeds", action="store_true",
                        help="permit the Study 2 test seeds (configs/study2.json only; used once, after freezing)")
    parser.add_argument("--untried", choices=("allow", "mask"), default="allow",
                        help="RL policies: allow untried actions (Study 1) or choose only among tried ones (Study 2)")
    parser.add_argument("--unseen", choices=("random", "heuristic"), default="random",
                        help="RL policies in states never seen in training: random tie-break (Study 1) or heuristic_rule")
    parser.add_argument("--out", default="outputs/metrics/evaluation")
    parser.add_argument("--no-traces", action="store_true", help="do not write the daily trace file")
    args = parser.parse_args(argv)

    if not args.include_baselines and not args.models:
        raise SystemExit("nothing to evaluate: pass --include-baselines and/or --models <path> ...")
    cfg = config_from_args(args)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    guard_seeds(cfg, seeds, args.allow_test_seeds, args.allow_study2_test_seeds)
    scenarios = list(cfg.scenarios) if args.scenario == "all" else [args.scenario]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policies: dict[str, Policy] = dict(make_baselines(cfg)) if args.include_baselines else {}
    model_meta: dict[str, Any] = {}
    if args.models:
        from .agents import GreedyAgentPolicy, load_agent, model_base, model_files

        model_paths: list[Path] = []
        for m in args.models:  # wildcards are expanded here (PowerShell passes them through)
            if any(ch in m for ch in "*?["):
                model_paths += sorted(model_base(p) for p in Path().glob(m) if p.suffix == ".npz")
            else:
                model_paths.append(model_base(m))
        if not model_paths:
            raise SystemExit(f"no saved models match {args.models}")
        for path in model_paths:
            if not model_files(path)[0].exists():
                raise SystemExit(f"model file not found: {model_files(path)[0]}")
            agent, meta = load_agent(path, cfg)
            name = meta.get("name", path.name)
            if (args.untried, args.unseen) != ("allow", "random"):
                name = f"{name}|{args.untried}_{args.unseen}"
            policies[name] = GreedyAgentPolicy(cfg, agent, name, untried=args.untried, unseen=args.unseen)
            model_meta[name] = {k: meta[k] for k in ("algorithm", "alpha", "gamma", "training_seed", "episodes",
                                                     "experiment", "config_hash") if k in meta}
    sink = None if args.no_traces else GzipCsvSink(out / "daily.csv.gz")
    summaries: list[dict[str, Any]] = []
    try:
        for scenario in scenarios:
            res = evaluate_policies(cfg, policies, scenario, seeds, trace_sink=sink or (lambda rows: None))
            summaries.extend(res.summaries)
    finally:
        if sink is not None:
            sink.close()
    write_csv(out / "episodes.csv", summaries)
    metrics = list(HEADLINE_METRICS) + (["unseen_state_rate", "untried_action_rate"] if model_meta else [])
    table = aggregate(summaries, metrics)
    write_csv(out / "aggregate.csv", table)
    meta = run_metadata(cfg, scenarios=scenarios, episode_seeds=[seeds[0], seeds[-1]], policies=list(policies),
                        seed_range_name=cfg.seeds.classify(seeds[0]), models=model_meta,
                        primary_metric=f"discounted_return_ref (gamma_ref={cfg.reference_gamma})",
                        note="myopic_greedy uses the one-step simulation model; "
                             "essential_only_counterfactual is a diagnostic, not a policy; "
                             "RL policies are greedy (epsilon=0) on frozen Q-tables")
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"wrote {out}/episodes.csv, aggregate.csv{'' if args.no_traces else ', daily.csv.gz'}, run_metadata.json")
    print(f"primary metric: discounted return with gamma_ref = {cfg.reference_gamma}")
    print(f"{'scenario':<20} {'policy':<36} {'disc. return (ref)':>18} {'undisc.':>8} {'health':>7} "
          f"{'avoid.ess':>9} {'opt_srv':>7} {'unseen':>7}")
    for row in table:
        unseen = row.get("unseen_state_rate_mean")
        unseen_txt = "" if unseen is None or math.isnan(unseen) else f"{unseen:.3f}"
        print(
            f"{row['scenario']:<20} {row['policy']:<36} "
            f"{row['discounted_return_ref_mean']:>8.3f} +/- {row['discounted_return_ref_std']:<6.3f} "
            f"{row['undiscounted_return_mean']:>8.3f} {row['final_mean_health_mean']:>7.3f} "
            f"{row['avoidable_essential_shortfall_volume_mean']:>9.1f} {row['optional_served_frac_mean']:>7.3f} "
            f"{unseen_txt:>7}"
        )


if __name__ == "__main__":
    main()
