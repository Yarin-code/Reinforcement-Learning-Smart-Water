"""Phase 1.5 environment diagnostics and calibration criteria (docs/CALIBRATION.md).

Runs, on calibration seeds only:

* the six baselines, all 15 constant actions and the essential-only counterfactual
  in every scenario (identical exogenous conditions per seed);
* action-diversity and immediate-reward-spread measurements along the
  ``balanced_full`` reference trajectories;
* reward-component activity, state-feature occupancy and random-policy state coverage;
* the pre-registered pass/fail criteria C1-C5.

No RL agent is involved. Example::

    python -m smartwater.diagnostics --out outputs/diagnostics/original
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from .actions import action_parameters
from .baselines import BASELINE_NAMES, RandomPolicy, make_baselines, make_constant_policies
from .cli import add_config_args, config_from_args
from .config import Config
from .environment import Observation, WaterEnv, simulate_day
from .evaluate import (
    ESSENTIAL_ONLY,
    HEADLINE_METRICS,
    GzipCsvSink,
    evaluate_policies,
    run_episode,
    run_metadata,
    write_csv,
)
from .metrics import aggregate
from .rewards import REWARD_COMPONENTS
from .state_encoding import FEATURE_NAMES, encode_state, n_states, state_dims, state_features

REFERENCE_POLICY = "balanced_full"
STRESS_SCENARIOS = ("drought", "heatwave")

# Pre-registered thresholds (docs/CALIBRATION.md, Part A). Do not edit after seeing results.
CRITERIA: dict[str, dict[str, Any]] = {
    "C1": {"text": "essential-only emergency days, normal", "op": "<=", "threshold": 0.01},
    "C2": {"text": "balanced_full emergency days, max(drought, heatwave)", "op": ">=", "threshold": 0.01},
    "C3_low": {"text": "balanced_full scarcity days, normal (lower bound)", "op": ">=", "threshold": 0.10},
    "C3_high": {"text": "balanced_full scarcity days, normal (upper bound)", "op": "<=", "threshold": 0.60},
    "C4": {"text": "balanced_full spill days, normal", "op": "<=", "threshold": 0.33},
    "C5": {"text": "days with >= 2 distinct action outcomes, normal", "op": ">=", "threshold": 0.25},
}


# --------------------------------------------------------------------------- day-level probes


class ReferenceProbe:
    """Collects per-day diagnostics along the reference policy's trajectories."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.params = [action_parameters(cfg, a) for a in range(cfg.n_actions)]
        self.days = 0
        self.distinct_hist: Counter[int] = Counter()
        self.release_matters = 0  # days on which the three release fractions give different totals
        self.profile_matters_at_full = 0  # days on which profiles differ at 100 % release
        self.reward_spread_sum = 0.0
        self.reward_spread_max = 0.0
        self.feature_counts = [Counter() for _ in FEATURE_NAMES]

    def __call__(self, obs: Observation, info: dict[str, Any]) -> None:
        outcomes = []
        rewards = []
        for fraction, profile in self.params:
            res = simulate_day(self.cfg, obs, fraction, profile.weights)
            outcomes.append(tuple(round(x, 6) for x in res.optional_alloc + res.irrigation))
            rewards.append(res.reward.total)
        n_distinct = len(set(outcomes))
        self.distinct_hist[n_distinct] += 1
        n_profiles = len(self.cfg.profiles)
        totals_by_release = {round(sum(outcomes[r * n_profiles]), 6) for r in range(len(self.cfg.release_fractions))}
        self.release_matters += len(totals_by_release) > 1
        full = len(self.cfg.release_fractions) - 1
        self.profile_matters_at_full += len(set(outcomes[full * n_profiles:(full + 1) * n_profiles])) > 1
        spread = max(rewards) - min(rewards)
        self.reward_spread_sum += spread
        self.reward_spread_max = max(self.reward_spread_max, spread)
        for counter, value in zip(self.feature_counts, state_features(self.cfg, obs)):
            counter[value] += 1
        self.days += 1

    def result(self) -> dict[str, Any]:
        d = max(1, self.days)
        return {
            "days": self.days,
            "share_days_ge2_distinct_outcomes": sum(v for k, v in self.distinct_hist.items() if k >= 2) / d,
            "mean_distinct_outcomes": sum(k * v for k, v in self.distinct_hist.items()) / d,
            "distinct_outcomes_histogram": {str(k): v for k, v in sorted(self.distinct_hist.items())},
            "share_days_release_fraction_matters": self.release_matters / d,
            "share_days_profile_matters_at_full_release": self.profile_matters_at_full / d,
            "mean_immediate_reward_spread": self.reward_spread_sum / d,
            "max_immediate_reward_spread": self.reward_spread_max,
            "feature_occupancy": {
                name: {str(k): v / d for k, v in sorted(c.items())} for name, c in zip(FEATURE_NAMES, self.feature_counts)
            },
        }


def random_coverage(cfg: Config, scenarios: Sequence[str], seeds: Sequence[int]) -> dict[str, Any]:
    """Distinct tabular states visited by the random policy (and visit counts)."""
    env = WaterEnv(cfg, check=False)
    policy = RandomPolicy(cfg)
    overall: Counter[int] = Counter()
    per_scenario: dict[str, int] = {}
    feature_counts = [Counter() for _ in FEATURE_NAMES]
    total_days = 0
    for scenario in scenarios:
        visited: Counter[int] = Counter()

        def hook(obs: Observation, _info: dict[str, Any]) -> None:
            nonlocal total_days
            visited[encode_state(cfg, obs)] += 1
            for counter, value in zip(feature_counts, state_features(cfg, obs)):
                counter[value] += 1
            total_days += 1

        for seed in seeds:
            run_episode(env, policy, seed, scenario, hook)
        per_scenario[scenario] = len(visited)
        overall.update(visited)
    return {
        "episodes_per_scenario": len(seeds),
        "nominal_states": n_states(cfg),
        "distinct_states_visited_all_scenarios": len(overall),
        "distinct_states_visited_by_scenario": per_scenario,
        "states_visited_at_least_10_times": sum(1 for v in overall.values() if v >= 10),
        "share_nominal_states_visited": len(overall) / n_states(cfg),
        "feature_occupancy": {
            name: {str(k): v / max(1, total_days) for k, v in sorted(c.items())}
            for name, c in zip(FEATURE_NAMES, feature_counts)
        },
        "feature_values_never_seen": {
            name: [k for k in range(size) if c[k] == 0]
            for name, c, size in zip(FEATURE_NAMES, feature_counts, state_dims(cfg))
        },
    }


# --------------------------------------------------------------------------- criteria and summaries


def _share(summaries: list[dict[str, Any]], policy: str, scenario: str, metric: str) -> float:
    items = [s for s in summaries if s["policy"] == policy and s["scenario"] == scenario]
    days = sum(s["days"] for s in items)
    return sum(s[metric] for s in items) / days if days else float("nan")


def evaluate_criteria(summaries: list[dict[str, Any]], probes: dict[str, dict[str, Any]], scenarios: Sequence[str]) -> dict[str, Any]:
    stress = [s for s in STRESS_SCENARIOS if s in scenarios]
    values = {
        "C1": _share(summaries, ESSENTIAL_ONLY, "normal", "emergency_days"),
        "C2": max((_share(summaries, REFERENCE_POLICY, s, "emergency_days") for s in stress), default=float("nan")),
        "C3_low": _share(summaries, REFERENCE_POLICY, "normal", "scarcity_days"),
        "C3_high": _share(summaries, REFERENCE_POLICY, "normal", "scarcity_days"),
        "C4": _share(summaries, REFERENCE_POLICY, "normal", "spill_days"),
        "C5": probes["normal"]["share_days_ge2_distinct_outcomes"],
    }
    out: dict[str, Any] = {}
    for key, spec in CRITERIA.items():
        v = values[key]
        ok = (v <= spec["threshold"]) if spec["op"] == "<=" else (v >= spec["threshold"])
        out[key] = {**spec, "value": v, "pass": bool(ok and not math.isnan(v))}
    out["all_pass"] = all(v["pass"] for k, v in out.items() if k != "all_pass")
    out["stress_scenario_emergency_shares"] = {s: _share(summaries, REFERENCE_POLICY, s, "emergency_days") for s in stress}
    return out


def component_activity(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Share of days on which each reward component is non-zero, per scenario and policy."""
    rows = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for s in summaries:
        groups.setdefault((s["scenario"], s["policy"]), []).append(s)
    for (scenario, policy), items in groups.items():
        days = sum(i["days"] for i in items)
        row: dict[str, Any] = {"scenario": scenario, "policy": policy}
        for c in REWARD_COMPONENTS:
            row[f"share_days_nonzero_{c}"] = sum(i[f"days_nonzero_r_{c}"] for i in items) / days
            row[f"mean_episode_sum_{c}"] = sum(i[f"sum_r_{c}"] for i in items) / len(items)
        row["share_days_overwet"] = sum(i["overwet_days"] for i in items) / days
        row["share_days_health_weak"] = sum(i["health_weak_days"] for i in items) / days
        row["share_days_stress"] = sum(i["stress_days"] for i in items) / days
        rows.append(row)
    return rows


def paired_differences(summaries: list[dict[str, Any]], reference: str = REFERENCE_POLICY) -> list[dict[str, Any]]:
    """Per-seed paired return difference (policy - reference); valid because seeds share exogenous conditions."""
    by_key = {(s["scenario"], s["policy"], s["seed"]): s["undiscounted_return"] for s in summaries}
    rows = []
    for scenario in sorted({s["scenario"] for s in summaries}):
        for policy in sorted({s["policy"] for s in summaries if s["scenario"] == scenario}):
            diffs = [
                by_key[(scenario, policy, seed)] - by_key[(scenario, reference, seed)]
                for (sc, pol, seed) in by_key
                if sc == scenario and pol == policy and (scenario, reference, seed) in by_key
            ]
            n = len(diffs)
            if n < 2:
                continue
            mean = sum(diffs) / n
            sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
            rows.append({
                "scenario": scenario,
                "policy": policy,
                "n": n,
                "mean_diff_vs_reference": mean,
                "std_err": sd / math.sqrt(n),
                "share_seeds_better": sum(1 for d in diffs if d > 1e-9) / n,
                "share_seeds_worse": sum(1 for d in diffs if d < -1e-9) / n,
            })
    return rows


def run_diagnostics(
    cfg: Config,
    seeds: Sequence[int],
    scenarios: Sequence[str] | None = None,
    include_constants: bool = True,
    coverage_seeds: Sequence[int] = (),
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    scenarios = list(scenarios or cfg.scenarios)
    policies = dict(make_baselines(cfg))
    if include_constants:
        policies.update(make_constant_policies(cfg))
    summaries: list[dict[str, Any]] = []
    probes: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        probe = ReferenceProbe(cfg)
        sink = GzipCsvSink(trace_dir / f"daily_{scenario}.csv.gz") if trace_dir is not None else None
        try:
            res = evaluate_policies(
                cfg, policies, scenario, seeds,
                keep_traces_for=set(BASELINE_NAMES) | {ESSENTIAL_ONLY},
                trace_sink=sink or (lambda rows: None),
                hooks={REFERENCE_POLICY: probe},
            )
        finally:
            if sink is not None:
                sink.close()
        summaries.extend(res.summaries)
        probes[scenario] = probe.result()
    metrics = list(HEADLINE_METRICS) + ["agri_share_of_discretionary_demand", "mean_available", "irrigation_A_total",
                                         "irrigation_B_total", "optional_served_frac_A", "optional_served_frac_B"]
    return {
        "summaries": summaries,
        "aggregate": aggregate(summaries, metrics),
        "criteria": evaluate_criteria(summaries, probes, scenarios),
        "action_diversity": probes,
        "component_activity": component_activity(summaries),
        "paired_vs_balanced_full": paired_differences(summaries),
        "coverage": random_coverage(cfg, scenarios, coverage_seeds) if coverage_seeds else None,
    }


# --------------------------------------------------------------------------- report


def _fmt(v: Any, digits: int = 3) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.{digits}f}"
    return str(v)


def markdown_summary(result: dict[str, Any], cfg: Config, seeds: Sequence[int]) -> str:
    lines = [
        "# Phase 1.5 diagnostics (generated)",
        "",
        f"Config: `{cfg.source}` overrides={list(cfg.overrides)}; calibration seeds {seeds[0]}-{seeds[-1]}"
        f" ({len(seeds)} episodes per scenario).",
        "`myopic_greedy` uses the one-step simulation model. `essential_only_counterfactual` is a diagnostic"
        " replay, not a policy.",
        "",
        "## Pre-registered criteria",
        "",
        "| ID | Measure | Rule | Value | Pass |",
        "|---|---|---|---:|---|",
    ]
    for key, c in result["criteria"].items():
        if key.startswith("C"):
            lines.append(f"| {key} | {c['text']} | {c['op']} {c['threshold']:.2f} | {_fmt(c['value'])} | {'PASS' if c['pass'] else 'FAIL'} |")
    lines += ["", f"All criteria pass: **{result['criteria']['all_pass']}**", ""]

    lines += ["## Baselines by scenario (mean +/- std across episodes)", "",
              "| scenario | policy | return | final health | mean stress | ess. shortfall | avoidable ess. | opt. served | spill | spill days | scarcity days | final storage |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["aggregate"]:
        if row["policy"].startswith("const_"):
            continue
        lines.append(
            f"| {row['scenario']} | {row['policy']} | {_fmt(row['undiscounted_return_mean'])} +/- {_fmt(row['undiscounted_return_std'])} "
            f"| {_fmt(row['final_mean_health_mean'])} | {_fmt(row['mean_daily_stress_mean'])} | {_fmt(row['essential_shortfall_volume_mean'], 1)} "
            f"| {_fmt(row['avoidable_essential_shortfall_volume_mean'], 1)} | {_fmt(row['optional_served_frac_mean'])} "
            f"| {_fmt(row['total_spill_mean'], 0)} | {_fmt(row['spill_days_mean'], 1)} | {_fmt(row['scarcity_days_mean'], 1)} "
            f"| {_fmt(row['final_storage_mean'], 0)} |"
        )
    lines += ["", "## Paired return difference vs balanced_full (same seeds)", "",
              "| scenario | policy | mean diff | std err | seeds better | seeds worse |", "|---|---|---:|---:|---:|---:|"]
    for row in result["paired_vs_balanced_full"]:
        if row["policy"] == REFERENCE_POLICY:
            continue
        lines.append(f"| {row['scenario']} | {row['policy']} | {_fmt(row['mean_diff_vs_reference'])} | {_fmt(row['std_err'])} "
                     f"| {_fmt(row['share_seeds_better'], 2)} | {_fmt(row['share_seeds_worse'], 2)} |")
    lines += ["", "## Action diversity along balanced_full trajectories", "",
              "| scenario | days >=2 distinct | mean distinct | release matters | profile matters at 100% | mean reward spread | max reward spread |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for scenario, p in result["action_diversity"].items():
        lines.append(f"| {scenario} | {_fmt(p['share_days_ge2_distinct_outcomes'])} | {_fmt(p['mean_distinct_outcomes'], 2)} "
                     f"| {_fmt(p['share_days_release_fraction_matters'])} | {_fmt(p['share_days_profile_matters_at_full_release'])} "
                     f"| {_fmt(p['mean_immediate_reward_spread'], 4)} | {_fmt(p['max_immediate_reward_spread'], 4)} |")
    lines += ["", "## Reward-component activity (share of days non-zero; mean episode sum)", "",
              "| scenario | policy | " + " | ".join(REWARD_COMPONENTS) + " | overwet days | health-weak days |",
              "|---|---|" + "---:|" * (len(REWARD_COMPONENTS) + 2)]
    for row in result["component_activity"]:
        if row["policy"].startswith("const_"):
            continue
        cells = [f"{_fmt(row[f'share_days_nonzero_{c}'], 2)} ({_fmt(row[f'mean_episode_sum_{c}'], 2)})" for c in REWARD_COMPONENTS]
        lines.append(f"| {row['scenario']} | {row['policy']} | " + " | ".join(cells)
                     + f" | {_fmt(row['share_days_overwet'], 3)} | {_fmt(row['share_days_health_weak'], 3)} |")
    cov = result.get("coverage")
    if cov:
        lines += ["", "## Random-policy state coverage", "",
                  f"- nominal states: {cov['nominal_states']}; distinct visited (all scenarios, "
                  f"{cov['episodes_per_scenario']} episodes each): {cov['distinct_states_visited_all_scenarios']} "
                  f"({_fmt(cov['share_nominal_states_visited'])}); visited >= 10 times: {cov['states_visited_at_least_10_times']}",
                  f"- by scenario: {cov['distinct_states_visited_by_scenario']}",
                  f"- feature values never seen: {cov['feature_values_never_seen']}",
                  f"- feature occupancy: {json.dumps(cov['feature_occupancy'])}"]
    return "\n".join(lines) + "\n"


def write_outputs(result: dict[str, Any], cfg: Config, seeds: Sequence[int], out: Path, **meta: Any) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", result["summaries"])
    write_csv(out / "aggregate.csv", result["aggregate"])
    write_csv(out / "component_activity.csv", result["component_activity"])
    write_csv(out / "paired_vs_balanced_full.csv", result["paired_vs_balanced_full"])
    payload = {k: v for k, v in result.items() if k not in ("summaries", "aggregate")}
    (out / "diagnostics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(markdown_summary(result, cfg, seeds), encoding="utf-8")
    (out / "run_metadata.json").write_text(
        json.dumps(run_metadata(cfg, episode_seeds=[seeds[0], seeds[-1]], **meta), indent=2), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--out", default="outputs/diagnostics/original")
    parser.add_argument("--episodes", type=int, default=100, help="calibration episodes per scenario")
    parser.add_argument("--coverage-episodes", type=int, default=1000, help="random-policy episodes per scenario")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    seeds = cfg.seeds.episode_seeds("calibration", args.episodes)
    coverage_seeds = cfg.seeds.episode_seeds("calibration", args.coverage_episodes)
    out = Path(args.out)

    result = run_diagnostics(cfg, seeds, include_constants=True, coverage_seeds=coverage_seeds, trace_dir=out)
    write_outputs(result, cfg, seeds, out, coverage_seeds=[coverage_seeds[0], coverage_seeds[-1]],
                  note="Phase 1.5 diagnostics; calibration seeds only; no RL agent involved")
    if not args.no_figures:
        from .plots import diagnostics_figures

        diagnostics_figures(cfg, out, result)
    print((out / "summary.md").read_text(encoding="utf-8").split("## Baselines")[0])
    print(f"full report: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
