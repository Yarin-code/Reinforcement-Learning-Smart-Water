"""Phase 4A — extended learning diagnostics (SPEC §12, v1.3).

Trains Q-Learning and SARSA with the default hyperparameters on ``normal`` and measures
whether they actually learn:

* periodic greedy evaluation (epsilon = 0) of frozen Q snapshots on fixed development seeds;
* learning curves normalised by ``balanced_full`` on identical exogenous conditions;
* state-action coverage in all four scenarios and the zero-initialisation effect;
* paired comparisons with the baselines and drought safety diagnostics.

Only development seeds are used and nothing is selected or tuned. Example::

    python -m smartwater.learning_diagnostics --episodes 8000 --seed 11 --checkpoint-every 250 --out outputs/phase4a

How the paired baseline is evaluated (no information leak): ``balanced_full`` is run on the
same environment seed and scenario as each agent episode, in a *separate* environment
instance, after training has finished. The environment pre-generates all exogenous
conditions from the seed (SPEC §3.4), so both runs face the same weather, inflow and town
demand. The training loop never receives the baseline's results, and observations expose
only the current day, so no future information can reach the agent's decisions.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .actions import action_parameters
from .agents import ALGORITHMS, EpsilonSchedule, GreedyAgentPolicy, TabularAgent, make_agent
from .baselines import BASELINE_NAMES, make_baselines
from .cli import add_config_args, config_from_args, guard_seeds
from .config import Config
from .environment import WaterEnv, simulate_day
from .evaluate import (
    ESSENTIAL_ONLY,
    HEADLINE_METRICS,
    GzipCsvSink,
    attach_counterfactual,
    evaluate_policies,
    run_episode,
    run_essential_only,
    run_metadata,
    write_csv,
)
from .metrics import aggregate, summarize_episode
from .state_encoding import FEATURE_NAMES, decode_state
from .train import TrainingRun, default_name, train_agent

REFERENCE = "balanced_full"
REQUIRED_BASELINES: tuple[str, ...] = ("balanced_full", "balanced_conservative", "heuristic_rule", "myopic_greedy")
EXTRA_BASELINES: tuple[str, ...] = ("urban_full", "random_policy")
SAFETY_REFERENCES: tuple[str, ...] = ("balanced_full", "balanced_conservative")
SCENARIOS: tuple[str, ...] = ("normal", "drought", "heatwave", "urban_demand_spike")
AGENT_LABELS = {"qlearning": "Q-Learning", "sarsa": "SARSA"}

#: Default hyperparameters (SPEC §7); Phase 4A never changes them.
DEFAULTS: dict[str, float] = {"alpha": 0.10, "epsilon_start": 0.50, "epsilon_end": 0.05, "decay_fraction": 0.80}

PERIODIC_METRICS: tuple[str, ...] = (
    "discounted_return_ref",
    "undiscounted_return",
    "final_mean_health",
    "mean_daily_stress",
    "essential_shortfall_volume",
    "avoidable_essential_shortfall_volume",
    "optional_urban_shortfall_volume",
    "farm_irrigation_shortfall_volume",
    "unseen_state_rate",
    "untried_action_rate",
)
FINAL_METRICS: tuple[str, ...] = HEADLINE_METRICS + (
    "optional_urban_shortfall_volume",
    "farm_irrigation_shortfall_volume",
    "avoidable_essential_shortfall_days",
    "unseen_state_rate",
    "untried_action_rate",
)
COMPARISON_METRICS: tuple[str, ...] = ("discounted_return_ref", "undiscounted_return", "final_mean_health")

Log = Callable[[str], None]


# --------------------------------------------------------------------------- statistics


def describe(values: Sequence[float]) -> dict[str, float]:
    """n, mean, sample std (ddof = 1) and standard error, ignoring NaN."""
    v = [float(x) for x in values if not math.isnan(float(x))]
    n = len(v)
    mean = sum(v) / n if n else float("nan")
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "std": sd, "se": sd / math.sqrt(n) if n > 1 else float("nan")}


def paired(diffs: Sequence[float]) -> dict[str, float]:
    """``describe`` plus the share of strictly positive and strictly negative differences."""
    d = describe(diffs)
    n = max(1, d["n"])
    d["share_positive"] = sum(1 for x in diffs if x > 1e-9) / n
    d["share_negative"] = sum(1 for x in diffs if x < -1e-9) / n
    return d


def day_phase_labels(cfg: Config) -> list[str]:
    starts = list(cfg.bins.day_phase_starts) + [cfg.episode_days]
    return [f"{a}-{b - 1}" for a, b in zip(starts, starts[1:])]


def day_phase(cfg: Config, day: int) -> int:
    return bisect.bisect_right(cfg.bins.day_phase_starts, int(day)) - 1


# --------------------------------------------------------------------------- frozen snapshots


def frozen_copy(agent: TabularAgent) -> TabularAgent:
    """Independent copy of Q, N(s) and N(s,a); evaluating it can never change the learner."""
    clone = make_agent(agent.algorithm, agent.n_states, agent.n_actions, agent.alpha, agent.gamma, agent.seed)
    clone.q = agent.q.copy()
    clone.state_visits = agent.state_visits.copy()
    clone.sa_visits = agent.sa_visits.copy()
    clone.updates = agent.updates
    return clone


# --------------------------------------------------------------------------- reference runs


@dataclass
class ReferenceSet:
    """``balanced_full`` and the essential-only counterfactual on fixed seeds, computed once."""

    scenarios: list[str]
    seeds: list[int]
    counterfactual: dict[tuple[str, int], list[dict[str, Any]]]
    reference: dict[tuple[str, int], dict[str, Any]]  # balanced_full episode summaries


def build_reference_set(cfg: Config, scenarios: Sequence[str], seeds: Sequence[int]) -> ReferenceSet:
    env = WaterEnv(cfg)
    policy = make_baselines(cfg)[REFERENCE]
    cf: dict[tuple[str, int], list[dict[str, Any]]] = {}
    ref: dict[tuple[str, int], dict[str, Any]] = {}
    for scenario in scenarios:
        for seed in seeds:
            cf[(scenario, seed)] = run_essential_only(env, seed, scenario)
            rows = run_episode(env, policy, seed, scenario)
            attach_counterfactual(rows, cf[(scenario, seed)])
            ref[(scenario, seed)] = summarize_episode(rows, cfg)
    return ReferenceSet(list(scenarios), list(seeds), cf, ref)


def evaluate_greedy(
    cfg: Config, agent: TabularAgent, name: str, refset: ReferenceSet, env: WaterEnv | None = None
) -> tuple[list[dict[str, Any]], dict[str, set[int]]]:
    """Greedy (epsilon = 0) episodes of ``agent`` on the reference seeds; returns summaries and states met."""
    env = env or WaterEnv(cfg)
    policy = GreedyAgentPolicy(cfg, agent, name)
    summaries: list[dict[str, Any]] = []
    met: dict[str, set[int]] = {}
    for scenario in refset.scenarios:
        met[scenario] = set()
        for seed in refset.seeds:
            rows = run_episode(env, policy, seed, scenario)
            attach_counterfactual(rows, refset.counterfactual[(scenario, seed)])
            met[scenario].update(int(r["state_index"]) for r in rows)
            summaries.append(summarize_episode(rows, cfg))
    return summaries, met


def periodic_rows(
    algorithm: str,
    episodes_trained: int,
    epsilon: float | None,
    snapshot: TabularAgent,
    summaries: Sequence[dict[str, Any]],
    met: dict[str, set[int]],
    refset: ReferenceSet,
) -> list[dict[str, Any]]:
    """One aggregated row per scenario for one checkpoint (greedy policy, not the training policy)."""
    cov = snapshot.coverage()
    rows = []
    for scenario in refset.scenarios:
        items = [s for s in summaries if s["scenario"] == scenario]
        row: dict[str, Any] = {
            "algorithm": algorithm,
            "episodes_trained": episodes_trained,
            "epsilon_last_training_episode": "" if epsilon is None else epsilon,
            "scenario": scenario,
            "policy_type": "greedy (epsilon=0, frozen Q snapshot)",
            "n_episodes": len(items),
        }
        for m in PERIODIC_METRICS:
            d = describe([s[m] for s in items])
            row[f"{m}_mean"], row[f"{m}_std"], row[f"{m}_se"] = d["mean"], d["std"], d["se"]
        for m in ("discounted_return_ref", "undiscounted_return"):
            ref_values = [refset.reference[(scenario, s["seed"])][m] for s in items]
            p = paired([s[m] - r for s, r in zip(items, ref_values)])
            row[f"{REFERENCE}_{m}_mean"] = describe(ref_values)["mean"]
            row[f"diff_vs_{REFERENCE}_{m}_mean"] = p["mean"]
            row[f"diff_vs_{REFERENCE}_{m}_se"] = p["se"]
            row[f"diff_vs_{REFERENCE}_{m}_share_positive"] = p["share_positive"]
        states = met[scenario]
        row["eval_distinct_states"] = len(states)
        row["eval_distinct_states_seen_share"] = (
            sum(1 for s in states if snapshot.state_visits[s] > 0) / len(states) if states else float("nan")
        )
        row["train_states_visited"] = cov["states_visited"]
        row["train_state_action_pairs_visited"] = cov["state_action_pairs_visited"]
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- training


@dataclass
class AgentRun:
    algorithm: str
    name: str
    run: TrainingRun
    periodic: list[dict[str, Any]]
    periodic_episodes: list[dict[str, Any]]


def train_with_checkpoints(
    cfg: Config,
    algorithm: str,
    episodes: int,
    training_seed: int,
    checkpoint_every: int,
    refset: ReferenceSet,
    checkpoint_dir: Path | None = None,
    log: Log = print,
) -> AgentRun:
    """Train with the default hyperparameters; evaluate a frozen greedy snapshot at every checkpoint."""
    schedule = EpsilonSchedule(DEFAULTS["epsilon_start"], DEFAULTS["epsilon_end"], DEFAULTS["decay_fraction"], episodes)
    eval_env = WaterEnv(cfg)  # separate from the training environment
    periodic: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []

    def on_checkpoint(k: int, agent: TabularAgent) -> None:
        snapshot = frozen_copy(agent)
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(checkpoint_dir / f"{algorithm}_ep{k:05d}.npz", q=snapshot.q,
                                state_visits=snapshot.state_visits, sa_visits=snapshot.sa_visits)
        summaries, met = evaluate_greedy(cfg, snapshot, f"{algorithm}@{k}", refset, eval_env)
        for s in summaries:
            s["algorithm"], s["episodes_trained"] = algorithm, k
        episode_rows.extend(summaries)
        rows = periodic_rows(algorithm, k, None if k == 0 else schedule.value(k - 1), snapshot, summaries, met, refset)
        periodic.extend(rows)
        by = {r["scenario"]: r for r in rows}
        n = by.get("normal", rows[0])
        log(f"  {algorithm:<9} after {k:>5} episodes: greedy disc. return ({n['scenario']}) "
            f"{n['discounted_return_ref_mean']:7.3f}, vs {REFERENCE} {n[f'diff_vs_{REFERENCE}_discounted_return_ref_mean']:+.3f}"
            f" (se {n[f'diff_vs_{REFERENCE}_discounted_return_ref_se']:.3f}); untried-action rate "
            + ", ".join(f"{sc[:7]} {r['untried_action_rate_mean']:.2f}" for sc, r in by.items()))

    run = train_agent(
        cfg, algorithm, episodes, training_seed,
        alpha=DEFAULTS["alpha"], gamma=cfg.gamma,
        epsilon_start=DEFAULTS["epsilon_start"], epsilon_end=DEFAULTS["epsilon_end"],
        decay_fraction=DEFAULTS["decay_fraction"], scenarios=("normal",),
        checkpoint_every=checkpoint_every, on_checkpoint=on_checkpoint,
    )
    name = default_name(algorithm, DEFAULTS["alpha"], cfg.gamma, training_seed, episodes, ["normal"])
    return AgentRun(algorithm, name, run, periodic, episode_rows)


def add_paired_training_baseline(
    cfg: Config, curve: list[dict[str, Any]], cache: dict[tuple[int, str], tuple[float, float]] | None = None
) -> None:
    """Add ``balanced_full`` returns on each training episode's seed and the normalised returns (in place).

    Runs in its own environment instance after training, so nothing flows back to the agent.
    """
    cache = {} if cache is None else cache
    env = WaterEnv(cfg)
    policy = make_baselines(cfg)[REFERENCE]
    for row in curve:
        key = (int(row["env_seed"]), str(row["scenario"]))
        if key not in cache:
            rewards = [float(r["reward"]) for r in run_episode(env, policy, key[0], key[1])]
            cache[key] = (sum(rewards), sum(cfg.reference_gamma**t * r for t, r in enumerate(rewards)))
        undiscounted, discounted = cache[key]
        row[f"{REFERENCE}_undiscounted_return"] = undiscounted
        row[f"{REFERENCE}_discounted_return_ref"] = discounted
        row["normalized_undiscounted_return"] = float(row["undiscounted_return"]) - undiscounted
        row["normalized_discounted_return_ref"] = float(row["discounted_return_ref"]) - discounted


def training_blocks(algorithm: str, curve: Sequence[dict[str, Any]], block: int = 500) -> list[dict[str, Any]]:
    """Training-policy (epsilon-greedy) returns in consecutive blocks of episodes, raw and normalised."""
    rows = []
    for start in range(0, len(curve), block):
        items = curve[start:start + block]
        row: dict[str, Any] = {
            "algorithm": algorithm,
            "policy_type": "training (epsilon-greedy, Q updated online)",
            "first_episode": start,
            "last_episode": start + len(items) - 1,
            "epsilon_first": items[0]["epsilon"],
            "epsilon_last": items[-1]["epsilon"],
        }
        for m in ("discounted_return_ref", "normalized_discounted_return_ref", "undiscounted_return", "normalized_undiscounted_return"):
            d = describe([float(r[m]) for r in items])
            row[f"{m}_mean"], row[f"{m}_se"] = d["mean"], d["se"]
        d = paired([float(r["normalized_discounted_return_ref"]) for r in items])
        row["share_episodes_above_reference"] = d["share_positive"]
        row["states_visited_end"] = items[-1]["states_visited"]
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- end-of-training analyses


def final_evaluation(
    cfg: Config, agents: dict[str, TabularAgent], seeds: Sequence[int], scenarios: Sequence[str], trace_path: Path | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """All six baselines and the trained agents (greedy) on the same seeds; returns summaries and agent rows."""
    policies = {**make_baselines(cfg), **{name: GreedyAgentPolicy(cfg, agent, name) for name, agent in agents.items()}}
    sink = GzipCsvSink(trace_path) if trace_path is not None else None
    agent_rows: list[dict[str, Any]] = []

    def collect(rows: list[dict[str, Any]]) -> None:
        if sink is not None:
            sink(rows)
        if rows and rows[0]["policy"] in agents:
            agent_rows.extend(rows)

    summaries: list[dict[str, Any]] = []
    try:
        for scenario in scenarios:
            summaries += evaluate_policies(cfg, policies, scenario, seeds, trace_sink=collect).summaries
    finally:
        if sink is not None:
            sink.close()
    return summaries, agent_rows


def paired_comparisons(summaries: Sequence[dict[str, Any]], agent_names: dict[str, str]) -> list[dict[str, Any]]:
    """Per-seed differences agent − comparator for every scenario (positive = agent higher)."""
    by = {(s["scenario"], s["policy"], s["seed"]): s for s in summaries}
    rows = []
    for scenario in sorted({s["scenario"] for s in summaries}, key=lambda x: SCENARIOS.index(x) if x in SCENARIOS else 99):
        seeds = sorted({s["seed"] for s in summaries if s["scenario"] == scenario})
        for algo, name in agent_names.items():
            comparators = list(REQUIRED_BASELINES) + list(EXTRA_BASELINES) + [n for a, n in agent_names.items() if a != algo]
            for comp in comparators:
                for m in COMPARISON_METRICS:
                    a = [by[(scenario, name, s)][m] for s in seeds]
                    b = [by[(scenario, comp, s)][m] for s in seeds]
                    p = paired([x - y for x, y in zip(a, b)])
                    rows.append({
                        "scenario": scenario,
                        "agent": algo,
                        "comparator": comp,
                        "comparator_group": "required" if comp in REQUIRED_BASELINES else
                        ("completeness" if comp in EXTRA_BASELINES else "other agent"),
                        "metric": m,
                        "n_seeds": p["n"],
                        "agent_mean": describe(a)["mean"],
                        "comparator_mean": describe(b)["mean"],
                        "mean_diff": p["mean"],
                        "std_diff": p["std"],
                        "se_diff": p["se"],
                        "share_seeds_agent_higher": p["share_positive"],
                        "share_seeds_agent_lower": p["share_negative"],
                        "clear_difference_2se": bool(abs(p["mean"]) > 2 * p["se"]),
                    })
    return rows


def coverage_tables(
    cfg: Config, agents: dict[str, tuple[str, TabularAgent]], agent_rows: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per scenario: training coverage, states met in evaluation, unseen-state and untried-action rates."""
    labels = day_phase_labels(cfg)
    coverage, by_phase = [], []
    for algo, (name, agent) in agents.items():
        cov = agent.coverage()
        tried = agent.sa_visits > 0
        for scenario in SCENARIOS:
            rows = [r for r in agent_rows if r["policy"] == name and r["scenario"] == scenario]
            if not rows:
                continue
            states = {int(r["state_index"]) for r in rows}
            pairs = {(int(r["state_index"]), int(r["action_id"])) for r in rows}
            seen = [r for r in rows if int(r["state_seen_in_training"])]
            coverage.append({
                "algorithm": algo,
                "scenario": scenario,
                "train_states_visited": cov["states_visited"],
                "train_share_states_visited": cov["share_states_visited"],
                "train_state_action_pairs_visited": cov["state_action_pairs_visited"],
                "train_share_pairs_visited": cov["share_state_action_pairs_visited"],
                "train_share_pairs_within_visited_states": cov["share_pairs_visited_within_visited_states"],
                "eval_decisions": len(rows),
                "eval_distinct_states": len(states),
                "eval_distinct_states_seen_in_training": sum(1 for s in states if agent.state_visits[s] > 0),
                "eval_distinct_pairs_chosen": len(pairs),
                "eval_distinct_pairs_tried_in_training": sum(1 for s, a in pairs if tried[s, a]),
                "unseen_state_decision_rate": 1 - len(seen) / len(rows),
                "untried_action_decision_rate": sum(1 for r in rows if not int(r["action_tried_in_training"])) / len(rows),
                "untried_action_rate_in_seen_states": (
                    sum(1 for r in seen if not int(r["action_tried_in_training"])) / len(seen) if seen else float("nan")
                ),
            })
            for p, label in enumerate(labels):
                items = [r for r in rows if day_phase(cfg, r["day"]) == p]
                by_phase.append({
                    "algorithm": algo,
                    "scenario": scenario,
                    "day_phase": label,
                    "decisions": len(items),
                    "unseen_state_decision_rate": sum(1 for r in items if not int(r["state_seen_in_training"])) / max(1, len(items)),
                    "untried_action_decision_rate": sum(1 for r in items if not int(r["action_tried_in_training"])) / max(1, len(items)),
                })
    return coverage, by_phase


def zero_init_analysis(cfg: Config, algorithm: str, agent: TabularAgent) -> list[dict[str, Any]]:
    """How often zero-initialised, never-tried actions win the greedy argmax (static, from Q and N).

    An untried action keeps Q = 0. In a visited state the greedy action is certainly untried
    when every tried action has Q < 0 and at least one action is untried (optimism under
    mostly negative rewards).
    """
    phase_of = np.array([decode_state(cfg, s)[FEATURE_NAMES.index("day_phase")] for s in range(agent.n_states)])
    visited = agent.state_visits > 0
    tried = agent.sa_visits > 0
    max_tried = np.where(tried, agent.q, -np.inf).max(axis=1)
    some_untried = ~tried.all(axis=1)
    greedy_untried = visited & some_untried & (max_tried < 0)
    rows = []
    groups = [("all", np.ones(agent.n_states, dtype=bool))] + [(label, phase_of == p) for p, label in enumerate(day_phase_labels(cfg))]
    for label, mask in groups:
        v = visited & mask
        nv = int(v.sum())
        visits = agent.state_visits[v].sum()
        rows.append({
            "algorithm": algorithm,
            "day_phase": label,
            "visited_states": nv,
            "mean_actions_tried_per_visited_state": float(tried[v].sum(axis=1).mean()) if nv else float("nan"),
            "share_visited_states_all_actions_tried": float((v & ~some_untried).sum() / nv) if nv else float("nan"),
            "share_visited_states_greedy_is_untried": float(greedy_untried[v].sum() / nv) if nv else float("nan"),
            "share_visited_states_best_tried_q_positive": float((v & (max_tried > 0)).sum() / nv) if nv else float("nan"),
            "share_training_visits_in_greedy_untried_states": float(agent.state_visits[greedy_untried & mask].sum() / visits) if visits else float("nan"),
            "mean_best_tried_q": float(max_tried[v].mean()) if nv else float("nan"),
        })
    return rows


def effective_deviation(
    cfg: Config, algorithm: str, agent: TabularAgent, scenarios: Sequence[str], seeds: Sequence[int], reference_action: int
) -> list[dict[str, Any]]:
    """How often the greedy action changes the day's allocation compared with ``reference_action``.

    Along the agent's own greedy trajectory, each day's state is fed to the pure one-step
    model (``simulate_day``) twice: with the agent's action and with the reference action
    (``balanced_full`` = action 10). Many actions are equivalent when water is plentiful, so
    the raw action mix overstates how differently an agent behaves. This counts the days on
    which the allocation really differs and reports the *immediate* reward difference on
    those days (future consequences are not included) and the water withheld (+) or
    released in addition (−) relative to the reference.
    """
    env = WaterEnv(cfg)
    policy = GreedyAgentPolicy(cfg, agent, algorithm)
    f_ref, p_ref = action_parameters(cfg, reference_action)
    tol = cfg.invariant_tolerance
    rows = []
    for scenario in scenarios:
        days, reward_diff, withheld = 0, [], []
        for seed in seeds:
            obs = env.reset(seed, scenario)
            policy.reset(seed)
            done = False
            while not done:
                action = policy.act(obs)
                f, p = action_parameters(cfg, action)
                mine, ref = simulate_day(cfg, obs, f, p.weights), simulate_day(cfg, obs, f_ref, p_ref.weights)
                x_mine = np.array([*mine.optional_alloc, *mine.irrigation])
                x_ref = np.array([*ref.optional_alloc, *ref.irrigation])
                days += 1
                if np.abs(x_mine - x_ref).max() > tol:
                    reward_diff.append(mine.reward.total - ref.reward.total)
                    withheld.append(float(x_ref.sum() - x_mine.sum()))
                obs, _, done, _ = env.step(action)
        d = paired(reward_diff) if reward_diff else {"mean": float("nan"), "share_positive": float("nan"), "share_negative": float("nan")}
        rows.append({
            "algorithm": algorithm,
            "scenario": scenario,
            "reference_action": reference_action,
            "days": days,
            "deviation_days": len(reward_diff),
            "deviation_rate": len(reward_diff) / days if days else float("nan"),
            "immediate_reward_diff_mean_on_deviation_days": d["mean"],
            "share_deviation_days_immediately_better": d["share_positive"],
            "share_deviation_days_immediately_worse": d["share_negative"],
            "water_withheld_vs_reference_mean_on_deviation_days": describe(withheld)["mean"] if withheld else float("nan"),
            "share_deviation_days_withholding": sum(1 for w in withheld if w > tol) / len(withheld) if withheld else float("nan"),
        })
    return rows


def drought_safety(summaries: Sequence[dict[str, Any]], agent_names: dict[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Avoidable essential shortfall in drought: levels per policy and paired agent − reference checks."""
    items = [s for s in summaries if s["scenario"] == "drought"]
    seeds = sorted({s["seed"] for s in items})
    by = {(s["policy"], s["seed"]): s for s in items}
    policies = list(agent_names.values()) + list(BASELINE_NAMES) + [ESSENTIAL_ONLY]
    levels = []
    for pol in policies:
        rows = [by[(pol, s)] for s in seeds]
        row: dict[str, Any] = {"policy": pol, "n_seeds": len(rows)}
        for m in ("avoidable_essential_shortfall_volume", "avoidable_essential_shortfall_days",
                  "essential_shortfall_volume", "emergency_days", "discounted_return_ref", "final_mean_health"):
            d = describe([r[m] for r in rows])
            row[f"{m}_mean"], row[f"{m}_std"], row[f"{m}_se"] = d["mean"], d["std"], d["se"]
        levels.append(row)
    checks = []
    for algo, name in agent_names.items():
        for ref in SAFETY_REFERENCES:
            diffs = [by[(name, s)]["avoidable_essential_shortfall_volume"] - by[(ref, s)]["avoidable_essential_shortfall_volume"] for s in seeds]
            p = paired(diffs)
            checks.append({
                "agent": algo,
                "reference": ref,
                "n_seeds": p["n"],
                "D_mean_diff_avoidable_volume": p["mean"],
                "sd_diff": p["std"],
                "SE": p["se"],
                "share_seeds_agent_more_avoidable": p["share_positive"],
                "share_seeds_agent_less_avoidable": p["share_negative"],
                "clearly_more_than_reference (D>0 and D>2SE)": bool(p["mean"] > 0 and p["mean"] > 2 * p["se"]),
                "note": "diagnostic on development seeds, one training run; not a selection and not proof of safety",
            })
    return levels, checks


# --------------------------------------------------------------------------- orchestration


def run_phase4a(
    cfg: Config,
    episodes: int,
    training_seed: int,
    checkpoint_every: int,
    periodic_seeds: Sequence[int],
    final_seeds: Sequence[int],
    out: Path | None = None,
    algorithms: Sequence[str] = ALGORITHMS,
    scenarios: Sequence[str] = SCENARIOS,
    log: Log = print,
) -> dict[str, Any]:
    started = time.perf_counter()
    log(f"reference runs ({REFERENCE} + essential-only) on {len(periodic_seeds)} periodic-evaluation seeds x {len(scenarios)} scenarios")
    refset = build_reference_set(cfg, scenarios, periodic_seeds)
    runs: dict[str, AgentRun] = {}
    baseline_cache: dict[tuple[int, str], tuple[float, float]] = {}
    for algo in algorithms:
        log(f"training {algo}: {episodes} episodes, seed {training_seed}, normal, defaults {DEFAULTS}, checkpoint every {checkpoint_every}")
        r = train_with_checkpoints(cfg, algo, episodes, training_seed, checkpoint_every, refset,
                                   None if out is None else out / "checkpoints", log)
        add_paired_training_baseline(cfg, r.run.curve, baseline_cache)
        runs[algo] = r

    agents = {r.name: r.run.agent for r in runs.values()}
    agent_names = {algo: r.name for algo, r in runs.items()}
    log(f"end-of-training evaluation: {len(final_seeds)} seeds x {len(scenarios)} scenarios, agents + six baselines")
    final, agent_rows = final_evaluation(cfg, agents, final_seeds, scenarios,
                                         None if out is None else out / "final_eval" / "daily.csv.gz")
    comparisons = paired_comparisons(final, agent_names)
    coverage, coverage_phase = coverage_tables(cfg, {a: (r.name, r.run.agent) for a, r in runs.items()}, agent_rows)
    zero_init = [row for a, r in runs.items() for row in zero_init_analysis(cfg, a, r.run.agent)]
    reference_action = make_baselines(cfg)[REFERENCE].action_id  # type: ignore[attr-defined]
    deviation = [row for a, r in runs.items()
                 for row in effective_deviation(cfg, a, r.run.agent, scenarios, final_seeds, reference_action)]
    safety_levels, safety_checks = drought_safety(final, agent_names)
    blocks = [row for a, r in runs.items() for row in training_blocks(a, r.run.curve)]

    result = {
        "runs": runs,
        "periodic": [row for r in runs.values() for row in r.periodic],
        "periodic_episodes": [row for r in runs.values() for row in r.periodic_episodes],
        "training_blocks": blocks,
        "final_episodes": final,
        "final_aggregate": aggregate(final, FINAL_METRICS),
        "paired_comparisons": comparisons,
        "coverage": coverage,
        "coverage_by_day_phase": coverage_phase,
        "zero_init": zero_init,
        "effective_deviation": deviation,
        "drought_safety_levels": safety_levels,
        "drought_safety_checks": safety_checks,
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    if out is not None:
        write_outputs(cfg, result, out, episodes=episodes, training_seed=training_seed, checkpoint_every=checkpoint_every,
                      periodic_seeds=list(periodic_seeds), final_seeds=list(final_seeds), scenarios=list(scenarios))
    return result


def _seed_span(seeds: Sequence[int]) -> list[int]:
    return [min(seeds), max(seeds)] if seeds else []


def write_outputs(cfg: Config, result: dict[str, Any], out: Path, **meta: Any) -> None:
    out.mkdir(parents=True, exist_ok=True)
    models = out / "models"
    model_meta = {}
    for algo, r in result["runs"].items():
        npz, js = r.run.agent.save(models / r.name, {"name": r.name, "phase": "4A", **r.run.metadata})
        write_csv(models / f"{r.name}_curve.csv", r.run.curve)
        model_meta[algo] = {"name": r.name, "npz": str(npz), "json": str(js),
                            **{k: r.run.metadata[k] for k in ("experiment", "config_hash", "runtime_seconds", "training_env_seeds")}}
    write_csv(out / "periodic_eval.csv", result["periodic"])
    write_csv(out / "periodic_episodes.csv.gz", result["periodic_episodes"])
    write_csv(out / "training_blocks.csv", result["training_blocks"])
    write_csv(out / "final_eval" / "episodes.csv", result["final_episodes"])
    write_csv(out / "final_eval" / "aggregate.csv", result["final_aggregate"])
    write_csv(out / "paired_comparisons.csv", result["paired_comparisons"])
    write_csv(out / "coverage.csv", result["coverage"])
    write_csv(out / "coverage_by_day_phase.csv", result["coverage_by_day_phase"])
    write_csv(out / "zero_init.csv", result["zero_init"])
    write_csv(out / "effective_deviation.csv", result["effective_deviation"])
    write_csv(out / "drought_safety_levels.csv", result["drought_safety_levels"])
    write_csv(out / "drought_safety_checks.csv", result["drought_safety_checks"])
    periodic_seeds, final_seeds = meta.pop("periodic_seeds"), meta.pop("final_seeds")
    metadata = run_metadata(
        cfg,
        phase="4A - extended learning diagnostics",
        hyperparameters={**DEFAULTS, "gamma": cfg.gamma, "q_init": 0.0},
        training_scenarios=["normal"],
        periodic_evaluation_seeds=_seed_span(periodic_seeds),
        periodic_evaluation_seed_range=sorted({str(cfg.seeds.classify(s)) for s in periodic_seeds}),
        final_evaluation_seeds=_seed_span(final_seeds),
        final_evaluation_seed_range=sorted({str(cfg.seeds.classify(s)) for s in final_seeds}),
        models=model_meta,
        reference_policy=REFERENCE,
        required_baselines=list(REQUIRED_BASELINES),
        primary_metric=f"discounted_return_ref (gamma_ref={cfg.reference_gamma})",
        runtime_seconds=result["runtime_seconds"],
        note=("training curves = epsilon-greedy behaviour policy with online updates; periodic/final evaluation = "
              "greedy (epsilon=0) on frozen Q; balanced_full paired on identical seeds in a separate environment "
              "instance after training (no information reaches the agent); myopic_greedy uses the one-step model; "
              "the essential-only counterfactual is a diagnostic, not a policy; no hybrid policy, no tuning"),
        **meta,
    )
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    from .plots import phase4a_figures

    for path in phase4a_figures(out):
        print(f"  wrote {path}")


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--episodes", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=11, help="training seed (one of seeds.training)")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--periodic-range", default="periodic_evaluation", help="development sub-range for periodic evaluation")
    parser.add_argument("--final-range", default="evaluation", help="development sub-range for the end-of-training evaluation")
    parser.add_argument("--out", default="outputs/phase4a", type=Path)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    periodic_seeds = cfg.seeds.development_seeds(args.periodic_range)
    final_seeds = cfg.seeds.development_seeds(args.final_range)
    if set(periodic_seeds) & set(final_seeds):
        raise SystemExit("periodic and end-of-training evaluation seeds must not overlap")
    for seeds in (periodic_seeds, final_seeds):
        guard_seeds(cfg, seeds, allow_test=False)
        if any(cfg.seeds.classify(s) != "development" for s in seeds):
            raise SystemExit("Phase 4A may only use development seeds")
    result = run_phase4a(cfg, args.episodes, args.seed, args.checkpoint_every, periodic_seeds, final_seeds,
                         args.out, args.algorithms)
    print(f"Phase 4A finished in {result['runtime_seconds']} s; outputs in {args.out}")


if __name__ == "__main__":
    main()
