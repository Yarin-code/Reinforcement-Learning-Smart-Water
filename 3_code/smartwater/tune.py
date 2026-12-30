"""Phase 4B — hyperparameter tuning of tabular Q-Learning and SARSA (SPEC §12, §12.1).

Fixed protocol (approved 2026-11-26; nothing here is configurable from the command line):

* grid: algorithm ∈ {Q-Learning, SARSA} × α ∈ {0.05, 0.10, 0.20} × γ ∈ {0.90, 0.97, 0.99}
  × training seeds {11, 12, 13} = 18 configurations, 54 runs;
* each run: a fresh agent (Q = 0, zero visit counts), 8,000 episodes on ``normal``,
  ε 0.50 → 0.05 linearly over 6,400 episodes then 0.05; environment seed of episode i
  of run t is ``1,000,000·t + i``;
* evaluation: the final model only (no checkpoints, no early stopping), greedy (ε = 0)
  on a frozen Q with the existing tie-breaking (RNG base 778), on exactly the validation
  seeds 20000–20099 in ``normal`` (selection) and ``drought`` (safety gate), together
  with the six baselines and the essential-only counterfactual on the same seeds;
* safety gate (SPEC §12.1): per seed d_s = mean over the 3 runs of avoidable essential
  shortfall − ``balanced_full``'s; D = mean d_s, SE = sd(d_s, ddof=1)/√100; a
  configuration is rejected iff D > 0 and D > 2·SE. A configuration with any failed run
  (NaN, invariant violation, error) is ineligible; nothing is averaged partially,
  imputed or replaced;
* selection, per algorithm, among eligible configurations: highest mean
  ``discounted_return_ref`` (γ_ref = 0.97 for every policy) in ``normal`` over 3 runs ×
  100 seeds. Exact ties (before rounding): smaller α, then γ closer to 0.97, then smaller γ.

Stages (each reads the previous stage's files from ``--out``)::

    python -m smartwater.tune --stage train       # 54 runs  -> runs/, manifest.csv
    python -m smartwater.tune --stage evaluate    # saved models + baselines -> eval/
    python -m smartwater.tune --stage summarize   # recompute from daily traces, gate, selection, figures
    python -m smartwater.tune --stage all         # the three in order

Test seeds (30000–30199) are refused unconditionally; calibration and development seeds
are refused for evaluation. ``myopic_greedy`` uses the one-step simulation model.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from .agents import GreedyAgentPolicy, TabularAgent, load_agent
from .baselines import BASELINE_NAMES, make_baselines
from .config import Config, load_config
from .evaluate import (
    ESSENTIAL_ONLY,
    GzipCsvSink,
    evaluate_policies,
    git_commit,
    read_trace_csv,
    run_metadata,
    source_hash,
    write_csv,
)
from .metrics import summarize_episode
from .train import config_hash, default_name, train_agent

ALGORITHMS: tuple[str, ...] = ("qlearning", "sarsa")
ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20)
GAMMAS: tuple[float, ...] = (0.90, 0.97, 0.99)
TRAINING_SEEDS: tuple[int, ...] = (11, 12, 13)
EPISODES = 8000
EPSILON_START, EPSILON_END, DECAY_FRACTION = 0.50, 0.05, 0.80
TRAINING_SCENARIOS: tuple[str, ...] = ("normal",)
SELECTION_SCENARIO = "normal"
GATE_SCENARIO = "drought"
EVAL_SCENARIOS: tuple[str, ...] = (SELECTION_SCENARIO, GATE_SCENARIO)
REFERENCE = "balanced_full"
CONTEXT_REFERENCE = "balanced_conservative"
SELECTION_METRIC = "discounted_return_ref"
GATE_METRIC = "avoidable_essential_shortfall_volume"
GAMMA_PREFERENCE = 0.97  # tie-break: γ closest to this value
COMPARISON_METRICS: tuple[str, ...] = (
    "discounted_return_ref",
    "undiscounted_return",
    "final_mean_health",
    "avoidable_essential_shortfall_volume",
)
TAG_FIELDS: tuple[str, ...] = ("policy_kind", "run_id", "config_id", "algorithm", "alpha", "gamma", "training_seed")
APPROVED_CONFIG_LABEL = "calibrated-K700"

RULE_TEXT = (
    "Per algorithm, among eligible configurations: highest mean discounted_return_ref (gamma_ref = 0.97) on "
    "validation seeds 20000-20099 in 'normal', averaged over the 3 training runs (equal weight, 3 x 100 episodes). "
    "Exact ties before rounding: smaller alpha, then gamma closer to 0.97, then smaller gamma."
)
GATE_TEXT = (
    "SPEC 12.1 on 'drought', validation seeds 20000-20099: d_s = mean over the 3 runs of avoidable essential "
    "shortfall minus balanced_full's; D = mean(d_s), SE = sd(d_s, ddof=1)/sqrt(100); reject iff D > 0 and D > 2*SE. "
    "A configuration with any failed run is ineligible (no partial averaging, imputation or seed replacement). "
    "Non-degradation diagnostic against balanced_full, not proof of safety."
)

Log = Callable[[str], None]


class SeedPolicyError(ValueError):
    """Raised when evaluation seeds violate the Phase 4B seed policy."""


# --------------------------------------------------------------------------- grid


@dataclass(frozen=True)
class RunSpec:
    algorithm: str
    alpha: float
    gamma: float
    training_seed: int
    episodes: int = EPISODES

    @property
    def config_id(self) -> str:
        return f"{self.algorithm}_a{self.alpha:g}_g{self.gamma:g}"

    @property
    def run_id(self) -> str:
        return default_name(self.algorithm, self.alpha, self.gamma, self.training_seed, self.episodes, ["normal"])

    def tags(self) -> dict[str, Any]:
        return {"policy_kind": "rl", "run_id": self.run_id, "config_id": self.config_id, "algorithm": self.algorithm,
                "alpha": self.alpha, "gamma": self.gamma, "training_seed": self.training_seed}


def make_grid(
    episodes: int = EPISODES,
    algorithms: Sequence[str] = ALGORITHMS,
    alphas: Sequence[float] = ALPHAS,
    gammas: Sequence[float] = GAMMAS,
    seeds: Sequence[int] = TRAINING_SEEDS,
) -> list[RunSpec]:
    """All runs in a fixed order: algorithm, α, γ, training seed."""
    return [RunSpec(a, float(al), float(g), int(s), int(episodes)) for a in algorithms for al in alphas for g in gammas for s in seeds]


def configurations(grid: Sequence[RunSpec]) -> dict[str, list[RunSpec]]:
    """config_id -> its runs (training-seed order), in grid order."""
    out: dict[str, list[RunSpec]] = {}
    for spec in grid:
        out.setdefault(spec.config_id, []).append(spec)
    return out


# --------------------------------------------------------------------------- seed policy


def check_tuning_seeds(cfg: Config, seeds: Iterable[int], mode: str = "validation") -> list[int]:
    """Enforce the Phase 4B evaluation seeds.

    ``mode="validation"`` (the CLI) requires exactly 20000–20099 in order. ``mode="unit_tests"``
    (tests only) accepts unit-test seeds. Test seeds are refused in every mode, as are
    calibration, development and training-episode seeds.
    """
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SeedPolicyError("no evaluation seeds given")
    if mode not in ("validation", "unit_tests"):
        raise SeedPolicyError(f"unknown seed mode {mode!r}")
    for s in seeds:
        kind = cfg.seeds.classify(s)
        if kind == "test":
            raise SeedPolicyError(f"test seed {s} refused: test seeds are reserved for Phase 5")
        if kind != mode:
            raise SeedPolicyError(f"seed {s} lies in range {kind!r}; this evaluation may use {mode!r} seeds only")
    if len(set(seeds)) != len(seeds):
        raise SeedPolicyError("duplicate evaluation seeds")
    if mode == "validation" and seeds != cfg.seeds.episode_seeds("validation"):
        raise SeedPolicyError("Phase 4B must evaluate on exactly the validation seeds 20000-20099, in order")
    return seeds


# --------------------------------------------------------------------------- helpers


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()[:16]


def describe(values: Sequence[float]) -> dict[str, float]:
    """n, mean, sample std (ddof = 1) and standard error. Values must be finite."""
    v = [float(x) for x in values]
    n = len(v)
    mean = sum(v) / n if n else float("nan")
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "std": sd, "se": sd / math.sqrt(n) if n > 1 else float("nan")}


def gate_rejects(d_mean: float, se: float) -> bool:
    """SPEC §12.1: reject iff D > 0 and D > 2·SE (strict; D == 2·SE is not rejected)."""
    return bool(d_mean > 0 and d_mean > 2 * se)


def environment_versions() -> dict[str, str]:
    import matplotlib

    return {"python": sys.version.split()[0], "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform()}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


# --------------------------------------------------------------------------- stage 1: training


def train_run(cfg: Config, spec: RunSpec, out: Path, phase: str = "4B") -> dict[str, Any]:
    """Train one run from scratch and save Q, N(s), N(s,a), metadata and the learning curve.

    Any exception is recorded in the returned manifest row (status "failed"); the run is never
    retried with another seed. ``phase`` is only written into the model metadata (Phase 4C
    reuses this function with ``phase="4C"``); training itself does not depend on it.
    """
    runs_dir = out / "runs"
    row: dict[str, Any] = {
        "run_id": spec.run_id, "config_id": spec.config_id, "algorithm": spec.algorithm, "alpha": spec.alpha,
        "gamma": spec.gamma, "training_seed": spec.training_seed, "episodes": spec.episodes,
        "env_seed_first": cfg.seeds.training_episode_seed(spec.training_seed, 0),
        "env_seed_last": cfg.seeds.training_episode_seed(spec.training_seed, spec.episodes - 1),
        "status": "", "error": "", "training_seconds": "", "q_sha256": "", "counts_sha256": "",
        "states_visited": "", "state_action_pairs_visited": "", "final_epsilon": "",
        "model_npz": "", "model_json": "", "curve_csv": "",
    }
    try:
        run = train_agent(cfg, spec.algorithm, spec.episodes, spec.training_seed, alpha=spec.alpha, gamma=spec.gamma,
                          epsilon_start=EPSILON_START, epsilon_end=EPSILON_END, decay_fraction=DECAY_FRACTION,
                          scenarios=TRAINING_SCENARIOS)
        agent = run.agent
        if (agent.algorithm, agent.alpha, agent.gamma) != (spec.algorithm, spec.alpha, spec.gamma):
            raise RuntimeError("trained agent does not carry the requested algorithm/alpha/gamma")
        if agent.state_visits.sum() != spec.episodes * cfg.episode_days:
            raise RuntimeError("visit counts do not match a fresh agent trained for the requested episodes")
        npz, js = agent.save(runs_dir / spec.run_id, {"name": spec.run_id, "phase": phase, "config_id": spec.config_id,
                                                    **run.metadata})
        curve = runs_dir / f"{spec.run_id}_curve.csv"
        write_csv(curve, run.curve)
        cov = agent.coverage()
        row.update(status="ok", training_seconds=run.metadata["runtime_seconds"], q_sha256=array_sha256(agent.q),
                   counts_sha256=array_sha256(agent.state_visits, agent.sa_visits), states_visited=cov["states_visited"],
                   state_action_pairs_visited=cov["state_action_pairs_visited"], final_epsilon=run.curve[-1]["epsilon"],
                   model_npz=_rel(npz, out), model_json=_rel(js, out), curve_csv=_rel(curve, out))
    except Exception as exc:  # recorded, never hidden or replaced
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    return row


def train_stage(cfg: Config, grid: Sequence[RunSpec], out: Path, log: Log = print, command: str = "") -> list[dict[str, Any]]:
    manifest_path = out / "manifest.csv"
    if manifest_path.exists():
        raise SystemExit(f"{manifest_path} already exists: re-running the training grid needs separate approval")
    out.mkdir(parents=True, exist_ok=True)
    started, t0 = _now(), time.perf_counter()
    rows: list[dict[str, Any]] = []
    for i, spec in enumerate(grid, 1):
        row = train_run(cfg, spec, out)
        rows.append(row)
        write_csv(manifest_path, rows)  # rewritten after every run, so a crash leaves a complete record so far
        extra = (f"{row['training_seconds']} s, {row['states_visited']} states" if row["status"] == "ok" else row["error"])
        log(f"  [{i:>2}/{len(grid)}] {spec.run_id:<42} {row['status']:<6} {extra}")
    _write_json(out / "metadata_train.json", {
        "stage": "train", "started_utc": started, "finished_utc": _now(), "wall_seconds": round(time.perf_counter() - t0, 1),
        "command": command, "git_commit": git_commit(), "source_hash": source_hash(), "config_hash": config_hash(cfg),
        "versions": environment_versions(), "runs_planned": len(grid),
        "runs_ok": sum(r["status"] == "ok" for r in rows), "runs_failed": sum(r["status"] != "ok" for r in rows),
    })
    return rows


# --------------------------------------------------------------------------- stage 2: evaluation


def load_trained(cfg: Config, out: Path, manifest: Sequence[dict[str, Any]]) -> dict[str, tuple[RunSpec, TabularAgent]]:
    """Load every successfully trained model and check it against its manifest row and the config."""
    loaded: dict[str, tuple[RunSpec, TabularAgent]] = {}
    for row in manifest:
        if row["status"] != "ok":
            continue
        spec = RunSpec(row["algorithm"], float(row["alpha"]), float(row["gamma"]), int(row["training_seed"]), int(row["episodes"]))
        if spec.run_id != row["run_id"]:
            raise ValueError(f"manifest row {row['run_id']} does not match its parameters")
        agent, meta = load_agent(out / row["model_npz"], cfg)
        checks = {
            "algorithm": (meta.get("algorithm"), spec.algorithm),
            "alpha": (meta.get("alpha"), spec.alpha),
            "gamma": (meta.get("gamma"), spec.gamma),
            "training_seed": (meta.get("training_seed"), spec.training_seed),
            "episodes": (meta.get("episodes"), spec.episodes),
            "experiment": (meta.get("experiment"), "primary-normal"),
            "training_scenarios": (meta.get("training_scenarios"), list(TRAINING_SCENARIOS)),
            "epsilon_start": (meta.get("epsilon_schedule", {}).get("start"), EPSILON_START),
            "epsilon_end": (meta.get("epsilon_schedule", {}).get("end"), EPSILON_END),
            "decay_fraction": (meta.get("epsilon_schedule", {}).get("decay_fraction"), DECAY_FRACTION),
            "config_label": (meta.get("config_label"), cfg.raw.get("config_label")),
            "config_hash": (meta.get("config_hash"), config_hash(cfg)),
            "q_sha256": (array_sha256(agent.q), row["q_sha256"]),
            "counts_sha256": (array_sha256(agent.state_visits, agent.sa_visits), row["counts_sha256"]),
            "agent_alpha": (agent.alpha, spec.alpha),
            "agent_gamma": (agent.gamma, spec.gamma),
        }
        bad = [k for k, (a, b) in checks.items() if a != b]
        if bad:
            raise ValueError(f"{spec.run_id}: saved model does not match its manifest/config in {bad}")
        if not np.isfinite(agent.q).all():
            raise ValueError(f"{spec.run_id}: Q-table contains non-finite values")
        loaded[spec.run_id] = (spec, agent)
    return loaded


def policy_tags(cfg: Config, trained: dict[str, tuple[RunSpec, TabularAgent]]) -> dict[str, dict[str, Any]]:
    empty = {k: "" for k in TAG_FIELDS}
    tags = {name: {**empty, "policy_kind": "baseline"} for name in make_baselines(cfg)}
    tags[ESSENTIAL_ONLY] = {**empty, "policy_kind": "counterfactual"}
    tags.update({rid: spec.tags() for rid, (spec, _) in trained.items()})
    return tags


def evaluate_trained(
    cfg: Config, trained: dict[str, tuple[RunSpec, TabularAgent]], seeds: Sequence[int], out: Path | None
) -> list[dict[str, Any]]:
    """Greedy evaluation of every trained model with the six baselines and the counterfactual, on shared seeds."""
    before = {rid: array_sha256(a.q, a.state_visits, a.sa_visits) for rid, (_, a) in trained.items()}
    policies: dict[str, Any] = dict(make_baselines(cfg))
    policies.update({rid: GreedyAgentPolicy(cfg, agent, rid) for rid, (_, agent) in trained.items()})
    tags = policy_tags(cfg, trained)
    summaries: list[dict[str, Any]] = []
    for scenario in EVAL_SCENARIOS:
        sink = GzipCsvSink(out / "eval" / f"daily_{scenario}.csv.gz") if out is not None else None

        def tagged(rows: list[dict[str, Any]], sink: GzipCsvSink | None = sink) -> None:
            if sink is not None and rows:
                t = tags[rows[0]["policy"]]
                sink([{**r, **t} for r in rows])

        try:
            res = evaluate_policies(cfg, policies, scenario, seeds, trace_sink=tagged)
        finally:
            if sink is not None:
                sink.close()
        summaries += [{**s, **tags[s["policy"]]} for s in res.summaries]
    after = {rid: array_sha256(a.q, a.state_visits, a.sa_visits) for rid, (_, a) in trained.items()}
    changed = [rid for rid in before if before[rid] != after[rid]]
    if changed:
        raise RuntimeError(f"evaluation changed Q or visit counts of {changed}")
    return summaries


def evaluate_stage(cfg: Config, seeds: Sequence[int], out: Path, log: Log = print, command: str = "",
                   seed_mode: str = "validation") -> list[dict[str, Any]]:
    seeds = check_tuning_seeds(cfg, seeds, seed_mode)  # enforced at the entry of the evaluation path
    manifest = read_trace_csv(out / "manifest.csv")
    started, t0 = _now(), time.perf_counter()
    trained = load_trained(cfg, out, manifest)
    log(f"  loaded and verified {len(trained)} of {len(manifest)} models; evaluating on {len(seeds)} seeds x {EVAL_SCENARIOS}")
    summaries = evaluate_trained(cfg, trained, seeds, out)
    write_csv(out / "eval" / "episodes.csv", summaries)
    _write_json(out / "metadata_evaluate.json", {
        "stage": "evaluate", "started_utc": started, "finished_utc": _now(), "wall_seconds": round(time.perf_counter() - t0, 1),
        "command": command, "git_commit": git_commit(), "source_hash": source_hash(), "config_hash": config_hash(cfg),
        "versions": environment_versions(), "models_evaluated": len(trained), "scenarios": list(EVAL_SCENARIOS),
        "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "seed_range": cfg.seeds.classify(seeds[0]),
        "policies": sorted(set(s["policy"] for s in summaries)), "q_unchanged_by_evaluation": True,
    })
    return summaries


# --------------------------------------------------------------------------- stage 3: recompute, gate, select


def _stream_episodes(path: Path) -> Iterator[list[dict[str, str]]]:
    """Yield one episode's daily rows at a time (rows of an episode are contiguous in the trace)."""
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        buf: list[dict[str, str]] = []
        key = None
        for row in csv.DictReader(fh):
            k = (row["policy"], row["seed"])
            if buf and k != key:
                yield buf
                buf = []
            key = k
            buf.append(row)
        if buf:
            yield buf


def recompute_episodes(cfg: Config, out: Path) -> list[dict[str, Any]]:
    """Episode summaries recomputed from the raw daily traces alone."""
    summaries: list[dict[str, Any]] = []
    for scenario in EVAL_SCENARIOS:
        for rows in _stream_episodes(out / "eval" / f"daily_{scenario}.csv.gz"):
            s = summarize_episode(rows, cfg)
            s["seed"] = int(rows[0]["seed"])
            first = rows[0]
            for k in TAG_FIELDS:
                s[k] = first[k]
            if first["policy_kind"] == "rl":
                s["alpha"], s["gamma"], s["training_seed"] = float(first["alpha"]), float(first["gamma"]), int(first["training_seed"])
            summaries.append(s)
    return summaries


def compare_with_stored(stored: Sequence[dict[str, str]], recomputed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Every numeric field of the stored episode table versus the recomputation (exact match expected)."""
    index = {(r["scenario"], r["policy"], int(r["seed"])): r for r in stored}
    if len(index) != len(recomputed) or len(stored) != len(recomputed):
        raise ValueError(f"episode counts differ: stored {len(stored)}, recomputed {len(recomputed)}")
    compared, max_abs, mismatches = 0, 0.0, []
    for s in recomputed:
        st = index[(s["scenario"], s["policy"], int(s["seed"]))]
        for k, v in s.items():
            if k in TAG_FIELDS or not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            a, b = float(st[k]), float(v)
            compared += 1
            if math.isnan(a) and math.isnan(b):
                continue
            diff = abs(a - b)
            max_abs = max(max_abs, diff)
            if diff > 1e-12 * max(1.0, abs(b)):
                mismatches.append((s["scenario"], s["policy"], s["seed"], k, a, b))
    return {"episodes": len(recomputed), "values_compared": compared, "max_abs_difference": max_abs,
            "mismatches": len(mismatches), "examples": mismatches[:5]}


class EpisodeIndex:
    """Episode summaries indexed by (scenario, policy) for fast per-seed lookups."""

    def __init__(self, summaries: Iterable[dict[str, Any]]) -> None:
        self._groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for s in summaries:
            self._groups.setdefault((str(s["scenario"]), str(s["policy"])), []).append(s)

    def values(self, scenario: str, policy: str, metric: str) -> dict[int, float]:
        return {int(s["seed"]): float(s[metric]) for s in self._groups.get((scenario, policy), [])}


def _values(index: EpisodeIndex, scenario: str, policy: str, metric: str) -> dict[int, float]:
    return index.values(scenario, policy, metric)


def _stats_fields(prefix: str, d: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_mean": d["mean"], f"{prefix}_se": d["se"]}


def config_statistics(
    summaries: Sequence[dict[str, Any]], manifest: Sequence[dict[str, Any]], grid: Sequence[RunSpec], seeds: Sequence[int]
) -> list[dict[str, Any]]:
    """One row per configuration: eligibility, selection score with seed-level SE, gate statistics, context."""
    idx = EpisodeIndex(summaries)
    status = {r["run_id"]: r for r in manifest}
    seeds = list(seeds)
    ref_normal = _values(idx,SELECTION_SCENARIO, REFERENCE, SELECTION_METRIC)
    ref_gate = _values(idx,GATE_SCENARIO, REFERENCE, GATE_METRIC)
    ctx_gate = _values(idx,GATE_SCENARIO, CONTEXT_REFERENCE, GATE_METRIC)
    rows = []
    for config_id, specs in configurations(grid).items():
        s0 = specs[0]
        row: dict[str, Any] = {"config_id": config_id, "algorithm": s0.algorithm, "alpha": s0.alpha, "gamma": s0.gamma,
                               "training_seeds": " ".join(str(s.training_seed) for s in specs)}
        failed = [s.run_id for s in specs if status.get(s.run_id, {}).get("status") != "ok"]
        row["runs_ok"] = len(specs) - len(failed)
        per_run: dict[str, dict[str, dict[int, float]]] = {}
        missing_eval = []
        for s in specs:
            if s.run_id in failed:
                continue
            per_run[s.run_id] = {}
            for scenario, metric in ((SELECTION_SCENARIO, SELECTION_METRIC), (SELECTION_SCENARIO, "undiscounted_return"),
                                     (SELECTION_SCENARIO, "final_mean_health"), (SELECTION_SCENARIO, "untried_action_rate"),
                                     (SELECTION_SCENARIO, "unseen_state_rate"), (GATE_SCENARIO, GATE_METRIC),
                                     (GATE_SCENARIO, SELECTION_METRIC), (GATE_SCENARIO, "untried_action_rate"),
                                     (GATE_SCENARIO, "unseen_state_rate")):
                vals = _values(idx,scenario, s.run_id, metric)
                if sorted(vals) != sorted(seeds) or not all(math.isfinite(v) for v in vals.values()):
                    missing_eval.append(f"{s.run_id}:{scenario}:{metric}")
                per_run[s.run_id][f"{scenario}:{metric}"] = vals
        if failed or missing_eval:
            reasons = []
            if failed:
                reasons.append("failed run(s): " + ", ".join(failed))
            if missing_eval:
                reasons.append(f"incomplete or non-finite evaluation ({len(missing_eval)} series)")
            row.update(eligible=False, gate_rejected="", reason="ineligible: " + "; ".join(reasons))
            rows.append(row)
            continue

        def seed_means(key: str) -> list[float]:
            # unit of analysis: the seed, after averaging the 3 training runs with equal weight
            return [sum(per_run[s.run_id][key][seed] for s in specs) / len(specs) for seed in seeds]

        sel = seed_means(f"{SELECTION_SCENARIO}:{SELECTION_METRIC}")
        d_sel = describe(sel)
        run_means = [describe([per_run[s.run_id][f"{SELECTION_SCENARIO}:{SELECTION_METRIC}"][seed] for seed in seeds])["mean"]
                     for s in specs]
        row.update(score=d_sel["mean"], score_se=d_sel["se"])
        for s, m in zip(specs, run_means):
            row[f"run_mean_seed{s.training_seed}"] = m
        row["sd_between_run_means"] = describe(run_means)["std"]
        row["balanced_full_normal_mean"] = describe([ref_normal[seed] for seed in seeds])["mean"]
        row.update(_stats_fields("diff_vs_balanced_full_normal", describe([m - ref_normal[seed] for m, seed in zip(sel, seeds)])))
        row["normal_undiscounted_mean"] = describe(seed_means(f"{SELECTION_SCENARIO}:undiscounted_return"))["mean"]
        row["normal_final_health_mean"] = describe(seed_means(f"{SELECTION_SCENARIO}:final_mean_health"))["mean"]
        row["normal_untried_action_rate"] = describe(seed_means(f"{SELECTION_SCENARIO}:untried_action_rate"))["mean"]
        row["normal_unseen_state_rate"] = describe(seed_means(f"{SELECTION_SCENARIO}:unseen_state_rate"))["mean"]
        avoid = seed_means(f"{GATE_SCENARIO}:{GATE_METRIC}")
        gate = describe([a - ref_gate[seed] for a, seed in zip(avoid, seeds)])
        ctx = describe([a - ctx_gate[seed] for a, seed in zip(avoid, seeds)])
        rejected = gate_rejects(gate["mean"], gate["se"])
        row.update(drought_avoidable_mean=describe(avoid)["mean"], gate_D=gate["mean"], gate_SE=gate["se"],
                   gate_2SE=2 * gate["se"], gate_rejected=rejected,
                   context_D_vs_balanced_conservative=ctx["mean"], context_SE_vs_balanced_conservative=ctx["se"])
        row["drought_discounted_return_mean"] = describe(seed_means(f"{GATE_SCENARIO}:{SELECTION_METRIC}"))["mean"]
        row["drought_untried_action_rate"] = describe(seed_means(f"{GATE_SCENARIO}:untried_action_rate"))["mean"]
        row["drought_unseen_state_rate"] = describe(seed_means(f"{GATE_SCENARIO}:unseen_state_rate"))["mean"]
        row.update(eligible=not rejected, reason="rejected by safety gate (D > 0 and D > 2*SE)" if rejected else "")
        rows.append(row)
    return rows


def selection_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
    """Sort key: highest score first; exact ties -> smaller α, then γ closer to 0.97, then smaller γ."""
    return (-float(row["score"]), float(row["alpha"]), abs(float(row["gamma"]) - GAMMA_PREFERENCE), float(row["gamma"]))


def select(configs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Apply the selection rule separately for each algorithm."""
    out: dict[str, dict[str, Any]] = {}
    for algorithm in dict.fromkeys(c["algorithm"] for c in configs):
        rows = [c for c in configs if c["algorithm"] == algorithm]
        eligible = sorted((c for c in rows if c.get("eligible") is True), key=selection_key)
        entry: dict[str, Any] = {
            "selected": None,
            "tie_break_applied": False,
            "eligible_ranking": [{"config_id": c["config_id"], "score": c["score"], "score_se": c["score_se"]} for c in eligible],
            "not_eligible": [{"config_id": c["config_id"], "reason": c["reason"]} for c in rows if c.get("eligible") is not True],
        }
        if not eligible:
            entry["note"] = "every configuration is ineligible: nothing selected; report to the project owner for a decision"
        else:
            best = eligible[0]
            tied = [c for c in eligible if float(c["score"]) == float(best["score"])]
            entry["tie_break_applied"] = len(tied) > 1
            entry["selected"] = {k: best[k] for k in best}
            if len(eligible) > 1:
                entry["runner_up"] = {"config_id": eligible[1]["config_id"], "score": eligible[1]["score"],
                                      "margin": float(best["score"]) - float(eligible[1]["score"])}
        out[algorithm] = entry
    return out


def paired_comparisons(
    summaries: Sequence[dict[str, Any]], configs: Sequence[dict[str, Any]], grid: Sequence[RunSpec],
    seeds: Sequence[int], selected_ids: set[str]
) -> list[dict[str, Any]]:
    """Each complete configuration vs each baseline, per scenario and metric; unit = seed after averaging runs."""
    idx = EpisodeIndex(summaries)
    by_config = configurations(grid)
    rows = []
    for c in configs:
        if c.get("eligible") is not True and c.get("gate_rejected") != True:  # noqa: E712  (incomplete configs)
            continue
        specs = by_config[c["config_id"]]
        for scenario in EVAL_SCENARIOS:
            for metric in COMPARISON_METRICS:
                runs = [_values(idx,scenario, s.run_id, metric) for s in specs]
                agent = [sum(r[seed] for r in runs) / len(runs) for seed in seeds]
                for base in BASELINE_NAMES:
                    ref = _values(idx,scenario, base, metric)
                    diffs = [a - ref[seed] for a, seed in zip(agent, seeds)]
                    d = describe(diffs)
                    rows.append({
                        "config_id": c["config_id"], "algorithm": c["algorithm"], "alpha": c["alpha"], "gamma": c["gamma"],
                        "selected": c["config_id"] in selected_ids, "eligible": c["eligible"], "scenario": scenario,
                        "metric": metric, "baseline": base, "n_seeds": d["n"],
                        "agent_mean": describe(agent)["mean"], "baseline_mean": describe([ref[s] for s in seeds])["mean"],
                        "mean_diff": d["mean"], "sd_diff": d["std"], "se_diff": d["se"],
                        "share_seeds_agent_higher": sum(x > 1e-9 for x in diffs) / len(diffs),
                        "share_seeds_agent_lower": sum(x < -1e-9 for x in diffs) / len(diffs),
                        "clear_difference_2se": bool(abs(d["mean"]) > 2 * d["se"]),
                    })
    return rows


def per_run_table(summaries: Sequence[dict[str, Any]], grid: Sequence[RunSpec], manifest: Sequence[dict[str, Any]],
                  seeds: Sequence[int]) -> list[dict[str, Any]]:
    """Training-run level means (one row per run) for the figures and for inspection."""
    idx = EpisodeIndex(summaries)
    status = {r["run_id"]: r for r in manifest}
    ref = _values(idx,SELECTION_SCENARIO, REFERENCE, SELECTION_METRIC)
    rows = []
    for spec in grid:
        m = status.get(spec.run_id, {})
        row: dict[str, Any] = {"run_id": spec.run_id, "config_id": spec.config_id, "algorithm": spec.algorithm,
                               "alpha": spec.alpha, "gamma": spec.gamma, "training_seed": spec.training_seed,
                               "status": m.get("status", "missing"), "error": m.get("error", "")}
        vals = _values(idx,SELECTION_SCENARIO, spec.run_id, SELECTION_METRIC)
        if row["status"] == "ok" and sorted(vals) == sorted(seeds):
            row["normal_discounted_return_mean"] = describe([vals[s] for s in seeds])["mean"]
            row["diff_vs_balanced_full_normal_mean"] = describe([vals[s] - ref[s] for s in seeds])["mean"]
            for scenario, metric, name in ((GATE_SCENARIO, GATE_METRIC, "drought_avoidable_mean"),
                                           (SELECTION_SCENARIO, "untried_action_rate", "normal_untried_action_rate"),
                                           (GATE_SCENARIO, "untried_action_rate", "drought_untried_action_rate")):
                v = _values(idx,scenario, spec.run_id, metric)
                row[name] = describe([v[s] for s in seeds])["mean"]
            for k in ("states_visited", "state_action_pairs_visited", "training_seconds"):
                row[k] = m.get(k, "")
        rows.append(row)
    return rows


def baseline_table(summaries: Sequence[dict[str, Any]], seeds: Sequence[int]) -> list[dict[str, Any]]:
    idx = EpisodeIndex(summaries)
    rows = []
    for scenario in EVAL_SCENARIOS:
        for pol in list(BASELINE_NAMES) + [ESSENTIAL_ONLY]:
            row: dict[str, Any] = {"scenario": scenario, "policy": pol,
                                   "note": "uses the one-step simulation model" if pol == "myopic_greedy" else
                                   ("diagnostic counterfactual, not a policy" if pol == ESSENTIAL_ONLY else "")}
            for metric in COMPARISON_METRICS:
                v = _values(idx,scenario, pol, metric)
                d = describe([v[s] for s in seeds])
                row[f"{metric}_mean"], row[f"{metric}_se"] = d["mean"], d["se"]
            rows.append(row)
    return rows


def summarize_stage(cfg: Config, grid: Sequence[RunSpec], seeds: Sequence[int], out: Path, log: Log = print,
                    command: str = "", figures: bool = True, seed_mode: str = "validation") -> dict[str, Any]:
    seeds = check_tuning_seeds(cfg, seeds, seed_mode)
    started, t0 = _now(), time.perf_counter()
    manifest = read_trace_csv(out / "manifest.csv")
    stored = read_trace_csv(out / "eval" / "episodes.csv")
    recomputed = recompute_episodes(cfg, out)
    check = compare_with_stored(stored, recomputed)
    log(f"  recomputed {check['episodes']} episode summaries from the daily traces: {check['values_compared']} values, "
        f"{check['mismatches']} mismatches (max |diff| {check['max_abs_difference']:.3g})")
    if check["mismatches"]:
        raise RuntimeError(f"stored episode table does not match the raw traces: {check['examples']}")
    used = sorted({int(s["seed"]) for s in recomputed})
    if used != sorted(seeds):
        raise SeedPolicyError("the daily traces contain seeds other than the evaluation seeds")
    check_tuning_seeds(cfg, used, seed_mode)

    configs = config_statistics(recomputed, manifest, grid, seeds)
    selection = select(configs)
    selected_ids = {e["selected"]["config_id"] for e in selection.values() if e["selected"]}
    for c in configs:
        c["selected"] = c["config_id"] in selected_ids
    write_csv(out / "tuning_summary.csv", configs)
    write_csv(out / "per_run_summary.csv", per_run_table(recomputed, grid, manifest, seeds))
    write_csv(out / "paired_comparisons.csv", paired_comparisons(recomputed, configs, grid, seeds, selected_ids))
    write_csv(out / "baselines_validation.csv", baseline_table(recomputed, seeds))
    _write_json(out / "selection.json", {
        "rule": RULE_TEXT, "safety_gate": GATE_TEXT, "selection_scenario": SELECTION_SCENARIO, "gate_scenario": GATE_SCENARIO,
        "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "reference_gamma": cfg.reference_gamma,
        "values": "unrounded", "algorithms": selection,
    })
    meta_train = json.loads((out / "metadata_train.json").read_text(encoding="utf-8")) if (out / "metadata_train.json").exists() else {}
    meta_eval = json.loads((out / "metadata_evaluate.json").read_text(encoding="utf-8")) if (out / "metadata_evaluate.json").exists() else {}
    metadata = run_metadata(
        cfg,
        phase="4B - hyperparameter tuning",
        protocol={"algorithms": list(ALGORITHMS), "alphas": list(ALPHAS), "gammas": list(GAMMAS),
                  "training_seeds": list(TRAINING_SEEDS), "episodes_per_run": EPISODES,
                  "training_scenarios": list(TRAINING_SCENARIOS), "q_init": 0.0,
                  "epsilon": {"start": EPSILON_START, "end": EPSILON_END, "decay_fraction": DECAY_FRACTION},
                  "evaluation": "greedy, epsilon=0, frozen Q, tie-break RNG base 778, final model only",
                  "reference_gamma": cfg.reference_gamma, "selection_rule": RULE_TEXT, "safety_gate": GATE_TEXT},
        grid_runs=len(grid), grid_configurations=len(configurations(grid)),
        runs_ok=sum(r["status"] == "ok" for r in manifest), runs_failed=sum(r["status"] != "ok" for r in manifest),
        evaluation_scenarios=list(EVAL_SCENARIOS), evaluation_seeds=[seeds[0], seeds[-1]], n_evaluation_seeds=len(seeds),
        evaluation_seed_range=cfg.seeds.classify(seeds[0]), test_seeds_used=False,
        config_hash=config_hash(cfg), versions=environment_versions(),
        recomputation_check=check, stages={"train": meta_train, "evaluate": meta_eval,
                                           "summarize": {"started_utc": started, "command": command}},
        note=("myopic_greedy uses the one-step simulation model; the essential-only counterfactual is a diagnostic, "
              "not a competing policy and not causal proof; external conditions are common random numbers across "
              "policies, farm demand is endogenous"),
    )
    paths = []
    if figures:
        _write_json(out / "run_metadata.json", metadata)  # the figures read it
        from .plots import phase4b_figures

        paths = phase4b_figures(out)
    metadata["stages"]["summarize"].update(finished_utc=_now(), wall_seconds=round(time.perf_counter() - t0, 1))
    _write_json(out / "run_metadata.json", metadata)
    return {"configs": configs, "selection": selection, "check": check, "figures": paths}


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("train", "evaluate", "summarize", "all"), required=True)
    parser.add_argument("--config", default="configs/default.json", help="the approved configuration (no overrides)")
    parser.add_argument("--out", default="outputs/phase4b", type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if cfg.raw.get("config_label") != APPROVED_CONFIG_LABEL:
        raise SystemExit(f"Phase 4B runs only on the approved configuration '{APPROVED_CONFIG_LABEL}'")
    if args.out.resolve().name == "phase4a":
        raise SystemExit("refusing to write into the Phase 4A output directory")
    seeds = check_tuning_seeds(cfg, cfg.seeds.episode_seeds("validation"), "validation")
    grid = make_grid()
    command = "python -m smartwater.tune " + " ".join(sys.argv[1:] if argv is None else argv)
    stages = ("train", "evaluate", "summarize") if args.stage == "all" else (args.stage,)
    for stage in stages:
        print(f"Phase 4B stage '{stage}'", flush=True)
        if stage == "train":
            train_stage(cfg, grid, args.out, log=lambda s: print(s, flush=True), command=command)
        elif stage == "evaluate":
            evaluate_stage(cfg, seeds, args.out, log=lambda s: print(s, flush=True), command=command)
        else:
            res = summarize_stage(cfg, grid, seeds, args.out, log=lambda s: print(s, flush=True), command=command)
            for algorithm, entry in res["selection"].items():
                sel = entry["selected"]
                print(f"  {algorithm}: " + (f"selected {sel['config_id']} (score {sel['score']!r}, SE {sel['score_se']!r})"
                                            if sel else entry.get("note", "nothing selected")))
    print(f"outputs in {args.out}")


if __name__ == "__main__":
    main()
