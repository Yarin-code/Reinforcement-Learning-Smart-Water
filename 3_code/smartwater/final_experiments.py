"""Phase 5 — final experiments on the held-out test seeds (SPEC §12; protocol PHASE5_INSTRUCTIONS_HE.md v1.0).

This is final evaluation, not tuning. The Phase 4C configurations are fixed: Q-Learning α 0.01,
γ 0.90 and SARSA α 0.01, γ 0.97. Each algorithm has five models (training seeds 11–15):

* the six Phase 4C models of seeds 11–13 are reused. They are verified and referenced in place,
  never copied or modified;
* exactly four models are new (seeds 14 and 15), trained from scratch under the frozen protocol:
  ``normal`` only, 8,000 episodes, Q = 0, ε 0.50 → 0.05 over 6,400 episodes, constant α.

All ten models are frozen (``frozen_models.json``) before the first test seed is used. Each is then
evaluated greedily (ε = 0, frozen Q, tie-break RNG base 778) on exactly the 200 test seeds
30000–30199 in each of the four scenarios. The evaluation also runs the six baselines (RNG base
777) and the essential-only counterfactual (a diagnostic, not a policy).

Stages (output in ``outputs/phase5`` only; no stage overwrites earlier outputs)::

    python -m smartwater.final_experiments --stage preflight --protocol-file <path to PHASE5_INSTRUCTIONS_HE.md>
    python -m smartwater.final_experiments --stage train
    python -m smartwater.final_experiments --stage freeze
    python -m smartwater.final_experiments --stage evaluate --allow-test-seeds
    python -m smartwater.final_experiments --stage summarize

Only ``evaluate`` uses test seeds. It requires ``--allow-test-seeds``, a passed preflight with the
owner-approved protocol, and a valid freeze manifest. The evaluation function itself enforces the
exact seed list, scenarios, models and baselines. Tests use a separate miniature interface
(:func:`evaluate_miniature`) that accepts unit-test seeds only.

The pipeline adds bookkeeping and statistics only. Training, evaluation and metrics reuse the
existing code (``tune.train_run``, ``evaluate.evaluate_policies``, ``metrics.summarize_episode``).
``myopic_greedy`` uses the one-step simulation model.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from .agents import EpsilonSchedule, GreedyAgentPolicy, TabularAgent, load_agent, model_base
from .baselines import BASELINE_NAMES, make_baselines
from .config import Config, load_config
from .evaluate import ESSENTIAL_ONLY, ROOT, GzipCsvSink, evaluate_policies, read_trace_csv, source_hash, write_csv
from .metrics import summarize_episode
from .refine import hash_tree
from .rewards import REWARD_COMPONENTS
from .state_encoding import n_states
from .train import config_hash
from .tune import APPROVED_CONFIG_LABEL, RunSpec, SeedPolicyError, array_sha256, compare_with_stored, train_run

PHASE = "5"
PHASE4A_DIR = ROOT / "outputs" / "phase4a"
PHASE4B_DIR = ROOT / "outputs" / "phase4b"
PHASE4C_DIR = ROOT / "outputs" / "phase4c"
PHASE5_DIR = ROOT / "outputs" / "phase5"
SCENARIOS: tuple[str, ...] = ("normal", "drought", "heatwave", "urban_demand_spike")
TEST_SEEDS: tuple[int, ...] = tuple(range(30000, 30200))
APPROVED_CONFIG_HASH = "b5d69a7a56654f39"
APPROVED_CONFIG_VERSION = "1.2"
PHASE4C_SOURCE_HASH = "7908e7263d5bb4db"  # source_hash of the code that produced Phase 4C
PHASE5_SOURCES: tuple[str, ...] = ("smartwater/final_experiments.py",)  # new Phase 5 infrastructure (not scientific)
EPSILON_START, EPSILON_END, DECAY_FRACTION = 0.50, 0.05, 0.80
PROTOCOL_INFO: dict[str, str] = {
    "document": "PHASE5_INSTRUCTIONS_HE.md",
    "version": "1.0",
    "dated": "2026-12-03",
    "approved_by": "project owner",
    "approved_on": "2026-12-03",
    "approval": ("approved in full for execution, including the experimental protocol, the statistical analysis "
                 "(section 7) and the Bonferroni control"),
}
Z95 = 1.96  # descriptive normal-approximation interval, as specified by the protocol
FAMILY_SIZE = 48  # primary comparisons: 2 algorithms x 6 baselines x 4 scenarios
Z_BONFERRONI = NormalDist().inv_cdf(1 - 0.05 / (2 * FAMILY_SIZE))
ZERO_TOL = 1e-9  # |d_s| <= this counts as a tie when sharing seeds (as in Phase 4B/4C)
RELATIVE_TOL = 1e-12  # stored vs recomputed episode metrics (tune.compare_with_stored, as in Phase 4B/4C)
REWARD_TOL = 1e-12  # reward components vs reward (environment check)
PRIMARY = "discounted_return_ref"
H2_METRICS: tuple[str, ...] = ("mean_daily_stress", "avoidable_essential_shortfall_volume")
REQUIRED_FINITE: tuple[str, ...] = (PRIMARY, "undiscounted_return", "mean_daily_stress",
                                    "avoidable_essential_shortfall_volume", "final_mean_health",
                                    "essential_shortfall_volume")
PAIRED_METRICS: tuple[str, ...] = (
    "discounted_return_ref", "undiscounted_return", "final_mean_health", "mean_daily_stress",
    "essential_shortfall_volume", "essential_shortfall_days", "avoidable_essential_shortfall_volume",
    "avoidable_essential_shortfall_days", "emergency_days", "optional_urban_shortfall_volume",
    "farm_irrigation_shortfall_volume", "optional_served_frac", "fairness_gap", "stress_days",
    "irrigation_total", "discretionary_released", "total_spill", "final_storage",
)
GROUP_METRICS: tuple[str, ...] = (
    "discounted_return_ref", "undiscounted_return", "final_mean_health", "mean_daily_stress",
    "essential_shortfall_volume", "avoidable_essential_shortfall_volume",
)
SAFETY_METRICS: tuple[str, ...] = ("avoidable_essential_shortfall_volume", "avoidable_essential_shortfall_days")
RL_ONLY_METRICS: tuple[str, ...] = ("unseen_state_decisions", "unseen_state_rate", "untried_action_rate")
HIGHER = "higher is better"
LOWER = "lower is better"
CONTEXT = "context (no preferred direction)"
DIRECTION: dict[str, str] = {
    "discounted_return_ref": HIGHER, "undiscounted_return": HIGHER, "final_mean_health": HIGHER,
    "final_health_A": HIGHER, "final_health_B": HIGHER, "optional_served_frac": HIGHER,
    "optional_served_frac_A": HIGHER, "optional_served_frac_B": HIGHER, "essential_served_total": HIGHER,
    "mean_daily_stress": LOWER, "essential_shortfall_volume": LOWER, "essential_shortfall_days": LOWER,
    "avoidable_essential_shortfall_volume": LOWER, "avoidable_essential_shortfall_days": LOWER,
    "emergency_days": LOWER, "optional_urban_shortfall_volume": LOWER, "farm_irrigation_shortfall_volume": LOWER,
    "fairness_gap": LOWER, "stress_days": LOWER, "overwet_days": LOWER, "health_weak_days": LOWER,
    "total_spill": LOWER, "spill_days": LOWER, "unseen_state_decisions": LOWER, "unseen_state_rate": LOWER,
    "untried_action_rate": LOWER,
}
TAG_FIELDS: tuple[str, ...] = ("policy_kind", "run_id", "config_id", "algorithm", "alpha", "gamma", "training_seed",
                               "model_phase")
EXOGENOUS_FIELDS: tuple[str, ...] = ("weather", "inflow", "town_demand_A", "town_demand_B", "essential_demand_A",
                                     "essential_demand_B", "optional_demand_A", "optional_demand_B")
DAY0_FIELDS: tuple[str, ...] = ("storage_before_inflow", "soil_before_A", "soil_before_B", "health_before_A",
                                "health_before_B")
SEED_COLUMNS: tuple[str, ...] = ("seed", "env_seed", "episode_seed")
NOTE = ("myopic_greedy uses the one-step simulation model; the essential-only counterfactual is a diagnostic, not a "
        "competing policy and not causal proof; external conditions (weather, inflow, town demand) are common random "
        "numbers across policies, farm demand is endogenous")

Log = Callable[[str], None]


class Phase5Error(RuntimeError):
    """A protocol, integrity or verification condition failed: stop and report."""


class ModelVerificationError(Phase5Error):
    """A saved model does not match its expected identity, metadata or invariants."""


# --------------------------------------------------------------------------- protocol


@dataclass(frozen=True)
class Protocol:
    """The frozen Phase 5 design. :data:`PRODUCTION` is the approved one; tests build miniatures."""

    configs: tuple[tuple[str, float, float], ...] = (("qlearning", 0.01, 0.90), ("sarsa", 0.01, 0.97))
    reused_seeds: tuple[int, ...] = (11, 12, 13)
    new_seeds: tuple[int, ...] = (14, 15)
    episodes: int = 8000
    scenarios: tuple[str, ...] = SCENARIOS
    n_test_seeds: int = len(TEST_SEEDS)
    phase4c_dir: Path = PHASE4C_DIR
    protected: tuple[Path, ...] = (PHASE4A_DIR, PHASE4B_DIR, PHASE4C_DIR)
    selection_scores: tuple[tuple[str, float], ...] = (("qlearning", -5.591492498925735), ("sarsa", -5.619617819307009))
    strict: bool = True  # production checks (git, config/source hashes, stored Phase 4B evidence)
    scan_root: Path | None = ROOT / "outputs"  # searched for any earlier use of test seeds
    miniature_seeds: tuple[int, ...] | None = None  # tests only: unit-test seeds instead of test seeds

    @property
    def algorithms(self) -> tuple[str, ...]:
        return tuple(a for a, _, _ in self.configs)

    @property
    def training_seeds(self) -> tuple[int, ...]:
        return self.reused_seeds + self.new_seeds

    def config_of(self, algorithm: str) -> tuple[float, float]:
        for a, alpha, gamma in self.configs:
            if a == algorithm:
                return alpha, gamma
        raise KeyError(algorithm)

    def _specs(self, seeds: Sequence[int]) -> list[RunSpec]:
        return [RunSpec(a, float(al), float(g), int(s), int(self.episodes)) for a, al, g in self.configs for s in seeds]

    def reused_specs(self) -> list[RunSpec]:
        return self._specs(self.reused_seeds)

    def new_specs(self) -> list[RunSpec]:
        return self._specs(self.new_seeds)

    def all_specs(self) -> list[RunSpec]:
        """All models in a fixed order: algorithm, then training seed."""
        return self._specs(self.training_seeds)

    def model_phase(self, spec: RunSpec) -> str:
        return "4C" if spec.training_seed in self.reused_seeds else PHASE

    def evaluation_seeds(self, cfg: Config) -> list[int]:
        """Production: exactly the 200 test seeds, ascending. Miniature: unit-test seeds only."""
        if self.miniature_seeds is None:
            seeds = cfg.seeds.episode_seeds("test")
            if tuple(seeds) != TEST_SEEDS or len(seeds) != self.n_test_seeds:
                raise SeedPolicyError("the configured test seeds are not exactly 30000-30199")
            return seeds
        seeds = [int(s) for s in self.miniature_seeds]
        bad = [s for s in seeds if cfg.seeds.classify(s) != "unit_tests"]
        if bad or not seeds or len(set(seeds)) != len(seeds):
            raise SeedPolicyError(f"miniature evaluation may use distinct unit-test seeds only (refused: {bad})")
        return seeds

    def budget(self, n_baselines: int = len(BASELINE_NAMES), days: int = 30) -> dict[str, int]:
        n_seeds = self.n_test_seeds if self.miniature_seeds is None else len(self.miniature_seeds)
        n_models = len(self.configs) * len(self.training_seeds)
        n_new = len(self.configs) * len(self.new_seeds)
        s = len(self.scenarios)
        total = (n_models + n_baselines + 1) * s * n_seeds
        return {"rl_models": n_models, "reused_models": len(self.configs) * len(self.reused_seeds), "new_runs": n_new,
                "new_training_episodes": n_new * self.episodes, "new_training_steps": n_new * self.episodes * days,
                "rl_evaluation_episodes": n_models * s * n_seeds, "baseline_episodes": n_baselines * s * n_seeds,
                "counterfactual_episodes": s * n_seeds, "total_episodes": total, "daily_rows": total * days,
                "episodes_per_scenario": (n_models + n_baselines + 1) * n_seeds}


PRODUCTION = Protocol()


# --------------------------------------------------------------------------- small helpers


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def full_array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _display(path: Path) -> str:
    """Repository-relative POSIX path when inside the repository, otherwise the absolute path."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _seed_digest(seeds: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(s)) for s in seeds).encode("utf-8")).hexdigest()


def environment_versions() -> dict[str, str]:
    import platform

    import matplotlib

    try:
        import pytest

        pytest_version = pytest.__version__
    except ImportError:  # pragma: no cover
        pytest_version = "not installed"
    return {"python": sys.version.split()[0], "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "pytest": pytest_version, "platform": platform.platform()}


def _git(*args: str) -> str:
    base = ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT)]
    return subprocess.run(base + list(args), capture_output=True, text=True, timeout=30, check=True).stdout.strip()


def git_info() -> dict[str, Any]:
    """HEAD, working-tree state and tracked archives (read only). The remote URL is not recorded."""
    try:
        head = _git("rev-parse", "HEAD")
        status = [line for line in _git("status", "--porcelain").splitlines() if line.strip()]
        try:
            origin = _git("rev-parse", "origin/main")
        except subprocess.SubprocessError:
            origin = ""
        tracked = _git("ls-files").splitlines()
        return {"head": head, "dirty": bool(status), "status": status, "origin_main": origin,
                "head_equals_origin_main": head == origin, "tracked_files": len(tracked),
                "tracked_zip_files": [t for t in tracked if t.lower().endswith(".zip")]}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _source_files() -> list[Path]:
    return sorted(list((ROOT / "smartwater").glob("*.py")) + list((ROOT / "configs").glob("*.json")))


def source_hash_excluding(excluded: Iterable[str] = PHASE5_SOURCES) -> str:
    """``evaluate.source_hash`` over the same files minus ``excluded`` (repository-relative POSIX paths).

    With the Phase 5 module excluded this equals the Phase 4C ``source_hash`` exactly when every
    pre-existing source and configuration file is unchanged since Phase 4C.
    """
    skip = set(excluded)
    digest = hashlib.sha256()
    for path in _source_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in skip:
            continue
        digest.update(rel.encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def source_file_hashes() -> dict[str, str]:
    files = _source_files() + sorted((ROOT / "tests").glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files}


def run_test_suite() -> dict[str, Any]:
    """The full pytest suite (unit-test seeds only), in a subprocess."""
    try:
        res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                             capture_output=True, text=True, timeout=1800)
        last = [line for line in res.stdout.strip().splitlines() if line.strip()][-1:]
        return {"returncode": res.returncode, "summary": last[0] if last else "", "ran_utc": _now()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"returncode": None, "summary": f"not run: {type(exc).__name__}: {exc}", "ran_utc": _now()}


# --------------------------------------------------------------------------- output paths


def check_output_dir(out: Path, protected: Sequence[Path]) -> Path:
    """Refuse an output path that is, contains or lies inside a protected directory, or that is a symlink."""
    o = Path(out).resolve()
    for p in [Path(out)] + list(Path(out).parents):
        if p.is_symlink():
            raise SystemExit(f"refusing to write to {out}: {p} is a symbolic link")
    for p in protected:
        p = Path(p).resolve()
        if o == p or p in o.parents or o in p.parents:
            raise SystemExit(f"refusing to write to {out}: it overlaps the protected directory {p}")
    return o


def production_out(out: Path) -> Path:
    """The production pipeline writes to ``outputs/phase5`` only."""
    o = check_output_dir(out, PRODUCTION.protected)
    if o != PHASE5_DIR.resolve():
        raise SystemExit(f"Phase 5 writes to {_display(PHASE5_DIR)} only, not {out}")
    return o


# --------------------------------------------------------------------------- model verification


def _expected_epsilon(episodes: int) -> dict[str, float]:
    sched = EpsilonSchedule(EPSILON_START, EPSILON_END, DECAY_FRACTION, episodes)
    return {"start": EPSILON_START, "end": EPSILON_END, "decay_fraction": DECAY_FRACTION,
            "decay_episodes": sched.decay_episodes}


def verify_model(cfg: Config, spec: RunSpec, npz: Path, js: Path, expected_phase: str,
                 manifest_row: dict[str, Any] | None = None) -> tuple[dict[str, Any], TabularAgent]:
    """Check one saved model against its identity, metadata, manifest row and table invariants.

    Returns a provenance record and the loaded agent; raises :class:`ModelVerificationError` listing
    every problem found.
    """
    problems: list[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    if not npz.is_file() or not js.is_file():
        raise ModelVerificationError(f"{spec.run_id}: model files missing")
    if npz.name != f"{spec.run_id}.npz" or js.name != f"{spec.run_id}.json":
        raise ModelVerificationError(f"{spec.run_id}: unexpected model file names {npz.name}, {js.name}")
    with np.load(npz) as raw:
        arrays = {k: raw[k] for k in raw.files}
    meta = _read_json(js)
    need(set(arrays) == {"q", "state_visits", "sa_visits"}, f"unexpected arrays {sorted(arrays)}")
    q, n_s, n_sa = arrays.get("q"), arrays.get("state_visits"), arrays.get("sa_visits")
    S, A = n_states(cfg), cfg.n_actions
    steps = spec.episodes * cfg.episode_days
    if q is None or n_s is None or n_sa is None:
        raise ModelVerificationError(f"{spec.run_id}: " + "; ".join(problems))
    need(q.shape == (S, A), f"Q shape {q.shape} != {(S, A)}")
    need(n_s.shape == (S,), f"N(s) shape {n_s.shape} != {(S,)}")
    need(n_sa.shape == (S, A), f"N(s,a) shape {n_sa.shape} != {(S, A)}")
    need(q.dtype.kind == "f" and bool(np.isfinite(q).all()), "Q is not a finite float table")
    need(n_s.dtype.kind in "iu" and n_sa.dtype.kind in "iu", "visit counts are not integers")
    need(bool((n_s >= 0).all()) and bool((n_sa >= 0).all()), "negative visit counts")
    need(int(n_s.sum()) == steps, f"sum N(s) = {int(n_s.sum())} != {steps}")
    need(int(n_sa.sum()) == steps, f"sum N(s,a) = {int(n_sa.sum())} != {steps}")
    if n_sa.shape == (S, A) and n_s.shape == (S,):
        need(bool((n_sa.sum(axis=1) == n_s).all()), "row sums of N(s,a) differ from N(s)")
    expected_meta = {
        "name": spec.run_id, "phase": expected_phase, "config_id": spec.config_id, "algorithm": spec.algorithm,
        "alpha": spec.alpha, "gamma": spec.gamma, "training_seed": spec.training_seed, "agent_seed": spec.training_seed,
        "episodes": spec.episodes, "experiment": "primary-normal", "training_scenarios": ["normal"],
        "training_env_seeds": [cfg.seeds.training_episode_seed(spec.training_seed, 0),
                               cfg.seeds.training_episode_seed(spec.training_seed, spec.episodes - 1)],
        "epsilon_schedule": _expected_epsilon(spec.episodes), "reference_gamma": cfg.reference_gamma,
        "config_label": cfg.raw.get("config_label"), "config_hash": config_hash(cfg), "config_overrides": [],
        "n_states": S, "n_actions": A, "updates": steps,
    }
    for k, v in expected_meta.items():
        need(meta.get(k) == v, f"metadata {k}: {meta.get(k)!r} != {v!r}")
    agent, _ = load_agent(model_base(npz), cfg)
    need(agent.algorithm == spec.algorithm and agent.alpha == spec.alpha and agent.gamma == spec.gamma,
         "loaded agent does not carry the expected algorithm/alpha/gamma")
    q16, c16 = array_sha256(agent.q), array_sha256(agent.state_visits, agent.sa_visits)
    need(q16 == array_sha256(q.astype(np.float64)), "Q changed on loading")
    coverage = agent.coverage()
    need(meta.get("coverage") == coverage, "stored coverage differs from the visit counts")
    if manifest_row is not None:
        need(manifest_row.get("run_id") == spec.run_id, "manifest run_id differs")
        need(manifest_row.get("status") == "ok", f"manifest status {manifest_row.get('status')!r}")
        need(manifest_row.get("q_sha256") == q16, "Q hash differs from the manifest")
        need(manifest_row.get("counts_sha256") == c16, "visit-count hash differs from the manifest")
    if problems:
        raise ModelVerificationError(f"{spec.run_id}: " + "; ".join(problems))
    record = {
        "run_id": spec.run_id, "config_id": spec.config_id, "algorithm": spec.algorithm, "alpha": spec.alpha,
        "gamma": spec.gamma, "training_seed": spec.training_seed, "episodes": spec.episodes,
        "model_phase": expected_phase,
        "provenance": ("Phase 4C model (selected configuration), reused unchanged and referenced in place"
                       if expected_phase == "4C" else "trained in Phase 5 from scratch under the frozen protocol"),
        "model_npz": _display(npz), "model_json": _display(js),
        "npz_sha256": file_sha256(npz), "json_sha256": file_sha256(js),
        "q_sha256": q16, "counts_sha256": c16,
        "q_sha256_full": full_array_sha256(q), "state_visits_sha256_full": full_array_sha256(n_s),
        "sa_visits_sha256_full": full_array_sha256(n_sa),
        "training_env_seeds": expected_meta["training_env_seeds"], "training_steps": steps,
        **{f"training_{k}": v for k, v in coverage.items()},
    }
    return record, agent


def verify_selection(protocol: Protocol) -> dict[str, list[dict[str, Any]]]:
    """Check the Phase 4C selection file: configurations, exact scores and the six model references."""
    path = protocol.phase4c_dir / "selection.json"
    sel = _read_json(path)
    problems: list[str] = []
    if sel.get("phase") != "4C":
        problems.append(f"selection phase {sel.get('phase')!r}")
    models: dict[str, list[dict[str, Any]]] = {}
    scores = dict(protocol.selection_scores)
    for algorithm, alpha, gamma in protocol.configs:
        entry = sel.get("algorithms", {}).get(algorithm, {})
        s = entry.get("selected") or {}
        cid = f"{algorithm}_a{alpha:g}_g{gamma:g}"
        for k, v in (("config_id", cid), ("alpha", alpha), ("gamma", gamma), ("score", scores[algorithm]),
                     ("eligible", True), ("gate_rejected", False), ("runs_ok", len(protocol.reused_seeds))):
            if s.get(k) != v:
                problems.append(f"{algorithm} selected {k}: {s.get(k)!r} != {v!r}")
        expected = [sp.run_id for sp in protocol.reused_specs() if sp.algorithm == algorithm]
        refs = entry.get("models", [])
        if [m.get("run_id") for m in refs] != expected:
            problems.append(f"{algorithm} models {[m.get('run_id') for m in refs]} != {expected}")
        for m in refs:
            want = (protocol.phase4c_dir / "runs" / f"{m.get('run_id')}.npz").resolve()
            if m.get("phase") != "4C" or _resolve(m.get("model_npz", "")).resolve() != want:
                problems.append(f"{m.get('run_id')}: unexpected model reference {m}")
        models[algorithm] = refs
    if problems:
        raise Phase5Error("Phase 4C selection does not match the approved Phase 5 configurations: " + "; ".join(problems))
    return models


def verify_reused(cfg: Config, protocol: Protocol) -> list[tuple[dict[str, Any], TabularAgent]]:
    """The six Phase 4C models, found by exact run_id (no globbing) and verified."""
    verify_selection(protocol)
    manifest = {r["run_id"]: r for r in read_trace_csv(protocol.phase4c_dir / "manifest.csv")}
    out = []
    for spec in protocol.reused_specs():
        row = manifest.get(spec.run_id)
        if row is None:
            raise ModelVerificationError(f"{spec.run_id}: not in the Phase 4C manifest")
        npz, js = protocol.phase4c_dir / row["model_npz"], protocol.phase4c_dir / row["model_json"]
        out.append(verify_model(cfg, spec, npz, js, "4C", row))
    return out


def verify_new(cfg: Config, out: Path, protocol: Protocol) -> list[tuple[dict[str, Any], TabularAgent]]:
    rows = read_trace_csv(out / "manifest_new.csv")
    expected = [s.run_id for s in protocol.new_specs()]
    if [r["run_id"] for r in rows] != expected:
        raise Phase5Error(f"new-model manifest lists {[r['run_id'] for r in rows]}, expected exactly {expected}")
    failed = [r["run_id"] for r in rows if r["status"] != "ok"]
    if failed:
        raise Phase5Error(f"training failed for {failed}: no seed replacement or rerun; the owner must decide")
    by_id = {r["run_id"]: r for r in rows}
    return [verify_model(cfg, spec, out / by_id[spec.run_id]["model_npz"], out / by_id[spec.run_id]["model_json"],
                         PHASE, by_id[spec.run_id]) for spec in protocol.new_specs()]


# --------------------------------------------------------------------------- test-seed exposure scan


def _seed_intervals(value: Any) -> list[tuple[int, int]]:
    """Seed values of a JSON field as closed intervals; an ascending pair is read as a [first, last] range
    (conservative: two separate seeds spanning the test range are also reported)."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [(value, value)]
    if isinstance(value, list) and value and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        if len(value) == 2 and value[0] <= value[1]:
            return [(value[0], value[1])]
        return [(v, v) for v in value]
    return []


def scan_for_test_seeds(cfg: Config, root: Path, exclude: Sequence[Path] = ()) -> dict[str, Any]:
    """Look for any test seed in earlier outputs: seed columns of every CSV and seed fields of every JSON."""
    lo, hi = cfg.seeds.test
    excluded = [Path(e).resolve() for e in exclude]
    files, rows, hits = 0, 0, []
    if root is None or not Path(root).exists():
        return {"root": None, "files_scanned": 0, "rows_scanned": 0, "test_seed_hits": 0, "examples": []}

    def walk(obj: Any, where: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if "seed" in str(k).lower():
                    for a, b in _seed_intervals(v):
                        if a <= hi and b >= lo:
                            hits.append((where, k, [a, b]))
                            break
                walk(v, where)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, where)

    for p in sorted(Path(root).rglob("*")):
        rp = p.resolve()
        if not p.is_file() or any(rp == e or e in rp.parents for e in excluded):
            continue
        name = p.name.lower()
        if name.endswith(".csv") or name.endswith(".csv.gz"):
            files += 1
            opener = gzip.open if name.endswith(".gz") else open
            with opener(p, "rt", newline="", encoding="utf-8") as fh:  # type: ignore[operator]
                reader = csv.reader(fh)
                header = next(reader, None) or []
                idx = [i for i, h in enumerate(header) if h in SEED_COLUMNS]
                for row in reader:
                    rows += 1
                    for i in idx:
                        try:
                            s = int(float(row[i]))
                        except (ValueError, IndexError):
                            continue
                        if lo <= s <= hi:
                            hits.append((_display(p), header[i], s))
        elif name.endswith(".json"):
            files += 1
            try:
                walk(_read_json(p), _display(p))
            except (ValueError, UnicodeDecodeError):
                hits.append((_display(p), "unreadable JSON", -1))
    return {"root": _display(Path(root)), "files_scanned": files, "rows_scanned": rows,
            "test_seed_hits": len(hits), "examples": hits[:10]}


# --------------------------------------------------------------------------- stage 1: preflight


def _preflight_dir_state(out: Path) -> None:
    for name in ("preflight.json", "manifest_new.csv", "runs", "frozen_models.json", "eval", "test_exposure.json"):
        if (out / name).exists():
            raise SystemExit(f"{out / name} already exists: Phase 5 outputs are never overwritten")


def preflight_stage(cfg: Config, out: Path, protocol: Protocol = PRODUCTION, protocol_file: Path | None = None,
                    log: Log = print, command: str = "", run_tests: bool = True) -> dict[str, Any]:
    """Read-only checks before any training or test data access; writes ``preflight.json`` only if all pass."""
    check_output_dir(out, protocol.protected)
    _preflight_dir_state(out)
    started = _now()
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        log(f"  [{'ok' if ok else 'FAIL'}] {name}")

    def attempt(name: str, fn: Callable[[], tuple[bool, Any]]) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # recorded, the preflight then fails
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        check(name, ok, detail)

    out.mkdir(parents=True, exist_ok=True)
    versions = environment_versions()
    git = git_info() if protocol.strict else {"skipped": "miniature protocol"}
    if protocol.strict:
        check("git: HEAD readable, no archive (.zip) tracked", "error" not in git and not git.get("tracked_zip_files"),
              {k: git.get(k) for k in ("head", "dirty", "head_equals_origin_main", "tracked_files", "tracked_zip_files")})

    def config_checks() -> tuple[bool, Any]:
        d = {"config_hash": config_hash(cfg), "config_label": cfg.raw.get("config_label"),
             "config_version": cfg.raw.get("config_version"), "overrides": list(cfg.overrides),
             "reference_gamma": cfg.reference_gamma, "n_states": n_states(cfg), "n_actions": cfg.n_actions,
             "episode_days": cfg.episode_days, "training_seeds": list(cfg.seeds.training),
             "test_seeds": list(cfg.seeds.test), "baseline_policy_seed": cfg.seeds.baseline_policy_seed,
             "evaluation_policy_seed": cfg.seeds.evaluation_policy_seed, "scenarios": list(cfg.scenarios)}
        ok = (d["config_label"] == APPROVED_CONFIG_LABEL and not d["overrides"] and d["reference_gamma"] == 0.97
              and d["n_states"] == 2592 and d["n_actions"] == 15 and d["episode_days"] == 30
              and set(protocol.training_seeds) <= set(d["training_seeds"]) and d["baseline_policy_seed"] == 777
              and d["evaluation_policy_seed"] == 778 and set(protocol.scenarios) <= set(d["scenarios"]))
        if protocol.strict:
            ok = ok and d["config_hash"] == APPROVED_CONFIG_HASH and d["config_version"] == APPROVED_CONFIG_VERSION \
                and tuple(cfg.seeds.episode_seeds("test")) == TEST_SEEDS
        return ok, d

    attempt("configuration: approved label, hash, version, no overrides, seeds and sizes", config_checks)

    def source_checks() -> tuple[bool, Any]:
        d = {"source_hash": source_hash(), "source_hash_excluding_phase5_module": source_hash_excluding(),
             "phase4c_source_hash": PHASE4C_SOURCE_HASH, "files": source_file_hashes()}
        return (d["source_hash_excluding_phase5_module"] == PHASE4C_SOURCE_HASH) if protocol.strict else True, d

    attempt("code: every pre-existing source/config file identical to Phase 4C", source_checks)
    attempt("Phase 4C selection: configurations, exact validation scores, six model references",
            lambda: (True, {a: [m["run_id"] for m in ms] for a, ms in verify_selection(protocol).items()}))
    reused_records: list[dict[str, Any]] = []

    def reused_checks() -> tuple[bool, Any]:
        reused_records.extend(r for r, _ in verify_reused(cfg, protocol))
        return len(reused_records) == len(protocol.reused_specs()), reused_records

    attempt("six reused Phase 4C models: files, metadata, manifest hashes, Q/N invariants", reused_checks)
    hashes = {Path(p).name: hash_tree(p) if Path(p).exists() else {} for p in protocol.protected}

    def evidence() -> tuple[bool, Any]:
        d: dict[str, Any] = {name: len(files) for name, files in hashes.items()}
        stored = protocol.phase4c_dir / "phase4b_hashes_before.json"
        if "phase4b" in hashes and stored.exists():
            before = _read_json(stored)["files"]
            d["phase4b_vs_phase4c_record"] = {"files_recorded": len(before), "identical": before == hashes["phase4b"]}
            return before == hashes["phase4b"], d
        return not protocol.strict, d

    attempt("Phase 4A/4B/4C outputs hashed; Phase 4B identical to the record kept by Phase 4C", evidence)

    def exposure() -> tuple[bool, Any]:
        scan = scan_for_test_seeds(cfg, protocol.scan_root, exclude=[out]) if protocol.scan_root else {"skipped": True}
        return scan.get("test_seed_hits", 0) == 0, scan

    attempt("no earlier use of test seeds 30000-30199 in any output; no earlier Phase 5 output", exposure)
    proto: dict[str, Any] = dict(PROTOCOL_INFO)
    if protocol_file is not None:
        src = Path(protocol_file)
        if src.is_file():
            dst = out / "protocol" / PROTOCOL_INFO["document"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            proto.update(copy=_display(dst), sha256=file_sha256(dst), bytes=dst.stat().st_size)
            check("approved protocol document copied and hashed", file_sha256(src) == proto["sha256"],
                  {"document": PROTOCOL_INFO["document"], "sha256": proto["sha256"]})
        else:
            check("approved protocol document copied and hashed", False, "protocol file not found")
    elif protocol.strict:
        check("approved protocol document copied and hashed", False, "no --protocol-file given")
    tests = run_test_suite() if run_tests else {"summary": "not run (miniature)", "returncode": 0}
    if run_tests:
        check("existing test suite passes", tests.get("returncode") == 0, tests)
    passed = all(c["passed"] for c in checks)
    payload = {"phase": PHASE, "stage": "preflight", "started_utc": started, "finished_utc": _now(), "passed": passed,
               "command": command, "protocol": proto, "git": git, "versions": versions,
               "config_hash": config_hash(cfg), "source_hash": source_hash(),
               "source_hash_excluding_phase5_module": source_hash_excluding(), "phase4c_source_hash": PHASE4C_SOURCE_HASH,
               "budget": protocol.budget(), "tests": tests, "checks": checks,
               "test_seeds_used": False}
    if not passed:
        failed = out / f"preflight_failed_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        _write_json(failed, payload)
        raise Phase5Error(f"preflight failed: {[c['check'] for c in checks if not c['passed']]} (see {failed.name})")
    _write_json(out / "hashes_before.json", {"recorded_utc": _now(), "directories": {
        Path(p).name: {"path": _display(Path(p)), "files": hashes[Path(p).name]} for p in protocol.protected}})
    _write_json(out / "preflight.json", payload)
    return payload


def _require_preflight(out: Path) -> dict[str, Any]:
    path = out / "preflight.json"
    if not path.exists():
        raise SystemExit("run the preflight stage first (no passed preflight.json)")
    pre = _read_json(path)
    if pre.get("passed") is not True:
        raise SystemExit("the preflight did not pass")
    return pre


# --------------------------------------------------------------------------- stage 2: train the four new models


def train_stage(cfg: Config, out: Path, protocol: Protocol = PRODUCTION, log: Log = print,
                command: str = "") -> list[dict[str, Any]]:
    """Train exactly the new models (seeds 14 and 15 for each algorithm). No evaluation of any kind."""
    check_output_dir(out, protocol.protected)
    _require_preflight(out)
    manifest_path = out / "manifest_new.csv"
    if manifest_path.exists() or (out / "runs").exists():
        raise SystemExit(f"{manifest_path} or {out / 'runs'} already exists: re-training needs separate approval")
    if (out / "frozen_models.json").exists() or (out / "test_exposure.json").exists():
        raise SystemExit("models are already frozen or evaluated: no further training")
    specs = protocol.new_specs()
    if len(specs) != len(protocol.configs) * len(protocol.new_seeds):
        raise Phase5Error("unexpected number of new training runs")
    started, t0 = _now(), time.perf_counter()
    rows: list[dict[str, Any]] = []
    for i, spec in enumerate(specs, 1):
        row = train_run(cfg, spec, out, phase=PHASE)
        rows.append(row)
        write_csv(manifest_path, rows)  # rewritten after every run
        extra = f"{row['training_seconds']} s, {row['states_visited']} states" if row["status"] == "ok" else row["error"]
        log(f"  [{i}/{len(specs)}] {spec.run_id:<40} {row['status']:<6} {extra}")
    _write_json(out / "metadata_train.json", {
        "phase": PHASE, "stage": "train", "started_utc": started, "finished_utc": _now(),
        "wall_seconds": round(time.perf_counter() - t0, 1), "command": command, "source_hash": source_hash(),
        "config_hash": config_hash(cfg), "versions": environment_versions(), "runs_planned": len(specs),
        "runs_ok": sum(r["status"] == "ok" for r in rows), "runs_failed": sum(r["status"] != "ok" for r in rows),
        "training_episodes": sum(s.episodes for s in specs),
        "training_steps": sum(s.episodes for s in specs) * cfg.episode_days, "evaluation_performed": False,
    })
    return rows


# --------------------------------------------------------------------------- stage 3: freeze


def _hashes_unchanged(out: Path, protocol: Protocol) -> dict[str, Any]:
    before = _read_json(out / "hashes_before.json")["directories"]
    result: dict[str, Any] = {}
    for p in protocol.protected:
        name = Path(p).name
        now = hash_tree(p) if Path(p).exists() else {}
        old = before.get(name, {}).get("files", {})
        changed = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
        result[name] = {"files": len(now), "identical": not changed, "changed_or_missing": changed[:20]}
    return result


def freeze_stage(cfg: Config, out: Path, protocol: Protocol = PRODUCTION, log: Log = print, command: str = "",
                 run_tests: bool = True) -> dict[str, Any]:
    """Verify all ten models and write ``frozen_models.json`` before any test seed is used."""
    check_output_dir(out, protocol.protected)
    pre = _require_preflight(out)
    if (out / "frozen_models.json").exists():
        raise SystemExit(f"{out / 'frozen_models.json'} already exists: the freeze is never redone")
    if (out / "test_exposure.json").exists() or (out / "eval").exists():
        raise Phase5Error("evaluation outputs exist before the freeze: stop and report")
    problems: list[str] = []
    reused = verify_reused(cfg, protocol)
    new = verify_new(cfg, out, protocol)
    by_id = {r["run_id"]: r for r, _ in reused + new}
    records = [by_id[s.run_id] for s in protocol.all_specs()]
    if len(records) != len(protocol.all_specs()) or len({r["run_id"] for r in records}) != len(records):
        problems.append("the ten model identifiers are not unique")
    hashes = _hashes_unchanged(out, protocol)
    if not all(v["identical"] for v in hashes.values()):
        problems.append(f"earlier phase outputs changed since the preflight: {hashes}")
    proto = dict(pre["protocol"])
    if proto.get("copy"):
        if file_sha256(_resolve(proto["copy"])) != proto.get("sha256"):
            problems.append("the protocol copy changed since the preflight")
    elif protocol.strict:
        problems.append("no approved protocol document recorded at preflight")
    if protocol.strict:
        if source_hash_excluding() != PHASE4C_SOURCE_HASH:
            problems.append("pre-existing source files changed since Phase 4C")
        if config_hash(cfg) != APPROVED_CONFIG_HASH:
            problems.append("configuration hash changed")
    tests = run_test_suite() if run_tests else {"summary": "not run (miniature)", "returncode": 0}
    if tests.get("returncode") != 0:
        problems.append(f"test suite failed: {tests.get('summary')}")
    if problems:
        raise Phase5Error("freeze refused: " + "; ".join(problems))
    seeds = protocol.evaluation_seeds(cfg)
    frozen_utc = _now()
    manifest_rows = [{k: r[k] for k in ("run_id", "algorithm", "alpha", "gamma", "training_seed", "model_phase",
                                        "provenance", "model_npz", "model_json", "npz_sha256", "json_sha256",
                                        "q_sha256", "counts_sha256", "training_states_visited",
                                        "training_state_action_pairs_visited")} for r in records]
    write_csv(out / "manifest.csv", manifest_rows)
    payload = {
        "phase": PHASE, "stage": "freeze", "frozen_utc": frozen_utc, "command": command,
        "protocol": proto, "models": records,
        "counts": {"models": len(records), "reused_4C": len(reused), "new_phase5": len(new)},
        "configurations": {a: {"alpha": al, "gamma": g} for a, al, g in protocol.configs},
        "training": {"scenarios": ["normal"], "episodes": protocol.episodes,
                     "epsilon": _expected_epsilon(protocol.episodes), "q_init": 0.0,
                     "training_seeds": list(protocol.training_seeds), "reused_seeds": list(protocol.reused_seeds),
                     "new_seeds": list(protocol.new_seeds)},
        "evaluation": {"seed_mode": "test" if protocol.miniature_seeds is None else "unit_tests",
                       "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "seed_list": seeds,
                       "seed_list_sha256": _seed_digest(seeds), "order": "ascending",
                       "scenarios": list(protocol.scenarios), "baselines": list(BASELINE_NAMES),
                       "counterfactual": ESSENTIAL_ONLY,
                       "rl_policy": "greedy (epsilon = 0) on the frozen Q-table; tie-break RNG seeded by (778, episode seed)",
                       "baseline_policy_rng_base": cfg.seeds.baseline_policy_seed,
                       "evaluation_policy_rng_base": cfg.seeds.evaluation_policy_seed,
                       "reference_gamma": cfg.reference_gamma, "primary_metric": PRIMARY},
        "budget": protocol.budget(),
        "config_hash": config_hash(cfg), "config_label": cfg.raw.get("config_label"),
        "source_hash": source_hash(), "source_hash_excluding_phase5_module": source_hash_excluding(),
        "source_files": source_file_hashes(), "git": git_info() if protocol.strict else {},
        "versions": environment_versions(), "earlier_outputs_unchanged": hashes, "tests": tests,
        "test_seeds_used_before_freeze": False,
        "note": "no single best model is selected among the five per algorithm; all ten are evaluated",
    }
    _write_json(out / "frozen_models.json", payload)
    log(f"  froze {len(records)} models ({len(reused)} reused from 4C, {len(new)} new) at {frozen_utc}")
    return payload


def _load_frozen(out: Path) -> dict[str, Any]:
    path = out / "frozen_models.json"
    if not path.exists():
        raise SystemExit("no frozen_models.json: run the freeze stage first")
    return _read_json(path)


def load_frozen_models(cfg: Config, frozen: dict[str, Any], protocol: Protocol) -> list[tuple[dict[str, Any], TabularAgent]]:
    """Reload every frozen model and require byte-identical files and identical tables."""
    expected = [s.run_id for s in protocol.all_specs()]
    if [m["run_id"] for m in frozen["models"]] != expected:
        raise Phase5Error(f"frozen models {[m['run_id'] for m in frozen['models']]} != {expected}")
    specs = {s.run_id: s for s in protocol.all_specs()}
    loaded = []
    for rec in frozen["models"]:
        spec = specs[rec["run_id"]]
        npz, js = _resolve(rec["model_npz"]), _resolve(rec["model_json"])
        if file_sha256(npz) != rec["npz_sha256"] or file_sha256(js) != rec["json_sha256"]:
            raise ModelVerificationError(f"{rec['run_id']}: model file changed since the freeze")
        now, agent = verify_model(cfg, spec, npz, js, rec["model_phase"])
        for k in ("q_sha256", "counts_sha256", "q_sha256_full", "state_visits_sha256_full", "sa_visits_sha256_full"):
            if now[k] != rec[k]:
                raise ModelVerificationError(f"{rec['run_id']}: {k} changed since the freeze")
        loaded.append((rec, agent))
    return loaded


# --------------------------------------------------------------------------- stage 4: evaluation


_ACCESS_KEY = object()


@dataclass(frozen=True)
class SeedAccess:
    """Proof that a guard validated the evaluation request (created only by the two guards below)."""

    seeds: tuple[int, ...]
    mode: str
    key: object = field(default=None, repr=False, compare=False)


def authorise_test_evaluation(cfg: Config, out: Path, protocol: Protocol, allow_test_seeds: bool) -> SeedAccess:
    """Production guard: explicit flag, production protocol, passed preflight, valid freeze, exact design."""
    if not allow_test_seeds:
        raise SeedPolicyError("test seeds 30000-30199 need --allow-test-seeds (Phase 5 only)")
    if protocol != PRODUCTION:
        raise SeedPolicyError("test seeds are reserved for the approved production protocol")
    pre = _require_preflight(out)
    if pre.get("protocol", {}).get("sha256") is None:
        raise SeedPolicyError("no approved protocol document recorded at preflight")
    frozen = _load_frozen(out)
    seeds = protocol.evaluation_seeds(cfg)
    ev = frozen["evaluation"]
    if ev.get("seed_mode") != "test" or ev.get("seed_list") != seeds or ev.get("seed_list_sha256") != _seed_digest(seeds):
        raise SeedPolicyError("the freeze manifest does not name exactly the 200 test seeds")
    if ev.get("scenarios") != list(SCENARIOS) or ev.get("baselines") != list(BASELINE_NAMES):
        raise SeedPolicyError("the freeze manifest does not name exactly the approved scenarios and baselines")
    if [m["run_id"] for m in frozen["models"]] != [s.run_id for s in protocol.all_specs()]:
        raise SeedPolicyError("the freeze manifest does not name exactly the ten approved models")
    return SeedAccess(tuple(seeds), "test", _ACCESS_KEY)


def authorise_miniature(cfg: Config, protocol: Protocol) -> SeedAccess:
    """Test-only guard: unit-test seeds only; test seeds are refused before anything is read."""
    if protocol.miniature_seeds is None:
        raise SeedPolicyError("the miniature interface needs a protocol with unit-test seeds")
    return SeedAccess(tuple(protocol.evaluation_seeds(cfg)), "unit_tests", _ACCESS_KEY)


def build_policies(cfg: Config, models: Sequence[tuple[dict[str, Any], TabularAgent]]
                   ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Six baselines plus the frozen greedy agents, with trace tags; names must be unique."""
    policies: dict[str, Any] = dict(make_baselines(cfg))
    if tuple(policies) != BASELINE_NAMES:
        raise Phase5Error(f"baselines {list(policies)} != {list(BASELINE_NAMES)}")
    empty = {k: "" for k in TAG_FIELDS}
    tags = {name: {**empty, "policy_kind": "baseline"} for name in policies}
    tags[ESSENTIAL_ONLY] = {**empty, "policy_kind": "counterfactual"}
    for rec, agent in models:
        name = rec["run_id"]
        if name in policies or name == ESSENTIAL_ONLY:
            raise Phase5Error(f"duplicate policy name {name!r}")
        policies[name] = GreedyAgentPolicy(cfg, agent, name)
        tags[name] = {"policy_kind": "rl", "run_id": name, "config_id": rec["config_id"], "algorithm": rec["algorithm"],
                      "alpha": rec["alpha"], "gamma": rec["gamma"], "training_seed": rec["training_seed"],
                      "model_phase": rec["model_phase"]}
    return policies, tags


def _evaluate_core(cfg: Config, out: Path, protocol: Protocol, access: SeedAccess, log: Log, command: str
                   ) -> list[dict[str, Any]]:
    if not isinstance(access, SeedAccess) or access.key is not _ACCESS_KEY:
        raise SeedPolicyError("evaluation without a validated seed access")
    seeds = list(access.seeds)
    kinds = {cfg.seeds.classify(s) for s in seeds}
    if "test" in kinds and (access.mode != "test" or tuple(seeds) != TEST_SEEDS or kinds != {"test"}):
        raise SeedPolicyError("test seeds may only be evaluated as the complete approved list")
    if "test" not in kinds and (access.mode != "unit_tests" or kinds != {"unit_tests"}):
        raise SeedPolicyError(f"seed ranges {sorted(map(str, kinds))} are not allowed for this evaluation")
    check_output_dir(out, protocol.protected)
    frozen = _load_frozen(out)
    ev = frozen["evaluation"]
    if ev.get("seed_list") != seeds or ev.get("scenarios") != list(protocol.scenarios):
        raise SeedPolicyError("the evaluation request differs from the freeze manifest")
    if (out / "eval").exists() or (out / "test_exposure.json").exists():
        raise SystemExit("evaluation outputs already exist: no re-run without the owner's decision")
    models = load_frozen_models(cfg, frozen, protocol)
    hashes = _hashes_unchanged(out, protocol)
    if not all(v["identical"] for v in hashes.values()):
        raise Phase5Error(f"earlier phase outputs changed since the preflight: {hashes}")
    policies, tags = build_policies(cfg, models)
    agents = {rec["run_id"]: agent for rec, agent in models}
    before = {rid: array_sha256(a.q, a.state_visits, a.sa_visits) for rid, a in agents.items()}
    exposure_path = out / "test_exposure.json"
    exposure: dict[str, Any] = {
        "status": "started", "seed_mode": access.mode, "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds),
        "scenarios": list(protocol.scenarios), "started_utc": _now(), "frozen_utc": frozen["frozen_utc"],
        "frozen_models_sha256": file_sha256(out / "frozen_models.json"), "scenarios_completed": [], "command": command,
    }
    _write_json(exposure_path, exposure)  # recorded before the first seed is simulated
    started, t0 = _now(), time.perf_counter()
    summaries: list[dict[str, Any]] = []
    try:
        for scenario in protocol.scenarios:
            sink = GzipCsvSink(out / "eval" / f"daily_{scenario}.csv.gz")

            def tagged(rows: list[dict[str, Any]], sink: GzipCsvSink = sink) -> None:
                if rows:
                    t = tags[rows[0]["policy"]]
                    sink([{**r, **t} for r in rows])

            try:
                res = evaluate_policies(cfg, policies, scenario, seeds, trace_sink=tagged)
            finally:
                sink.close()
            summaries += [{**s, **tags[s["policy"]]} for s in res.summaries]
            exposure["scenarios_completed"].append(scenario)
            _write_json(exposure_path, exposure)
            log(f"  {scenario}: {len(res.summaries)} episodes ({time.perf_counter() - t0:.1f} s)")
        after = {rid: array_sha256(a.q, a.state_visits, a.sa_visits) for rid, a in agents.items()}
        changed = [rid for rid in before if before[rid] != after[rid]]
        if changed:
            raise Phase5Error(f"evaluation changed Q or visit counts of {changed}")
        budget = protocol.budget()
        if len(summaries) != budget["total_episodes"]:
            raise Phase5Error(f"{len(summaries)} episodes evaluated, the protocol budget is {budget['total_episodes']}")
    except BaseException as exc:
        exposure.update(status="interrupted", error=f"{type(exc).__name__}: {exc}", interrupted_utc=_now())
        _write_json(exposure_path, exposure)
        raise
    write_csv(out / "eval" / "episodes.csv", summaries)
    kinds_count = Counter(s["policy_kind"] for s in summaries)
    exposure.update(status="completed", finished_utc=_now(), episodes=len(summaries),
                    daily_rows=sum(int(s["days"]) for s in summaries))
    _write_json(exposure_path, exposure)
    _write_json(out / "metadata_evaluate.json", {
        "phase": PHASE, "stage": "evaluate", "started_utc": started, "finished_utc": _now(),
        "wall_seconds": round(time.perf_counter() - t0, 1), "command": command, "source_hash": source_hash(),
        "config_hash": config_hash(cfg), "versions": environment_versions(), "seed_mode": access.mode,
        "seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "scenarios": list(protocol.scenarios),
        "policies": list(policies) + [ESSENTIAL_ONLY], "episodes": len(summaries),
        "episodes_by_kind": dict(kinds_count), "daily_rows": exposure["daily_rows"], "q_unchanged_by_evaluation": True,
        "frozen_utc": frozen["frozen_utc"],
    })
    return summaries


def evaluate_stage(cfg: Config, out: Path, protocol: Protocol = PRODUCTION, allow_test_seeds: bool = False,
                   log: Log = print, command: str = "") -> list[dict[str, Any]]:
    """Production evaluation on the 200 test seeds. There is no seed, scenario or model override."""
    access = authorise_test_evaluation(cfg, out, protocol, allow_test_seeds)
    return _evaluate_core(cfg, out, protocol, access, log, command)


def evaluate_miniature(cfg: Config, out: Path, protocol: Protocol, log: Log = print) -> list[dict[str, Any]]:
    """Test-only evaluation on unit-test seeds (never test seeds)."""
    access = authorise_miniature(cfg, protocol)
    return _evaluate_core(cfg, out, protocol, access, log, "miniature")


# --------------------------------------------------------------------------- stage 5: audit and recompute


def _stream_episodes(path: Path) -> Iterator[list[dict[str, str]]]:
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


def _fmt_tag(v: Any) -> str:
    return "" if v == "" or v is None else str(v)


class TraceAudit:
    """Checks every daily row: identity, seeds, days, shared exogenous paths, counterfactual alignment,
    accounting invariants, reward sums, state continuity and, for agents, greedy actions and coverage flags."""

    def __init__(self, cfg: Config, scenarios: Sequence[str], seeds: Sequence[int], tags: dict[str, dict[str, Any]],
                 agents: dict[str, TabularAgent]) -> None:
        self.cfg, self.tol = cfg, cfg.invariant_tolerance
        self.scenarios, self.seed_list, self.seeds = list(scenarios), list(seeds), set(int(s) for s in seeds)
        self.tags = {p: {k: _fmt_tag(v) for k, v in t.items()} for p, t in tags.items()}
        self.agents = agents
        self.exo: dict[tuple[str, int, int], tuple[str, ...]] = {}
        self.cf: dict[tuple[str, int, int], float] = {}
        self.seen: dict[tuple[str, str], list[int]] = {}
        self.problems: Counter[str] = Counter()
        self.examples: list[str] = []
        self.rows = self.episodes = self.greedy_checked = self.exogenous_checked = 0

    def _bad(self, kind: str, detail: str) -> None:
        self.problems[kind] += 1
        if len(self.examples) < 25:
            self.examples.append(f"{kind}: {detail}")

    def episode(self, scenario: str, rows: list[dict[str, str]]) -> None:
        cfg, tol = self.cfg, self.tol
        self.episodes += 1
        self.rows += len(rows)
        p, seed = rows[0]["policy"], int(rows[0]["seed"])
        where = f"{scenario}/{p}/{seed}"
        if any(r["policy"] != p or int(r["seed"]) != seed or r["scenario"] != scenario for r in rows):
            self._bad("mixed episode", where)
        if [int(r["day"]) for r in rows] != list(range(cfg.episode_days)):
            self._bad("days not 0..29", where)
        if p not in self.tags:
            self._bad("unknown policy", where)
            return
        if seed not in self.seeds:
            self._bad("seed outside the evaluation list", where)
        self.seen.setdefault((scenario, p), []).append(seed)
        tags = self.tags[p]
        if any(r.get(k, "") != v for r in rows for k, v in tags.items()):
            self._bad("trace tags differ from the frozen identity", where)
        kind = tags["policy_kind"]
        agent = self.agents.get(p) if kind == "rl" else None
        last = len(rows) - 1
        for i, r in enumerate(rows):
            f = lambda k: float(r[k])  # noqa: E731
            key = (scenario, seed, i)
            sig = tuple(r[k] for k in EXOGENOUS_FIELDS) + (tuple(r[k] for k in DAY0_FIELDS) if i == 0 else ())
            if kind == "counterfactual":
                if key in self.exo:
                    self._bad("duplicate counterfactual day", f"{where}/{i}")
                self.exo[key], self.cf[key] = sig, f("essential_unmet")
                if int(r["action_id"]) != -1 or f("discretionary_allocated") > tol:
                    self._bad("counterfactual released discretionary water", f"{where}/{i}")
            elif key not in self.exo:
                self._bad("policy row before or without its counterfactual", f"{where}/{i}")
            else:
                self.exogenous_checked += 1
                if self.exo[key] != sig:
                    self._bad("exogenous conditions differ between policies", f"{where}/{i}")
            cf_unmet = self.cf.get(key)
            if cf_unmet is None or f("essential_unmet_counterfactual") != cf_unmet:
                self._bad("counterfactual misaligned", f"{where}/{i}")
            if abs(f("avoidable_essential_unmet") - max(0.0, f("essential_unmet") - f("essential_unmet_counterfactual"))) > REWARD_TOL:
                self._bad("avoidable shortfall inconsistent", f"{where}/{i}")
            self._invariants(r, f"{where}/{i}")
            if abs(sum(f(f"r_{c}") for c in REWARD_COMPONENTS) - f("reward")) > REWARD_TOL:
                self._bad("reward components do not sum to the reward", f"{where}/{i}")
            if i < last and f("r_terminal") != 0.0:
                self._bad("terminal reward before the last day", f"{where}/{i}")
            if (r["done"] in ("1", "True", "true")) != (i == last):
                self._bad("done flag", f"{where}/{i}")
            if i > 0:
                prev = rows[i - 1]
                for a, b in (("storage_before_inflow", "storage_after"), ("soil_before_A", "soil_after_A"),
                             ("soil_before_B", "soil_after_B"), ("health_before_A", "health_after_A"),
                             ("health_before_B", "health_after_B")):
                    if abs(f(a) - float(prev[b])) > tol:
                        self._bad("state not continuous between days", f"{where}/{i}/{a}")
            if agent is not None:
                state, action = int(r["state_index"]), int(r["action_id"])
                qrow = agent.q[state]
                self.greedy_checked += 1
                if action not in set(np.flatnonzero(qrow == qrow.max()).tolist()):
                    self._bad("agent action is not greedy on the frozen Q", f"{where}/{i}")
                if int(r["state_seen_in_training"]) != int(agent.state_visits[state] > 0) or \
                        int(r["action_tried_in_training"]) != int(agent.sa_visits[state, action] > 0):
                    self._bad("coverage flags differ from the frozen visit counts", f"{where}/{i}")
            elif any(r.get(k, "") != "" for k in ("state_index", "state_seen_in_training", "action_tried_in_training")):
                self._bad("non-agent row carries agent fields", f"{where}/{i}")

    def _invariants(self, r: dict[str, str], where: str) -> None:
        tol, cap = self.tol, self.cfg.capacity
        f = lambda k: float(r[k])  # noqa: E731
        sb, av, sa, spill = f("storage_before_inflow"), f("available"), f("storage_after"), f("spill")
        ok = [-tol <= sb <= cap + tol, -tol <= av <= cap + tol, -tol <= sa <= cap + tol, spill >= -tol,
              abs(av + spill - (sb + f("inflow"))) <= tol]
        allocs = [(f(f"essential_alloc_{t}"), f(f"essential_demand_{t}")) for t in "AB"]
        allocs += [(f(f"optional_alloc_{t}"), f(f"optional_demand_{t}")) for t in "AB"]
        allocs += [(f(f"irrigation_{t}"), f(f"farm_demand_{t}")) for t in "AB"]
        ok += [-tol <= a <= d + tol for a, d in allocs]
        ess = f("essential_alloc_A") + f("essential_alloc_B")
        disc = f("optional_alloc_A") + f("optional_alloc_B") + f("irrigation_A") + f("irrigation_B")
        total, disc_alloc = f("total_allocated"), f("discretionary_allocated")
        ok += [total <= av + tol, abs(sa - (av - total)) <= tol, abs(total - (ess + disc)) <= tol,
               abs(disc_alloc - disc) <= tol]
        ess_demand = f("essential_demand_A") + f("essential_demand_B")
        ok.append(abs(f("essential_unmet") - max(0.0, ess_demand - ess)) <= tol)
        emergency = int(float(r["emergency_shortfall"]))
        if av >= ess_demand:
            ok += [f("essential_unmet") <= tol, emergency == 0]
        if emergency:
            ok.append(disc_alloc <= tol)
        ok.append(disc_alloc <= f("release_fraction") * max(0.0, av - ess) + tol)
        for k in ("soil_after_A", "soil_after_B", "health_after_A", "health_after_B", "stress_A", "stress_B",
                  "overwet_A", "overwet_B"):
            ok.append(-tol <= f(k) <= 1.0 + tol)
        if not all(ok):
            self._bad("accounting invariant violated", where)

    def finish(self, expected_policies: Sequence[str]) -> dict[str, Any]:
        for scenario in self.scenarios:
            for p in expected_policies:
                got = self.seen.get((scenario, p), [])
                if got != self.seed_list:
                    self._bad("episodes missing, duplicated or out of order",
                              f"{scenario}/{p}: {len(got)} episodes, {len(set(got))} distinct")
        extra = {k for k in self.seen if k[0] not in self.scenarios or k[1] not in expected_policies}
        if extra:
            self._bad("unexpected (scenario, policy) groups", str(sorted(extra)[:5]))
        n_cf = sum(1 for k in self.exo if k[2] == 0)
        return {"episodes": self.episodes, "daily_rows": self.rows, "counterfactual_episodes": n_cf,
                "exogenous_rows_compared": self.exogenous_checked, "greedy_decisions_checked": self.greedy_checked,
                "problems": sum(self.problems.values()), "problems_by_kind": dict(self.problems),
                "examples": self.examples, "invariant_tolerance": self.tol, "reward_tolerance": REWARD_TOL}


def recompute_and_audit(cfg: Config, out: Path, protocol: Protocol, seeds: Sequence[int],
                        tags: dict[str, dict[str, Any]], agents: dict[str, TabularAgent]
                        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Episode summaries recomputed from the raw daily traces alone, with a full audit of every row."""
    audit = TraceAudit(cfg, protocol.scenarios, seeds, tags, agents)
    summaries: list[dict[str, Any]] = []
    for scenario in protocol.scenarios:
        for rows in _stream_episodes(out / "eval" / f"daily_{scenario}.csv.gz"):
            audit.episode(scenario, rows)
            s = summarize_episode(rows, cfg)
            s["seed"] = int(rows[0]["seed"])
            t = tags.get(rows[0]["policy"], {})
            for k in TAG_FIELDS:
                s[k] = t.get(k, rows[0].get(k, ""))
            summaries.append(s)
    report = audit.finish(list(BASELINE_NAMES) + [s.run_id for s in protocol.all_specs()] + [ESSENTIAL_ONLY])
    return summaries, report


def compare_episode_tables(stored: Sequence[dict[str, str]], recomputed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """tune.compare_with_stored (relative tolerance 1e-12) plus column and key checks."""
    keys = [(r["scenario"], r["policy"], int(r["seed"])) for r in stored]
    duplicates = len(keys) - len(set(keys))
    try:
        check = compare_with_stored(stored, recomputed)
    except (ValueError, KeyError) as exc:  # different episode sets: recorded as a blocking mismatch
        return {"episodes": len(recomputed), "values_compared": 0, "max_abs_difference": math.nan, "mismatches": -1,
                "error": f"{type(exc).__name__}: {exc}", "duplicate_keys": duplicates, "column_problems": -1,
                "relative_tolerance": RELATIVE_TOL}
    columns = set(stored[0]) if stored else set()
    index = {(r["scenario"], r["policy"], int(r["seed"])): r for r in stored}
    column_problems = 0
    for s in recomputed:
        st = index[(s["scenario"], s["policy"], int(s["seed"]))]
        if not set(s) <= columns or any(st[k] != "" for k in columns - set(s)):
            column_problems += 1
    check.update(duplicate_keys=duplicates, column_problems=column_problems, relative_tolerance=RELATIVE_TOL)
    return check


# --------------------------------------------------------------------------- statistics


def stats(values: Iterable[float]) -> dict[str, Any]:
    """n, valid n, mean, sample SD (ddof = 1), SE = SD/sqrt(n) and mean ± 1.96·SE; NaN marks undefined."""
    v = [float(x) for x in values]
    valid = [x for x in v if math.isfinite(x)]
    n = len(valid)
    mean = sum(valid) / n if n else math.nan
    sd = math.sqrt(sum((x - mean) ** 2 for x in valid) / (n - 1)) if n > 1 else math.nan
    se = sd / math.sqrt(n) if n > 1 else math.nan
    return {"n": len(v), "n_valid": n, "mean": mean, "sd": sd, "se": se,
            "ci95_low": mean - Z95 * se, "ci95_high": mean + Z95 * se}


def paired(left: dict[int, float], right: dict[int, float], seeds: Sequence[int]) -> dict[str, Any]:
    """d_s = left_s − right_s over seeds where both are defined; D, SD, SE, CI95 and sign shares."""
    pairs, missing = [], 0
    for s in seeds:
        a, b = left.get(s, math.nan), right.get(s, math.nan)
        if math.isfinite(a) and math.isfinite(b):
            pairs.append((s, a, b, a - b))
        else:
            missing += 1
    diffs = [p[3] for p in pairs]
    st = stats(diffs)
    n = st["n_valid"]
    share = (lambda c: c / n) if n else (lambda c: math.nan)
    return {"n_pairs": n, "n_missing_pairs": missing, "left_mean": stats(p[1] for p in pairs)["mean"],
            "right_mean": stats(p[2] for p in pairs)["mean"],
            "D": st["mean"], "SD": st["sd"], "SE": st["se"], "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
            "share_positive": share(sum(d > ZERO_TOL for d in diffs)),
            "share_negative": share(sum(d < -ZERO_TOL for d in diffs)),
            "share_zero": share(sum(abs(d) <= ZERO_TOL for d in diffs)), "_pairs": pairs}


def mean_over_models(per_model: Sequence[dict[int, float]], seeds: Sequence[int]) -> dict[int, float]:
    """M_s = mean over the training seeds' models of X_{t,s}; NaN when any model's value is undefined."""
    out = {}
    for s in seeds:
        vals = [m.get(s, math.nan) for m in per_model]
        out[s] = sum(vals) / len(vals) if vals and all(math.isfinite(v) for v in vals) else math.nan
    return out


class Index:
    """Episode values by (scenario, policy, metric) -> {seed: value}."""

    def __init__(self, records: Iterable[dict[str, Any]], metrics: Sequence[str]) -> None:
        self.v: dict[tuple[str, str, str], dict[int, float]] = {}
        for r in records:
            for m in metrics:
                if m in r and r[m] != "":
                    self.v.setdefault((r["scenario"], r["policy"], m), {})[int(r["seed"])] = float(r[m])

    def get(self, scenario: str, policy: str, metric: str) -> dict[int, float]:
        return self.v.get((scenario, policy, metric), {})

    def has(self, scenario: str, policy: str, metric: str) -> bool:
        return (scenario, policy, metric) in self.v


def metric_names(records: Sequence[dict[str, Any]]) -> list[str]:
    """Numeric episode metrics in first-seen order (identifiers excluded)."""
    skip = set(TAG_FIELDS) | {"policy", "scenario", "seed", "days"}
    names: dict[str, None] = {}
    for r in records:
        for k, v in r.items():
            if k in skip or k in names:
                continue
            try:
                float(v)
            except (TypeError, ValueError):
                continue
            if v != "":
                names[k] = None
    return list(names)


def analyse(records: Sequence[dict[str, Any]], frozen: dict[str, Any], protocol: Protocol, seeds: Sequence[int]
            ) -> dict[str, list[dict[str, Any]]]:
    """Every Phase 5 analysis table, from episode records only (deterministic)."""
    metrics = metric_names(records)
    idx = Index(records, metrics)
    scen = list(protocol.scenarios)
    models = frozen["models"]
    by_alg = {a: [m for m in models if m["algorithm"] == a] for a in protocol.algorithms}
    groups = {"11-15 (all five, primary)": list(protocol.training_seeds),
              f"{protocol.reused_seeds[0]}-{protocol.reused_seeds[-1]} (used in tuning)": list(protocol.reused_seeds),
              f"{protocol.new_seeds[0]}-{protocol.new_seeds[-1]} (new)": list(protocol.new_seeds)}
    direction = lambda m: DIRECTION.get(m, CONTEXT)  # noqa: E731
    tables: dict[str, list[dict[str, Any]]] = {k: [] for k in (
        "per_run_summary", "baselines_summary", "algorithm_summary", "paired_comparisons", "paired_seed_differences",
        "training_seed_groups", "safety_diagnostics", "coverage", "hypothesis_tests")}

    # ---- per model (RL) and per baseline
    for m in models:
        for scenario in scen:
            for metric in metrics:
                if not idx.has(scenario, m["run_id"], metric):
                    continue
                vals = idx.get(scenario, m["run_id"], metric)
                st = stats(vals.get(s, math.nan) for s in seeds)
                tables["per_run_summary"].append({
                    "algorithm": m["algorithm"], "training_seed": m["training_seed"], "run_id": m["run_id"],
                    "model_phase": m["model_phase"], "scenario": scenario, "metric": metric,
                    "direction": direction(metric), "n_episodes": st["n"], "n_valid": st["n_valid"], "mean": st["mean"],
                    "sd": st["sd"], "se": st["se"], "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"]})
    baseline_rank: dict[tuple[str, str], int] = {}
    for scenario in scen:
        order = sorted(BASELINE_NAMES, key=lambda b: -stats(idx.get(scenario, b, PRIMARY).values())["mean"])
        for i, b in enumerate(order, 1):
            baseline_rank[(scenario, b)] = i
        for b in list(BASELINE_NAMES) + [ESSENTIAL_ONLY]:
            for metric in metrics:
                if not idx.has(scenario, b, metric):
                    continue
                vals = idx.get(scenario, b, metric)
                st = stats(vals.get(s, math.nan) for s in seeds)
                tables["baselines_summary"].append({
                    "scenario": scenario, "policy": b,
                    "kind": "diagnostic counterfactual, not a policy" if b == ESSENTIAL_ONLY else "baseline",
                    "rank_by_mean_discounted_return": baseline_rank.get((scenario, b), ""),
                    "note": "uses the one-step simulation model" if b == "myopic_greedy" else "",
                    "metric": metric, "direction": direction(metric), "n_episodes": st["n"], "n_valid": st["n_valid"],
                    "mean": st["mean"], "sd": st["sd"], "se": st["se"], "ci95_low": st["ci95_low"],
                    "ci95_high": st["ci95_high"]})

    def matrix(algorithm: str, scenario: str, metric: str, tseeds: Sequence[int]) -> list[dict[int, float]]:
        return [idx.get(scenario, m["run_id"], metric) for m in by_alg[algorithm] if m["training_seed"] in tseeds]

    def level(algorithm: str, scenario: str, metric: str, tseeds: Sequence[int]) -> dict[str, Any]:
        mats = matrix(algorithm, scenario, metric, tseeds)
        M = mean_over_models(mats, seeds)
        env = stats(M[s] for s in seeds)
        R = [stats(mt.get(s, math.nan) for s in seeds)["mean"] for mt in mats]
        tr = stats(R)
        everything = stats(v for mt in mats for v in (mt.get(s, math.nan) for s in seeds))
        row = {"n_training": len(mats), "n_env": env["n_valid"], "mean": env["mean"], "sd_env": env["sd"],
               "se_env": env["se"], "ci95_low_env": env["ci95_low"], "ci95_high_env": env["ci95_high"]}
        row.update({f"R_seed{t}": r for t, r in zip(tseeds, R)})
        row.update(sd_training=tr["sd"], se_training=tr["se"], min_R=min(R) if R else math.nan,
                   max_R=max(R) if R else math.nan, sd_all_episodes_descriptive=everything["sd"])
        return {"row": row, "M": M}

    def vs(algorithm: str, scenario: str, metric: str, tseeds: Sequence[int], right: dict[int, float],
           right_per_model: list[dict[int, float]] | None = None) -> dict[str, Any]:
        mats = matrix(algorithm, scenario, metric, tseeds)
        M = mean_over_models(mats, seeds)
        p = paired(M, right, seeds)
        D_t = []
        for j, mt in enumerate(mats):
            other = right_per_model[j] if right_per_model is not None else right
            D_t.append(paired(mt, other, seeds)["D"])
        tr = stats(D_t)
        p.update({f"D_seed{t}": d for t, d in zip(tseeds, D_t)})
        p.update(sd_training_D=tr["sd"], min_D_t=min(D_t) if D_t else math.nan, max_D_t=max(D_t) if D_t else math.nan)
        return p

    # ---- algorithm level
    for a in protocol.algorithms:
        for scenario in scen:
            for metric in metrics:
                if not all(idx.has(scenario, m["run_id"], metric) for m in by_alg[a]):
                    continue
                lv = level(a, scenario, metric, protocol.training_seeds)
                tables["algorithm_summary"].append({"algorithm": a, "scenario": scenario, "metric": metric,
                                                    "direction": direction(metric), **lv["row"]})

    # ---- paired comparisons
    def favourable(metric: str, D: float) -> str:
        d = direction(metric)
        if not math.isfinite(D) or d == CONTEXT:
            return ""
        if abs(D) <= ZERO_TOL:
            return "tie"
        return "left" if (D > 0) == (d == HIGHER) else "right"

    def add_paired(kind: str, left: str, right: str, scenario: str, metric: str, p: dict[str, Any]) -> None:
        pairs = p.pop("_pairs")
        row = {"comparison": kind, "left": left, "right": right, "scenario": scenario, "metric": metric,
               "direction": direction(metric), "sign": "D = left - right", **p,
               "favours": favourable(metric, p["D"]), "clear_difference_2se": bool(abs(p["D"]) > 2 * p["SE"])
               if math.isfinite(p["SE"]) else ""}
        primary = kind == "algorithm_vs_baseline" and metric == PRIMARY
        row["bonferroni_family"] = f"{FAMILY_SIZE} primary comparisons" if primary else ""
        row["z_bonferroni"] = Z_BONFERRONI if primary else ""
        row["bonferroni_low"] = p["D"] - Z_BONFERRONI * p["SE"] if primary else ""
        row["bonferroni_high"] = p["D"] + Z_BONFERRONI * p["SE"] if primary else ""
        tables["paired_comparisons"].append(row)
        for s, a_val, b_val, d in pairs:
            tables["paired_seed_differences"].append({"comparison": kind, "left": left, "right": right,
                                                       "scenario": scenario, "metric": metric, "seed": s,
                                                       "left_value": a_val, "right_value": b_val, "d": d})

    for scenario in scen:
        for metric in PAIRED_METRICS:
            for a in protocol.algorithms:
                if not all(idx.has(scenario, m["run_id"], metric) for m in by_alg[a]):
                    continue
                for b in BASELINE_NAMES:
                    add_paired("algorithm_vs_baseline", a, b, scenario, metric,
                               vs(a, scenario, metric, protocol.training_seeds, idx.get(scenario, b, metric)))
            if len(protocol.algorithms) == 2:
                qa, sa = protocol.algorithms
                if all(idx.has(scenario, m["run_id"], metric) for m in by_alg[qa] + by_alg[sa]):
                    right_models = matrix(sa, scenario, metric, protocol.training_seeds)
                    add_paired(f"{qa}_vs_{sa}", qa, sa, scenario, metric,
                               vs(qa, scenario, metric, protocol.training_seeds,
                                  mean_over_models(right_models, seeds), right_models))

    # ---- training-seed groups (secondary, descriptive)
    for a in protocol.algorithms:
        for gname, tseeds in groups.items():
            for scenario in scen:
                for metric in GROUP_METRICS:
                    lv = level(a, scenario, metric, tseeds)
                    base = {"algorithm": a, "group": gname, "training_seeds": " ".join(map(str, tseeds)),
                            "scenario": scenario, "metric": metric, "direction": direction(metric)}
                    tables["training_seed_groups"].append({**base, "comparator": "", **lv["row"]})
                    for b in BASELINE_NAMES:
                        p = vs(a, scenario, metric, tseeds, idx.get(scenario, b, metric))
                        p.pop("_pairs")
                        tables["training_seed_groups"].append({**base, "comparator": b, "n_training": len(tseeds),
                                                               **p, "favours": favourable(metric, p["D"])})

    # ---- safety diagnostics (avoidable essential shortfall; diagnostic only)
    for scenario in scen:
        for metric in SAFETY_METRICS:
            subjects: list[tuple[str, str, dict[int, float]]] = []
            for a in protocol.algorithms:
                subjects.append(("algorithm (mean of 5 models)", a,
                                 mean_over_models(matrix(a, scenario, metric, protocol.training_seeds), seeds)))
            for m in models:
                subjects.append(("single model", m["run_id"], idx.get(scenario, m["run_id"], metric)))
            for kind, name, vals in subjects:
                for b in BASELINE_NAMES:
                    p = paired(vals, idx.get(scenario, b, metric), seeds)
                    p.pop("_pairs")
                    tables["safety_diagnostics"].append({
                        "scenario": scenario, "metric": metric, "subject_kind": kind, "subject": name, "comparator": b,
                        **p, "D_gt_0": bool(p["D"] > 0), "D_gt_2SE": bool(p["D"] > 2 * p["SE"]) if math.isfinite(p["SE"]) else "",
                        "note": "diagnostic only: not a selection threshold, not a rejection rule, not proof of safety"})

    # ---- coverage (training from visit counts; evaluation from the decision flags)
    for m in models:
        row = {"algorithm": m["algorithm"], "training_seed": m["training_seed"], "run_id": m["run_id"],
               "model_phase": m["model_phase"]}
        row.update({k: m[k] for k in m if k.startswith("training_") and k not in ("training_seed", "training_env_seeds")})
        for scenario in scen:
            for metric in RL_ONLY_METRICS:
                row[f"{scenario}_{metric}_mean"] = stats(idx.get(scenario, m["run_id"], metric).values())["mean"]
        tables["coverage"].append(row)
    for a in protocol.algorithms:
        row = {"algorithm": a, "training_seed": "all five (mean)", "run_id": "", "model_phase": ""}
        for scenario in scen:
            for metric in RL_ONLY_METRICS:
                row[f"{scenario}_{metric}_mean"] = stats(
                    mean_over_models(matrix(a, scenario, metric, protocol.training_seeds), seeds).values())["mean"]
        tables["coverage"].append(row)

    # ---- hypotheses (decided by rules fixed before the test data were seen)
    pc = {(r["left"], r["right"], r["scenario"], r["metric"]): r for r in tables["paired_comparisons"]
          if r["comparison"] == "algorithm_vs_baseline"}
    for scenario in scen:
        strongest = min(BASELINE_NAMES, key=lambda b: baseline_rank[(scenario, b)])
        for a in protocol.algorithms:
            rows = [pc[(a, b, scenario, PRIMARY)] for b in BASELINE_NAMES]
            s = pc[(a, strongest, scenario, PRIMARY)]
            tables["hypothesis_tests"].append({
                "hypothesis": "H1", "scenario": scenario, "algorithm": a, "comparator": strongest,
                "comparator_role": "strongest baseline (highest mean discounted return in this scenario)",
                "metric": PRIMARY, "algorithm_mean": s["left_mean"], "comparator_mean": s["right_mean"], "D": s["D"],
                "SE": s["SE"], "ci95_low": s["ci95_low"], "ci95_high": s["ci95_high"],
                "bonferroni_low": s["bonferroni_low"], "bonferroni_high": s["bonferroni_high"],
                "min_D_over_six_baselines": min(r["D"] for r in rows),
                "baselines_with_D_positive": sum(r["D"] > 0 for r in rows),
                "descriptive_support_all_six_D_positive": all(r["D"] > 0 for r in rows),
                "baselines_with_bonferroni_low_positive": sum(r["bonferroni_low"] > 0 for r in rows),
                "bonferroni_support_all_six_lower_bounds_positive": all(r["bonferroni_low"] > 0 for r in rows)})
        for a in protocol.algorithms:
            for b in BASELINE_NAMES:
                st, av = pc[(a, b, scenario, "mean_daily_stress")], pc[(a, b, scenario, "avoidable_essential_shortfall_volume")]
                he, es = pc[(a, b, scenario, "final_mean_health")], pc[(a, b, scenario, "essential_shortfall_volume")]
                tables["hypothesis_tests"].append({
                    "hypothesis": "H2", "scenario": scenario, "algorithm": a, "comparator": b,
                    "comparator_role": "baseline", "metric": "mean_daily_stress & avoidable_essential_shortfall_volume",
                    "D_stress": st["D"], "SE_stress": st["SE"], "ci95_low_stress": st["ci95_low"],
                    "ci95_high_stress": st["ci95_high"], "D_avoidable": av["D"], "SE_avoidable": av["SE"],
                    "ci95_low_avoidable": av["ci95_low"], "ci95_high_avoidable": av["ci95_high"],
                    "descriptive_support_stress_lower_and_avoidable_not_higher": bool(st["D"] < 0 and av["D"] <= 0),
                    "D_final_mean_health": he["D"], "SE_final_mean_health": he["SE"],
                    "D_essential_shortfall_volume": es["D"], "SE_essential_shortfall_volume": es["SE"]})
    return tables


# --------------------------------------------------------------------------- serialisation


def _cell(v: Any) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "NA"
        return repr(v)
    if isinstance(v, (list, tuple)):
        return " ".join(map(str, v))
    return str(v)


def table_bytes(rows: Sequence[dict[str, Any]]) -> bytes:
    """Deterministic CSV: header from first-seen keys, floats by repr, undefined values as NA."""
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow([_cell(r[k]) if k in r else "" for k in fields])
    return buf.getvalue().encode("utf-8")


TABLE_FILES: dict[str, str] = {
    "per_run_summary": "per_run_summary.csv", "baselines_summary": "baselines_summary.csv",
    "algorithm_summary": "algorithm_summary.csv", "paired_comparisons": "paired_comparisons.csv",
    "paired_seed_differences": "paired_seed_differences.csv.gz", "training_seed_groups": "training_seed_groups.csv",
    "safety_diagnostics": "safety_diagnostics.csv", "coverage": "coverage.csv", "hypothesis_tests": "hypothesis_tests.csv",
}


def _records_from_stored(stored: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    return [dict(r) for r in stored]


# --------------------------------------------------------------------------- stage 5: summarize


def summarize_stage(cfg: Config, out: Path, protocol: Protocol = PRODUCTION, log: Log = print, command: str = "",
                    run_tests: bool = True) -> dict[str, Any]:
    """Audit and recompute everything from the raw files (no simulation), then the fixed analysis."""
    check_output_dir(out, protocol.protected)
    started, t0 = _now(), time.perf_counter()
    frozen = _load_frozen(out)
    exposure = _read_json(out / "test_exposure.json") if (out / "test_exposure.json").exists() else {}
    if exposure.get("status") != "completed":
        raise Phase5Error(f"the evaluation is not complete (status {exposure.get('status')!r}): stop and report")
    seeds = list(frozen["evaluation"]["seed_list"])
    mode = frozen["evaluation"]["seed_mode"]
    if mode == "test" and (tuple(seeds) != TEST_SEEDS or protocol != PRODUCTION):
        raise SeedPolicyError("the production summary needs the production protocol and the 200 test seeds")
    if mode != "test" and any(cfg.seeds.classify(s) != "unit_tests" for s in seeds):
        raise SeedPolicyError("a miniature summary may contain unit-test seeds only")
    models = load_frozen_models(cfg, frozen, protocol)
    _, tags = build_policies(cfg, models)
    agents = {rec["run_id"]: agent for rec, agent in models}
    recomputed, audit = recompute_and_audit(cfg, out, protocol, seeds, tags, agents)
    log(f"  audited {audit['daily_rows']} daily rows of {audit['episodes']} episodes: {audit['problems']} problems")
    stored = read_trace_csv(out / "eval" / "episodes.csv")
    check = compare_episode_tables(stored, recomputed)
    log(f"  recomputed {check['episodes']} episode summaries: {check['values_compared']} values, "
        f"{check['mismatches']} mismatches (max |diff| {check['max_abs_difference']:.3g})")
    budget = protocol.budget()
    counts = {"episodes": len(recomputed), "expected_episodes": budget["total_episodes"],
              "daily_rows": audit["daily_rows"], "expected_daily_rows": budget["daily_rows"],
              "by_kind": dict(Counter(s["policy_kind"] for s in recomputed)),
              "by_scenario": dict(Counter(s["scenario"] for s in recomputed)),
              "distinct_seeds": len({int(s["seed"]) for s in recomputed}),
              "seeds_outside_list": sorted({int(s["seed"]) for s in recomputed} - set(seeds))[:5]}
    nonfinite = {m: sum(1 for s in recomputed if m in s and not math.isfinite(float(s[m]))) for m in REQUIRED_FINITE}
    missing = {m: sum(1 for s in recomputed if s["policy_kind"] != "counterfactual" and m not in s) for m in REQUIRED_FINITE}
    blocking = []
    if audit["problems"]:
        blocking.append(f"trace audit found {audit['problems']} problems")
    if check["mismatches"] or check["duplicate_keys"] or check["column_problems"]:
        blocking.append("stored episode table does not match the raw traces")
    if counts["episodes"] != counts["expected_episodes"] or counts["daily_rows"] != counts["expected_daily_rows"]:
        blocking.append(f"budget mismatch: {counts}")
    if counts["seeds_outside_list"] or counts["distinct_seeds"] != len(seeds):
        blocking.append("seed list mismatch")
    if any(nonfinite.values()) or any(missing.values()):
        blocking.append(f"primary or H2 metrics missing/non-finite: {nonfinite} {missing}")
    integrity = {"phase": PHASE, "checked_utc": _now(), "trace_audit": audit, "episode_table": check, "counts": counts,
                 "nonfinite_required_metrics": nonfinite, "missing_required_metrics": missing,
                 "blocking_problems": blocking}
    if blocking:
        _write_json(out / "integrity.json", integrity)
        raise Phase5Error("integrity checks failed: " + "; ".join(blocking))

    first = analyse(recomputed, frozen, protocol, seeds)
    second = analyse(_records_from_stored(stored), frozen, protocol, seeds)
    rendered = {name: table_bytes(rows) for name, rows in first.items()}
    again = {name: table_bytes(rows) for name, rows in second.items()}
    determinism = {name: {"rows": len(first[name]), "sha256": hashlib.sha256(rendered[name]).hexdigest(),
                          "identical_second_computation": rendered[name] == again[name]} for name in first}
    if not all(d["identical_second_computation"] for d in determinism.values()):
        raise Phase5Error(f"analysis tables differ between the two computations: {determinism}")
    rewrite = []
    for name, data in rendered.items():
        path = out / TABLE_FILES[name]
        if path.exists():
            existing = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
            if existing != data:
                raise Phase5Error(f"{path.name} exists with different content: derived tables are never silently replaced")
            continue
        rewrite.append(path.name)
        path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    log(f"  analysis tables computed twice from the files: identical ({len(rendered)} tables; written: {len(rewrite)})")

    hashes = _hashes_unchanged(out, protocol)
    model_files = {rec["run_id"]: {"npz_identical": file_sha256(_resolve(rec["model_npz"])) == rec["npz_sha256"],
                                   "json_identical": file_sha256(_resolve(rec["model_json"])) == rec["json_sha256"]}
                   for rec in frozen["models"]}
    tests = run_test_suite() if run_tests else {"summary": "not run (miniature)", "returncode": 0}
    hyp = first["hypothesis_tests"]
    h1 = {f"{r['scenario']}:{r['algorithm']}": {
        "strongest_baseline": r["comparator"], "D": r["D"], "SE": r["SE"],
        "descriptive_support": r["descriptive_support_all_six_D_positive"],
        "bonferroni_support": r["bonferroni_support_all_six_lower_bounds_positive"]} for r in hyp if r["hypothesis"] == "H1"}
    gate = {
        "ten_valid_frozen_models_6_reused_4_new": frozen["counts"] == {"models": 10, "reused_4C": 6, "new_phase5": 4}
        if mode == "test" else frozen["counts"]["models"] == len(protocol.all_specs()),
        "complete_evaluation_all_seeds_scenarios_policies": not blocking,
        "every_number_recomputed_from_raw_files": check["mismatches"] == 0 and audit["problems"] == 0,
        "analysis_tables_deterministic": all(d["identical_second_computation"] for d in determinism.values()),
        "earlier_phase_outputs_unchanged": all(v["identical"] for v in hashes.values()),
        "frozen_models_unchanged": all(all(v.values()) for v in model_files.values()),
        "tests_pass_after_evaluation": tests.get("returncode") == 0,
        "test_seeds_used_for_selection_or_training": False,
    }
    gate_passed = all(v for k, v in gate.items() if k != "test_seeds_used_for_selection_or_training") \
        and gate["test_seeds_used_for_selection_or_training"] is False
    recomputation = {"phase": PHASE, "computed_utc": _now(), "episode_table": check,
                     "trace_audit_summary": {k: audit[k] for k in ("episodes", "daily_rows", "problems",
                                                                     "exogenous_rows_compared",
                                                                     "greedy_decisions_checked")},
                     "analysis_tables": determinism, "tables_written": rewrite,
                     "statistics": {"z95": Z95, "bonferroni_family": FAMILY_SIZE, "z_bonferroni": Z_BONFERRONI,
                                    "zero_tolerance_for_sign_shares": ZERO_TOL, "sd": "sample SD, ddof = 1",
                                    "relative_tolerance_stored_vs_recomputed": RELATIVE_TOL}}
    integrity.update(earlier_outputs=hashes, frozen_model_files=model_files, tests_after=tests, gate=gate,
                     gate_passed=gate_passed)
    _write_json(out / "integrity.json", integrity)
    _write_json(out / "recomputation.json", recomputation)
    meta_eval = _read_json(out / "metadata_evaluate.json") if (out / "metadata_evaluate.json").exists() else {}
    meta_train = _read_json(out / "metadata_train.json") if (out / "metadata_train.json").exists() else {}
    _write_json(out / "run_metadata.json", {
        "phase": "5 - final experiments", "created_utc": _now(), "command": command, "protocol": frozen["protocol"],
        "config_hash": config_hash(cfg), "config_label": cfg.raw.get("config_label"), "source_hash": source_hash(),
        "source_hash_excluding_phase5_module": source_hash_excluding(), "versions": environment_versions(),
        "git": git_info() if protocol.strict else {}, "budget": budget, "counts": counts,
        "seeds": {"mode": mode, "first": seeds[0], "last": seeds[-1], "n": len(seeds)},
        "scenarios": list(protocol.scenarios), "models": [m["run_id"] for m in frozen["models"]],
        "baselines": list(BASELINE_NAMES), "primary_metric": f"{PRIMARY} (gamma_ref = {cfg.reference_gamma})",
        "units_of_analysis": ("per algorithm, the evaluation seed after averaging the five models (M_s); training-run "
                              "variance reported separately from the five per-model means R_t"),
        "h1_summary": h1, "gate": gate, "gate_passed": gate_passed,
        "stages": {"preflight": {k: _read_json(out / "preflight.json").get(k) for k in ("started_utc", "finished_utc",
                                                                                       "command")},
                   "train": meta_train, "freeze": {"frozen_utc": frozen["frozen_utc"]}, "evaluate": meta_eval,
                   "test_exposure": exposure,
                   "summarize": {"started_utc": started, "finished_utc": _now(),
                                 "wall_seconds": round(time.perf_counter() - t0, 1)}},
        "note": NOTE,
    })
    log(f"  gate {'passed' if gate_passed else 'NOT passed'}: {gate}")
    return {"tables": first, "integrity": integrity, "recomputation": recomputation, "gate": gate,
            "gate_passed": gate_passed, "tests": tests}


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("preflight", "train", "freeze", "evaluate", "summarize"), required=True)
    parser.add_argument("--protocol-file", type=Path, default=None,
                        help="preflight only: the owner-approved protocol document (copied and hashed)")
    parser.add_argument("--allow-test-seeds", action="store_true", help="evaluate only: use the 200 test seeds")
    args = parser.parse_args(argv)
    cfg = load_config(ROOT / "configs" / "default.json")
    if cfg.raw.get("config_label") != APPROVED_CONFIG_LABEL or config_hash(cfg) != APPROVED_CONFIG_HASH:
        raise SystemExit("Phase 5 runs only on the approved configuration")
    out = production_out(PHASE5_DIR)
    command = "python -m smartwater.final_experiments " + " ".join(
        a if not str(a).lower().endswith(".md") else Path(a).name for a in (sys.argv[1:] if argv is None else argv))
    log = lambda s: print(s, flush=True)  # noqa: E731
    print(f"Phase 5 stage '{args.stage}'", flush=True)
    if args.allow_test_seeds and args.stage != "evaluate":
        raise SystemExit("--allow-test-seeds applies to the evaluate stage only")
    if args.stage == "preflight":
        res = preflight_stage(cfg, out, PRODUCTION, args.protocol_file, log=log, command=command)
        print(f"  preflight passed; budget {res['budget']}")
    elif args.stage == "train":
        train_stage(cfg, out, PRODUCTION, log=log, command=command)
    elif args.stage == "freeze":
        freeze_stage(cfg, out, PRODUCTION, log=log, command=command)
    elif args.stage == "evaluate":
        evaluate_stage(cfg, out, PRODUCTION, allow_test_seeds=args.allow_test_seeds, log=log, command=command)
    else:
        res = summarize_stage(cfg, out, PRODUCTION, log=log, command=command)
        print(f"  tests after evaluation: {res['tests'].get('summary')}")
    print(f"outputs in {_display(out)}")


if __name__ == "__main__":
    main()
