"""Phase 4C — focused learning-rate refinement (SPEC §12, §12.1, v1.5).

Phase 4B selected α = 0.05, the lowest value of its grid, for both algorithms. Phase 4C trains
α ∈ {0.01, 0.025} at the training γ selected in 4B (Q-Learning 0.90, SARSA 0.97), with the same
budget and protocol, and re-applies the 4B selection rule to the union of the 18 Phase 4B
configurations and the 4 new ones. It is adaptive tuning on the same validation set, not an
independent confirmation.

Fixed protocol (no command-line options change it):

* 12 runs: {Q-Learning γ 0.90, SARSA γ 0.97} × α {0.01, 0.025} × training seeds {11, 12, 13};
  a fresh agent each (Q = 0, zero visit counts), 8,000 episodes on ``normal``, constant α,
  ε 0.50 → 0.05 over 6,400 episodes then 0.05, environment seed 1,000,000·t + i;
* evaluation of the final models only, greedy (ε = 0) on exactly the validation seeds
  20000–20099 in ``normal`` and ``drought``. The six baselines and the 18 Phase 4B
  configurations are **not** re-run: their verified Phase 4B traces are reused. The existing
  evaluation code replays the essential-only counterfactual for each seed (needed for the
  avoidable-shortfall metric); those 200 episodes are checked against Phase 4B's;
* safety gate and selection exactly as SPEC §12.1 (Phase 4B rules), per algorithm, over all
  eligible configurations of 4B and 4C.

Stages::

    python -m smartwater.refine --stage train
    python -m smartwater.refine --stage evaluate
    python -m smartwater.refine --stage summarize

``outputs/phase4b`` is read only (hashed before and after); writing into ``outputs/phase4a`` or
``outputs/phase4b`` is refused. Test seeds are refused unconditionally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .agents import GreedyAgentPolicy, TabularAgent
from .baselines import BASELINE_NAMES
from .config import Config, load_config
from .evaluate import ESSENTIAL_ONLY, ROOT, GzipCsvSink, evaluate_policies, git_commit, read_trace_csv, run_metadata, source_hash, write_csv
from .train import config_hash
from .tune import (
    APPROVED_CONFIG_LABEL,
    EVAL_SCENARIOS,
    GATE_SCENARIO,
    GATE_TEXT,
    REFERENCE,
    RULE_TEXT,
    SELECTION_METRIC,
    SELECTION_SCENARIO,
    EpisodeIndex,
    RunSpec,
    array_sha256,
    check_tuning_seeds,
    compare_with_stored,
    config_statistics,
    configurations,
    describe,
    environment_versions,
    load_trained,
    policy_tags,
    recompute_episodes,
    select,
    selection_key,
    train_run,
)

PHASE = "4C"
ALGORITHMS: tuple[str, ...] = ("qlearning", "sarsa")
NEW_ALPHAS: tuple[float, ...] = (0.01, 0.025)
FIXED_GAMMA: dict[str, float] = {"qlearning": 0.90, "sarsa": 0.97}  # the training γ selected in Phase 4B
TRAINING_SEEDS: tuple[int, ...] = (11, 12, 13)
EPISODES = 8000
REFERENCE_CONFIGS: dict[str, str] = {"qlearning": "qlearning_a0.05_g0.9", "sarsa": "sarsa_a0.05_g0.97"}
REFERENCE_SCORES: dict[str, float] = {"qlearning": -5.617086730328505, "sarsa": -5.7709161611217805}
PHASE4A_DIR = ROOT / "outputs" / "phase4a"
PHASE4B_DIR = ROOT / "outputs" / "phase4b"
DEFAULT_OUT = Path("outputs/phase4c")
METRICS: tuple[str, ...] = (
    "discounted_return_ref", "undiscounted_return", "final_mean_health", "mean_daily_stress",
    "essential_shortfall_volume", "avoidable_essential_shortfall_volume", "optional_urban_shortfall_volume",
    "farm_irrigation_shortfall_volume", "discretionary_released", "total_spill", "final_storage",
)
RL_METRICS: tuple[str, ...] = ("unseen_state_rate", "untried_action_rate")


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------------- grid and guards


def make_refine_grid(episodes: int = EPISODES, alphas: Sequence[float] = NEW_ALPHAS,
                     seeds: Sequence[int] = TRAINING_SEEDS) -> list[RunSpec]:
    """The 12 Phase 4C runs: each algorithm at its fixed γ, the new α values, three training seeds."""
    return [RunSpec(a, float(al), FIXED_GAMMA[a], int(s), int(episodes)) for a in ALGORITHMS for al in alphas for s in seeds]


def check_output_dir(out: Path, protected: Sequence[Path] = (PHASE4A_DIR, PHASE4B_DIR)) -> Path:
    """Refuse any output path that is, contains or lies inside a protected directory (after resolving)."""
    o = Path(out).resolve()
    for p in protected:
        p = Path(p).resolve()
        if o == p or p in o.parents or o in p.parents:
            raise SystemExit(f"refusing to write to {out}: it overlaps the protected directory {p}")
    return o


def hash_tree(directory: Path) -> dict[str, str]:
    """SHA-256 of every file below ``directory`` (relative POSIX paths)."""
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(directory).rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- stage 1: train


def train_stage(cfg: Config, grid: Sequence[RunSpec], out: Path, phase4b_dir: Path = PHASE4B_DIR,
                log=print, command: str = "") -> list[dict[str, Any]]:
    manifest_path = out / "manifest.csv"
    if manifest_path.exists():
        raise SystemExit(f"{manifest_path} already exists: re-running the Phase 4C grid needs separate approval")
    for spec in grid:
        if spec.training_seed not in TRAINING_SEEDS or spec.gamma != FIXED_GAMMA[spec.algorithm]:
            raise SystemExit(f"{spec.run_id} is outside the approved Phase 4C protocol")
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "phase4b_hashes_before.json", {"directory": str(phase4b_dir), "recorded_utc": _now(),
                                                    "files": hash_tree(phase4b_dir)})
    started, t0 = _now(), time.perf_counter()
    rows: list[dict[str, Any]] = []
    for i, spec in enumerate(grid, 1):
        row = train_run(cfg, spec, out, phase=PHASE)
        rows.append(row)
        write_csv(manifest_path, rows)
        extra = f"{row['training_seconds']} s, {row['states_visited']} states" if row["status"] == "ok" else row["error"]
        log(f"  [{i:>2}/{len(grid)}] {spec.run_id:<42} {row['status']:<6} {extra}")
    _write_json(out / "metadata_train.json", {
        "stage": "train", "phase": PHASE, "started_utc": started, "finished_utc": _now(),
        "wall_seconds": round(time.perf_counter() - t0, 1), "command": command, "git_commit": git_commit(),
        "source_hash": source_hash(), "config_hash": config_hash(cfg), "versions": environment_versions(),
        "runs_planned": len(grid), "runs_ok": sum(r["status"] == "ok" for r in rows),
        "runs_failed": sum(r["status"] != "ok" for r in rows),
        "planned_training_episodes": sum(s.episodes for s in grid),
        "planned_training_steps": sum(s.episodes for s in grid) * cfg.episode_days,
    })
    return rows


# --------------------------------------------------------------------------- stage 2: evaluate


def verify_models(cfg: Config, out: Path, manifest: Sequence[dict[str, Any]]) -> dict[str, tuple[RunSpec, TabularAgent]]:
    """Load and verify the Phase 4C models (tune.load_trained checks) plus phase, shape and step counts."""
    trained = load_trained(cfg, out, manifest)
    for rid, (spec, agent) in trained.items():
        row = next(r for r in manifest if r["run_id"] == rid)
        meta = _read_json(out / row["model_json"])
        if meta.get("phase") != PHASE:
            raise ValueError(f"{rid}: model metadata names phase {meta.get('phase')!r}, expected {PHASE!r}")
        if agent.q.shape != (agent.n_states, agent.n_actions) or not np.isfinite(agent.q).all():
            raise ValueError(f"{rid}: Q-table has the wrong shape or non-finite values")
        steps = spec.episodes * cfg.episode_days
        if agent.state_visits.sum() != steps or agent.sa_visits.sum() != steps:
            raise ValueError(f"{rid}: visit counts do not add up to {steps} training steps")
    return trained


def evaluate_new(cfg: Config, trained: dict[str, tuple[RunSpec, TabularAgent]], seeds: Sequence[int],
                 out: Path | None) -> list[dict[str, Any]]:
    """Greedy evaluation of the new models only. The essential-only counterfactual is replayed by the
    existing evaluation code for every seed; baselines and Phase 4B agents are not run."""
    before = {rid: array_sha256(a.q, a.state_visits, a.sa_visits) for rid, (_, a) in trained.items()}
    policies = {rid: GreedyAgentPolicy(cfg, agent, rid) for rid, (_, agent) in trained.items()}
    tags = {name: {**t, "source_phase": PHASE} for name, t in policy_tags(cfg, trained).items()}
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
    if any(before[r] != after[r] for r in before):
        raise RuntimeError("evaluation changed Q or visit counts")
    return summaries


def evaluate_stage(cfg: Config, seeds: Sequence[int], out: Path, log=print, command: str = "",
                   seed_mode: str = "validation") -> list[dict[str, Any]]:
    seeds = check_tuning_seeds(cfg, seeds, seed_mode)
    if (out / "eval" / "episodes.csv").exists():
        raise SystemExit(f"{out / 'eval' / 'episodes.csv'} already exists: refusing to overwrite evaluation traces")
    manifest = read_trace_csv(out / "manifest.csv")
    started, t0 = _now(), time.perf_counter()
    trained = verify_models(cfg, out, manifest)
    log(f"  loaded and verified {len(trained)} of {len(manifest)} Phase 4C models; evaluating on {len(seeds)} seeds x {EVAL_SCENARIOS}")
    summaries = evaluate_new(cfg, trained, seeds, out)
    write_csv(out / "eval" / "episodes.csv", summaries)
    n_rl = sum(s["policy_kind"] == "rl" for s in summaries)
    n_cf = sum(s["policy_kind"] == "counterfactual" for s in summaries)
    _write_json(out / "metadata_evaluate.json", {
        "stage": "evaluate", "phase": PHASE, "started_utc": started, "finished_utc": _now(),
        "wall_seconds": round(time.perf_counter() - t0, 1), "command": command, "git_commit": git_commit(),
        "source_hash": source_hash(), "config_hash": config_hash(cfg), "versions": environment_versions(),
        "models_evaluated": len(trained), "scenarios": list(EVAL_SCENARIOS), "seeds": [seeds[0], seeds[-1]],
        "n_seeds": len(seeds), "seed_range": cfg.seeds.classify(seeds[0]), "rl_episodes": n_rl,
        "counterfactual_episodes": n_cf, "baselines_rerun": False, "q_unchanged_by_evaluation": True,
    })
    return summaries


# --------------------------------------------------------------------------- stage 3: verify 4B, combine, select


def verify_phase4b(cfg: Config, phase4b_dir: Path, seeds: Sequence[int], log=print) -> dict[str, Any]:
    """Verify the Phase 4B outputs used as reference data and recompute them (no simulation)."""
    manifest = read_trace_csv(phase4b_dir / "manifest.csv")
    grid = [RunSpec(r["algorithm"], float(r["alpha"]), float(r["gamma"]), int(r["training_seed"]), int(r["episodes"]))
            for r in manifest]
    if [s.run_id for s in grid] != [r["run_id"] for r in manifest] or len({s.run_id for s in grid}) != len(grid):
        raise ValueError("Phase 4B manifest is inconsistent or has duplicate runs")
    trained = load_trained(cfg, phase4b_dir, manifest)
    for rid, (spec, agent) in trained.items():
        if not np.isfinite(agent.q).all() or agent.state_visits.sum() != spec.episodes * cfg.episode_days:
            raise ValueError(f"Phase 4B model {rid} failed verification")
    stored = read_trace_csv(phase4b_dir / "eval" / "episodes.csv")
    keys = [(e["scenario"], e["policy"], int(e["seed"])) for e in stored]
    if len(keys) != len(set(keys)):
        raise ValueError("Phase 4B episode table contains duplicates")
    for scenario in EVAL_SCENARIOS:
        per_policy: dict[str, set[int]] = {}
        for e in stored:
            if e["scenario"] == scenario:
                per_policy.setdefault(e["policy"], set()).add(int(e["seed"]))
        if any(sorted(v) != list(seeds) for v in per_policy.values()):
            raise ValueError(f"Phase 4B '{scenario}' episodes do not cover exactly the evaluation seeds")
    recomputed = recompute_episodes(cfg, phase4b_dir)
    check = compare_with_stored(stored, recomputed)
    if check["mismatches"]:
        raise ValueError(f"Phase 4B raw traces do not reproduce the stored table: {check['examples']}")
    for s in recomputed:
        s["source_phase"] = "4B"
    configs = config_statistics(recomputed, manifest, grid, seeds)
    selection = select(configs)
    stored_summary = {r["config_id"]: r for r in read_trace_csv(phase4b_dir / "tuning_summary.csv")}
    for c in configs:
        s = stored_summary[c["config_id"]]
        for k in ("score", "score_se", "gate_D", "gate_SE", "sd_between_run_means"):
            if k in c and float(s[k]) != c[k]:
                raise ValueError(f"Phase 4B {c['config_id']} {k}: stored {s[k]} != recomputed {c[k]!r}")
        if str(c["eligible"]) != s["eligible"]:
            raise ValueError(f"Phase 4B {c['config_id']}: eligibility differs from the stored summary")
    stored_sel = _read_json(phase4b_dir / "selection.json")["algorithms"]
    for algo, entry in selection.items():
        st = stored_sel[algo]
        if (entry["selected"] or {}).get("config_id") != (st["selected"] or {}).get("config_id") or \
                [r["config_id"] for r in entry["eligible_ranking"]] != [r["config_id"] for r in st["eligible_ranking"]]:
            raise ValueError(f"Phase 4B selection for {algo} does not reproduce")
    meta = _read_json(phase4b_dir / "run_metadata.json")
    if meta.get("config_hash") != config_hash(cfg) or meta["config"]["evaluation"]["reference_gamma"] != cfg.reference_gamma:
        raise ValueError("Phase 4B was produced with a different configuration or reference gamma")
    log(f"  Phase 4B verified: {len(trained)} models, {check['episodes']} episodes recomputed "
        f"({check['values_compared']} values, {check['mismatches']} mismatches), {len(configs)} configurations reproduced")
    return {"manifest": manifest, "grid": grid, "summaries": recomputed, "configs": configs, "selection": selection,
            "check": check, "models_verified": len(trained), "metadata": meta}


def combine(summaries_4b: Sequence[dict[str, Any]], summaries_4c: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Union of Phase 4B episodes and the new agents' episodes, with provenance and duplicate checks.

    The 4C counterfactual episodes are not added (4B's are used); they must match 4B's exactly.
    """
    if any(s.get("policy_kind") == "baseline" for s in summaries_4c):
        raise ValueError("Phase 4C must not contain re-run baseline episodes")
    cf4b = {(s["scenario"], int(s["seed"])): s for s in summaries_4b if s["policy_kind"] == "counterfactual"}
    cf4c = [s for s in summaries_4c if s["policy_kind"] == "counterfactual"]
    compared, mismatches = 0, []
    for s in cf4c:
        ref = cf4b.get((s["scenario"], int(s["seed"])))
        if ref is None:
            mismatches.append((s["scenario"], s["seed"], "missing in 4B"))
            continue
        for k, v in s.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k in ref and k not in ("alpha", "gamma", "training_seed"):
                compared += 1
                a, b = float(ref[k]), float(v)
                if not (a == b or (math.isnan(a) and math.isnan(b))):
                    mismatches.append((s["scenario"], s["seed"], k, a, b))
    cf_check = {"counterfactual_episodes_4c": len(cf4c), "values_compared": compared, "mismatches": len(mismatches),
                "examples": mismatches[:5]}
    if mismatches:
        raise ValueError(f"Phase 4C counterfactual episodes differ from Phase 4B's: {mismatches[:3]}")
    agents = [{**s, "source_phase": "4C"} for s in summaries_4c if s["policy_kind"] == "rl"]
    combined = [{**s, "source_phase": s.get("source_phase", "4B")} for s in summaries_4b] + agents
    keys = [(s["scenario"], s["policy"], int(s["seed"])) for s in combined]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate (scenario, policy, seed) records after combining Phase 4B and 4C")
    return combined, cf_check


def seed_means(idx: EpisodeIndex, specs: Sequence[RunSpec], scenario: str, metric: str, seeds: Sequence[int]) -> list[float]:
    """Per-seed mean over a configuration's runs (the unit of analysis)."""
    runs = [idx.values(scenario, s.run_id, metric) for s in specs]
    return [sum(r[seed] for r in runs) / len(runs) for seed in seeds]


def paired_row(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    diffs = [x - y for x, y in zip(a, b)]
    d = describe(diffs)
    return {"n_seeds": d["n"], "agent_mean": describe(a)["mean"], "comparator_mean": describe(b)["mean"],
            "mean_diff": d["mean"], "sd_diff": d["std"], "se_diff": d["se"],
            "share_seeds_agent_higher": sum(x > 1e-9 for x in diffs) / len(diffs),
            "share_seeds_agent_lower": sum(x < -1e-9 for x in diffs) / len(diffs),
            "clear_difference_2se": bool(abs(d["mean"]) > 2 * d["se"])}


def analyse(combined: Sequence[dict[str, Any]], manifest_all: Sequence[dict[str, Any]], grid_all: Sequence[RunSpec],
            phase_of: dict[str, str], seeds: Sequence[int], reference_configs: dict[str, str] = REFERENCE_CONFIGS) -> dict[str, Any]:
    """Gate and selection over all configurations (4B + 4C), plus focused comparisons."""
    configs = config_statistics(combined, manifest_all, grid_all, seeds)
    for c in configs:
        c["source_phase"] = phase_of[c["config_id"]]
    selection = select(configs)
    by_config = configurations(grid_all)
    idx = EpisodeIndex(combined)
    complete = {c["config_id"] for c in configs if "score" in c}

    def vs_reference(config_id: str, algorithm: str, scenario: str, metric: str) -> dict[str, Any] | None:
        ref = reference_configs[algorithm]
        if config_id not in complete or ref not in complete:
            return None
        return paired_row(seed_means(idx, by_config[config_id], scenario, metric, seeds),
                          seed_means(idx, by_config[ref], scenario, metric, seeds))

    for c in configs:
        r = vs_reference(c["config_id"], c["algorithm"], SELECTION_SCENARIO, SELECTION_METRIC)
        c["diff_vs_4B_reference_normal_mean"] = "" if r is None else r["mean_diff"]
        c["diff_vs_4B_reference_normal_se"] = "" if r is None else r["se_diff"]
    for algo, entry in selection.items():
        entry["reference_4B_config"] = reference_configs[algo]
        sel = entry["selected"]
        if sel:
            sel["source_phase"] = phase_of[sel["config_id"]]
            entry["changed_from_4B"] = sel["config_id"] != reference_configs[algo]
            entry["diff_vs_4B_reference"] = vs_reference(sel["config_id"], algo, SELECTION_SCENARIO, SELECTION_METRIC)
            entry["runs"] = [s.run_id for s in by_config[sel["config_id"]]]
        for r in entry["eligible_ranking"]:
            r["source_phase"] = phase_of[r["config_id"]]
        for r in entry["not_eligible"]:
            r["source_phase"] = phase_of[r["config_id"]]
    return {"configs": configs, "selection": selection, "index": idx, "by_config": by_config}


def focused_ids(grid_4c: Sequence[RunSpec], reference_configs: dict[str, str] = REFERENCE_CONFIGS) -> list[str]:
    """The six configurations Phase 4C is about: the two 4B references and the four new ones."""
    new = list(dict.fromkeys(s.config_id for s in grid_4c))
    return [reference_configs[a] for a in ALGORITHMS if a in reference_configs] + new


def paired_comparisons(analysis: dict[str, Any], focus: Sequence[str], seeds: Sequence[int],
                       reference_configs: dict[str, str] = REFERENCE_CONFIGS) -> list[dict[str, Any]]:
    idx, by_config = analysis["index"], analysis["by_config"]
    status = {c["config_id"]: c for c in analysis["configs"]}
    rows = []
    for cid in focus:
        c = status[cid]
        if "score" not in c:
            continue
        comparators = list(BASELINE_NAMES)
        ref = reference_configs[c["algorithm"]]
        if cid != ref and "score" in status[ref]:
            comparators.append(ref)
        for scenario in EVAL_SCENARIOS:
            for metric in METRICS + RL_METRICS:
                agent = seed_means(idx, by_config[cid], scenario, metric, seeds)
                for comp in comparators:
                    if comp in BASELINE_NAMES:
                        if metric in RL_METRICS:
                            continue
                        v = idx.values(scenario, comp, metric)
                        other = [v[s] for s in seeds]
                    else:
                        other = seed_means(idx, by_config[comp], scenario, metric, seeds)
                    rows.append({"config_id": cid, "source_phase": c["source_phase"], "algorithm": c["algorithm"],
                                 "alpha": c["alpha"], "gamma": c["gamma"], "selected": bool(c.get("selected")),
                                 "scenario": scenario, "metric": metric, "comparator": comp,
                                 "comparator_kind": "baseline" if comp in BASELINE_NAMES else "4B reference configuration",
                                 **paired_row(agent, other)})
    return rows


def per_run_rows(analysis: dict[str, Any], focus: Sequence[str], manifest_all: Sequence[dict[str, Any]],
                 dirs: dict[str, Path], seeds: Sequence[int]) -> list[dict[str, Any]]:
    """Run-level means for the focused configurations (training-seed breakdown)."""
    idx, by_config = analysis["index"], analysis["by_config"]
    manifest = {r["run_id"]: r for r in manifest_all}
    ref = idx.values(SELECTION_SCENARIO, REFERENCE, SELECTION_METRIC)
    rows = []
    for cid in focus:
        for spec in by_config.get(cid, []):
            m = manifest.get(spec.run_id, {})
            row: dict[str, Any] = {"run_id": spec.run_id, "config_id": cid, "source_phase": m.get("_phase", ""),
                                   "algorithm": spec.algorithm, "alpha": spec.alpha, "gamma": spec.gamma,
                                   "training_seed": spec.training_seed, "status": m.get("status", "missing"),
                                   "error": m.get("error", "")}
            if row["status"] == "ok":
                base = dirs[m["_phase"]]
                row["model_npz"] = (base / m["model_npz"]).as_posix()
                row["curve_csv"] = (base / m["curve_csv"]).as_posix()
                for k in ("training_seconds", "states_visited", "state_action_pairs_visited"):
                    row[k] = m.get(k, "")
                v = idx.values(SELECTION_SCENARIO, spec.run_id, SELECTION_METRIC)
                if sorted(v) == sorted(seeds):
                    row["diff_vs_balanced_full_normal_mean"] = describe([v[s] - ref[s] for s in seeds])["mean"]
                    for scenario in EVAL_SCENARIOS:
                        for metric in METRICS + RL_METRICS:
                            vals = idx.values(scenario, spec.run_id, metric)
                            row[f"{scenario}_{metric}_mean"] = describe([vals[s] for s in seeds])["mean"]
                curve = read_trace_csv(base / m["curve_csv"])
                last = [float(r["mean_abs_td_error"]) for r in curve[-500:]]
                row["mean_abs_td_error_last500"] = sum(last) / len(last)
                row["alpha_times_mean_abs_td_last500"] = spec.alpha * row["mean_abs_td_error_last500"]
            rows.append(row)
    return rows


def run_test_suite() -> dict[str, Any]:
    try:
        res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                             capture_output=True, text=True, timeout=900)
        last = [line for line in res.stdout.strip().splitlines() if line.strip()][-1:]
        return {"returncode": res.returncode, "summary": last[0] if last else "", "ran_utc": _now()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"returncode": None, "summary": f"not run: {exc}"}


def summarize_stage(cfg: Config, grid: Sequence[RunSpec], seeds: Sequence[int], out: Path,
                    phase4b_dir: Path = PHASE4B_DIR, log=print, command: str = "", seed_mode: str = "validation",
                    figures: bool = True, run_tests: bool = False,
                    reference_configs: dict[str, str] = REFERENCE_CONFIGS) -> dict[str, Any]:
    seeds = check_tuning_seeds(cfg, seeds, seed_mode)
    started, t0 = _now(), time.perf_counter()
    ref = verify_phase4b(cfg, phase4b_dir, seeds, log)
    manifest_4c = read_trace_csv(out / "manifest.csv")
    stored_4c = read_trace_csv(out / "eval" / "episodes.csv")
    recomputed_4c = recompute_episodes(cfg, out)
    check_4c = compare_with_stored(stored_4c, recomputed_4c)
    if check_4c["mismatches"]:
        raise RuntimeError(f"Phase 4C episode table does not match its raw traces: {check_4c['examples']}")
    used = sorted({int(s["seed"]) for s in recomputed_4c})
    if used != sorted(seeds):
        raise ValueError("Phase 4C traces contain seeds other than the evaluation seeds")
    if any(s["days"] != 30 for s in recomputed_4c):
        raise ValueError("an evaluation episode does not have 30 days")
    log(f"  Phase 4C: {check_4c['episodes']} episode summaries recomputed from the daily traces "
        f"({check_4c['values_compared']} values, {check_4c['mismatches']} mismatches)")
    combined, cf_check = combine(ref["summaries"], recomputed_4c)
    log(f"  counterfactual: {cf_check['counterfactual_episodes_4c']} Phase 4C episodes identical to Phase 4B's "
        f"({cf_check['values_compared']} values)")

    for r in ref["manifest"]:
        r["_phase"] = "4B"
    for r in manifest_4c:
        r["_phase"] = PHASE
    manifest_all = list(ref["manifest"]) + list(manifest_4c)
    grid_all = list(ref["grid"]) + list(grid)
    phase_of = {s.config_id: "4B" for s in ref["grid"]} | {s.config_id: PHASE for s in grid}
    if len(set(s.run_id for s in grid_all)) != len(grid_all):
        raise ValueError("Phase 4C run identifiers collide with Phase 4B's")
    analysis = analyse(combined, manifest_all, grid_all, phase_of, seeds, reference_configs)
    configs, selection = analysis["configs"], analysis["selection"]
    selected_ids = {e["selected"]["config_id"] for e in selection.values() if e["selected"]}
    for c in configs:
        c["selected"] = c["config_id"] in selected_ids
    # The 18 Phase 4B configurations must be unchanged by the union.
    for c in configs:
        if c["source_phase"] == "4B":
            r = next(x for x in ref["configs"] if x["config_id"] == c["config_id"])
            if r.get("score") != c.get("score") or r.get("gate_D") != c.get("gate_D") or r["eligible"] != c["eligible"]:
                raise ValueError(f"{c['config_id']}: Phase 4B statistics changed in the combined analysis")

    focus = focused_ids(grid, reference_configs)
    by_id = {c["config_id"]: c for c in configs}
    ranks: dict[str, int] = {}
    for algo in ALGORITHMS:
        for i, c in enumerate(sorted((c for c in configs if c["algorithm"] == algo and c.get("eligible") is True),
                                     key=selection_key), 1):
            ranks[c["config_id"]] = i
    ranking = [{"rank_within_algorithm": ranks.get(c["config_id"], ""), **{k: c.get(k, "") for k in (
        "config_id", "source_phase", "algorithm", "alpha", "gamma", "eligible", "reason", "score", "score_se",
        "diff_vs_balanced_full_normal_mean", "diff_vs_balanced_full_normal_se", "gate_D", "gate_SE", "gate_rejected",
        "sd_between_run_means", "selected")}} for c in sorted(configs, key=lambda c: (c["algorithm"], ranks.get(c["config_id"], 99)))]
    refinement = [by_id[cid] for cid in focus]
    dirs = {"4B": phase4b_dir, PHASE: out}
    write_csv(out / "refinement_summary.csv", refinement)
    write_csv(out / "ranking_all_configurations.csv", ranking)
    write_csv(out / "per_run_summary.csv", per_run_rows(analysis, focus, manifest_all, dirs, seeds))
    write_csv(out / "paired_comparisons.csv", paired_comparisons(analysis, focus, seeds, reference_configs))
    model_refs = {}
    for algo, entry in selection.items():
        if entry["selected"]:
            rows = [r for r in manifest_all if r["config_id"] == entry["selected"]["config_id"]]
            model_refs[algo] = [{"run_id": r["run_id"], "phase": r["_phase"],
                                 "model_npz": (dirs[r["_phase"]] / r["model_npz"]).as_posix(),
                                 "model_json": (dirs[r["_phase"]] / r["model_json"]).as_posix()} for r in rows]
            entry["models"] = model_refs[algo]
    _write_json(out / "selection.json", {
        "phase": PHASE, "rule": RULE_TEXT, "safety_gate": GATE_TEXT,
        "scope": "all eligible configurations of Phase 4B (18) and Phase 4C (4), per algorithm",
        "selection_scenario": SELECTION_SCENARIO, "gate_scenario": GATE_SCENARIO, "seeds": [seeds[0], seeds[-1]],
        "n_seeds": len(seeds), "reference_gamma": cfg.reference_gamma, "values": "unrounded",
        "note": "adaptive tuning on the same validation set as Phase 4B; not an independent confirmation",
        "algorithms": selection,
    })
    before = _read_json(out / "phase4b_hashes_before.json").get("files", {})
    after = hash_tree(phase4b_dir)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    integrity = {"phase4b_directory": str(phase4b_dir), "files_before": len(before), "files_after": len(after),
                 "identical": bool(before) and not changed, "changed_or_missing": changed[:20],
                 "verification": {"models_verified": ref["models_verified"], "recomputation": ref["check"],
                                  "configurations_reproduced": len(ref["configs"]),
                                  "selection_reproduced": {a: (e["selected"] or {}).get("config_id") for a, e in ref["selection"].items()},
                                  "reference_scores": {a: (e["selected"] or {}).get("score") for a, e in ref["selection"].items()}},
                 "files_used": ["manifest.csv", "runs/*.npz", "runs/*.json", "runs/*_curve.csv", "eval/episodes.csv",
                                "eval/daily_normal.csv.gz", "eval/daily_drought.csv.gz", "tuning_summary.csv",
                                "selection.json", "run_metadata.json"]}
    _write_json(out / "phase4b_reference.json", integrity)
    _write_json(out / "counterfactual_check.json", {**cf_check, "note": (
        "evaluate_policies replays the essential-only counterfactual for every seed to compute avoidable shortfall; "
        "these Phase 4C replays must equal Phase 4B's exactly (same seeds, same pre-generated exogenous conditions)")})
    tests = run_test_suite() if run_tests else {"summary": "not run by this stage"}
    meta_train, meta_eval = _read_json(out / "metadata_train.json"), _read_json(out / "metadata_evaluate.json")
    metadata = run_metadata(
        cfg, phase="4C - focused learning-rate refinement",
        protocol={"algorithms": list(ALGORITHMS), "new_alphas": list(NEW_ALPHAS), "fixed_training_gamma": FIXED_GAMMA,
                  "training_seeds": list(TRAINING_SEEDS), "episodes_per_run": EPISODES, "training_scenarios": ["normal"],
                  "q_init": 0.0, "epsilon": {"start": 0.50, "end": 0.05, "decay_fraction": 0.80},
                  "evaluation": "greedy, epsilon=0, frozen Q, tie-break RNG base 778, final model only",
                  "reference_gamma": cfg.reference_gamma, "selection_rule": RULE_TEXT, "safety_gate": GATE_TEXT,
                  "reference_configurations_4B": reference_configs},
        grid_runs=len(grid), grid_configurations=len(configurations(grid)),
        runs_ok=sum(r["status"] == "ok" for r in manifest_4c), runs_failed=sum(r["status"] != "ok" for r in manifest_4c),
        compute={"training_episodes": sum(s.episodes for s in grid),
                 "training_steps": sum(s.episodes for s in grid) * cfg.episode_days,
                 "rl_evaluation_episodes": sum(s["policy_kind"] == "rl" for s in recomputed_4c),
                 "rl_daily_rows": 30 * sum(s["policy_kind"] == "rl" for s in recomputed_4c),
                 "counterfactual_episodes": cf_check["counterfactual_episodes_4c"], "baseline_episodes_rerun": 0},
        evaluation_scenarios=list(EVAL_SCENARIOS), evaluation_seeds=[seeds[0], seeds[-1]], n_evaluation_seeds=len(seeds),
        evaluation_seed_range=cfg.seeds.classify(seeds[0]), test_seeds_used=False, config_hash=config_hash(cfg),
        versions=environment_versions(), recomputation_check_4c=check_4c, counterfactual_check=cf_check,
        phase4b_reference=integrity, tests=tests,
        stages={"train": meta_train, "evaluate": meta_eval, "summarize": {"started_utc": started, "command": command}},
        note=("myopic_greedy uses the one-step simulation model; the essential-only counterfactual is a diagnostic, "
              "not a competing policy; adaptive tuning on the Phase 4B validation set (winner's curse applies)"),
    )
    _write_json(out / "run_metadata.json", metadata)
    paths = []
    if figures:
        from .plots import phase4c_figures

        paths = phase4c_figures(out)
    metadata["stages"]["summarize"].update(finished_utc=_now(), wall_seconds=round(time.perf_counter() - t0, 1))
    _write_json(out / "run_metadata.json", metadata)
    return {"configs": configs, "selection": selection, "check_4c": check_4c, "cf_check": cf_check,
            "integrity": integrity, "tests": tests, "figures": paths}


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("train", "evaluate", "summarize", "all"), required=True)
    parser.add_argument("--config", default="configs/default.json", help="the approved configuration (no overrides)")
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if cfg.raw.get("config_label") != APPROVED_CONFIG_LABEL:
        raise SystemExit(f"Phase 4C runs only on the approved configuration '{APPROVED_CONFIG_LABEL}'")
    check_output_dir(args.out)
    seeds = check_tuning_seeds(cfg, cfg.seeds.episode_seeds("validation"), "validation")
    grid = make_refine_grid()
    command = "python -m smartwater.refine " + " ".join(sys.argv[1:] if argv is None else argv)
    stages = ("train", "evaluate", "summarize") if args.stage == "all" else (args.stage,)
    for stage in stages:
        print(f"Phase 4C stage '{stage}'", flush=True)
        log = lambda s: print(s, flush=True)  # noqa: E731
        if stage == "train":
            train_stage(cfg, grid, args.out, log=log, command=command)
        elif stage == "evaluate":
            evaluate_stage(cfg, seeds, args.out, log=log, command=command)
        else:
            res = summarize_stage(cfg, grid, seeds, args.out, log=log, command=command, run_tests=True)
            ref_scores = res["integrity"]["verification"]["reference_scores"]
            if ref_scores != REFERENCE_SCORES:
                raise SystemExit(f"Phase 4B reference scores {ref_scores} differ from the documented {REFERENCE_SCORES}")
            print(f"  tests: {res['tests'].get('summary')}")
            for algorithm, entry in res["selection"].items():
                sel = entry["selected"]
                print(f"  {algorithm}: " + (f"selected {sel['config_id']} from Phase {sel['source_phase']} "
                                            f"(score {sel['score']!r}); changed from 4B: {entry['changed_from_4B']}"
                                            if sel else entry.get("note", "nothing selected")))
    print(f"outputs in {args.out}")


if __name__ == "__main__":
    main()
