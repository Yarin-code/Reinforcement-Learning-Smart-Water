"""Study 3 evaluation, seed guards and the pre-registered selection rule (docs/STUDY3_PROTOCOL.md).

Commands (from ``3_code/``)::

    python -m smartwater.study3 record-protocol
    python -m smartwater.study3 evaluate --mode smoke --scenarios normal drought --include-baselines \
        --models "outputs/study3/smoke/models/*.npz" --out outputs/study3/smoke/eval
    python -m smartwater.study3 evaluate --mode validation --include-baselines \
        --models "outputs/study3/models/screen/*.npz" --out outputs/study3/validation/eval_screen
    python -m smartwater.study3 select --inputs outputs/study3/validation/eval_screen/episodes.csv.gz \
        --out outputs/study3/validation

Evaluation seeds are fixed by ``--mode`` (smoke: 51000-51099; validation: 22000-22199). Every Study 1/2 test
seed and the locked Study 3 test range 61000-61999 are refused; there is no confirm mode in Gate A.
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .agents import GreedyAgentPolicy, load_agent, model_base, model_files
from .baselines import BASELINE_NAMES, make_baselines
from .cli import STUDY2_TEST_RANGE, STUDY3_TEST_RANGE
from .config import Config, load_config
from .evaluate import ESSENTIAL_ONLY, HEADLINE_METRICS, evaluate_policies, git_commit, source_hash
from .tile_coding import TileCoder
from .tile_sarsa import GreedyTilePolicy, load_tile_agent

CONFIG = "configs/study3.json"
PROTOCOL = Path("docs/STUDY3_PROTOCOL.md")
PROTOCOL_RECORD = Path("outputs/study3/protocol_record.json")
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
PRIMARY = "discounted_return_ref"
SHORTFALL = "avoidable_essential_shortfall_volume"
TARGET = "drought"

#: Seed ranges that Gate A may never touch (Study 1 test, Study 2 test, locked Study 3 test).
FORBIDDEN_RANGES: dict[str, tuple[int, int]] = {
    "study1_test": (30000, 30199),
    "study2_test": STUDY2_TEST_RANGE,
    "study3_test_locked": STUDY3_TEST_RANGE,
}
MODES = ("smoke", "validation")


class SeedGuardError(SystemExit):
    pass


def allowed_range(cfg: Config, mode: str) -> tuple[int, int]:
    s3 = cfg.raw.get("study3") or {}
    if mode == "smoke":
        lo, hi = s3["development_smoke"]
    elif mode == "validation":
        lo, hi = s3["validation_3"]
    elif mode == "confirm":
        raise SeedGuardError("confirm seeds are not available through mode_seeds; use study3_gate_b confirm-evaluate")
    else:
        raise SeedGuardError(f"unknown Study 3 evaluation mode {mode!r}; choose from {MODES}")
    return int(lo), int(hi)


def guard_study3_seeds(cfg: Config, seeds: Sequence[int], mode: str, confirm_verified: bool = False) -> list[int]:
    """Refuse anything outside the mode's allow-list, any test seed, and any request crossing a range boundary.

    ``mode="confirm"`` (Gate B) is accepted only with ``confirm_verified=True``, which the Gate B entry point sets
    after verifying the frozen pre-registration and model manifest (``study3_gate_b.verify_for_confirmation``),
    and only for the complete locked range 61000-61999 in order. Study 1/2 test seeds stay refused in every mode.
    """
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SeedGuardError("no seeds requested")
    if mode == "confirm":
        if not confirm_verified:
            raise SeedGuardError("confirm mode needs the verified Gate B freeze (study3_gate_b confirm-evaluate)")
        lo, hi = (cfg.raw.get("study3") or {})["test_3_locked"]
        if seeds != list(range(int(lo), int(hi) + 1)):
            raise SeedGuardError(f"confirm mode evaluates exactly the full locked range {lo}-{hi}, once")
        return seeds
    for name, (lo, hi) in FORBIDDEN_RANGES.items():
        touched = [s for s in seeds if lo <= s <= hi]
        if touched:
            raise SeedGuardError(f"refusing {len(touched)} seed(s) of the {name} range {lo}-{hi}")
    lo, hi = allowed_range(cfg, mode)
    outside = [s for s in seeds if not lo <= s <= hi]
    if outside:
        raise SeedGuardError(f"mode {mode!r} allows only seeds {lo}-{hi}; refused e.g. {outside[:3]}")
    if len(set(seeds)) != len(seeds):
        raise SeedGuardError("duplicate episode seeds requested")
    return seeds


def mode_seeds(cfg: Config, mode: str, episodes: int | None = None) -> list[int]:
    lo, hi = allowed_range(cfg, mode)
    seeds = list(range(lo, hi + 1))
    if episodes is not None:
        if not 1 <= episodes <= len(seeds):
            raise SeedGuardError(f"mode {mode!r} has {len(seeds)} seeds; {episodes} requested")
        seeds = seeds[:episodes]
    return guard_study3_seeds(cfg, seeds, mode)


# --------------------------------------------------------------------------- protocol record


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_protocol(cfg: Config) -> dict[str, Any]:
    if PROTOCOL_RECORD.exists():
        raise SystemExit(f"{PROTOCOL_RECORD} already exists; the protocol is recorded once (add an amendment instead)")
    coder = TileCoder(cfg)
    record = {
        "protocol": PROTOCOL.as_posix(),
        "sha256": file_sha256(PROTOCOL),
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_hash": source_hash(),
        "git_commit": git_commit(),
        "config": CONFIG,
        "config_sha256": file_sha256(Path(CONFIG)),
        "feature_schema": coder.schema(),
        "feature_schema_hash": coder.schema_hash(),
        "coarse_feature_schema_hash": TileCoder(cfg, "coarse").schema_hash(),
        "n_weights": cfg.n_actions * coder.n_features,
        "note": "recorded before the Study 3 smoke run and before any use of validation seeds 22000-22199",
    }
    PROTOCOL_RECORD.parent.mkdir(parents=True, exist_ok=True)
    PROTOCOL_RECORD.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


# --------------------------------------------------------------------------- loading models


def expand_models(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for m in patterns:
        if any(ch in m for ch in "*?["):
            paths += sorted(model_base(p) for p in Path().glob(m) if p.suffix == ".npz")
        else:
            paths.append(model_base(m))
    return paths


def load_policy(cfg: Config, path: Path):
    """Dispatch on the stored algorithm: tile models never reach the tabular loader."""
    _, meta_path = model_files(path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("algorithm") == "tile_sarsa":
        agent, meta = load_tile_agent(path, cfg)
        return GreedyTilePolicy(cfg, agent, meta.get("name", path.name)), meta, agent
    agent, meta = load_agent(path, cfg)
    return GreedyAgentPolicy(cfg, agent, meta.get("name", path.name)), meta, agent


def model_state_hash(agent) -> str:
    if hasattr(agent, "weights_hash"):
        return agent.weights_hash()
    from .tile_sarsa import array_hash

    return array_hash(agent.q, agent.state_visits, agent.sa_visits)


# --------------------------------------------------------------------------- evaluation with diagnostics


class DiagnosticSink:
    """Receives each episode's daily rows; keeps per-episode tile diagnostics and action counts, drops the rows."""

    def __init__(self) -> None:
        self.episode: dict[tuple[str, str, int], dict[str, Any]] = {}
        self.actions: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.tab_states: dict[tuple[str, str], set] = defaultdict(set)

    def __call__(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        policy, scenario, seed = rows[0]["policy"], rows[0]["scenario"], int(rows[0]["seed"])
        if policy == ESSENTIAL_ONLY:
            return
        self.actions[(policy, scenario)].update(int(r["action_id"]) for r in rows)
        if "state_index" in rows[0]:
            self.tab_states[(policy, scenario)].update(int(r["state_index"]) for r in rows)
        if "tile_q_selected" in rows[0]:
            n = len(rows)
            self.episode[(policy, scenario, seed)] = {
                "tile_share_active_unseen_for_action": sum(r["tile_active_unseen_for_action"] for r in rows) / (24 * n),
                "tile_share_decisions_action_all_unseen": sum(r["tile_action_all_unseen"] for r in rows) / n,
                "tile_share_decisions_all_features_unseen": sum(r["tile_all_features_unseen"] for r in rows) / n,
                "tile_share_decisions_any_feature_unseen": sum(r["tile_any_feature_unseen"] for r in rows) / n,
                "tile_share_decisions_with_ties": sum(r["tile_n_ties"] > 1 for r in rows) / n,
                "tile_q_abs_max": max(r["tile_q_abs_max"] for r in rows),
                "tile_mean_q_selected": sum(r["tile_q_selected"] for r in rows) / n,
            }


def eval_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one model (or the six baselines) on the given scenarios and seeds."""
    cfg = load_config(spec["config"])
    if spec["mode"] == "confirm":
        from .study3_gate_b import verify_model_file

        if spec["model"] is not None:
            verify_model_file(Path(spec["model"]))
        seeds = guard_study3_seeds(cfg, spec["seeds"], "confirm", confirm_verified=bool(spec.get("confirm_verified")))
    else:
        seeds = guard_study3_seeds(cfg, spec["seeds"], spec["mode"])
    started = time.perf_counter()
    info: dict[str, Any] = {}
    if spec["model"] is None:
        policies = dict(make_baselines(cfg))
        include_cf = True
        agent = None
    else:
        pol, meta, agent = load_policy(cfg, Path(spec["model"]))
        policies = {pol.name: pol}
        include_cf = False
        info = {"name": pol.name, "algorithm": meta.get("algorithm"), "model_path": spec["model"],
                "hash_before": model_state_hash(agent),
                "meta": {k: meta.get(k) for k in ("alpha", "alpha_effective", "alpha_per_feature", "gamma",
                                                  "training_seed", "episodes", "input_mode", "role", "config_hash",
                                                  "model_hash", "feature_schema_hash", "runtime_seconds")}}
    sink = DiagnosticSink()
    summaries: list[dict[str, Any]] = []
    for sc in spec["scenarios"]:
        res = evaluate_policies(cfg, policies, sc, seeds, include_essential_only=include_cf, trace_sink=sink)
        summaries.extend(res.summaries)
    if agent is not None:
        info["hash_after"] = model_state_hash(agent)
        if info["hash_after"] != info["hash_before"]:
            raise RuntimeError(f"evaluation changed model {info['name']}")
    for s in summaries:
        s.update(sink.episode.get((s["policy"], s["scenario"], int(s["seed"])), {}))
    actions = {f"{p}|{sc}": dict(sorted(c.items())) for (p, sc), c in sink.actions.items()}
    tab_states = {f"{p}|{sc}": len(v) for (p, sc), v in sink.tab_states.items()}
    info["seconds"] = round(time.perf_counter() - started, 1)
    return {"summaries": summaries, "actions": actions, "tabular_states_encountered": tab_states, "info": info}


def write_episodes(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as fh:  # type: ignore[operator]
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})  # full precision


def read_episodes(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        p = Path(p)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8", newline="") as fh:  # type: ignore[operator]
            rows += list(csv.DictReader(fh))
    return rows


def machine_info() -> dict[str, Any]:
    import os

    return {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count()}


def cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = load_config(CONFIG)
    seeds = mode_seeds(cfg, args.mode, args.episodes)
    scenarios = list(SCENARIOS) if args.scenarios == ["all"] else args.scenarios
    for sc in scenarios:
        cfg.scenario(sc)
    models = expand_models(args.models)
    if args.models and not models:
        raise SystemExit(f"no models match {args.models}")
    specs = []
    if args.include_baselines:
        specs.append({"config": CONFIG, "mode": args.mode, "seeds": seeds, "scenarios": scenarios, "model": None})
    specs += [{"config": CONFIG, "mode": args.mode, "seeds": seeds, "scenarios": scenarios, "model": str(m)}
              for m in models]
    if not specs:
        raise SystemExit("nothing to evaluate")
    if not 1 <= args.workers <= 4:
        raise SystemExit("use 1-4 workers")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    actions: dict[str, Any] = {}
    states: dict[str, Any] = {}
    infos = []
    with ProcessPoolExecutor(args.workers) as pool:
        for res in pool.map(eval_job, specs):
            summaries += res["summaries"]
            actions.update(res["actions"])
            states.update(res["tabular_states_encountered"])
            infos.append(res["info"])
            print(f"evaluated {res['info'].get('name', 'baselines')} in {res['info']['seconds']} s", flush=True)
    write_episodes(out / "episodes.csv.gz", summaries)
    (out / "action_counts.json").write_text(json.dumps(actions, indent=1), encoding="utf-8")
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode, "episode_seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "scenarios": scenarios,
        "models": infos, "tabular_states_encountered": states, "include_baselines": args.include_baselines,
        "source_hash": source_hash(), "git_commit": git_commit(), "config": CONFIG,
        "config_sha256": file_sha256(Path(CONFIG)), "protocol_sha256": file_sha256(PROTOCOL),
        "machine": machine_info(), "wall_seconds": round(time.perf_counter() - t0, 1), "workers": args.workers,
        "note": "greedy (epsilon = 0) frozen policies; weights hashed before/after evaluation; "
                "essential_only_counterfactual is a diagnostic, not a policy",
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out}/episodes.csv.gz ({len(summaries)} episode rows), action_counts.json, run_metadata.json")


# --------------------------------------------------------------------------- analysis helpers


def _mean(x: Sequence[float]) -> float:
    return float(sum(x) / len(x))


def _sd(x: Sequence[float]) -> float:
    m = _mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")


def config_of(policy: str) -> tuple[str, int | None]:
    """Configuration id and training seed of a Study 3 model name (``..._s31``); baselines map to themselves."""
    if policy in BASELINE_NAMES or policy == ESSENTIAL_ONLY or "_s" not in policy:
        return policy, None
    head, _, tail = policy.rpartition("_s")
    return (head, int(tail)) if tail.isdigit() else (policy, None)


def per_episode(rows: Sequence[dict[str, Any]], metric: str) -> dict[str, dict[str, dict[int, dict[int | None, float]]]]:
    """table[scenario][config][seed][training_seed] = value."""
    table: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in rows:
        if r.get(metric) in (None, ""):
            continue
        cfg, t = config_of(r["policy"])
        table[r["scenario"]][cfg][int(r["seed"])][t] = float(r[metric])
    return table


def seed_means(cell: dict[int, dict[int | None, float]]) -> dict[int, float]:
    return {s: _mean(list(v.values())) for s, v in cell.items()}


def paired(a: dict[int, float], b: dict[int, float]) -> dict[str, float]:
    seeds = sorted(set(a) & set(b))
    if len(seeds) != len(a) or len(seeds) != len(b):
        raise ValueError("paired comparison on different episode sets")
    d = [a[s] - b[s] for s in seeds]
    m, sd = _mean(d), _sd(d)
    se = sd / math.sqrt(len(d))
    return {"n": len(d), "D": m, "SD": sd, "SE": se, "ci95_low": m - 1.96 * se, "ci95_high": m + 1.96 * se}


def best_baseline(table_sc: dict) -> str:
    """Highest mean return; exact ties broken by lexicographic name order."""
    means = {b: _mean(list(seed_means(table_sc[b]).values())) for b in BASELINE_NAMES}
    top = max(means.values())
    return sorted(b for b, m in means.items() if m == top)[0]


def per_run_means(cell: dict[int, dict[int | None, float]]) -> dict[int, float]:
    runs: dict[int, list[float]] = defaultdict(list)
    for v in cell.values():
        for t, x in v.items():
            runs[t].append(x)
    return {t: _mean(x) for t, x in sorted(runs.items())}


def selection(rows: Sequence[dict[str, Any]], settings: dict[str, Any]) -> dict[str, Any]:
    """The pre-registered Gate A selection rule (protocol §7)."""
    ret = per_episode(rows, PRIMARY)
    sf = per_episode(rows, SHORTFALL)
    qmax = per_episode(rows, "tile_q_abs_max")
    dr, dr_sf = ret[TARGET], sf[TARGET]
    ref = best_baseline(dr)
    ref_seed = seed_means(dr[ref])
    ref_sf = _mean(list(seed_means(dr_sf[ref]).values()))
    tol = float(settings["shortfall_tolerance"])
    qlim = float(settings["q_abs_instability_limit"])
    tile_cfgs = sorted(c for c in dr if c.startswith("tile_sarsa_") and c.endswith("_raw"))
    tab_cfgs = sorted(c for c in dr if c.startswith("sarsa_"))
    candidates = []
    for c in tile_cfgs:
        mine = seed_means(dr[c])
        p = paired(mine, ref_seed)
        shortfall = _mean(list(seed_means(dr_sf[c]).values()))
        q_abs = max((x for sc in SCENARIOS for v in qmax[sc].get(c, {}).values() for x in v.values()), default=0.0)
        finite = all(math.isfinite(x) for v in dr[c].values() for x in v.values())
        runs = sorted({t for v in dr[c].values() for t in v})
        cand = {
            "config": c, "alpha_effective": float(c.split("_a")[1].split("_")[0]), "training_seeds": runs,
            "score_D_vs_reference": p["D"], "SE": p["SE"], "ci95": [p["ci95_low"], p["ci95_high"]],
            "mean_drought_return": _mean(list(mine.values())), "avoidable_shortfall": shortfall,
            "reference_avoidable_shortfall": ref_sf, "shortfall_gate_pass": shortfall <= ref_sf + tol,
            "finite": finite, "q_abs_max_evaluation": q_abs, "q_instability": q_abs > qlim,
            "per_run_mean_D_vs_reference": {t: _mean([dr[c][s][t] - ref_seed[s] for s in dr[c]]) for t in runs},
        }
        cand["eligible"] = cand["finite"] and cand["shortfall_gate_pass"] and len(runs) == 3
        candidates.append(cand)
    eligible = [c for c in candidates if c["eligible"]]
    chosen = None
    if eligible:
        top = max(eligible, key=lambda c: c["score_D_vs_reference"])
        near = [c for c in eligible if c["score_D_vs_reference"] >= top["score_D_vs_reference"] - top["SE"]]
        chosen = min(near, key=lambda c: c["alpha_effective"])
    out: dict[str, Any] = {
        "reference_baseline": ref, "reference_mean_drought_return": _mean(list(ref_seed.values())),
        "reference_avoidable_shortfall": ref_sf, "shortfall_tolerance": tol, "candidates": candidates,
        "selected": None if chosen is None else chosen["config"],
        "selected_alpha_effective": None if chosen is None else chosen["alpha_effective"],
        "rule": "max mean paired drought D vs reference baseline among eligible tile alphas; within one SE of the "
                "top -> smallest alpha; eligibility = finite, 3 runs, avoidable shortfall <= reference + 10",
    }
    if chosen is not None and tab_cfgs:
        tab = tab_cfgs[0]
        p = paired(seed_means(dr[chosen["config"]]), seed_means(dr[tab]))
        out["selected_vs_matched_tabular"] = {"tabular": tab, **p}
        out["beats_matched_tabular_on_mean"] = p["D"] > 0
        out["serious_instability"] = (not chosen["finite"]) or chosen["q_instability"]
        out["gate_b_recommended_by_rule"] = out["beats_matched_tabular_on_mean"] and not out["serious_instability"]
    return out


def comparison_tables(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """(policy summary per scenario, paired comparisons, per-run summary)."""
    ret = per_episode(rows, PRIMARY)
    summary, comps, per_run = [], [], []
    metrics = [m for m in HEADLINE_METRICS] + ["essential_shortfall_days", "avoidable_essential_shortfall_days",
                                               "optional_urban_shortfall_volume", "farm_irrigation_shortfall_volume"]
    tile_diag = ["tile_share_active_unseen_for_action", "tile_share_decisions_action_all_unseen",
                 "tile_share_decisions_all_features_unseen", "tile_share_decisions_any_feature_unseen",
                 "tile_share_decisions_with_ties", "tile_q_abs_max", "unseen_state_rate", "untried_action_rate"]
    tables = {m: per_episode(rows, m) for m in metrics + tile_diag}
    for sc in SCENARIOS:
        if sc not in ret:
            continue
        for c in sorted(ret[sc]):
            row: dict[str, Any] = {"scenario": sc, "policy_or_config": c,
                                   "runs": len({t for v in ret[sc][c].values() for t in v if t is not None}) or None,
                                   "n_episodes": len(ret[sc][c])}
            for m in metrics + tile_diag:
                cell = tables[m][sc].get(c)
                if cell:
                    vals = list(seed_means(cell).values())
                    row[f"{m}_mean"] = _mean(vals)
                    row[f"{m}_sd"] = _sd(vals)
            summary.append(row)
        if ESSENTIAL_ONLY in ret[sc]:
            pass
        learned = [c for c in ret[sc] if c.startswith(("tile_sarsa_", "sarsa_", "qlearning_"))]
        tab = sorted(c for c in learned if c.startswith(("sarsa_", "qlearning_")))
        for c in sorted(learned):
            mine = seed_means(ret[sc][c])
            others = list(BASELINE_NAMES) + [t for t in tab if t != c]
            for b in others:
                if b not in ret[sc]:
                    continue
                p = paired(mine, seed_means(ret[sc][b]))
                comps.append({"scenario": sc, "config": c, "versus": b, **p})
            for t, m in per_run_means(ret[sc][c]).items():
                ref = seed_means(ret[sc][best_baseline(ret[sc])])
                d = _mean([ret[sc][c][s][t] - ref[s] for s in ret[sc][c]])
                per_run.append({"scenario": sc, "config": c, "training_seed": t, "mean_return": m,
                                "best_baseline": best_baseline(ret[sc]), "mean_D_vs_best_baseline": d})
    return summary, comps, per_run


def write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def cmd_select(args: argparse.Namespace) -> None:
    cfg = load_config(CONFIG)
    paths = [p for pat in args.inputs for p in (sorted(glob.glob(pat)) or [pat])]
    rows = read_episodes(paths)
    seeds = sorted({int(r["seed"]) for r in rows})
    guard_study3_seeds(cfg, seeds, "validation")  # selection uses validation episodes only
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = selection(rows, cfg.raw["study3"])
    sel["inputs"] = paths
    sel["protocol_sha256"] = file_sha256(PROTOCOL)
    (out / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    summary, comps, per_run = comparison_tables(rows)
    write_rows(out / "policy_summary.csv", summary)
    write_rows(out / "paired_comparisons.csv", comps)
    write_rows(out / "per_run_summary.csv", per_run)
    table = [{k: (v if not isinstance(v, (list, dict)) else json.dumps(v)) for k, v in c.items()}
             for c in sel["candidates"]]
    write_rows(out / "selection_table.csv", table)
    print(f"reference baseline (drought, validation): {sel['reference_baseline']}")
    for c in sel["candidates"]:
        print(f"  {c['config']:<46} D={c['score_D_vs_reference']:+.3f} (SE {c['SE']:.3f}) "
              f"shortfall {c['avoidable_shortfall']:.1f} vs {c['reference_avoidable_shortfall']:.1f} "
              f"eligible={c['eligible']}")
    print("selected:", sel["selected"])
    if "selected_vs_matched_tabular" in sel:
        p = sel["selected_vs_matched_tabular"]
        print(f"selected vs matched tabular: D={p['D']:+.3f} [{p['ci95_low']:+.3f}, {p['ci95_high']:+.3f}]")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record-protocol")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--mode", choices=MODES, required=True)
    ev.add_argument("--episodes", type=int, default=None, help="use only the first N seeds of the mode's range")
    ev.add_argument("--scenarios", nargs="+", default=["all"])
    ev.add_argument("--models", nargs="*", default=[])
    ev.add_argument("--include-baselines", action="store_true")
    ev.add_argument("--workers", type=int, default=2)
    ev.add_argument("--out", required=True)
    se = sub.add_parser("select")
    se.add_argument("--inputs", nargs="+", required=True)
    se.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "record-protocol":
        rec = record_protocol(load_config(CONFIG))
        print(json.dumps({k: rec[k] for k in ("protocol", "sha256", "source_hash", "feature_schema_hash")}, indent=1))
    elif args.cmd == "evaluate":
        cmd_evaluate(args)
    else:
        cmd_select(args)


if __name__ == "__main__":
    main()
