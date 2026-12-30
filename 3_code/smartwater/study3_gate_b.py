"""Study 3 Gate B: freeze, single confirmatory evaluation and pre-registered analysis
(docs/STUDY3_PROTOCOL.md §9, docs/STUDY3_GATE_B_PREREGISTRATION.md).

Order enforced by the code::

    python -m smartwater.study3_gate_b freeze-protocol        # pre-registration + config/protocol/source hashes
    python -m smartwater.study3_train final --out outputs/study3/models/final --workers 4
    python -m smartwater.study3_gate_b freeze-models          # sha256 of all 30 model files
    python -m smartwater.study3_gate_b confirm-evaluate --workers 4   # 61000-61999, once
    python -m smartwater.study3_gate_b analyze

``confirm-evaluate`` verifies the frozen pre-registration, configuration, source and every model file before it
touches the locked range, writes ``test_exposure.json`` first and refuses to run a second time.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .baselines import BASELINE_NAMES
from .config import load_config
from .evaluate import ESSENTIAL_ONLY, git_commit, source_hash
from .tile_coding import TileCoder

CONFIG = "configs/study3.json"
PROTOCOL = Path("docs/STUDY3_PROTOCOL.md")
PREREG = Path("docs/STUDY3_GATE_B_PREREGISTRATION.md")
SELECTION = Path("outputs/study3/validation/selection.json")
GATE_B = Path("outputs/study3/gate_b")
FREEZE_RECORD = GATE_B / "freeze_record.json"
FROZEN_MODELS = GATE_B / "frozen_models.json"
TEST_EXPOSURE = GATE_B / "test_exposure.json"
TEST_DIR = GATE_B / "test"
MODELS_DIR = Path("outputs/study3/models/final")
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
PRIMARY = "discounted_return_ref"
SHORTFALL = "avoidable_essential_shortfall_volume"

#: Pre-registered analysis constants (also written into the freeze record).
REFERENCE_BASELINE = "heuristic_rule"  # fixed on validation (outputs/study3/validation/selection.json)
Z_BONFERRONI_6 = 2.638  # Phi^-1(1 - 0.05 / (2 * 6))
Z_95 = 1.96
T_975_DF9 = 2.262  # two-sided 95 % t quantile, 9 degrees of freedom (10 training seeds)
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261213
SHORTFALL_TOLERANCE = 10.0
SEVERE_SHORTFALL_UNITS = 220.0  # one full day of total essential demand (120 + 100)
E4_HISTORICAL = 0.194  # Study 2 threshold: context only


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def tile_config(alpha: float) -> str:
    return f"tile_sarsa_a{alpha:g}_g0.97_e32000_eps0.5_raw"


# --------------------------------------------------------------------------- freezing


def freeze_protocol() -> dict[str, Any]:
    if FREEZE_RECORD.exists():
        raise SystemExit(f"{FREEZE_RECORD} exists: the Gate B protocol is frozen once")
    cfg = load_config(CONFIG)
    s3 = cfg.raw["study3"]
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    alpha = float(sel["selected_alpha_effective"])
    if sel["reference_baseline"] != REFERENCE_BASELINE:
        raise SystemExit("reference baseline differs from the validation selection")
    if alpha != 0.10:
        raise SystemExit(f"validation selected alpha {alpha}, the approval froze 0.10")
    record = {
        "stage": "Study 3 Gate B freeze (before training final models and before any test seed)",
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preregistration": PREREG.as_posix(), "preregistration_sha256": sha256(PREREG),
        "protocol": PROTOCOL.as_posix(), "protocol_sha256": sha256(PROTOCOL),
        "config": CONFIG, "config_sha256": sha256(Path(CONFIG)),
        "validation_selection_sha256": sha256(SELECTION),
        "source_hash": source_hash(), "git_commit": git_commit(),
        "feature_schema_hash": TileCoder(cfg).schema_hash(),
        "frozen_settings": {
            "tile_config": tile_config(alpha), "tile_alpha_effective": alpha,
            "tabular_sarsa_alpha": float(s3["tabular_sarsa_alpha"]),
            "tabular_qlearning_alpha": float(s3["tabular_qlearning_alpha_gate_b"]),
            "gamma": cfg.gamma, "episodes": int(s3["episodes"]), "epsilon": s3["epsilon"],
            "training_scenario": "normal", "training_seeds": s3["confirmatory_training_seeds"],
            "test_seeds": s3["test_3_locked"], "scenarios": list(SCENARIOS),
        },
        "analysis": {
            "primary": "drought: tile SARSA - matched tabular SARSA; per-episode mean over 10 runs each; "
                       "two-sided 95% CI (z=1.96); supported iff lower bound > 0",
            "secondary_family": "drought: tile SARSA - each of the six baselines; Bonferroni z=2.638; "
                                "superiority over all six iff all six adjusted lower bounds > 0",
            "reference_baseline": REFERENCE_BASELINE, "z_bonferroni_6": Z_BONFERRONI_6,
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                          "scheme": "crossed: episodes resampled jointly across all policies; training-seed "
                                    "indices 41-50 resampled jointly across the learned agents; percentile CIs"},
            "shortfall_tolerance": SHORTFALL_TOLERANCE, "severe_shortfall_units": SEVERE_SHORTFALL_UNITS,
            "e4_historical_context_only": E4_HISTORICAL,
        },
    }
    GATE_B.mkdir(parents=True, exist_ok=True)
    FREEZE_RECORD.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def verify_freeze_record() -> dict[str, Any]:
    """The frozen pre-registration, protocol, configuration and validation selection must be unchanged."""
    if not FREEZE_RECORD.exists():
        raise SystemExit(f"{FREEZE_RECORD} is missing: freeze the Gate B protocol first")
    rec = json.loads(FREEZE_RECORD.read_text(encoding="utf-8"))
    checks = {"preregistration_sha256": PREREG, "protocol_sha256": PROTOCOL, "config_sha256": Path(CONFIG),
              "validation_selection_sha256": SELECTION}
    for key, path in checks.items():
        if sha256(path) != rec[key]:
            raise SystemExit(f"{path} changed after the Gate B freeze ({key} mismatch)")
    if TileCoder(load_config(CONFIG)).schema_hash() != rec["feature_schema_hash"]:
        raise SystemExit("feature schema changed after the Gate B freeze")
    return rec


def expected_models(rec: dict[str, Any]) -> list[str]:
    fz = rec["frozen_settings"]
    names = []
    for t in fz["training_seeds"]:
        names += [f"{fz['tile_config']}_s{t}",
                  f"sarsa_a{fz['tabular_sarsa_alpha']:g}_g0.97_e{fz['episodes']}_eps0.5_normal_s{t}",
                  f"qlearning_a{fz['tabular_qlearning_alpha']:g}_g0.97_e{fz['episodes']}_eps0.5_normal_s{t}"]
    return sorted(names)


def freeze_models() -> dict[str, Any]:
    rec = verify_freeze_record()
    if FROZEN_MODELS.exists():
        raise SystemExit(f"{FROZEN_MODELS} exists: models are frozen once")
    fz = rec["frozen_settings"]
    entries = []
    for name in expected_models(rec):
        npz, js = MODELS_DIR / f"{name}.npz", MODELS_DIR / f"{name}.json"
        if not npz.exists() or not js.exists():
            raise SystemExit(f"missing final model {name}")
        meta = json.loads(js.read_text(encoding="utf-8"))
        if meta["episodes"] != fz["episodes"] or meta["training_scenarios"] != ["normal"] or \
                meta["epsilon_schedule"]["start"] != fz["epsilon"]["start"] or meta["gamma"] != fz["gamma"]:
            raise SystemExit(f"{name}: training settings differ from the frozen settings")
        entries.append({"name": name, "algorithm": meta["algorithm"], "training_seed": meta["training_seed"],
                        "npz": npz.as_posix(), "npz_sha256": sha256(npz), "json": js.as_posix(),
                        "json_sha256": sha256(js), "model_hash": meta.get("model_hash"),
                        "runtime_seconds": meta["runtime_seconds"]})
    extra = sorted({p.name[:-4] for p in MODELS_DIR.glob("*.npz")} - set(expected_models(rec)))
    if extra:
        raise SystemExit(f"unexpected models in {MODELS_DIR}: {extra}")
    out = {"recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "freeze_record_sha256": sha256(FREEZE_RECORD), "source_hash": source_hash(), "git_commit": git_commit(),
           "n_models": len(entries), "models": entries,
           "note": "frozen before any use of test seeds 61000-61999; all 10 runs per algorithm, no selection"}
    FROZEN_MODELS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def verify_model_file(path: Path) -> None:
    """A model passed to the confirmatory evaluation must be listed in the frozen manifest with the same bytes."""
    manifest = json.loads(FROZEN_MODELS.read_text(encoding="utf-8"))
    name = path.name[:-4] if path.suffix == ".npz" else path.name
    entry = next((m for m in manifest["models"] if m["name"] == name), None)
    if entry is None:
        raise SystemExit(f"{name} is not a frozen Gate B model")
    if sha256(Path(entry["npz"])) != entry["npz_sha256"] or sha256(Path(entry["json"])) != entry["json_sha256"]:
        raise SystemExit(f"{name} changed after it was frozen")


def verify_for_confirmation() -> tuple[dict[str, Any], dict[str, Any]]:
    rec = verify_freeze_record()
    if not FROZEN_MODELS.exists():
        raise SystemExit("models are not frozen")
    manifest = json.loads(FROZEN_MODELS.read_text(encoding="utf-8"))
    if manifest["freeze_record_sha256"] != sha256(FREEZE_RECORD):
        raise SystemExit("freeze record changed after the models were frozen")
    if sorted(m["name"] for m in manifest["models"]) != expected_models(rec):
        raise SystemExit("frozen manifest does not list exactly the 30 expected models")
    for m in manifest["models"]:
        verify_model_file(Path(m["npz"]))
    if manifest["source_hash"] != source_hash():
        raise SystemExit("source code changed after the models were frozen")
    return rec, manifest


# --------------------------------------------------------------------------- confirmatory evaluation (once)


def confirm_evaluate(workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from .study3 import eval_job, guard_study3_seeds, machine_info, write_episodes

    rec, manifest = verify_for_confirmation()
    if TEST_EXPOSURE.exists():
        raise SystemExit(f"{TEST_EXPOSURE} exists: the confirmatory test seeds have already been used once")
    if not 1 <= workers <= 4:
        raise SystemExit("use 1-4 workers")
    cfg = load_config(CONFIG)
    lo, hi = rec["frozen_settings"]["test_seeds"]
    seeds = guard_study3_seeds(cfg, list(range(lo, hi + 1)), "confirm", confirm_verified=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    TEST_EXPOSURE.write_text(json.dumps({"status": "started", "started_utc": started, "seeds": [lo, hi],
                                         "freeze_record_sha256": sha256(FREEZE_RECORD),
                                         "frozen_models_sha256": sha256(FROZEN_MODELS)}, indent=1), encoding="utf-8")
    specs = [{"config": CONFIG, "mode": "confirm", "confirm_verified": True, "seeds": seeds,
              "scenarios": list(SCENARIOS), "model": None}]
    specs += [{"config": CONFIG, "mode": "confirm", "confirm_verified": True, "seeds": seeds,
               "scenarios": list(SCENARIOS), "model": m["npz"][:-4]} for m in manifest["models"]]
    t0 = time.perf_counter()
    summaries, actions, states, infos = [], {}, {}, []
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(eval_job, specs):
            summaries += res["summaries"]
            actions.update(res["actions"])
            states.update(res["tabular_states_encountered"])
            infos.append(res["info"])
            print(f"evaluated {res['info'].get('name', 'baselines')} in {res['info']['seconds']} s", flush=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    write_episodes(TEST_DIR / "episodes.csv.gz", summaries)
    (TEST_DIR / "action_counts.json").write_text(json.dumps(actions, indent=1), encoding="utf-8")
    meta = {"mode": "confirm (Gate B)", "episode_seeds": [lo, hi], "n_seeds": len(seeds), "scenarios": list(SCENARIOS),
            "models": infos, "tabular_states_encountered": states, "source_hash": source_hash(),
            "git_commit": git_commit(), "freeze_record_sha256": sha256(FREEZE_RECORD),
            "frozen_models_sha256": sha256(FROZEN_MODELS), "machine": machine_info(),
            "wall_seconds": round(time.perf_counter() - t0, 1), "workers": workers,
            "all_models_unchanged_by_evaluation": all(i.get("hash_before") == i.get("hash_after")
                                                      for i in infos if "name" in i)}
    (TEST_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    TEST_EXPOSURE.write_text(json.dumps({"status": "completed", "started_utc": started,
                                         "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                         "seeds": [lo, hi], "n_episode_rows": len(summaries),
                                         "freeze_record_sha256": sha256(FREEZE_RECORD),
                                         "frozen_models_sha256": sha256(FROZEN_MODELS)}, indent=1), encoding="utf-8")
    print(f"wrote {TEST_DIR}/episodes.csv.gz ({len(summaries)} rows) in {meta['wall_seconds']} s")


# --------------------------------------------------------------------------- analysis


def matrices(rows: Sequence[dict[str, Any]], scenario: str, metric: str = PRIMARY
             ) -> tuple[list[int], dict[str, np.ndarray], list[int]]:
    """(episode seeds, {config or baseline: array}, training seeds); learned agents are (n_episodes, n_runs)."""
    from .study3 import config_of

    cells: dict[str, dict[tuple[int, int | None], float]] = {}
    for r in rows:
        if r["scenario"] != scenario or r.get(metric) in (None, ""):
            continue
        c, t = config_of(r["policy"])
        cells.setdefault(c, {})[(int(r["seed"]), t)] = float(r[metric])
    seeds = sorted({s for v in cells.values() for (s, _) in v})
    tseeds = sorted({t for v in cells.values() for (_, t) in v if t is not None})
    out: dict[str, np.ndarray] = {}
    for c, v in cells.items():
        ts = sorted({t for (_, t) in v})
        if ts == [None]:
            out[c] = np.array([v[(s, None)] for s in seeds])
        else:
            if ts != tseeds:
                raise ValueError(f"{c}: training seeds {ts} != {tseeds}")
            out[c] = np.array([[v[(s, t)] for t in tseeds] for s in seeds])
    return seeds, out, tseeds


def _mean_over_runs(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=1) if a.ndim == 2 else a


def paired_stats(a: np.ndarray, b: np.ndarray, z_adj: float | None = None) -> dict[str, float]:
    d = _mean_over_runs(a) - _mean_over_runs(b)
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(len(d))
    out = {"n_episodes": len(d), "D": m, "SD": sd, "SE": se, "ci95_low": m - Z_95 * se, "ci95_high": m + Z_95 * se}
    if z_adj is not None:
        out.update({"adj_low": m - z_adj * se, "adj_high": m + z_adj * se})
    return out


def seed_matched(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Training-seed level: per matched seed index k, mean over episodes of a[:, k] - b(:, k)."""
    per = (a - (b if b.ndim == 2 else b[:, None])).mean(axis=0)
    m, sd = float(per.mean()), float(per.std(ddof=1))
    se = sd / math.sqrt(len(per))
    return {"per_run_D": [float(x) for x in per], "mean": m, "SD": sd, "t_ci95_low": m - T_975_DF9 * se,
            "t_ci95_high": m + T_975_DF9 * se, "n_positive": int((per > 0).sum()), "n_runs": len(per)}


def bootstrap_weights(n_episodes: int, n_runs: int, replicates: int = BOOTSTRAP_REPLICATES,
                      seed: int = BOOTSTRAP_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial resampling counts: episodes (R, N) and training-seed indices (R, K), from one fixed generator."""
    rng = np.random.default_rng(seed)
    we = rng.multinomial(n_episodes, np.full(n_episodes, 1.0 / n_episodes), size=replicates).astype(np.float64)
    wk = rng.multinomial(n_runs, np.full(n_runs, 1.0 / n_runs), size=replicates).astype(np.float64)
    return we, wk


def bootstrap_means(x: np.ndarray, we: np.ndarray, wk: np.ndarray) -> np.ndarray:
    """Replicate means of a learned (N, K) matrix or a baseline (N,) vector under the crossed resampling."""
    n = we.shape[1]
    if x.ndim == 1:
        return we @ x / n
    k = wk.shape[1]
    return np.einsum("rn,nk,rk->r", we, x, wk, optimize=True) / (n * k)


def bootstrap_ci(diff: np.ndarray, alpha: float) -> tuple[float, float]:
    return float(np.quantile(diff, alpha / 2)), float(np.quantile(diff, 1 - alpha / 2))


def analyze(rows: Sequence[dict[str, Any]], rec: dict[str, Any]) -> dict[str, Any]:
    fz = rec["frozen_settings"]
    tile = fz["tile_config"]
    tab = f"sarsa_a{fz['tabular_sarsa_alpha']:g}_g0.97_e{fz['episodes']}_eps0.5_normal"
    ql = f"qlearning_a{fz['tabular_qlearning_alpha']:g}_g0.97_e{fz['episodes']}_eps0.5_normal"
    result: dict[str, Any] = {"tile": tile, "tabular_sarsa": tab, "qlearning": ql, "scenarios": {}}
    for sc in SCENARIOS:
        seeds, m, tseeds = matrices(rows, sc)
        if len(seeds) != 1000 or tseeds != list(range(41, 51)):
            raise ValueError(f"{sc}: expected 1000 episodes x seeds 41-50, got {len(seeds)} x {tseeds}")
        for name in (tile, tab, ql, *BASELINE_NAMES):
            if name not in m:
                raise ValueError(f"{sc}: {name} missing")
        we, wk = bootstrap_weights(len(seeds), len(tseeds))  # the same replicates for every comparison
        boot = {c: bootstrap_means(m[c], we, wk) for c in (tile, tab, ql, *BASELINE_NAMES)}
        comps = []
        for other in (tab, ql, *BASELINE_NAMES):
            is_base = other in BASELINE_NAMES
            st = paired_stats(m[tile], m[other], Z_BONFERRONI_6 if is_base else None)
            diff = boot[tile] - boot[other]
            st["boot_ci95_low"], st["boot_ci95_high"] = bootstrap_ci(diff, 0.05)
            if is_base:
                st["boot_adj_low"], st["boot_adj_high"] = bootstrap_ci(diff, 0.05 / 6)
            st["seed_level"] = seed_matched(m[tile], m[other])
            comps.append({"versus": other, "family": "primary" if other == tab and sc == "drought" else
                          ("secondary" if is_base and sc == "drought" else "descriptive"), **st})
        best = max(BASELINE_NAMES, key=lambda b: (float(m[b].mean()), [-ord(ch) for ch in b]))
        result["scenarios"][sc] = {
            "means": {c: float(_mean_over_runs(m[c]).mean()) for c in (tile, tab, ql, *BASELINE_NAMES)},
            "per_run_means": {c: [float(x) for x in m[c].mean(axis=0)] for c in (tile, tab, ql)},
            "best_baseline_on_test": best, "comparisons": comps,
            "tabular_vs_baselines": [{"agent": a, "versus": b, **paired_stats(m[a], m[b])}
                                     for a in (tab, ql) for b in BASELINE_NAMES],
        }
    dr = result["scenarios"]["drought"]
    prim = next(c for c in dr["comparisons"] if c["family"] == "primary")
    sec = [c for c in dr["comparisons"] if c["family"] == "secondary"]
    result["primary"] = {
        "hypothesis": "tile SARSA > matched tabular SARSA in drought (discounted_return_ref)",
        **{k: prim[k] for k in ("D", "SE", "ci95_low", "ci95_high", "boot_ci95_low", "boot_ci95_high")},
        "seed_level": prim["seed_level"],
        "supported_episode_level": prim["ci95_low"] > 0,
        "supported_crossed_bootstrap": prim["boot_ci95_low"] > 0,
    }
    result["primary"]["conclusions_agree"] = (result["primary"]["supported_episode_level"]
                                              == result["primary"]["supported_crossed_bootstrap"])
    result["secondary"] = {
        "hypothesis": "tile SARSA > each of the six baselines in drought (Bonferroni z=2.638)",
        "comparisons": [{k: c[k] for k in ("versus", "D", "SE", "ci95_low", "adj_low", "adj_high", "boot_adj_low",
                                           "boot_adj_high")} for c in sec],
        "n_adjusted_lower_bounds_above_zero": sum(c["adj_low"] > 0 for c in sec),
        "n_bootstrap_adjusted_lower_bounds_above_zero": sum(c["boot_adj_low"] > 0 for c in sec),
        "supported_all_six_episode_level": all(c["adj_low"] > 0 for c in sec),
        "supported_all_six_crossed_bootstrap": all(c["boot_adj_low"] > 0 for c in sec),
    }
    ref = next(c for c in sec if c["versus"] == REFERENCE_BASELINE)
    result["reference_baseline"] = {
        "name": REFERENCE_BASELINE, "D": ref["D"],
        "models_beating_it": ref["seed_level"]["n_positive"], "of": ref["seed_level"]["n_runs"],
        "historical_reference_models_beating": "Study 2 Q-Learning 10/10, SARSA 6/10 (different seeds; context)",
        "D_relative_to_historical_E4_0.194": ref["D"] / E4_HISTORICAL,
    }
    result["safety"] = safety(rows, tile, tab, ql)
    return result


def safety(rows: Sequence[dict[str, Any]], tile: str, tab: str, ql: str) -> dict[str, Any]:
    out: dict[str, Any] = {"tolerance": SHORTFALL_TOLERANCE, "severe_shortfall_units": SEVERE_SHORTFALL_UNITS}
    _, av, _ = matrices(rows, "drought", SHORTFALL)
    _, act, _ = matrices(rows, "drought", "essential_shortfall_volume")
    _, days, _ = matrices(rows, "drought", "essential_shortfall_days")
    agents = (tile, tab, ql, *BASELINE_NAMES)
    out["avoidable_mean"] = {c: float(av[c].mean()) for c in agents}
    out["actual_mean"] = {c: float(act[c].mean()) for c in agents}
    out["shortfall_days_mean"] = {c: float(days[c].mean()) for c in agents}
    out["severe_episode_rate"] = {c: float((act[c] >= SEVERE_SHORTFALL_UNITS).mean()) for c in agents}
    out["actual_p99"] = {c: float(np.quantile(act[c], 0.99)) for c in agents}
    out["actual_max"] = {c: float(act[c].max()) for c in agents}
    out["tile_minus_reference_avoidable"] = paired_stats(av[tile], av[REFERENCE_BASELINE])
    out["tile_minus_balanced_conservative_avoidable"] = paired_stats(av[tile], av["balanced_conservative"])
    out["tile_minus_tabular_avoidable"] = paired_stats(av[tile], av[tab])
    out["screen_pass"] = out["avoidable_mean"][tile] <= out["avoidable_mean"][REFERENCE_BASELINE] + SHORTFALL_TOLERANCE
    out["note"] = "passing the +10 screen is not a proof of safety"
    return out


def flat_tables(res: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comps, runs = [], []
    for sc, v in res["scenarios"].items():
        for c in v["comparisons"]:
            comps.append({"scenario": sc, "agent": res["tile"], **{k: x for k, x in c.items() if k != "seed_level"},
                          "seed_level_mean": c["seed_level"]["mean"], "seed_level_t_ci95_low": c["seed_level"]["t_ci95_low"],
                          "seed_level_t_ci95_high": c["seed_level"]["t_ci95_high"],
                          "runs_positive": c["seed_level"]["n_positive"]})
        for c in v["tabular_vs_baselines"]:
            comps.append({"scenario": sc, "family": "descriptive", **c})
        for agent, vals in v["per_run_means"].items():
            for t, x in zip(range(41, 51), vals):
                runs.append({"scenario": sc, "agent": agent, "training_seed": t, "mean_return": x})
    return comps, runs


def cmd_analyze() -> None:
    from .study3 import comparison_tables, read_episodes, write_rows

    rec = json.loads(FREEZE_RECORD.read_text(encoding="utf-8"))
    rows = read_episodes([TEST_DIR / "episodes.csv.gz"])
    res = analyze(rows, rec)
    res["analysis_source_hash"] = source_hash()
    res["frozen_source_hash"] = json.loads(FROZEN_MODELS.read_text(encoding="utf-8"))["source_hash"]
    res["analysis_code_changed_since_freeze"] = res["analysis_source_hash"] != res["frozen_source_hash"]
    (GATE_B / "confirmatory_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    comps, runs = flat_tables(res)
    write_rows(GATE_B / "comparisons.csv", comps)
    write_rows(GATE_B / "per_run_results.csv", runs)
    summary, _, _ = comparison_tables(rows)
    write_rows(GATE_B / "policy_summary.csv", summary)
    p, s = res["primary"], res["secondary"]
    print(f"PRIMARY drought tile - tabular: D={p['D']:+.3f} 95% CI [{p['ci95_low']:+.3f}, {p['ci95_high']:+.3f}] "
          f"bootstrap [{p['boot_ci95_low']:+.3f}, {p['boot_ci95_high']:+.3f}] runs+ {p['seed_level']['n_positive']}/10")
    for c in s["comparisons"]:
        print(f"  vs {c['versus']:<22} D={c['D']:+.3f} adj [{c['adj_low']:+.3f}, {c['adj_high']:+.3f}] "
              f"boot adj [{c['boot_adj_low']:+.3f}, {c['boot_adj_high']:+.3f}]")
    print("secondary all six (episode / bootstrap):", s["supported_all_six_episode_level"],
          s["supported_all_six_crossed_bootstrap"])
    print("safety screen pass:", res["safety"]["screen_pass"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze-protocol")
    sub.add_parser("freeze-models")
    ce = sub.add_parser("confirm-evaluate")
    ce.add_argument("--workers", type=int, default=4)
    sub.add_parser("analyze")
    args = ap.parse_args(argv)
    if args.cmd == "freeze-protocol":
        rec = freeze_protocol()
        print(json.dumps({k: rec[k] for k in ("preregistration_sha256", "protocol_sha256", "config_sha256",
                                              "source_hash", "git_commit")}, indent=1))
    elif args.cmd == "freeze-models":
        out = freeze_models()
        print(f"froze {out['n_models']} models; source {out['source_hash']}")
    elif args.cmd == "confirm-evaluate":
        confirm_evaluate(args.workers)
    else:
        cmd_analyze()


if __name__ == "__main__":
    main()
