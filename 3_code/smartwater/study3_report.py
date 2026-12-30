"""Study 3 Gate A reporting: smoke summary, feature-overlap diagnostic, coverage, learning curves, validation figures.

Reads only Study 3 outputs (``outputs/study3/``) and development seeds 51000-51099; writes compact CSV/JSON/PNG.

    python -m smartwater.study3_report smoke
    python -m smartwater.study3_report overlap
    python -m smartwater.study3_report screening --models outputs/study3/models/screen --coarse outputs/study3/models/coarse
    python -m smartwater.study3_report validation --dir outputs/study3/validation
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import BASELINE_NAMES, make_baselines
from .config import load_config
from .environment import WaterEnv
from .study3 import CONFIG, guard_study3_seeds, read_episodes, write_rows
from .tile_coding import TileCoder

TILE_COLORS = {"0.01": "#8fbcf0", "0.05": "#257de0", "0.1": "#16509a"}  # one blue ramp: alpha small -> large
TAB_COLOR = "#f47230"
COARSE_COLOR = "#00b894"
QL_COLOR = "#6a4ce2"
GRAY = "#8a8a8a"
SCEN4 = ("normal", "drought", "heatwave", "urban_demand_spike")
TEXT = "#191919"
TEXT2 = "#666666"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                         "grid.linewidth": 0.8, "legend.frameon": False})
    return plt


def _style(name: str) -> tuple[str, str]:
    """(color, short label) for a configuration name."""
    if name.startswith("tile_sarsa_") and name.endswith("_coarse"):
        return COARSE_COLOR, f"tile coarse-input α={name.split('_a')[1].split('_')[0]}"
    if name.startswith("tile_sarsa_"):
        a = name.split("_a")[1].split("_")[0]
        return TILE_COLORS.get(a, "#257de0"), f"tile SARSA α_eff={a}"
    if name.startswith("sarsa_"):
        return TAB_COLOR, "tabular SARSA α=0.01"
    if name.startswith("qlearning_"):
        return QL_COLOR, f"tabular Q-Learning α={name.split('_a')[1].split('_')[0]}"
    return GRAY, name


# --------------------------------------------------------------------------- smoke


def smoke(base: Path = Path("outputs/study3/smoke")) -> dict[str, Any]:
    log = json.loads((base / "models" / "train_log_smoke.json").read_text(encoding="utf-8"))
    repro = json.loads((base / "models_repro" / "train_log_smoke.json").read_text(encoding="utf-8"))
    meta = json.loads((base / "eval" / "run_metadata.json").read_text(encoding="utf-8"))
    actions = json.loads((base / "eval" / "action_counts.json").read_text(encoding="utf-8"))
    rows = read_episodes([base / "eval" / "episodes.csv.gz"])
    from .tile_sarsa import array_hash

    def tab_hash(d: str, n: str) -> str:
        with np.load(base / d / f"{n}.npz") as f:
            return array_hash(f["q"], f["state_visits"], f["sa_visits"])

    runs = log[-1]["results"]
    repro_runs = {r["name"]: r for r in repro[-1]["results"]}
    checks = []
    for r in runs:
        n = r["name"]
        h1 = r.get("model_hash") or tab_hash("models", n)
        h2 = repro_runs[n].get("model_hash") or tab_hash("models_repro", n)
        checks.append({"model": n, "hash": h1, "hash_retrained": h2, "reproducible": h1 == h2,
                       "runtime_seconds_traced": r["runtime_seconds"],
                       "runtime_seconds_untraced": repro_runs[n]["runtime_seconds"],
                       "peak_traced_memory_mb": r["peak_traced_memory_mb"],
                       "last_100_mean_abs_td": r["last_episodes_mean_abs_td"],
                       "max_abs_weight_or_q": r.get("max_abs_weight", r.get("q_abs_max"))})
    for m in meta["models"]:
        for c in checks:
            if c["model"] == m.get("name"):
                c["hash_before_eval"], c["hash_after_eval"] = m["hash_before"], m["hash_after"]
                c["eval_unchanged"] = m["hash_before"] == m["hash_after"]
    table = []
    for sc in ("normal", "drought"):
        for p in sorted({r["policy"] for r in rows if r["scenario"] == sc}):
            rr = [r for r in rows if r["scenario"] == sc and r["policy"] == p]
            row = {"scenario": sc, "policy": p, "n": len(rr)}
            for k in ("discounted_return_ref", "undiscounted_return", "essential_shortfall_volume",
                      "avoidable_essential_shortfall_volume", "final_mean_health", "mean_daily_stress",
                      "optional_served_frac", "total_spill", "final_storage", "unseen_state_rate",
                      "tile_share_decisions_action_all_unseen", "tile_share_decisions_all_features_unseen",
                      "tile_share_active_unseen_for_action", "tile_q_abs_max"):
                v = [float(r[k]) for r in rr if r.get(k) not in (None, "")]
                if v:
                    row[k] = float(np.max(v)) if k == "tile_q_abs_max" else float(np.mean(v))
            table.append(row)
    tile_meta = json.loads(next((base / "models").glob("tile_sarsa_*.json")).read_text(encoding="utf-8"))
    out = {
        "purpose": "smoke run only (not selection): tile SARSA 500 episodes, seed 31, alpha_eff 0.05; matched tabular",
        "checks": checks,
        "all_reproducible": all(c["reproducible"] for c in checks),
        "evaluation_never_changed_a_model": all(c.get("eval_unchanged") for c in checks),
        "tile_coverage": tile_meta["coverage"],
        "tile_alpha_effective": tile_meta["alpha_effective"], "tile_alpha_per_feature": tile_meta["alpha_per_feature"],
        "development_seeds": meta["episode_seeds"],
        "action_counts": {k: v for k, v in actions.items() if "sarsa" in k},
        "note": "no invariant violation occurred (WaterEnv checks every day and raises); all weights finite",
    }
    (base / "smoke_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_rows(base / "smoke_table.csv", table)
    print(json.dumps({k: out[k] for k in ("all_reproducible", "evaluation_never_changed_a_model")}))
    return out


# --------------------------------------------------------------------------- feature overlap (design diagnostic)


def overlap(out: Path = Path("outputs/study3/diagnostics")) -> dict[str, Any]:
    """How many of the 24 features nearby observations share (rollouts of balanced_full on development seeds)."""
    cfg = load_config(CONFIG)
    seeds = guard_study3_seeds(cfg, list(range(51000, 51020)), "smoke")
    coder = TileCoder(cfg)
    env = WaterEnv(cfg)
    pol = make_baselines(cfg)["balanced_full"]
    from dataclasses import replace

    consecutive: list[int] = []
    perturb: dict[str, list[int]] = defaultdict(list)
    from .state_encoding import encode_state

    same_tab_shared, diff_tab_shared = [], []
    obs_all = []
    for sc in ("normal", "drought"):
        for s in seeds:
            obs = env.reset(s, sc)
            pol.reset(s)
            prev = None
            while not env.done:
                x = set(coder.active(obs).tolist())
                obs_all.append(obs)
                if prev is not None:
                    consecutive.append(len(x & prev))
                for label, change in (("available+10", {"available": min(1200.0, obs.available + 10)}),
                                      ("available+50", {"available": min(1200.0, obs.available + 50)}),
                                      ("available+200", {"available": min(1200.0, obs.available + 200)}),
                                      ("soil_A+0.02", {"soil": (min(1.0, obs.soil[0] + 0.02), obs.soil[1])}),
                                      ("health_A-0.05", {"health": (max(0.0, obs.health[0] - 0.05), obs.health[1])}),
                                      ("day+1", {"day": min(29, obs.day + 1)})):
                    perturb[label].append(len(x & set(coder.active(replace(obs, **change)).tolist())))
                prev = x
                obs, *_ = env.step(pol.act(obs))
    rng = np.random.default_rng(0)
    for _ in range(3000):
        a, b = (obs_all[i] for i in rng.integers(0, len(obs_all), 2))
        shared = len(set(coder.active(a).tolist()) & set(coder.active(b).tolist()))
        (same_tab_shared if encode_state(cfg, a) == encode_state(cfg, b) else diff_tab_shared).append(shared)
    res = {
        "observations": len(obs_all), "seeds": [seeds[0], seeds[-1]], "rollout_policy": "balanced_full",
        "consecutive_days_mean_shared_of_24": float(np.mean(consecutive)),
        "perturbation_mean_shared_of_24": {k: float(np.mean(v)) for k, v in perturb.items()},
        "random_pairs_same_tabular_state_mean_shared": float(np.mean(same_tab_shared)) if same_tab_shared else None,
        "random_pairs_same_tabular_state_n": len(same_tab_shared),
        "random_pairs_same_tabular_state_share_identical_features":
            float(np.mean([v == 24 for v in same_tab_shared])) if same_tab_shared else None,
        "random_pairs_different_tabular_state_mean_shared": float(np.mean(diff_tab_shared)),
        "note": "design diagnostic only (no learning); identical tile features imply the same tabular state is "
                "not guaranteed, and vice versa",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature_overlap.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


# --------------------------------------------------------------------------- screening: coverage and learning curves


def _ma(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[w:] - c[:-w]) / w


def screening(model_dirs: list[Path], out: Path = Path("outputs/study3/validation")) -> None:
    plt = _plt()
    out.mkdir(parents=True, exist_ok=True)
    cov_rows, ck_rows, curve_summary = [], [], []
    curves: dict[str, list[np.ndarray]] = defaultdict(list)
    for d in model_dirs:
        for meta_path in sorted(d.glob("*.json")):
            if meta_path.name.startswith("train_log"):
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            name = meta["name"]
            cfgname = name.rpartition("_s")[0]
            row: dict[str, Any] = {"model": name, "config": cfgname, "training_seed": meta["training_seed"],
                                   "role": meta.get("role"), "runtime_seconds": meta["runtime_seconds"],
                                   "updates": meta["updates"]}
            if meta["algorithm"] == "tile_sarsa":
                c = meta["coverage"]
                row.update({"alpha_effective": meta["alpha_effective"], "alpha_per_feature": meta["alpha_per_feature"],
                            "model_hash": meta["model_hash"], "features": c["features"],
                            "features_visited": c["features_visited"],
                            "share_features_visited": c["features_visited"] / c["features"],
                            "action_feature_pairs_updated": c["action_feature_pairs_updated"],
                            "share_action_feature_pairs_updated": c["action_feature_pairs_updated"] / (15 * c["features"])})
                for g in c["groups"]:
                    row[f"G{g['group']}_share_features_visited"] = g["features_visited"] / g["features"]
                    row[f"G{g['group']}_share_action_feature_pairs"] = g["action_feature_pairs_updated"] / (15 * g["features"])
            else:
                c = meta["coverage"]
                row.update({"alpha": meta["alpha"], "tabular_states_visited": c["states_visited"],
                            "share_tabular_states_visited": c["share_states_visited"],
                            "tabular_state_action_pairs_visited": c["state_action_pairs_visited"],
                            "share_tabular_state_action_pairs": c["share_state_action_pairs_visited"]})
            cov_rows.append(row)
            curve_path = d / f"{name}_curve.csv"
            if curve_path.exists():
                with open(curve_path, encoding="utf-8") as fh:
                    rr = list(csv.DictReader(fh))
                ret = np.array([float(r["discounted_return_ref"]) for r in rr])
                td = np.array([float(r["mean_abs_td_error"]) for r in rr])
                curves[cfgname].append(ret)
                curve_summary.append({"model": name, "episodes": len(ret),
                                      "behaviour_return_first_1000": float(ret[:1000].mean()),
                                      "behaviour_return_last_1000": float(ret[-1000:].mean()),
                                      "mean_abs_td_first_1000": float(td[:1000].mean()),
                                      "mean_abs_td_last_1000": float(td[-1000:].mean()),
                                      "max_abs_weight_end": next((float(r["max_abs_weight"]) for r in reversed(rr)
                                                                  if r.get("max_abs_weight")), None)})
            ck_path = d / f"{name}_checkpoints.csv"
            if ck_path.exists():
                with open(ck_path, encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        ck_rows.append({"model": name, "config": cfgname, **r})
    write_rows(out / "training_coverage.csv", cov_rows)
    write_rows(out / "training_curve_summary.csv", curve_summary)
    write_rows(out / "greedy_checkpoints_development.csv", ck_rows)

    # learning curves: behaviour return (moving average) and greedy checkpoints on development seeds
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    order = sorted(curves, key=lambda c: (not c.startswith("sarsa_"), c))
    for c in order:
        col, lab = _style(c)
        arr = np.vstack(curves[c])
        ma = np.vstack([_ma(a, 500) for a in arr])
        x = np.arange(500, arr.shape[1] + 1)
        for m in ma:
            axes[0].plot(x, m, color=col, lw=0.8, alpha=0.35)
        axes[0].plot(x, ma.mean(0), color=col, lw=2, label=f"{lab} (n={len(arr)})")
    axes[0].set_title("Training (ε-greedy behaviour) return, normal\n500-episode moving average; thin = single runs",
                      fontsize=10, loc="left")
    axes[0].set_xlabel("training episode")
    axes[0].set_ylabel("discounted return (γ_ref = 0.97)")
    axes[0].legend(fontsize=8)
    for ax, sc in zip(axes[1:], ("normal", "drought")):
        by = defaultdict(lambda: defaultdict(list))
        for r in ck_rows:
            by[r["config"]][int(r["episodes_completed"])].append(float(r[f"{sc}_greedy_discounted_return_ref"]))
        for c in order:
            if c not in by:
                continue
            col, lab = _style(c)
            ks = sorted(by[c])
            means = [np.mean(by[c][k]) for k in ks]
            for t in range(max(len(v) for v in by[c].values())):
                ax.plot(ks, [by[c][k][t] if t < len(by[c][k]) else np.nan for k in ks], color=col, lw=0.8, alpha=0.35)
            ax.plot(ks, means, color=col, lw=2, marker="o", ms=5, label=lab)
        ax.set_title(f"Greedy checkpoints, {sc}\ndev. seeds 51000-51099; diagnostic, not used for selection",
                     fontsize=10, loc="left")
        ax.set_xlabel("training episodes completed")
        ax.set_ylabel("mean discounted return (γ_ref = 0.97)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curves.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out}/training_coverage.csv, training_curve_summary.csv, greedy_checkpoints_development.csv, "
          "fig_learning_curves.png")


# --------------------------------------------------------------------------- validation figures


def validation(d: Path = Path("outputs/study3/validation")) -> None:
    plt = _plt()
    sel = json.loads((d / "selection.json").read_text(encoding="utf-8"))
    with open(d / "paired_comparisons.csv", encoding="utf-8") as fh:
        comps = list(csv.DictReader(fh))
    with open(d / "per_run_summary.csv", encoding="utf-8") as fh:
        per_run = list(csv.DictReader(fh))
    with open(d / "policy_summary.csv", encoding="utf-8") as fh:
        summ = list(csv.DictReader(fh))
    ref = sel["reference_baseline"]

    # Figure 1: drought paired differences vs the reference baseline and vs matched tabular SARSA (95% CI)
    learned = sorted({c["config"] for c in comps if c["scenario"] == "drought"},
                     key=lambda c: (c.startswith("sarsa_"), "coarse" in c, c))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(learned) + 1.8), sharey=True)
    for ax, versus, title in ((axes[0], ref, f"vs the reference drought baseline ({ref})"),
                              (axes[1], "TAB", "vs matched tabular SARSA (seeds 31-33)")):
        for i, c in enumerate(learned):
            col, lab = _style(c)
            if versus == "TAB":
                hit = [r for r in comps if r["scenario"] == "drought" and r["config"] == c and r["versus"].startswith("sarsa_")]
            else:
                hit = [r for r in comps if r["scenario"] == "drought" and r["config"] == c and r["versus"] == versus]
            if not hit:
                continue
            h = hit[0]
            D, lo, hi = float(h["D"]), float(h["ci95_low"]), float(h["ci95_high"])
            ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
            ax.plot(D, i, "o", color=col, ms=8, mec="white", mew=2)
            ax.annotate(f"{D:+.3f}", (hi, i), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=TEXT2)
            if versus == ref:
                for r in per_run:
                    if r["scenario"] == "drought" and r["config"] == c:
                        ax.plot(float(r["mean_D_vs_best_baseline"]), i - 0.25, "|", color=col, ms=8, mew=1.5)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_title(f"Drought D {title}\nmean paired difference over 200 validation episodes, 95% CI",
                     fontsize=10, loc="left")
        ax.set_xlabel("D (discounted return, γ_ref = 0.97)")
    axes[0].set_yticks(range(len(learned)), [_style(c)[1] for c in learned])
    axes[0].invert_yaxis()
    fig.text(0.01, 0.01, "short ticks above each row: single training runs (mean D per run vs the reference baseline). "
             "Episode-level CI is conditional on the 3 trained models.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(d / "fig_drought_paired.png", dpi=150)
    plt.close(fig)

    # Figure 2: every scenario, D vs the best baseline of that scenario (no hidden regressions)
    scen = ("normal", "drought", "heatwave", "urban_demand_spike")
    fig, axes = plt.subplots(1, 4, figsize=(16, 0.5 * len(learned) + 1.8), sharey=True)
    for ax, sc in zip(axes, scen):
        bb = next((r["best_baseline"] for r in per_run if r["scenario"] == sc), "?")
        for i, c in enumerate(learned):
            col, _ = _style(c)
            hit = [r for r in comps if r["scenario"] == sc and r["config"] == c and r["versus"] == bb]
            if not hit:
                continue
            D, lo, hi = float(hit[0]["D"]), float(hit[0]["ci95_low"]), float(hit[0]["ci95_high"])
            ax.plot([lo, hi], [i, i], color=col, lw=2)
            ax.plot(D, i, "o", color=col, ms=7, mec="white", mew=1.5)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_title(f"{sc}\nD vs best baseline ({bb})", fontsize=10, loc="left")
        ax.set_xlabel("D (95% CI)")
    axes[0].set_yticks(range(len(learned)), [_style(c)[1] for c in learned])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(d / "fig_all_scenarios.png", dpi=150)
    plt.close(fig)

    # Figure 3: drought safety: avoidable essential shortfall vs return
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in summ:
        if r["scenario"] != "drought" or r["policy_or_config"] == "essential_only_counterfactual":
            continue
        c = r["policy_or_config"]
        x, y = float(r["avoidable_essential_shortfall_volume_mean"]), float(r["discounted_return_ref_mean"])
        col, lab = _style(c)
        ax.plot(x, y, "o" if col != GRAY else "s", color=col, ms=8, mec="white", mew=1.5)
        left = col == COARSE_COLOR  # keep this label clear of the nearby heuristic_rule marker
        ax.annotate(lab.replace("tile SARSA ", "tile "), (x, y), xytext=(6, -13) if left else (6, 3),
                    textcoords="offset points", fontsize=8, color=TEXT2)
    rsf = sel["reference_avoidable_shortfall"]
    ax.axvline(rsf + sel["shortfall_tolerance"], color=TEXT2, lw=1, ls="--")
    ax.annotate(f"eligibility limit: {ref} + 10", (rsf + sel["shortfall_tolerance"], ax.get_ylim()[0]),
                xytext=(4, 6), textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xlabel("mean avoidable essential shortfall per episode (units)")
    ax.set_ylabel("mean discounted return (γ_ref = 0.97)")
    ax.set_title("Drought, validation seeds 22000-22199: return vs avoidable essential shortfall\n"
                 "squares = rule-based baselines; up-left is better", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(d / "fig_drought_safety.png", dpi=150)
    plt.close(fig)
    print(f"wrote {d}/fig_drought_paired.png, fig_all_scenarios.png, fig_drought_safety.png")


# --------------------------------------------------------------------------- Gate B figures


def gate_b(d: Path = Path("outputs/study3/gate_b")) -> None:
    """Confirmatory figures from ``confirmatory_result.json`` (no new statistics are computed here)."""
    plt = _plt()
    res = json.loads((d / "confirmatory_result.json").read_text(encoding="utf-8"))
    tile, tab, ql = res["tile"], res["tabular_sarsa"], res["qlearning"]
    dr = res["scenarios"]["drought"]

    # Figure 1: drought, tile SARSA minus each comparator: ordinary 95 %, Bonferroni (baselines), crossed bootstrap
    comps = dr["comparisons"]
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(comps) + 1.9))
    for i, c in enumerate(comps):
        col = TAB_COLOR if c["versus"] == tab else (QL_COLOR if c["versus"] == ql else GRAY)
        y = i
        ax.plot([c["ci95_low"], c["ci95_high"]], [y, y], color=col, lw=3, solid_capstyle="round")
        if "adj_low" in c:
            ax.plot([c["adj_low"], c["adj_high"]], [y + 0.18, y + 0.18], color=col, lw=1.2, ls="--")
        blo, bhi = (c["boot_adj_low"], c["boot_adj_high"]) if "boot_adj_low" in c else (c["boot_ci95_low"], c["boot_ci95_high"])
        ax.plot([blo, bhi], [y - 0.18, y - 0.18], color=col, lw=1.2, ls=":")
        ax.plot(c["D"], y, "o", color=col, ms=8, mec="white", mew=2)
        for x in c["seed_level"]["per_run_D"]:
            ax.plot(x, y - 0.36, "|", color=col, ms=6, mew=1.2, alpha=0.8)
        ax.annotate(f"{c['D']:+.3f}", (max(c["ci95_high"], c.get("adj_high", -9), bhi), y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT2)
    labels = [("tabular SARSA (primary)" if c["versus"] == tab else
               "tabular Q-Learning (descriptive)" if c["versus"] == ql else c["versus"]) for c in comps]
    ax.set_yticks(range(len(comps)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_xlabel("D = tile SARSA − comparator, drought (discounted return, γ_ref = 0.97)")
    ax.set_title("Gate B confirmatory test, drought, seeds 61000-61999 (1,000 episodes × 10 runs per agent)\n"
                 "thick: episode-level 95% CI · dashed (below): Bonferroni z=2.638, baselines only\n"
                 "dotted (above): crossed bootstrap (Bonferroni-adjusted for baselines) · ticks: single training runs", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(d / "fig_gate_b_drought.png", dpi=150)
    plt.close(fig)

    # Figure 2: all scenarios, tile minus tabular SARSA / Q-Learning / best baseline on test (descriptive outside drought)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
    for ax, sc in zip(axes, SCEN4):
        v = res["scenarios"][sc]
        targets = [(tab, "vs tabular SARSA", TAB_COLOR), (ql, "vs tabular Q-Learning", QL_COLOR),
                   (v["best_baseline_on_test"], f"vs best baseline ({v['best_baseline_on_test']})", GRAY)]
        for i, (name, lab, col) in enumerate(targets):
            c = next(x for x in v["comparisons"] if x["versus"] == name)
            ax.plot([c["ci95_low"], c["ci95_high"]], [i, i], color=col, lw=3)
            ax.plot([c["boot_ci95_low"], c["boot_ci95_high"]], [i - 0.2, i - 0.2], color=col, lw=1.2, ls=":")
            ax.plot(c["D"], i, "o", color=col, ms=7, mec="white", mew=1.5)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_title(sc + ("  (primary scenario)" if sc == "drought" else "  (descriptive)"), fontsize=10, loc="left")
        ax.set_xlabel("D, tile SARSA − comparator")
    axes[0].set_yticks(range(3), ["vs tabular SARSA", "vs tabular Q-Learning", "vs best baseline on test"])
    axes[0].invert_yaxis()
    fig.text(0.01, 0.01, "thick: episode-level 95% CI; dotted: crossed bootstrap 95% CI (episodes × training seeds)",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(d / "fig_gate_b_all_scenarios.png", dpi=150)
    plt.close(fig)

    # Figure 3: drought safety trade-off (avoidable shortfall vs return)
    sf = res["safety"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, y in dr["means"].items():
        x = sf["avoidable_mean"][c]
        col, lab = _style(c)
        ax.plot(x, y, "o" if col != GRAY else "s", color=col, ms=8, mec="white", mew=1.5)
        below = c == "heuristic_rule"  # cosmetic (post-freeze): keep clear of the nearby myopic_greedy label
        ax.annotate(lab, (x, y), xytext=(6, -13) if below else (6, 3), textcoords="offset points", fontsize=8,
                    color=TEXT2)
    lim = sf["avoidable_mean"]["heuristic_rule"] + sf["tolerance"]
    ax.axvline(lim, color=TEXT2, lw=1, ls="--")
    ax.annotate("screen limit: heuristic_rule + 10", (lim, ax.get_ylim()[0]), xytext=(4, 6),
                textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xlabel("mean avoidable essential shortfall per episode (units)")
    ax.set_ylabel("mean discounted return (γ_ref = 0.97)")
    ax.set_title("Drought, test seeds 61000-61999: return vs avoidable essential shortfall\n"
                 "squares = rule-based baselines; up-left is better", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(d / "fig_gate_b_drought_safety.png", dpi=150)
    plt.close(fig)
    print(f"wrote {d}/fig_gate_b_drought.png, fig_gate_b_all_scenarios.png, fig_gate_b_drought_safety.png")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sub.add_parser("overlap")
    sc = sub.add_parser("screening")
    sc.add_argument("--models", nargs="+", type=Path, required=True)
    sc.add_argument("--out", type=Path, default=Path("outputs/study3/validation"))
    gb = sub.add_parser("gate-b")
    gb.add_argument("--dir", type=Path, default=Path("outputs/study3/gate_b"))
    va = sub.add_parser("validation")
    va.add_argument("--dir", type=Path, default=Path("outputs/study3/validation"))
    args = ap.parse_args(argv)
    if args.cmd == "smoke":
        smoke()
    elif args.cmd == "overlap":
        overlap()
    elif args.cmd == "gate-b":
        gate_b(args.dir)
    elif args.cmd == "screening":
        screening(args.models, args.out)
    else:
        validation(args.dir)


if __name__ == "__main__":
    main()
