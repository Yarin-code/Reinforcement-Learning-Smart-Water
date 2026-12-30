"""Phase 6A: academic figures from the saved results only.

Reads the existing outputs of Phases 4B, 4C and 5 and writes figures, the data behind each figure and a
manifest. It trains nothing, simulates nothing and evaluates nothing: it imports no environment, agent,
training or evaluation module of this package (``tests/test_visualize.py`` checks this).

    python -m smartwater.visualize --out outputs/phase6

Writes ``<out>/figures/<id>.png`` (300 DPI) and ``<id>.svg``, ``<out>/figure_data/<id>*.csv`` (full
precision) and ``<out>/visualisation_manifest.json``. Refuses to write into or above the outputs of
earlier phases, and refuses to overwrite an earlier visualisation run.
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
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROTECTED_PHASES = ("phase4a", "phase4b", "phase4c", "phase5")
COMMAND = "python -m smartwater.visualize --out outputs/phase6"

# ----------------------------------------------------------------------------- frozen facts (checked against the files)

SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
SCENARIO_TITLE = {"normal": "Normal", "drought": "Drought", "heatwave": "Heatwave (extreme stress test)",
                  "urban_demand_spike": "Urban demand spike"}
ALGORITHMS = ("qlearning", "sarsa")
BASELINES = ("balanced_full", "balanced_conservative", "urban_full", "random_policy", "heuristic_rule", "myopic_greedy")
POLICIES = ALGORITHMS + BASELINES
PRIMARY = "discounted_return_ref"
GAMMA_REF = 0.97
FINAL_CONFIG = {"qlearning": (0.01, 0.90), "sarsa": (0.01, 0.97)}
TRAINING_SEEDS = (11, 12, 13, 14, 15)
TUNING_SEEDS = (11, 12, 13)
NEW_SEEDS = (14, 15)
N_STATES, N_ACTIONS = 2592, 15
DAYS = 30
TRAINING_EPISODES = 8000
EPSILON_DECAY_EPISODES = 6400
EPSILON_END = 0.05
WINDOW = 200
TEST_SEEDS = (30000, 30199)
VALIDATION_SEEDS = (20000, 20099)
N_TEST_SEEDS = 200

# F09 example episode: fixed before looking at any trace (protocol §6, F09)
EXAMPLE_SEED = 30000
EXAMPLE_TRAINING_SEED = 11
EXAMPLE_SCENARIOS = ("normal", "drought")
TIMELINE_BASELINE = "balanced_full"  # the SPEC §12.1 reference baseline

# ----------------------------------------------------------------------------- sources (repository-relative)

P5 = "outputs/phase5"
ALG_SUM = f"{P5}/algorithm_summary.csv"
BAS_SUM = f"{P5}/baselines_summary.csv"
PAIRED = f"{P5}/paired_comparisons.csv"
PAIRED_SEEDS = f"{P5}/paired_seed_differences.csv.gz"
GROUPS = f"{P5}/training_seed_groups.csv"
SAFETY = f"{P5}/safety_diagnostics.csv"
COVERAGE = f"{P5}/coverage.csv"
HYPOTHESES = f"{P5}/hypothesis_tests.csv"
PER_RUN = f"{P5}/per_run_summary.csv"
FROZEN = f"{P5}/frozen_models.json"
EPISODES = f"{P5}/eval/episodes.csv"
DAILY = P5 + "/eval/daily_{}.csv.gz"
P4B_TUNING = "outputs/phase4b/tuning_summary.csv"
P4B_SELECTION = "outputs/phase4b/selection.json"
P4C_REFINEMENT = "outputs/phase4c/refinement_summary.csv"
P4C_RANKING = "outputs/phase4c/ranking_all_configurations.csv"
P4C_SELECTION = "outputs/phase4c/selection.json"
SPEC = "docs/SPEC.md"
MDP = "docs/MDP.md"
DEFAULT_CONFIG = "configs/default.json"
SCENARIO_CONFIG = "configs/scenarios.json"

# ----------------------------------------------------------------------------- visual standard (protocol §8)

INK, INK_2, GRID, SURFACE = "#0f172a", "#475569", "#e2e8f0", "#ffffff"
COLOR = {"qlearning": "#0D9488", "sarsa": "#6366F1", "baseline": "#94A3B8", "water": "#0284C7",
         "agriculture": "#16A34A", "warning": "#DC2626"}
BASELINE_EDGE = "#475569"  # darker outline: the neutral baseline grey alone is below 3:1 contrast on white
MARKER = {"qlearning": "o", "sarsa": "D", "balanced_full": "s", "balanced_conservative": "^", "urban_full": "v",
          "random_policy": "X", "heuristic_rule": "P", "myopic_greedy": "*"}
NAME = {"qlearning": "Q-Learning", "sarsa": "SARSA"}
MYOPIC_NOTE = "† myopic_greedy chooses each action with the one-step simulation model."


class InputError(ValueError):
    """A required input file, column or value is missing or invalid."""


def plabel(p: str, five: bool = True) -> str:
    if p in ALGORITHMS:
        return f"{NAME[p]} (5 models)" if five else NAME[p]
    return p + ("†" if p == "myopic_greedy" else "")


def pcolor(p: str) -> str:
    return COLOR[p] if p in ALGORITHMS else COLOR["baseline"]


def pedge(p: str) -> str:
    return COLOR[p] if p in ALGORITHMS else BASELINE_EDGE


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "svg.hashsalt": "smartwater-phase6a", "svg.fonttype": "path", "savefig.dpi": 300,
    })


# ----------------------------------------------------------------------------- reading and validation


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(path: Path) -> str:
    """SHA-256 after CRLF -> LF, as Phase 5 recorded the source files."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def num(row: dict[str, str], key: str, where: str = "") -> float:
    """A required finite number; raises InputError for a missing, NA or non-finite value."""
    value = row.get(key)
    if value in (None, "", "NA"):
        raise InputError(f"{where}: required value '{key}' is missing")
    try:
        x = float(value)
    except ValueError as exc:
        raise InputError(f"{where}: '{key}' = {value!r} is not a number") from exc
    if not math.isfinite(x):
        raise InputError(f"{where}: '{key}' = {value!r} is not finite")
    return x


class Results:
    """Read-only access to the saved results, with column checks and SHA-256 of every file read."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self._tables: dict[str, list[dict[str, str]]] = {}
        self._fields: dict[str, list[str]] = {}
        self._json: dict[str, Any] = {}
        self._sha: dict[str, str] = {}

    def path(self, rel: str) -> Path:
        return self.root / rel

    def sha(self, rel: str) -> str:
        if rel not in self._sha:
            path = self.path(rel)
            if not path.is_file():
                raise InputError(f"missing input file: {rel}")
            self._sha[rel] = sha256_file(path)
        return self._sha[rel]

    def table(self, rel: str, required: Sequence[str] = ()) -> list[dict[str, str]]:
        if rel not in self._tables:
            path = self.path(rel)
            if not path.is_file():
                raise InputError(f"missing input file: {rel}")
            opener = gzip.open if rel.endswith(".gz") else open
            with opener(path, "rt", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                rows = list(reader)
                fields = reader.fieldnames or []
            if not rows:
                raise InputError(f"{rel}: no rows")
            self._tables[rel] = rows
            self._fields[rel] = list(fields)
        missing = [c for c in required if c not in self._fields[rel]]
        if missing:
            raise InputError(f"{rel}: missing columns {missing}")
        return self._tables[rel]

    def json(self, rel: str) -> Any:
        if rel not in self._json:
            path = self.path(rel)
            if not path.is_file():
                raise InputError(f"missing input file: {rel}")
            self._json[rel] = json.loads(path.read_text(encoding="utf-8"))
        return self._json[rel]


def pick(rows: Iterable[dict[str, str]], where: str, **match: str) -> dict[str, str]:
    found = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    if len(found) != 1:
        raise InputError(f"{where}: expected exactly one row for {match}, found {len(found)}")
    return found[0]


SUMMARY_COLUMNS = ("algorithm", "scenario", "metric", "n_training", "n_env", "mean", "se_env", "ci95_low_env",
                   "ci95_high_env", "sd_training") + tuple(f"R_seed{t}" for t in TRAINING_SEEDS)
BASELINE_COLUMNS = ("scenario", "policy", "metric", "n_episodes", "n_valid", "mean", "se", "ci95_low", "ci95_high")
PAIRED_COLUMNS = ("comparison", "left", "right", "scenario", "metric", "n_pairs", "D", "SE", "ci95_low", "ci95_high",
                  "share_positive", "share_negative", "sd_training_D", "bonferroni_low", "bonferroni_high") + \
    tuple(f"D_seed{t}" for t in TRAINING_SEEDS)


def summary(res: Results, policy: str, scenario: str, metric: str) -> dict[str, Any]:
    """Mean, SE and 95 % CI of one policy: RL = five-model mean per seed (M_s); baselines over 200 episodes."""
    if policy in ALGORITHMS:
        r = pick(res.table(ALG_SUM, SUMMARY_COLUMNS), ALG_SUM, algorithm=policy, scenario=scenario, metric=metric)
        w = f"{ALG_SUM} {policy}/{scenario}/{metric}"
        if int(r["n_training"]) != 5 or int(r["n_env"]) != N_TEST_SEEDS:
            raise InputError(f"{w}: expected 5 models x {N_TEST_SEEDS} seeds")
        out = {"mean": num(r, "mean", w), "se": num(r, "se_env", w), "ci95_low": num(r, "ci95_low_env", w),
               "ci95_high": num(r, "ci95_high_env", w), "n": N_TEST_SEEDS, "sd_training": num(r, "sd_training", w),
               "R": {t: num(r, f"R_seed{t}", w) for t in TRAINING_SEEDS}}
    else:
        r = pick(res.table(BAS_SUM, BASELINE_COLUMNS), BAS_SUM, policy=policy, scenario=scenario, metric=metric)
        w = f"{BAS_SUM} {policy}/{scenario}/{metric}"
        if int(r["n_episodes"]) != N_TEST_SEEDS or int(r["n_valid"]) != N_TEST_SEEDS:
            raise InputError(f"{w}: expected {N_TEST_SEEDS} valid episodes")
        out = {"mean": num(r, "mean", w), "se": num(r, "se", w), "ci95_low": num(r, "ci95_low", w),
               "ci95_high": num(r, "ci95_high", w), "n": N_TEST_SEEDS, "sd_training": None, "R": None}
    if not out["ci95_low"] <= out["mean"] <= out["ci95_high"]:
        raise InputError(f"{w}: mean outside its CI")
    return out


def paired(res: Results, left: str, right: str, scenario: str, metric: str = PRIMARY) -> dict[str, str]:
    return pick(res.table(PAIRED, PAIRED_COLUMNS), PAIRED, left=left, right=right, scenario=scenario, metric=metric)


def frozen_models(res: Results) -> list[dict[str, Any]]:
    models = res.json(FROZEN)["models"]
    return sorted(models, key=lambda m: (ALGORITHMS.index(m["algorithm"]), int(m["training_seed"])))


def validate_inputs(res: Results) -> dict[str, Any]:
    """Stop (InputError) unless the saved results hold exactly what the figures need."""
    frozen = res.json(FROZEN)
    for a, (alpha, gamma) in FINAL_CONFIG.items():
        if frozen["configurations"][a] != {"alpha": alpha, "gamma": gamma}:
            raise InputError(f"{FROZEN}: configuration of {a} is {frozen['configurations'][a]}, expected α {alpha}, γ {gamma}")
    models = frozen_models(res)
    seeds = {a: sorted(int(m["training_seed"]) for m in models if m["algorithm"] == a) for a in ALGORITHMS}
    if len(models) != 10 or any(seeds[a] != list(TRAINING_SEEDS) for a in ALGORITHMS):
        raise InputError(f"{FROZEN}: expected ten models, training seeds 11-15 per algorithm, got {seeds}")
    for m in models:
        if (float(m["alpha"]), float(m["gamma"])) != FINAL_CONFIG[m["algorithm"]]:
            raise InputError(f"{FROZEN}: {m['run_id']} has α {m['alpha']}, γ {m['gamma']}")
        expected_phase = "4C" if int(m["training_seed"]) in TUNING_SEEDS else "5"
        if m["model_phase"] != expected_phase:
            raise InputError(f"{FROZEN}: {m['run_id']} has phase {m['model_phase']}, expected {expected_phase}")
    ev = frozen["evaluation"]
    if ev["reference_gamma"] != GAMMA_REF or ev["primary_metric"] != PRIMARY:
        raise InputError(f"{FROZEN}: reference γ {ev['reference_gamma']} / metric {ev['primary_metric']}")
    if ev["seeds"] != list(TEST_SEEDS) or ev["n_seeds"] != N_TEST_SEEDS or tuple(ev["scenarios"]) != SCENARIOS:
        raise InputError(f"{FROZEN}: evaluation seeds or scenarios differ from the protocol")
    if set(ev["baselines"]) != set(BASELINES):
        raise InputError(f"{FROZEN}: baselines {ev['baselines']}")
    selection = res.json(P4C_SELECTION)["algorithms"]
    for a, (alpha, gamma) in FINAL_CONFIG.items():
        s = selection[a]["selected"]
        if (float(s["alpha"]), float(s["gamma"])) != (alpha, gamma):
            raise InputError(f"{P4C_SELECTION}: selected {a} α {s['alpha']}, γ {s['gamma']}")
    for sc in SCENARIOS:  # all four scenarios x eight policies, primary metric and the H2 metrics
        for p in POLICIES:
            for metric in (PRIMARY, "undiscounted_return", "mean_daily_stress", "avoidable_essential_shortfall_volume",
                           "essential_shortfall_volume", "final_mean_health", "optional_urban_shortfall_volume"):
                summary(res, p, sc, metric)
    family = [r for r in res.table(PAIRED, PAIRED_COLUMNS)
              if r["comparison"] == "algorithm_vs_baseline" and r["metric"] == PRIMARY]
    if len(family) != 48 or {(r["left"], r["right"], r["scenario"]) for r in family} != \
            {(a, b, sc) for a in ALGORITHMS for b in BASELINES for sc in SCENARIOS}:
        raise InputError(f"{PAIRED}: expected the 48 primary comparisons")
    for r in family:
        w = f"{PAIRED} {r['left']}/{r['right']}/{r['scenario']}"
        if int(r["n_pairs"]) != N_TEST_SEEDS:
            raise InputError(f"{w}: n_pairs {r['n_pairs']}")
        for k in ("D", "SE", "ci95_low", "ci95_high", "bonferroni_low", "bonferroni_high", "sd_training_D"):
            num(r, k, w)
    return {"final_configurations": {a: {"alpha": FINAL_CONFIG[a][0], "gamma": FINAL_CONFIG[a][1]} for a in ALGORITHMS},
            "models": [m["run_id"] for m in models], "reference_gamma": GAMMA_REF, "primary_metric": PRIMARY,
            "test_seeds": list(TEST_SEEDS), "scenarios": list(SCENARIOS), "policies": list(POLICIES),
            "primary_comparisons": len(family)}


# ----------------------------------------------------------------------------- figure bookkeeping


@dataclass
class FigureResult:
    fid: str
    title: str
    description: str
    fig: Any
    sources: list[str]
    metrics: list[str]
    scenarios: list[str]
    policies: list[str]
    filters: str
    aggregation: str
    interval: str
    data_split: str  # "test (Phase 5)", "validation (Phases 4B/4C)", "training", "specification"
    episode_rule: str | None = None
    tables: dict[str, tuple[list[str], list[list[Any]]]] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)


def _fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        return "NA" if math.isnan(float(value)) else repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"{path.name}: row length {len(row)} != header length {len(header)}")
            w.writerow([_fmt(v) for v in row])


def _title(fig: Any, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)


def _note(fig: Any, lines: Sequence[str], width: int | None = None) -> None:
    """Notes below the figure (kept by bbox_inches='tight'); line length follows the figure width."""
    width = width or int(fig.get_figwidth() * 16)
    wrapped = "\n".join(textwrap.fill(line, width=width) for line in lines)
    fig._sw_note = fig.text(0.01, -0.01, wrapped, ha="left", va="top", fontsize=8, color=INK_2, linespacing=1.35)


def _legend(fig: Any, handles: Sequence[Any], ncols: int) -> None:
    """Figure legend centred below the panels (outside the layout, so it never overlaps titles)."""
    fig._sw_legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncols=ncols,
                                frameon=False, fontsize=9)


def _finalize(fig: Any) -> None:
    """After layout: move the notes below the legend."""
    legend, note = getattr(fig, "_sw_legend", None), getattr(fig, "_sw_note", None)
    if legend is not None and note is not None:
        fig.canvas.draw()
        box = legend.get_window_extent().transformed(fig.transFigure.inverted())
        note.set_y(box.y0 - 0.012)


def _policy_handle(p: str, five: bool = True, **kw: Any) -> Line2D:
    return Line2D([], [], marker=MARKER[p], color=pcolor(p), markeredgecolor=pedge(p), linestyle="none",
                  markersize=7 if p != "myopic_greedy" else 9, label=plabel(p, five), **kw)


def _ylabels_bold(ax: Any, policies: Sequence[str]) -> None:
    for tick, p in zip(ax.get_yticklabels(), policies):
        if p in ALGORITHMS:
            tick.set_fontweight("bold")
            tick.set_color(COLOR[p])
        else:
            tick.set_color(INK)


# ----------------------------------------------------------------------------- F01 final performance


def fig_f01(res: Results) -> FigureResult:
    rows = []
    for sc in SCENARIOS:
        for p in POLICIES:
            s = summary(res, p, sc, PRIMARY)
            rows.append([sc, p, "rl" if p in ALGORITHMS else "baseline", s["mean"], s["se"], s["ci95_low"],
                         s["ci95_high"], s["n"], s["sd_training"]])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), layout="constrained")
    for ax, sc in zip(axes.flat, SCENARIOS):
        rs = sorted((r for r in rows if r[0] == sc), key=lambda r: r[3])
        for y, r in enumerate(rs):
            p, mean, lo, hi = r[1], r[3], r[5], r[6]
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt=MARKER[p], color=pcolor(p), mec=pedge(p),
                        ecolor=pcolor(p) if p in ALGORITHMS else BASELINE_EDGE, elinewidth=1.6, capsize=3,
                        ms=7 if p != "myopic_greedy" else 10, zorder=3)
        ax.set_yticks(range(len(rs)), [plabel(r[1]) for r in rs])
        _ylabels_bold(ax, [r[1] for r in rs])
        ax.set_title(SCENARIO_TITLE[sc], loc="left", fontweight="bold")
        ax.set_xlabel("Mean discounted return (γ_ref = 0.97)   higher is better →")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(rs) - 0.4)
    _title(fig, "F01 · Final performance on the test seeds 30000–30199 (Phase 5), by scenario")
    _note(fig, [
        "Points: mean over the 200 test seeds; for Q-Learning and SARSA the mean of the five trained models per seed (M_s). "
        "Whiskers: 95 % confidence interval over seeds (mean ± 1.96 SE, normal approximation), as stored in "
        "algorithm_summary.csv and baselines_summary.csv. RL intervals are conditional on the five trained models and do "
        "not include training variance (see F07).",
        "Policies are ordered by mean within each panel; the x-axis scale differs between panels. Level intervals overlap "
        "because returns vary strongly between seeds; differences are assessed with paired comparisons (F04). The "
        "essential-only counterfactual is a diagnostic and is not ranked. " + MYOPIC_NOTE,
    ])
    return FigureResult(
        "F01_final_performance", "Final performance comparison (test seeds)",
        "Mean discounted return (γ_ref 0.97) with 95 % CIs of both algorithms and the six baselines in all four scenarios.",
        fig, [ALG_SUM, BAS_SUM], [PRIMARY], list(SCENARIOS), list(POLICIES),
        "metric = discounted_return_ref; Phase 5 test seeds 30000-30199; counterfactual excluded",
        "RL: mean over seeds of M_s (five-model mean per seed); baselines: mean over 200 episodes (stored values)",
        "95 % CI over 200 seeds, mean ± 1.96 SE (stored); RL conditional on the five models", "test (Phase 5)",
        tables={"F01_final_performance.csv": (["scenario", "policy", "kind", "mean", "se", "ci95_low", "ci95_high",
                                                "n_seeds", "sd_training"], rows)})


# ----------------------------------------------------------------------------- F02 learning curves


def trailing_mean(values: Sequence[float], window: int) -> np.ndarray:
    """Element k is the mean of values[k : k + window] (full windows only; plotted at episode k + window)."""
    a = np.asarray(values, dtype=float)
    if len(a) < window:
        raise InputError(f"need at least {window} values, got {len(a)}")
    c = np.concatenate(([0.0], np.cumsum(a)))
    return (c[window:] - c[:-window]) / window


def training_curves(res: Results) -> list[dict[str, Any]]:
    runs = []
    for m in frozen_models(res):
        rel = m["model_npz"].replace(".npz", "_curve.csv")
        rows = res.table(rel, ("episode", "scenario", "env_seed", "epsilon", "undiscounted_return",
                               "discounted_return_ref"))
        t = int(m["training_seed"])
        if len(rows) != TRAINING_EPISODES:
            raise InputError(f"{rel}: {len(rows)} episodes, expected {TRAINING_EPISODES}")
        for i, r in enumerate(rows):
            if int(r["episode"]) != i or r["scenario"] != "normal" or int(r["env_seed"]) != 1_000_000 * t + i:
                raise InputError(f"{rel}: episode {i} out of order or not a normal training episode of seed {t}")
        eps = [num(r, "epsilon", rel) for r in rows]
        first_end = next(i for i, e in enumerate(eps) if e <= EPSILON_END + 1e-12)
        runs.append({"run_id": m["run_id"], "algorithm": m["algorithm"], "seed": t, "phase": m["model_phase"],
                     "rel": rel, "rows": rows, "epsilon_end_index": first_end, "epsilon_start": eps[0]})
    return runs


def fig_f02(res: Results, metric: str, suffix: str) -> FigureResult:
    runs = training_curves(res)
    bad = [r["run_id"] for r in runs if r["epsilon_end_index"] != EPSILON_DECAY_EPISODES]
    if bad:
        raise InputError(f"ε does not reach {EPSILON_END} after {EPSILON_DECAY_EPISODES} episodes in {bad}")
    ylab = {"discounted_return_ref": "Discounted return per episode (γ_ref = 0.97)",
            "undiscounted_return": "Undiscounted 30-day return per episode"}[metric]
    x = np.arange(WINDOW, TRAINING_EPISODES + 1)
    fig = plt.figure(figsize=(11.5, 4.6), layout="constrained")
    gs = fig.add_gridspec(1, 4, width_ratios=[5, 1.05, 5, 1.05])
    curve_rows: list[list[Any]] = [[int(e)] for e in x]
    curve_header = ["episode_window_end"]
    greedy_rows = []
    first = None
    for k, a in enumerate(ALGORITHMS):
        axc = fig.add_subplot(gs[0, 2 * k], sharey=first)
        first = first or axc
        axg = fig.add_subplot(gs[0, 2 * k + 1], sharey=first)
        smoothed = []
        for run in (r for r in runs if r["algorithm"] == a):
            ma = trailing_mean([num(row, metric, run["rel"]) for row in run["rows"]], WINDOW)
            smoothed.append(ma)
            new = run["seed"] in NEW_SEEDS
            axc.plot(x, ma, color=COLOR[a], lw=0.6, alpha=0.45 if new else 0.35, ls=(0, (4, 2)) if new else "-")
            curve_header.append(f"{a}_seed{run['seed']}")
            for row, v in zip(curve_rows, ma):
                row.append(float(v))
        mean = np.mean(np.vstack(smoothed), axis=0)
        curve_header.append(f"{a}_mean_of_5")
        for row, v in zip(curve_rows, mean):
            row.append(float(v))
        axc.plot(x, mean, color=COLOR[a], lw=2.4)
        axc.axvline(EPSILON_DECAY_EPISODES, color=INK_2, lw=0.9, ls=":")
        axc.annotate("ε = 0.05 from here", (EPSILON_DECAY_EPISODES, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(3, -2), textcoords="offset points", ha="left", va="top", fontsize=7.5, color=INK_2)
        axc.set_title(f"{NAME[a]}: training (ε-greedy), α {FINAL_CONFIG[a][0]:g}, γ {FINAL_CONFIG[a][1]:.2f}",
                      loc="left", fontweight="bold", color=COLOR[a], fontsize=9.5)
        axc.set_xlabel(f"Training episode (end of the {WINDOW}-episode window)")
        axc.set_xlim(0, TRAINING_EPISODES + 100)
        axc.set_xticks(range(0, TRAINING_EPISODES + 1, 2000))
        if k == 0:
            axc.set_ylabel(ylab)
        else:
            plt.setp(axc.get_yticklabels(), visible=False)
        # greedy evaluation of each final model (Phase 5 test seeds, normal): a different policy and different seeds
        alg = summary(res, a, "normal", metric)
        for j, t in enumerate(TRAINING_SEEDS):
            r = pick(res.table(PER_RUN), PER_RUN, algorithm=a, training_seed=str(t), scenario="normal", metric=metric)
            v = num(r, "mean", PER_RUN)
            if abs(v - alg["R"][t]) > 1e-9 * max(1.0, abs(v)):
                raise InputError(f"{PER_RUN} and {ALG_SUM} disagree for {a} seed {t}")
            new = t in NEW_SEEDS
            axg.scatter((j - 2) * 0.13, v, marker="^" if new else "o", s=30, color="white" if new else COLOR[a],
                        edgecolor=COLOR[a], linewidth=1.1, zorder=3)
            greedy_rows.append([a, t, "4C" if not new else "5", v])
        axg.hlines(alg["mean"], -0.42, 0.42, color=COLOR[a], lw=2.4)
        greedy_rows.append([a, "mean_of_5", "", alg["mean"]])
        axg.set_xlim(-0.6, 0.6)
        axg.set_xticks([])
        axg.grid(axis="x", visible=False)
        axg.set_title("Greedy eval.\n(test, normal)", fontsize=8, color=INK_2)
        plt.setp(axg.get_yticklabels(), visible=False)
    handles = [Line2D([], [], color=INK_2, lw=0.8, label="single run, seeds 11–13 (Phase 4C)"),
               Line2D([], [], color=INK_2, lw=0.8, ls=(0, (4, 2)), label="single run, seeds 14–15 (Phase 5)"),
               Line2D([], [], color=INK_2, lw=2.4, label="mean of the five runs"),
               Line2D([], [], marker="o", color=INK_2, ls="none", label="final greedy model, seeds 11–13"),
               Line2D([], [], marker="^", color=INK_2, mfc="white", ls="none", label="final greedy model, seeds 14–15")]
    _legend(fig, handles, 5)
    _title(fig, f"F02{suffix} · Learning curves of the final configurations, five training runs per algorithm")
    _note(fig, [
        f"Training curves: trailing mean of {WINDOW} consecutive training episodes, plotted at the last episode of each "
        f"window (episodes {WINDOW}–{TRAINING_EPISODES:,}; the first {WINDOW - 1} incomplete windows are not drawn). The "
        "thick line is the mean of the five smoothed runs. Training returns come from the ε-greedy behaviour policy "
        "(ε 0.50 → 0.05 linearly over 6,400 episodes, then 0.05) on the training environment seeds 1,000,000·t + i "
        "in the normal scenario, from the saved *_curve.csv files. Run t of both algorithms uses the same environment "
        "seeds, so the two panels share the weather-driven fluctuations.",
        "Narrow panels: greedy evaluation (ε = 0) of each final model, mean over the 200 test seeds in normal "
        "(per_run_summary.csv; no interval drawn). It is a different policy on different seeds, shown separately. A "
        "greedy evaluation curve during training was not recorded for these models (only Phase 4A has one, for other "
        "hyperparameters). Levels are not directly comparable: the seeds differ, and a mean over 200 episodes has an "
        "SE of about 0.6 here. Both algorithms are measured with the same metric; Q-Learning learns with γ = 0.90.",
    ])
    return FigureResult(
        f"F02{suffix}_learning_curves_{'discounted' if metric == PRIMARY else 'undiscounted'}",
        f"Learning curves ({'discounted, γ_ref 0.97' if metric == PRIMARY else 'undiscounted'})",
        "Training return of the ten final models (five per algorithm), 200-episode trailing mean, with the greedy "
        "evaluation of each final model shown separately.",
        fig, [r["rel"] for r in runs] + [PER_RUN, ALG_SUM, FROZEN], [metric, "epsilon"], ["normal"],
        list(ALGORITHMS), "training episodes 0-7999 of each final model (normal); greedy points: test seeds, normal",
        f"trailing mean over {WINDOW} episodes, full windows only; mean across the five runs",
        "none drawn (individual runs shown)", "training (curves); test (greedy points)",
        tables={f"F02{suffix}_training_curves.csv": (curve_header, curve_rows),
                f"F02{suffix}_greedy_evaluation.csv": (["algorithm", "training_seed", "model_phase", "mean_test_normal"],
                                                        greedy_rows)},
        checks={"epsilon_reaches_0.05_at_episode_index": {r["run_id"]: r["epsilon_end_index"] for r in runs},
                "episodes_per_run": TRAINING_EPISODES})


# ----------------------------------------------------------------------------- F03 tuning (validation only)


def _luminance(rgba: Sequence[float]) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def fig_f03a(res: Results) -> FigureResult:
    cols = ("config_id", "algorithm", "alpha", "gamma", "runs_ok", "score", "score_se", "sd_between_run_means",
            "gate_rejected", "eligible", "selected")
    rows = res.table(P4B_TUNING, cols)
    sel = res.json(P4B_SELECTION)
    alphas = sorted({float(r["alpha"]) for r in rows})
    gammas = sorted({float(r["gamma"]) for r in rows})
    if len(rows) != 18 or len(alphas) != 3 or len(gammas) != 3:
        raise InputError(f"{P4B_TUNING}: expected a 3 x 3 grid per algorithm")
    scores = [num(r, "score", P4B_TUNING) for r in rows]
    norm = Normalize(vmin=min(scores), vmax=max(scores))
    cmap = plt.get_cmap("Blues")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), layout="constrained")
    data = []
    for ax, a in zip(axes, ALGORITHMS):
        chosen = sel["algorithms"][a]["selected"]["config_id"]
        grid = np.full((3, 3), np.nan)
        for r in (r for r in rows if r["algorithm"] == a):
            i, j = alphas.index(float(r["alpha"])), gammas.index(float(r["gamma"]))
            score, sd = num(r, "score", P4B_TUNING), num(r, "sd_between_run_means", P4B_TUNING)
            grid[i, j] = score
            is_sel = r["selected"] == "True"
            if is_sel != (r["config_id"] == chosen):
                raise InputError(f"{P4B_TUNING} and {P4B_SELECTION} disagree on the selection of {a}")
            rgba = cmap(norm(score))
            ink = "white" if _luminance(rgba) < 0.35 else INK
            ax.text(j, i, f"{score:.3f}".replace("-", "−") + f"\nSD {sd:.3f}" + ("\n4B selection" if is_sel else ""),
                    ha="center",
                    va="center", fontsize=8.5, color=ink, fontweight="bold" if is_sel else "normal")
            if is_sel:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=2.6, edgecolor=INK, zorder=4))
            data.append([a, float(r["alpha"]), float(r["gamma"]), score, num(r, "score_se", P4B_TUNING), sd,
                         int(r["runs_ok"]), r["gate_rejected"] == "True", r["eligible"] == "True", is_sel])
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(3), [f"γ = {g:.2f}" for g in gammas])
        ax.set_yticks(range(3), [f"α = {al:g}" for al in alphas])
        ax.grid(False)
        ax.set_title(NAME[a], loc="left", fontweight="bold", color=COLOR[a])
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.9)
    cb.set_label("Validation score: mean discounted return (γ_ref 0.97)\nhigher is better (darker)")
    rejected = [d for d in data if d[7]]
    _title(fig, "F03a · Phase 4B hyperparameter grid, validation seeds 20000–20099 (normal), shared colour scale")
    _note(fig, [
        "Cell: selection score = mean discounted return over 3 training runs (seeds 11–13) × 100 validation seeds in "
        "normal, and the SD between the three run means. The framed cell is the Phase 4B selection (SPEC §12.1). "
        + ("All 18 configurations passed the drought safety gate." if not rejected else
           f"{len(rejected)} configuration(s) were rejected by the safety gate.") +
        " These are validation results used for tuning, not test results; Phase 4C later refined α (F03b).",
    ])
    return FigureResult(
        "F03a_tuning_phase4b_heatmaps", "Phase 4B tuning grid (validation)",
        "3×3 heatmaps (α × γ) of the validation score per algorithm with a shared colour scale; 4B selection framed.",
        fig, [P4B_TUNING, P4B_SELECTION], ["score (mean discounted_return_ref, validation, normal)"], ["normal"],
        list(ALGORITHMS), "all 18 Phase 4B configurations; validation seeds 20000-20099",
        "stored score: mean over 3 runs x 100 seeds; SD between the 3 run means", "SD between runs (no CI drawn)",
        "validation (Phases 4B/4C)",
        tables={"F03a_tuning_phase4b.csv": (["algorithm", "alpha", "gamma", "score", "score_se", "sd_between_run_means",
                                             "runs_ok", "gate_rejected", "eligible", "selected_4b"], data)})


def fig_f03b(res: Results) -> FigureResult:
    cols = ("config_id", "algorithm", "alpha", "gamma", "score", "score_se", "run_mean_seed11", "run_mean_seed12",
            "run_mean_seed13", "sd_between_run_means", "diff_vs_balanced_full_normal_mean",
            "diff_vs_balanced_full_normal_se", "source_phase", "selected")
    rows = res.table(P4C_REFINEMENT, cols)
    ranking = res.table(P4C_RANKING, ("config_id", "selected", "source_phase"))
    selection = res.json(P4C_SELECTION)["algorithms"]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), layout="constrained", sharex="col")
    data = []
    for k, a in enumerate(ALGORITHMS):
        cfgs = sorted((r for r in rows if r["algorithm"] == a), key=lambda r: float(r["alpha"]))
        alphas = [float(r["alpha"]) for r in cfgs]
        gamma = {float(r["gamma"]) for r in cfgs}
        if alphas != [0.01, 0.025, 0.05] or gamma != {FINAL_CONFIG[a][1]}:
            raise InputError(f"{P4C_REFINEMENT}: {a} expected α 0.01/0.025/0.05 at γ {FINAL_CONFIG[a][1]}")
        final_id = selection[a]["selected"]["config_id"]
        final_rank = [r["config_id"] for r in ranking if r["selected"] == "True" and r["config_id"].startswith(a + "_")]
        if final_rank != [final_id] or float(selection[a]["selected"]["alpha"]) != 0.01:
            raise InputError(f"{P4C_RANKING}/{P4C_SELECTION}: final selection of {a} is not α = 0.01")
        ax0, ax1 = axes[0, k], axes[1, k]
        for i, r in enumerate(cfgs):
            w = f"{P4C_REFINEMENT} {r['config_id']}"
            runs = [num(r, f"run_mean_seed{t}", w) for t in TUNING_SEEDS]
            score, sd = num(r, "score", w), num(r, "sd_between_run_means", w)
            d, dse = num(r, "diff_vs_balanced_full_normal_mean", w), num(r, "diff_vs_balanced_full_normal_se", w)
            final = r["config_id"] == final_id
            for j, v in enumerate(runs):
                ax0.scatter(i + (j - 1) * 0.12, v, marker="o", s=22, color="white", edgecolor=COLOR[a], lw=1.1, zorder=3)
            ax0.errorbar(i, score, yerr=sd, fmt="_", ms=26, mew=2.6, color=COLOR[a], elinewidth=1.2, capsize=4, zorder=4)
            ax1.errorbar(i, d, yerr=dse, fmt=MARKER[a], ms=7, color=COLOR[a], elinewidth=1.4, capsize=4, zorder=4)
            if final:
                for ax in (ax0, ax1):
                    ax.axvspan(i - 0.4, i + 0.4, color=COLOR[a], alpha=0.08, lw=0)
                ax1.annotate("final selection", (i, 0.0), xycoords=("data", "axes fraction"), ha="center",
                             va="bottom", fontsize=8, color=COLOR[a], fontweight="bold", xytext=(0, 3),
                             textcoords="offset points")
            data.append([a, float(r["alpha"]), float(r["gamma"]), r["source_phase"], *runs, score,
                         num(r, "score_se", w), sd, d, dse, final])
        ax1.axhline(0, color=INK_2, lw=0.9)
        ax0.set_title(f"{NAME[a]} (γ fixed at {FINAL_CONFIG[a][1]:.2f})", loc="left", fontweight="bold", color=COLOR[a])
        ax1.set_xticks(range(3), [f"α = {al:g}\n({r['source_phase']})" for al, r in zip(alphas, cfgs)])
        ax1.set_xlim(-0.6, 2.6)
        ax0.grid(axis="x", visible=False)
        ax1.grid(axis="x", visible=False)
        if k == 0:
            ax0.set_ylabel("Validation score (mean disc. return)\nhigher is better")
            ax1.set_ylabel("Difference to balanced_full\n(paired over 100 seeds) ± 1 SE")
    handles = [Line2D([], [], marker="o", mfc="white", mec=INK_2, ls="none", label="mean of one training run (seeds 11–13)"),
               Line2D([], [], marker="_", ms=16, mew=2.6, color=INK_2, ls="none", label="configuration score ± 1 SD between runs"),
               Line2D([], [], marker="o", color=INK_2, ls="none", label="paired difference ± 1 SE (lower panels)")]
    _legend(fig, handles, 3)
    _title(fig, "F03b · Phase 4C step-size refinement at the fixed γ, validation seeds 20000–20099 (normal)")
    _note(fig, [
        "α = 0.05 values are the Phase 4B runs; α = 0.025 and 0.01 were trained in Phase 4C with the same seeds and "
        "schedule. Upper panels: validation score and the three run means (whisker: ±1 SD between the three run means). "
        "Lower panels: paired difference to balanced_full over the 100 validation seeds ± 1 SE (the SE does not include "
        "training variance). Phase 4C is adaptive tuning on the same validation seeds as 4B, not an independent "
        "confirmation, and these are not test results.",
    ])
    return FigureResult(
        "F03b_tuning_phase4c_alpha", "Phase 4C step-size refinement (validation)",
        "Validation score and paired difference to balanced_full for α = 0.01, 0.025, 0.05 at the fixed γ of each "
        "algorithm, with the three runs; final selection α = 0.01 marked.",
        fig, [P4C_REFINEMENT, P4C_RANKING, P4C_SELECTION], ["score", "diff_vs_balanced_full_normal_mean"], ["normal"],
        list(ALGORITHMS), "the six configurations of refinement_summary.csv (α 0.01, 0.025 from 4C; 0.05 from 4B)",
        "stored values", "±1 SD between run means (upper); ±1 SE paired over 100 seeds (lower)",
        "validation (Phases 4B/4C)",
        tables={"F03b_tuning_phase4c.csv": (["algorithm", "alpha", "gamma", "source_phase", "run_mean_seed11",
                                             "run_mean_seed12", "run_mean_seed13", "score", "score_se",
                                             "sd_between_run_means", "diff_vs_balanced_full", "diff_se", "final_selection"],
                                            data)})


# ----------------------------------------------------------------------------- F04 forest plots


def fig_f04(res: Results) -> FigureResult:
    hyp = res.table(HYPOTHESES, ("hypothesis", "scenario", "algorithm", "baselines_with_D_positive",
                                 "baselines_with_bonferroni_low_positive", "descriptive_support_all_six_D_positive"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4), layout="constrained")
    data = []
    for ax, sc in zip(axes.flat, SCENARIOS):
        ys, labels = [], []
        y = 0.0
        for b in BASELINES:
            for a in ALGORITHMS:
                r = paired(res, a, b, sc)
                w = f"{PAIRED} {a}/{b}/{sc}"
                d, lo, hi = num(r, "D", w), num(r, "ci95_low", w), num(r, "ci95_high", w)
                blo, bhi = num(r, "bonferroni_low", w), num(r, "bonferroni_high", w)
                ci_cross, bonf_cross = lo <= 0 <= hi, blo <= 0 <= bhi
                ax.hlines(y, blo, bhi, color=COLOR[a], lw=1.0, ls=":" if bonf_cross else "-", zorder=2)
                ax.hlines(y, lo, hi, color=COLOR[a], lw=3.2, alpha=0.55 if ci_cross else 1.0, zorder=3)
                ax.plot(d, y, marker=MARKER[a], ms=6.5, color=COLOR[a], mfc="white" if ci_cross else COLOR[a],
                        mew=1.3, zorder=4, ls="none")
                data.append([sc, a, b, d, num(r, "SE", w), lo, hi, blo, bhi, ci_cross, bonf_cross,
                             num(r, "share_positive", w), num(r, "sd_training_D", w)])
                ys.append(y)
                y += 1.0
            labels.append((y - 1.5, plabel(b)))
            y += 0.7
        ax.axvline(0, color=INK, lw=1.0, zorder=1)
        ax.set_yticks([p for p, _ in labels], [t for _, t in labels])
        ax.set_ylim(y - 0.2, -0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(SCENARIO_TITLE[sc], loc="left", fontweight="bold")
        ax.set_xlabel("D = RL − baseline, mean discounted return (γ_ref 0.97)\n← baseline higher    RL higher →")
        if sc == "drought":  # the descriptive H1 support of SARSA, without hiding the other rows
            h = pick(hyp, HYPOTHESES, hypothesis="H1", scenario=sc, algorithm="sarsa")
            sarsa_rows = [yy for yy, (bb, aa) in zip(ys, [(b, a) for b in BASELINES for a in ALGORITHMS]) if aa == "sarsa"]
            for yy in sarsa_rows:
                ax.axhspan(yy - 0.45, yy + 0.45, color=COLOR["sarsa"], alpha=0.09, lw=0, zorder=0)
            ax.set_ylim(y + 1.3, -0.8)  # room below the last row for the note
            ax.text(0.99, 0.015, f"shaded SARSA rows: D > 0 against {h['baselines_with_D_positive']} of 6 baselines "
                    f"(descriptive);\nBonferroni lower bound > 0 against {h['baselines_with_bonferroni_low_positive']} of 6",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=COLOR["sarsa"], zorder=6,
                    bbox=dict(fc="white", ec="none", pad=1.5))
    handles = [_policy_handle("qlearning", five=False), _policy_handle("sarsa", five=False),
               Line2D([], [], color=INK_2, lw=3.2, label="95 % CI"),
               Line2D([], [], color=INK_2, lw=1.0, label="Bonferroni interval (48 comparisons, z = 3.279)"),
               Line2D([], [], marker="o", color=INK_2, mfc="white", ls="none", label="hollow / faded: 95 % CI includes 0"),
               Line2D([], [], color=INK_2, lw=1.0, ls=":", label="dotted: Bonferroni interval includes 0")]
    _legend(fig, handles, 3)
    _title(fig, "F04 · Paired differences of the 48 primary comparisons (test seeds), with 95 % and Bonferroni intervals")
    _note(fig, [
        "D is the mean over the 200 test seeds of d_s = M_s − B_s (M_s: five-model mean of the algorithm on seed s; "
        "B_s: the baseline on the same seed). Intervals as stored in paired_comparisons.csv: 95 % CI = D ± 1.96 SE and "
        "Bonferroni interval = D ± 3.279 SE, SE = SD(d_s)/√200. They are conditional on the five models tested and do not "
        "include the full uncertainty of the training process. The x-axis scale differs between panels; in heatwave the "
        "intervals are narrower than the markers (SE 0.02–0.05). " + MYOPIC_NOTE,
    ])
    return FigureResult(
        "F04_paired_forest", "Paired comparisons with 95 % and Bonferroni intervals (test seeds)",
        "Forest plots of D = RL − baseline for all 48 primary comparisons, with stored 95 % and Bonferroni intervals; "
        "intervals including 0 drawn differently; SARSA in drought highlighted.",
        fig, [PAIRED, HYPOTHESES], [PRIMARY], list(SCENARIOS), list(POLICIES),
        "comparison = algorithm_vs_baseline, metric = discounted_return_ref (the 48-comparison Bonferroni family)",
        "stored paired statistics: d_s = M_s - B_s over 200 seeds", "95 % CI (D ± 1.96 SE) and Bonferroni (D ± 3.279 SE), stored",
        "test (Phase 5)",
        tables={"F04_paired_forest.csv": (["scenario", "algorithm", "baseline", "D", "SE", "ci95_low", "ci95_high",
                                           "bonferroni_low", "bonferroni_high", "ci95_includes_0",
                                           "bonferroni_includes_0", "share_positive", "sd_training_D"], data)},
        checks={"comparisons": len(data)})


# ----------------------------------------------------------------------------- F05 drought shortfall and safety


def counterfactual_shortfall(res: Results, scenario: str) -> dict[str, Any]:
    rows = [r for r in res.table(EPISODES, ("policy_kind", "scenario", "essential_shortfall_volume"))
            if r["policy_kind"] == "counterfactual" and r["scenario"] == scenario]
    vals = [num(r, "essential_shortfall_volume", EPISODES) for r in rows]
    if len(vals) != N_TEST_SEEDS:
        raise InputError(f"{EPISODES}: {len(vals)} counterfactual episodes in {scenario}")
    return {"episodes": len(vals), "max": max(vals), "all_zero": all(v == 0 for v in vals)}


def fig_f05(res: Results) -> FigureResult:
    sc = "drought"
    cf = counterfactual_shortfall(res, sc)
    safety = res.table(SAFETY, ("scenario", "metric", "subject_kind", "subject", "comparator", "n_pairs", "D", "SE",
                                "ci95_low", "ci95_high", "D_gt_0", "D_gt_2SE"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    levels = []
    for p in POLICIES:
        tot = summary(res, p, sc, "essential_shortfall_volume")
        avo = summary(res, p, sc, "avoidable_essential_shortfall_volume")
        levels.append((p, tot, avo))
    levels.sort(key=lambda t: -t[2]["mean"])
    for y, (p, tot, avo) in enumerate(levels):
        for off, s, col in ((-0.19, tot, "#fca5a5"), (0.19, avo, COLOR["warning"])):
            ax.barh(y + off, s["mean"], height=0.36, color=col, edgecolor="white", lw=0.8)
            ax.errorbar(s["mean"], y + off, xerr=[[s["mean"] - s["ci95_low"]], [s["ci95_high"] - s["mean"]]],
                        fmt="none", ecolor=INK_2, elinewidth=1.0, capsize=2.5)
    ax.set_yticks(range(len(levels)), [plabel(p) for p, _, _ in levels])
    _ylabels_bold(ax, [p for p, _, _ in levels])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Essential shortfall volume per episode (water units)   ← lower is better")
    ax.set_title("A · Shortfall levels in drought (mean, 95 % CI)", loc="left", fontweight="bold")
    ax = axes[1]
    rows_d = []
    y = 0.0
    yt = []
    for b in BASELINES:
        for a in ALGORITHMS:
            r = pick(safety, SAFETY, scenario=sc, metric="avoidable_essential_shortfall_volume",
                     subject_kind="algorithm (mean of 5 models)", subject=a, comparator=b)
            w = f"{SAFETY} {a}/{b}"
            d, lo, hi = num(r, "D", w), num(r, "ci95_low", w), num(r, "ci95_high", w)
            ax.hlines(y, lo, hi, color=COLOR[a], lw=3.0)
            ax.plot(d, y, marker=MARKER[a], ms=6.5, color=COLOR[a], ls="none", zorder=4)
            singles = [x for x in safety if x["scenario"] == sc and x["metric"] == "avoidable_essential_shortfall_volume"
                       and x["subject_kind"] == "single model" and x["comparator"] == b
                       and x["subject"].startswith(a + "_")]
            if len(singles) != 5:
                raise InputError(f"{SAFETY}: expected five single-model rows for {a} vs {b}")
            sv = [num(x, "D", SAFETY) for x in singles]
            ax.scatter(sv, [y + 0.28] * 5, s=9, color=COLOR[a], alpha=0.75, lw=0, zorder=3)
            rows_d.append([a, b, d, num(r, "SE", w), lo, hi, r["D_gt_0"] == "True", r["D_gt_2SE"] == "True",
                           *sorted(sv)])
            y += 1.0
        yt.append((y - 1.5, plabel(b)))
        y += 0.6
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_yticks([p for p, _ in yt], [t for _, t in yt])
    ax.set_ylim(y - 0.2, -0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("D = agent − baseline, avoidable essential shortfall per episode\n← agent has less    agent has more →")
    ax.set_title("B · Paired difference to each baseline (95 % CI)", loc="left", fontweight="bold")
    _legend(fig, [Patch(color="#fca5a5", label="A: total essential shortfall"),
                  Patch(color=COLOR["warning"], label="A: avoidable essential shortfall"),
                  _policy_handle("qlearning", five=True), _policy_handle("sarsa", five=True),
                  Line2D([], [], marker="o", ms=3, color=INK_2, ls="none", label="B: single models (5 per algorithm)")], 5)
    _title(fig, "F05 · Essential water shortfall in drought (test seeds): diagnostic, not proof of safety")
    _note(fig, [
        "A: means over the 200 test seeds with 95 % CIs (RL: five-model mean per seed). Avoidable shortfall = "
        "max(0, policy shortfall − shortfall of the essential-only counterfactual on the same seed). On these test seeds "
        f"the counterfactual has zero essential shortfall in all {cf['episodes']} drought episodes, so total and avoidable "
        "shortfall coincide here; outside drought every policy has zero essential shortfall.",
        "B: paired D over 200 seeds with 95 % CI (safety_diagnostics.csv); small dots are the ten single models. The "
        "agents have less avoidable shortfall than balanced_full, heuristic_rule, urban_full and myopic_greedy, and more "
        "than balanced_conservative and random_policy. This is the SPEC §12.1 quantity reported as a diagnostic only: it "
        "is not a safety proof and not a model-selection rule. " + MYOPIC_NOTE,
    ])
    return FigureResult(
        "F05_drought_shortfall_safety", "Essential and avoidable shortfall in drought (diagnostic)",
        "Total and avoidable essential shortfall of all eight policies in drought, and the paired differences of the "
        "agents to each baseline.", fig, [ALG_SUM, BAS_SUM, SAFETY, EPISODES],
        ["essential_shortfall_volume", "avoidable_essential_shortfall_volume"], ["drought"], list(POLICIES),
        "scenario = drought; test seeds", "stored means and paired statistics",
        "95 % CI (stored)", "test (Phase 5)",
        tables={"F05_levels.csv": (["policy", "essential_mean", "essential_ci95_low", "essential_ci95_high",
                                    "avoidable_mean", "avoidable_ci95_low", "avoidable_ci95_high"],
                                   [[p, t["mean"], t["ci95_low"], t["ci95_high"], v["mean"], v["ci95_low"],
                                     v["ci95_high"]] for p, t, v in levels]),
                "F05_paired_avoidable.csv": (["algorithm", "baseline", "D", "SE", "ci95_low", "ci95_high", "D_gt_0",
                                              "D_gt_2SE"] + [f"single_model_D_{i + 1}_sorted" for i in range(5)], rows_d)},
        checks={"drought_counterfactual_essential_shortfall": cf})


# ----------------------------------------------------------------------------- F06 trade-offs


def _scatter_panel(ax: Any, res: Results, sc: str, xm: str, ym: str, rows: list[list[Any]]) -> None:
    for p in POLICIES:
        sx, sy = summary(res, p, sc, xm), summary(res, p, sc, ym)
        ax.errorbar(sx["mean"], sy["mean"], xerr=[[sx["mean"] - sx["ci95_low"]], [sx["ci95_high"] - sx["mean"]]],
                    yerr=[[sy["mean"] - sy["ci95_low"]], [sy["ci95_high"] - sy["mean"]]], fmt=MARKER[p],
                    color=pcolor(p), mec=pedge(p), ecolor=pcolor(p) if p in ALGORITHMS else BASELINE_EDGE,
                    elinewidth=0.9, capsize=2, ms=8 if p in ALGORITHMS else (10 if p == "myopic_greedy" else 7),
                    zorder=4 if p in ALGORITHMS else 3)
        rows.append([sc, p, sx["mean"], sx["ci95_low"], sx["ci95_high"], sy["mean"], sy["ci95_low"], sy["ci95_high"]])


def fig_f06a(res: Results) -> FigureResult:
    xm, ym = "optional_urban_shortfall_volume", "final_mean_health"
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), layout="constrained")
    rows: list[list[Any]] = []
    for ax, sc in zip(axes.flat, SCENARIOS):
        _scatter_panel(ax, res, sc, xm, ym, rows)
        ax.set_title(SCENARIO_TITLE[sc], loc="left", fontweight="bold")
        ax.set_xlabel("Optional urban shortfall per episode (water units)   ← better")
        ax.set_ylabel("Final mean crop health   better ↑")
        if sc == "heatwave":
            top = max(r[5] for r in rows if r[0] == sc)
            ax.set_ylim(-0.03, 1.0)
            ax.text(0.5, 0.55, f"Final crop health is below 0.001 for every policy\n(highest mean {top:.5f}): the "
                    "floor of the extreme\nstress test. No difference in crop outcome can be read here.",
                    transform=ax.transAxes, ha="center", va="center", fontsize=8, color=COLOR["warning"],
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=COLOR["warning"], lw=0.6))
    heat = [r for r in rows if r[0] == "heatwave"]
    _legend(fig, [_policy_handle(p) for p in POLICIES], 4)
    _title(fig, "F06a · Trade-off between urban water service and crop condition (test seeds)")
    _note(fig, [
        "Means over the 200 test seeds with 95 % CIs on both axes (RL: five-model mean per seed). Lower optional urban "
        "shortfall and higher final crop health are better; no policy is best on both. Axis scales differ between "
        "panels; the heatwave panel uses the full 0–1 health scale because all values lie at its floor. A higher return "
        "does not imply better values on every physical metric. " + MYOPIC_NOTE,
    ])
    return FigureResult(
        "F06a_tradeoff_urban_vs_health", "Optional urban shortfall vs final crop health",
        "Scatter of optional urban shortfall against final mean crop health for all eight policies in each scenario.",
        fig, [ALG_SUM, BAS_SUM], [xm, ym], list(SCENARIOS), list(POLICIES), "test seeds; all four scenarios",
        "stored means", "95 % CI on both axes (stored)", "test (Phase 5)",
        tables={"F06a_tradeoff_urban_vs_health.csv": (["scenario", "policy", f"{xm}_mean", f"{xm}_ci95_low",
                                                       f"{xm}_ci95_high", f"{ym}_mean", f"{ym}_ci95_low",
                                                       f"{ym}_ci95_high"], rows)},
        checks={"heatwave_final_health_max_mean": max(r[5] for r in heat),
                "heatwave_final_health_below_0.001_for_all_policies": all(r[5] < 0.001 for r in heat)})


def fig_f06b(res: Results) -> FigureResult:
    xm, ym = "mean_daily_stress", "avoidable_essential_shortfall_volume"
    zero = {sc: all(summary(res, p, sc, ym)["mean"] == 0 for p in POLICIES) for sc in SCENARIOS}
    shown = [sc for sc in SCENARIOS if not zero[sc]]
    if shown != ["drought"]:
        raise InputError(f"expected avoidable shortfall to be non-zero only in drought, got {shown}")
    fig, ax = plt.subplots(figsize=(7.4, 5.4), layout="constrained")
    rows: list[list[Any]] = []
    _scatter_panel(ax, res, "drought", xm, ym, rows)
    ax.set_title("Drought", loc="left", fontweight="bold")
    ax.set_xlabel("Mean daily crop stress (0–1)   ← better")
    ax.set_ylabel("Avoidable essential shortfall per episode\n(water units)   lower is better ↓")
    ax.legend(handles=[_policy_handle(p) for p in POLICIES], loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _title(fig, "F06b · Crop stress vs avoidable essential shortfall in drought (test seeds)")
    _note(fig, [
        "Means over the 200 test seeds with 95 % CIs on both axes (level intervals; the paired differences are in F05 "
        "and the Phase 5 report). Lower is better on both axes. H2 asks for less stress "
        "without more avoidable shortfall: in drought the agents have less avoidable shortfall than balanced_full and "
        "heuristic_rule but more stress, and more avoidable shortfall than balanced_conservative and random_policy. "
        "Other scenarios are not shown because avoidable essential shortfall is exactly 0 for every policy there "
        f"(checked: {', '.join(sc for sc in SCENARIOS if zero[sc])}). " + MYOPIC_NOTE,
    ])
    return FigureResult(
        "F06b_tradeoff_stress_vs_avoidable_drought", "Crop stress vs avoidable essential shortfall (drought)",
        "Scatter of mean daily stress against avoidable essential shortfall for all eight policies in drought.",
        fig, [ALG_SUM, BAS_SUM], [xm, ym], ["drought"], list(POLICIES),
        "drought only: avoidable shortfall is 0 for every policy in the other scenarios", "stored means",
        "95 % CI on both axes (stored)", "test (Phase 5)",
        tables={"F06b_tradeoff_stress_vs_avoidable.csv": (["scenario", "policy", f"{xm}_mean", f"{xm}_ci95_low",
                                                           f"{xm}_ci95_high", f"{ym}_mean", f"{ym}_ci95_low",
                                                           f"{ym}_ci95_high"], rows)},
        checks={"avoidable_shortfall_zero_for_all_policies": zero})


# ----------------------------------------------------------------------------- F07 training-seed variability


def fig_f07a(res: Results) -> FigureResult:
    hyp = res.table(HYPOTHESES, ("hypothesis", "scenario", "algorithm", "comparator"))
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.4), layout="constrained")
    rows = []
    for ax, sc in zip(axes, SCENARIOS):
        strongest = {r["comparator"] for r in hyp if r["hypothesis"] == "H1" and r["scenario"] == sc}
        if len(strongest) != 1:
            raise InputError(f"{HYPOTHESES}: strongest baseline of {sc} not unique")
        strong = strongest.pop()
        for k, a in enumerate(ALGORITHMS):
            s = summary(res, a, sc, PRIMARY)
            for j, t in enumerate(TRAINING_SEEDS):
                new = t in NEW_SEEDS
                ax.scatter(k + (j - 2) * 0.09, s["R"][t], marker="^" if new else "o", s=32,
                           color="white" if new else COLOR[a], edgecolor=COLOR[a], lw=1.2, zorder=4)
                rows.append([sc, a, t, "new (Phase 5)" if new else "tuning (4C)", s["R"][t], s["mean"], s["sd_training"]])
            ax.errorbar(k + 0.33, s["mean"], yerr=s["sd_training"], fmt="_", ms=14, mew=2.4, color=COLOR[a],
                        capsize=3, elinewidth=1.2, zorder=4)
        refs = [("balanced_full", (0, (5, 3)))] + ([(strong, ":")] if strong != "balanced_full" else [])
        for b, ls in refs:
            m = summary(res, b, sc, PRIMARY)["mean"]
            ax.axhline(m, color=BASELINE_EDGE, lw=1.0, ls=ls, zorder=1)
            rows.append([sc, b, "", "baseline mean", m, m, None])
        ax.set_xlim(-0.55, 1.6)
        ax.set_xticks([0, 1], ["", ""])
        for k, a in enumerate(ALGORITHMS):  # text labels: tick labels created later would copy the first colour
            ax.text(k, -0.025, NAME[a], transform=ax.get_xaxis_transform(), ha="center", va="top", color=COLOR[a],
                    fontweight="bold", fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{SCENARIO_TITLE[sc]}\nstrongest baseline: {plabel(strong)}", loc="left", fontweight="bold",
                     fontsize=9.5)
    axes[0].set_ylabel("Mean discounted return over 200 test seeds (R_t)")
    handles = [Line2D([], [], marker="o", color=INK_2, ls="none", label="model from a tuning seed (11–13)"),
               Line2D([], [], marker="^", color=INK_2, mfc="white", ls="none", label="model from a new seed (14–15)"),
               Line2D([], [], marker="_", ms=12, mew=2.4, color=INK_2, ls="none", label="mean of five ± 1 SD between models"),
               Line2D([], [], color=BASELINE_EDGE, ls=(0, (5, 3)), label="balanced_full mean"),
               Line2D([], [], color=BASELINE_EDGE, ls=":", label="strongest baseline mean")]
    _legend(fig, handles, 5)
    _title(fig, "F07a · Each trained model separately: mean test return per training seed (R_t)")
    _note(fig, [
        "R_t is the mean over the 200 test seeds of the model trained with seed t. The whisker is ±1 SD between the five "
        "R_t (SD_training, n = 5); it is a different measure from the environment SE over seeds and is not a confidence "
        "interval. Y-axis scales differ between panels. Seeds 11–13 were used in tuning (Phase 4C); 14–15 are new.",
    ])
    return FigureResult(
        "F07a_training_seed_returns", "Mean test return of each trained model",
        "The five per-training-seed means R_t per algorithm and scenario, with mean ± SD between models and baseline "
        "reference lines.", fig, [ALG_SUM, BAS_SUM, HYPOTHESES], [PRIMARY], list(SCENARIOS),
        list(ALGORITHMS) + ["balanced_full", "strongest baseline per scenario"], "test seeds",
        "R_t = mean over 200 seeds of model t (stored); mean and SD over the five R_t (stored)",
        "±1 SD between the five models (no CI)", "test (Phase 5)",
        tables={"F07a_training_seed_returns.csv": (["scenario", "policy", "training_seed", "group", "value",
                                                    "algorithm_mean", "sd_training"], rows)})


def fig_f07b(res: Results) -> FigureResult:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), layout="constrained")
    rows = []
    for ax, sc in zip(axes.flat, SCENARIOS):
        y = 0.0
        yt = []
        for b in BASELINES:
            for a in ALGORITHMS:
                r = paired(res, a, b, sc)
                w = f"{PAIRED} {a}/{b}/{sc}"
                d = num(r, "D", w)
                dt = {t: num(r, f"D_seed{t}", w) for t in TRAINING_SEEDS}
                for t, v in dt.items():
                    new = t in NEW_SEEDS
                    ax.scatter(v, y, marker="^" if new else "o", s=20, color="white" if new else COLOR[a],
                               edgecolor=COLOR[a], lw=1.0, zorder=3)
                ax.plot(d, y, marker="|", ms=13, mew=2.4, color=COLOR[a], zorder=4, ls="none")
                rows.append([sc, a, b, d, num(r, "sd_training_D", w), *[dt[t] for t in TRAINING_SEEDS]])
                y += 1.0
            yt.append((y - 1.5, plabel(b)))
            y += 0.6
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_yticks([p for p, _ in yt], [t for _, t in yt])
        ax.set_ylim(y - 0.2, -0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(SCENARIO_TITLE[sc], loc="left", fontweight="bold")
        ax.set_xlabel("D_t = R_t − baseline mean (discounted return)\n← baseline higher    RL higher →")
    handles = [Patch(color=COLOR["qlearning"], label="Q-Learning (upper row)"),
               Patch(color=COLOR["sarsa"], label="SARSA (lower row)"),
               Line2D([], [], marker="o", color=INK_2, ls="none", label="D_t, tuning seed (11–13)"),
               Line2D([], [], marker="^", mfc="white", color=INK_2, ls="none", label="D_t, new seed (14–15)"),
               Line2D([], [], marker="|", ms=12, mew=2.4, color=INK_2, ls="none", label="D (mean over the five models)")]
    _legend(fig, handles, 5)
    _title(fig, "F07b · Difference to each baseline for each trained model (test seeds)")
    _note(fig, [
        "Each dot is one trained model's mean difference to the baseline over the 200 test seeds (D_t, stored in "
        "paired_comparisons.csv); the bar is their mean D. The spread of the dots is the training-seed variation that "
        "the 95 % CIs of F04 do not contain. Upper row of each pair: Q-Learning; lower row: SARSA. The x-axis scale "
        "differs between panels. " + MYOPIC_NOTE,
    ])
    return FigureResult(
        "F07b_training_seed_differences", "Per-training-seed differences to each baseline",
        "D_t of each of the five models against each baseline in every scenario, with the mean D.",
        fig, [PAIRED], [PRIMARY], list(SCENARIOS), list(POLICIES), "48 primary comparisons",
        "stored D_seed11..15 and D", "none (individual models shown; SD between models in the CSV)", "test (Phase 5)",
        tables={"F07b_training_seed_differences.csv": (["scenario", "algorithm", "baseline", "D", "sd_training_D"]
                                                       + [f"D_seed{t}" for t in TRAINING_SEEDS], rows)})


def fig_f07c(res: Results) -> FigureResult:
    seeds_tab = res.table(PAIRED_SEEDS, ("comparison", "left", "right", "scenario", "metric", "seed", "d"))
    index: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
    for r in seeds_tab:
        if r["comparison"] == "algorithm_vs_baseline" and r["metric"] == PRIMARY:
            index.setdefault((r["left"], r["right"], r["scenario"]), []).append((int(r["seed"]), num(r, "d", PAIRED_SEEDS)))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), layout="constrained")
    rows = []
    stats_rows = []
    for ax, sc in zip(axes.flat, SCENARIOS):
        pos, lab = [], []
        y = 0.0
        for b in BASELINES:
            for a in ALGORITHMS:
                pairs = sorted(index.get((a, b, sc), []))
                if [s for s, _ in pairs] != list(range(TEST_SEEDS[0], TEST_SEEDS[1] + 1)):
                    raise InputError(f"{PAIRED_SEEDS}: {a}/{b}/{sc} does not hold exactly the 200 test seeds")
                d = np.array([v for _, v in pairs])
                stored = num(paired(res, a, b, sc), "D", PAIRED)
                if abs(float(d.mean()) - stored) > 1e-9 * max(1.0, abs(stored)):
                    raise InputError(f"{PAIRED_SEEDS}: mean of d_s differs from the stored D for {a}/{b}/{sc}")
                bp = ax.boxplot(d, positions=[y], orientation="horizontal", widths=0.7, whis=(5, 95), showfliers=False,
                                patch_artist=True, manage_ticks=False)
                for box in bp["boxes"]:
                    box.set(facecolor=COLOR[a], alpha=0.25, edgecolor=COLOR[a])
                for part in ("whiskers", "caps", "medians"):
                    for line in bp[part]:
                        line.set(color=COLOR[a], lw=1.1)
                ax.plot(d.mean(), y, marker=MARKER[a], ms=5.5, color=COLOR[a], ls="none", zorder=4)
                q = np.percentile(d, [5, 25, 50, 75, 95])
                stats_rows.append([sc, a, b, len(d), float(d.mean()), *map(float, q)])
                rows.extend([sc, a, b, s, v] for s, v in pairs)
                pos.append(y)
                y += 1.0
            lab.append((y - 1.5, plabel(b)))
            y += 0.6
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_yticks([p for p, _ in lab], [t for _, t in lab])
        ax.set_ylim(y - 0.2, -0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(SCENARIO_TITLE[sc], loc="left", fontweight="bold")
        ax.set_xlabel("d_s = M_s − B_s per test seed (discounted return)\n← baseline higher    RL higher →")
    handles = [Patch(facecolor=COLOR["qlearning"], alpha=0.35, label="Q-Learning: box 25–75 %, whiskers 5–95 %"),
               Patch(facecolor=COLOR["sarsa"], alpha=0.35, label="SARSA: box 25–75 %, whiskers 5–95 %"),
               Line2D([], [], color=INK_2, label="median"),
               Line2D([], [], marker="o", color=INK_2, ls="none", label="mean = D")]
    _legend(fig, handles, 4)
    _title(fig, "F07c · Distribution of the per-seed paired differences d_s over the 200 test seeds (supplementary)")
    _note(fig, [
        "Each distribution has 200 values, one per test seed: d_s is the five-model mean of the algorithm on seed s minus "
        "the baseline on the same seed (paired_seed_differences.csv.gz). The 1,000 episodes of an algorithm are not 1,000 "
        "independent observations: the five models share the same seeds and are averaged per seed first. Whiskers span "
        "the 5th–95th percentiles; values beyond them are not drawn. The x-axis scale differs between panels.",
    ])
    return FigureResult(
        "F07c_seed_difference_distributions", "Distributions of per-seed paired differences",
        "Box plots of the 200 per-seed differences d_s for the 48 primary comparisons.",
        fig, [PAIRED_SEEDS, PAIRED], [PRIMARY], list(SCENARIOS), list(POLICIES),
        "comparison = algorithm_vs_baseline, metric = discounted_return_ref",
        "d_s = M_s - B_s (stored); box statistics computed here", "percentiles (5, 25, 50, 75, 95); no CI",
        "test (Phase 5)",
        tables={"F07c_seed_differences.csv": (["scenario", "algorithm", "baseline", "seed", "d"], rows),
                "F07c_distribution_summary.csv": (["scenario", "algorithm", "baseline", "n", "mean", "p05", "p25",
                                                   "median", "p75", "p95"], stats_rows)})


# ----------------------------------------------------------------------------- F08 coverage


def fig_f08a(res: Results) -> FigureResult:
    cov = res.table(COVERAGE, ("algorithm", "training_seed", "run_id", "model_phase", "training_states_visited",
                               "training_state_action_pairs_visited", "training_steps"))
    models = frozen_models(res)
    rows, checks = [], {}
    for m in models:
        c = pick(cov, COVERAGE, run_id=m["run_id"])
        with np.load(res.path(m["model_npz"])) as z:  # read only: visit counts, never Q values
            sv, sav = np.asarray(z["state_visits"]), np.asarray(z["sa_visits"])
        if sv.shape != (N_STATES,) or sav.shape != (N_STATES, N_ACTIONS):
            raise InputError(f"{m['model_npz']}: unexpected count shapes")
        states, pairs = int((sv > 0).sum()), int((sav > 0).sum())
        if states != int(c["training_states_visited"]) or pairs != int(c["training_state_action_pairs_visited"]) \
                or states != int(m["training_states_visited"]) or pairs != int(m["training_state_action_pairs_visited"]):
            raise InputError(f"coverage of {m['run_id']}: NPZ counts disagree with coverage.csv or frozen_models.json")
        checks[m["run_id"]] = {"states": states, "pairs": pairs, "npz_matches_coverage_csv_and_freeze": True}
        rows.append([m["algorithm"], int(m["training_seed"]), m["model_phase"], states, states / N_STATES, pairs,
                     pairs / (N_STATES * N_ACTIONS), int(sv.sum())])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained", sharey=True)
    labels = [f"{NAME[r[0]]} · seed {r[1]} ({r[2]})" for r in rows]
    for ax, col, denom, title in ((axes[0], 3, N_STATES, "States visited in training"),
                                  (axes[1], 5, N_STATES * N_ACTIONS, "State–action pairs tried in training")):
        for y, r in enumerate(rows):
            new = r[1] in NEW_SEEDS
            ax.barh(y, r[col], height=0.62, color=COLOR[r[0]], alpha=0.55 if new else 0.9, edgecolor=COLOR[r[0]], lw=0.8)
            ax.text(r[col], y, f"  {r[col]:,} ({100 * r[col] / denom:.1f} %)", va="center", ha="left", fontsize=7.5,
                    color=INK)
        ax.set_xlim(0, max(r[col] for r in rows) * 1.35)
        ax.set_xlabel(f"count (of {denom:,})")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].invert_yaxis()
    _title(fig, "F08a · Training coverage of the ten final models (from the saved visit counts)")
    _note(fig, [
        f"Counts of states with N(s) > 0 and of state–action pairs with N(s, a) > 0 after 8,000 training episodes "
        f"(240,000 decisions), read from the model files and checked against coverage.csv and frozen_models.json. "
        f"Denominators: {N_STATES:,} tabular states and {N_STATES * N_ACTIONS:,} state–action pairs. Lighter bars: new "
        "seeds 14–15 (Phase 5). Coverage is taken from the visit counts, never from Q values.",
    ])
    return FigureResult(
        "F08a_training_coverage", "Training coverage of the final models",
        "States and state-action pairs visited in training by each of the ten final models, absolute and in percent.",
        fig, [COVERAGE, FROZEN] + [m["model_npz"] for m in models], ["training_states_visited",
                                                                      "training_state_action_pairs_visited"],
        ["normal (training)"], list(ALGORITHMS), "the ten frozen models", "counts > 0 in N(s) and N(s, a)",
        "none", "training",
        tables={"F08a_training_coverage.csv": (["algorithm", "training_seed", "model_phase", "states_visited",
                                               "share_of_2592", "state_action_pairs_visited", "share_of_38880",
                                               "total_state_visits"], rows)},
        checks={"npz_counts": checks})


def fig_f08b(res: Results) -> FigureResult:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    rows = []
    for ax, metric, title in ((axes[0], "unseen_state_rate", "Decisions in states never visited in training"),
                              (axes[1], "untried_action_rate", "Greedy actions never tried in that state")):
        for i, sc in enumerate(SCENARIOS):
            for k, a in enumerate(ALGORITHMS):
                s = summary(res, a, sc, metric)
                x = i + (k - 0.5) * 0.36
                ax.bar(x, 100 * s["mean"], width=0.34, color=COLOR[a], edgecolor="white", lw=0.8)
                ax.errorbar(x, 100 * s["mean"], yerr=[[100 * (s["mean"] - s["ci95_low"])], [100 * (s["ci95_high"] - s["mean"])]],
                            fmt="none", ecolor=INK_2, elinewidth=1.0, capsize=2.5)
                ax.text(x, 100 * s["ci95_high"], f"{100 * s['mean']:.1f} %\n{DAYS * s['mean']:.2f}/30",
                        ha="center", va="bottom", fontsize=6.8, color=INK)
                rows.append([metric, sc, a, s["mean"], s["ci95_low"], s["ci95_high"], DAYS * s["mean"]])
        ax.set_xticks(range(len(SCENARIOS)), [SCENARIO_TITLE[sc].replace(" (extreme stress test)", "") for sc in SCENARIOS])
        ax.set_ylabel("share of the 30 daily decisions (%)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.18)
    _legend(fig, [Patch(color=COLOR[a], label=f"{NAME[a]} (mean of 5 models)") for a in ALGORITHMS], 2)
    _title(fig, "F08b · Coverage at test time: unseen states and untried actions (test seeds)")
    _note(fig, [
        "Mean over the 200 test seeds of the per-episode rates (RL: five-model mean per seed), with 95 % CIs over seeds. "
        "Labels give the rate and the mean number of the 30 daily decisions per episode. In an unseen state all Q values "
        "are still 0 and the tie-break decides; an untried greedy action has an unlearned Q value of 0. Only normal was "
        "used in training.",
    ])
    return FigureResult(
        "F08b_evaluation_coverage", "Unseen-state and untried-action rates at test time",
        "Mean unseen-state and untried-action rates per algorithm and scenario, with 95 % CIs and absolute numbers.",
        fig, [ALG_SUM], ["unseen_state_rate", "untried_action_rate"], list(SCENARIOS), list(ALGORITHMS),
        "test seeds; RL only", "stored means; absolute = rate x 30 decisions", "95 % CI over seeds (stored)",
        "test (Phase 5)",
        tables={"F08b_evaluation_coverage.csv": (["metric", "scenario", "algorithm", "mean_rate", "ci95_low",
                                                  "ci95_high", "mean_decisions_per_episode_of_30"], rows)})


# ----------------------------------------------------------------------------- F09 timelines

DAILY_VARS = ("storage_after", "inflow", "spill", "town_allocation", "farm_irrigation", "essential_shortfall",
              "optional_urban_shortfall", "farm_shortfall", "soil_moisture_mean", "crop_health_mean", "reward",
              "cumulative_reward", "essential_shortfall_flag")
DAILY_COLUMNS = ("policy", "policy_kind", "scenario", "seed", "day", "algorithm", "training_seed", "run_id",
                 "storage_after", "inflow", "spill", "essential_alloc_A", "essential_alloc_B", "optional_alloc_A",
                 "optional_alloc_B", "irrigation_A", "irrigation_B", "farm_demand_A", "farm_demand_B", "essential_unmet",
                 "optional_unmet", "soil_after_A", "soil_after_B", "health_after_A", "health_after_B", "reward")


def _day_values(r: dict[str, str], where: str) -> dict[str, float]:
    f = lambda k: num(r, k, where)  # noqa: E731
    return {"storage_after": f("storage_after"), "inflow": f("inflow"), "spill": f("spill"),
            "town_allocation": f("essential_alloc_A") + f("essential_alloc_B") + f("optional_alloc_A") + f("optional_alloc_B"),
            "farm_irrigation": f("irrigation_A") + f("irrigation_B"),
            "essential_shortfall": f("essential_unmet"), "optional_urban_shortfall": f("optional_unmet"),
            "farm_shortfall": (f("farm_demand_A") - f("irrigation_A")) + (f("farm_demand_B") - f("irrigation_B")),
            "soil_moisture_mean": (f("soil_after_A") + f("soil_after_B")) / 2,
            "crop_health_mean": (f("health_after_A") + f("health_after_B")) / 2, "reward": f("reward"),
            "essential_shortfall_flag": 1.0 if f("essential_unmet") > 0 else 0.0}


def daily_traces(res: Results, scenario: str) -> dict[str, Any]:
    """Per-day means for each policy group (RL: all five models) and the fixed example seed, from the raw traces."""
    rel = DAILY.format(scenario)
    rows = res.table(rel, DAILY_COLUMNS)
    episodes: dict[tuple[str, int], list[dict[str, str]]] = {}
    for r in rows:
        if r["scenario"] != scenario:
            raise InputError(f"{rel}: row of scenario {r['scenario']}")
        episodes.setdefault((r["policy"], int(r["seed"])), []).append(r)
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    example: dict[str, dict[str, list[float]]] = {}
    for (policy, seed), ep in episodes.items():
        ep.sort(key=lambda r: int(r["day"]))
        if [int(r["day"]) for r in ep] != list(range(DAYS)):
            raise InputError(f"{rel}: {policy} seed {seed} does not have days 0-29")
        kind = ep[0]["policy_kind"]
        group = ep[0]["algorithm"] if kind == "rl" else policy
        vals = [_day_values(r, rel) for r in ep]
        cum = np.cumsum([v["reward"] for v in vals])
        mat = np.array([[v[k] for k in DAILY_VARS if k != "cumulative_reward"] + [cum[d]] for d, v in enumerate(vals)])
        sums[group] = sums.get(group, 0) + mat
        counts[group] = counts.get(group, 0) + 1
        if seed == EXAMPLE_SEED:
            example[policy] = {"kind": kind, "training_seed": ep[0]["training_seed"], "algorithm": ep[0]["algorithm"],
                               "matrix": mat}
    expected = {**{a: 5 * N_TEST_SEEDS for a in ALGORITHMS}, **{b: N_TEST_SEEDS for b in BASELINES},
                "essential_only_counterfactual": N_TEST_SEEDS}
    if counts != expected:
        raise InputError(f"{rel}: episode counts per policy group {counts} differ from {expected}")
    cols = [k for k in DAILY_VARS if k != "cumulative_reward"] + ["cumulative_reward"]
    means = {g: {k: (sums[g][:, i] / counts[g]) for i, k in enumerate(cols)} for g in sums}
    ex = {p: {"kind": v["kind"], "training_seed": v["training_seed"], "algorithm": v["algorithm"],
              **{k: v["matrix"][:, i] for i, k in enumerate(cols)}} for p, v in example.items()}
    return {"rel": rel, "means": means, "counts": counts, "example": ex, "columns": cols}


def _timeline_figure(series: dict[str, dict[str, np.ndarray]], styles: dict[str, dict[str, Any]], title: str,
                     notes: Sequence[str]) -> Any:
    panels = [("storage_after", "Reservoir storage after allocation", "water units"),
              ("spill", "Inflow (exogenous, same for all) and spill", "water units"),
              ("town_allocation", "Water to the towns (essential + optional)", "water units"),
              ("farm_irrigation", "Water to the farms (irrigation A + B)", "water units"),
              ("essential_shortfall", "Essential shortfall (unmet essential demand)", "water units"),
              ("optional_urban_shortfall", "Non-essential: optional urban shortfall", "water units"),
              ("farm_shortfall", "Non-essential: farm irrigation shortfall", "water units"),
              ("soil_moisture_mean", "Soil moisture (mean of farms A, B)", "fraction"),
              ("crop_health_mean", "Crop health (mean of farms A, B)", "0–1"),
              ("reward", "Daily reward", "reward"),
              ("cumulative_reward", "Cumulative reward (undiscounted)", "reward")]
    fig, axes = plt.subplots(6, 2, figsize=(10.5, 14.5), layout="constrained", sharex=True)
    days = np.arange(DAYS)
    first = next(iter(series.values()))
    for ax, (key, name, unit) in zip(axes.flat, panels):
        if key == "spill":
            ax.bar(days, first["inflow"], width=0.8, color=COLOR["water"], alpha=0.22, label="inflow")
        if key == "storage_after":
            ax.axhline(1200, color=COLOR["water"], lw=0.9, ls=(0, (4, 3)))
            ax.annotate("capacity 1,200", (0, 1200), xytext=(2, -2), textcoords="offset points", va="top",
                        fontsize=7, color=COLOR["water"])
        for p, s in series.items():
            st = styles[p]
            ax.plot(days, s[key], color=st["color"], lw=st["lw"], ls=st["ls"], marker=st["marker"], ms=3.5,
                    markevery=5, mec=st.get("mec", st["color"]), label=st["label"])
            if key == "essential_shortfall":
                flag = s["essential_shortfall_flag"] > 0
                ax.scatter(days[flag], s[key][flag], marker="o", s=26, facecolor="none", edgecolor=COLOR["warning"],
                           lw=1.2, zorder=5)
        largest = max(float(np.max(np.abs(s[key]))) for s in series.values())
        if key in ("essential_shortfall", "optional_urban_shortfall", "farm_shortfall") and largest < 1e-6:
            # all zero (to floating-point residue): a fixed scale, so that residues of ~1e-14 do not look like events
            ax.set_ylim(-0.5, 10)
            text = ("no essential shortfall in these episodes" if key == "essential_shortfall" and largest == 0 else
                    f"0 in these episodes (largest |value| {largest:.0e}: floating-point residue)")
            ax.text(0.5, 0.6, text, transform=ax.transAxes, ha="center", fontsize=8.5,
                    color=COLOR["warning"] if key == "essential_shortfall" else INK_2)
        ax.set_title(name, loc="left", fontsize=9, fontweight="bold",
                     color=COLOR["warning"] if key == "essential_shortfall" else INK)
        ax.set_ylabel(unit)
        if key in ("crop_health_mean",):
            ax.set_ylim(-0.03, 1.03)
    ax_leg = axes.flat[-1]
    ax_leg.axis("off")
    handles = [Line2D([], [], color=st["color"], lw=st["lw"], ls=st["ls"], marker=st["marker"], ms=4,
                      mec=st.get("mec", st["color"]), label=st["label"]) for st in styles.values()]
    handles += [Patch(color=COLOR["water"], alpha=0.22, label="inflow (exogenous)"),
                Line2D([], [], marker="o", color=COLOR["warning"], mfc="none", ls="none",
                       label="day with essential shortfall")]
    ax_leg.legend(handles=handles, loc="upper left", fontsize=8)
    axes[-2, 1].tick_params(labelbottom=True)
    axes[-2, 1].set_xlabel("day of the episode (0–29)")
    axes[-1, 0].set_xlabel("day of the episode (0–29)")
    _title(fig, title)
    _note(fig, notes)
    return fig


def _styles(policies: Sequence[str], labels: dict[str, str]) -> dict[str, dict[str, Any]]:
    out = {}
    for p in policies:
        base = p if p in POLICIES else next(a for a in ALGORITHMS if p.startswith(a + "_"))
        if base in ALGORITHMS:
            out[p] = {"color": COLOR[base], "lw": 1.8, "ls": "-", "marker": MARKER[base], "label": labels[p]}
        else:
            out[p] = {"color": BASELINE_EDGE, "lw": 1.6, "ls": (0, (5, 2)), "marker": MARKER[base], "label": labels[p]}
    return out


def _timeline_rows(scenario: str, group: str, data: dict[str, Any], cols: Sequence[str], extra: Sequence[Any]) -> list[list[Any]]:
    return [[scenario, group, *extra, d, *[float(data[c][d]) for c in cols]] for d in range(DAYS)]


def fig_f09_mean(res: Results, scenario: str, traces: dict[str, Any]) -> FigureResult:
    means = traces["means"]
    show = list(ALGORITHMS) + [TIMELINE_BASELINE]
    labels = {a: f"{NAME[a]} (mean of 5 models × 200 seeds)" for a in ALGORITHMS}
    labels[TIMELINE_BASELINE] = f"{TIMELINE_BASELINE} (mean of 200 seeds)"
    fig = _timeline_figure({p: means[p] for p in show}, _styles(show, labels),
                           f"F09a · Average 30-day episode in {SCENARIO_TITLE[scenario].lower()} (all test seeds)", [
        "Per-day means over all existing test episodes of the scenario: 1,000 per algorithm (five models × 200 seeds) and "
        "200 for balanced_full (the SPEC §12.1 reference baseline, fixed in advance as the comparison policy). Means only; "
        "no interval is drawn. Circles mark days on which at least one episode had essential shortfall. The figure data "
        "holds the same daily means for every policy, including the other five baselines and the counterfactual.",
        "Cumulative reward is the running undiscounted sum; the primary metric discounts with γ_ref = 0.97. An average "
        "episode is an illustration, not a substitute for the aggregate results (F01, F04).",
    ])
    cols = traces["columns"]
    rows = []
    for g in POLICIES + ("essential_only_counterfactual",):
        rows += _timeline_rows(scenario, g, means[g], cols, [traces["counts"][g]])
    return FigureResult(
        f"F09a_timeline_mean_{scenario}", f"Average episode timeline, {scenario}",
        "Per-day means of storage, inflow and spill, allocations, shortfalls, soil, crop health and reward.",
        fig, [traces["rel"]], list(cols), [scenario], list(POLICIES), "all test episodes of the scenario",
        "per-day mean over episodes (RL: all five models x 200 seeds); cumulative reward = running sum per episode, then mean",
        "none (means only)", "test (Phase 5)",
        episode_rule="all existing episodes (no selection)",
        tables={f"F09a_timeline_mean_{scenario}.csv": (["scenario", "policy_group", "episodes", "day", *cols], rows)},
        checks={"episodes_per_group": traces["counts"]})


def fig_f09_example(res: Results, scenario: str, traces: dict[str, Any]) -> FigureResult:
    ex = traces["example"]
    models = {m["algorithm"]: m["run_id"] for m in frozen_models(res) if int(m["training_seed"]) == EXAMPLE_TRAINING_SEED}
    show = [models[a] for a in ALGORITHMS] + [TIMELINE_BASELINE]
    missing = [p for p in show if p not in ex]
    if missing:
        raise InputError(f"{traces['rel']}: example seed {EXAMPLE_SEED} missing for {missing}")
    for a in ALGORITHMS:
        if int(ex[models[a]]["training_seed"]) != EXAMPLE_TRAINING_SEED:
            raise InputError("example model has the wrong training seed")
    labels = {models[a]: f"{NAME[a]} model {models[a]}" for a in ALGORITHMS}
    labels[TIMELINE_BASELINE] = TIMELINE_BASELINE
    fig = _timeline_figure({p: ex[p] for p in show}, _styles(show, labels),
                           f"F09b · Example episode: {SCENARIO_TITLE[scenario].lower()}, test seed {EXAMPLE_SEED}, "
                           f"models of training seed {EXAMPLE_TRAINING_SEED}", [
        f"Selection rule fixed before looking at any trace (Phase 6A protocol): evaluation seed {EXAMPLE_SEED}, the "
        f"models of training seed {EXAMPLE_TRAINING_SEED} ({', '.join(models[a] for a in ALGORITHMS)}) and the reference "
        f"baseline balanced_full, all on the same scenario and seed, so they face identical weather, inflow and town "
        "demand. Shown for normal and drought. One real episode; it is not representative and does not replace the "
        "aggregate results (F01, F04).",
        "Circles mark days with essential shortfall. The figure data holds this seed's daily values for all 17 policies.",
    ])
    cols = traces["columns"]
    rows = []
    for p in sorted(ex):
        rows += _timeline_rows(scenario, p, ex[p], cols, [EXAMPLE_SEED, ex[p]["kind"], ex[p]["training_seed"] or "NA"])
    return FigureResult(
        f"F09b_timeline_example_{scenario}_seed{EXAMPLE_SEED}", f"Example episode, {scenario}, seed {EXAMPLE_SEED}",
        "Daily values of one real test episode for the training-seed-11 models and balanced_full.",
        fig, [traces["rel"], FROZEN], list(cols), [scenario], show, f"seed = {EXAMPLE_SEED}",
        "none (single episode)", "none", "test (Phase 5)",
        episode_rule=(f"fixed in advance: evaluation seed {EXAMPLE_SEED}; RL models of training seed "
                      f"{EXAMPLE_TRAINING_SEED}; baseline {TIMELINE_BASELINE}; same scenario and seed for all; "
                      f"scenarios {', '.join(EXAMPLE_SCENARIOS)}"),
        tables={f"F09b_timeline_example_{scenario}_seed{EXAMPLE_SEED}.csv":
                (["scenario", "policy", "seed", "policy_kind", "training_seed", "day", *cols], rows)},
        checks={"example_policies": show, "seed": EXAMPLE_SEED})


# ----------------------------------------------------------------------------- A01 MDP diagram


LINE = 0.19  # data units per text line in A01


def _box(ax: Any, x: float, y: float, w: float, h: float, title: str, lines: Sequence[str], color: str,
         dashed: bool = False, fill: str = "white", fs: float = 9.6) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fill, ec=color,
                                lw=1.6, ls=(0, (5, 3)) if dashed else "-", zorder=2))
    ax.text(x + 0.12, y + h - 0.1, title, ha="left", va="top", fontsize=10.5, fontweight="bold", color=color, zorder=3)
    for i, line in enumerate(lines):  # one text per line, so mathtext and plain lines mix safely
        ax.text(x + 0.12, y + h - 0.52 - i * LINE * fs / 8.0, line, ha="left", va="top", fontsize=fs, color=INK,
                zorder=3)


def _arrow(ax: Any, a: tuple[float, float], b: tuple[float, float], color: str = INK_2, text: str = "",
           tx: tuple[float, float] = (0, 0), ha: str = "center") -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color, zorder=4))
    if text:
        ax.text((a[0] + b[0]) / 2 + tx[0], (a[1] + b[1]) / 2 + tx[1], text, ha=ha, va="center", fontsize=9.5,
                color=color, zorder=5, bbox=dict(fc="white", ec="none", pad=0.5))


DIAGRAM_FACTS = {  # every number written in A01, checked against the configuration before drawing
    ("reservoir", "capacity"): 1200, ("towns", "essential"): [120, 100], ("farms", "irrigation_to_moisture"): 700,
    ("farms", "farm_demand_cap"): 700, ("farms", "soil_stress_threshold"): 0.4, ("farms", "overwet_threshold"): 0.9,
    ("farms", "overwet_range"): 0.1, ("farms", "health_daily_growth"): 0.01, ("farms", "health_stress_penalty"): 0.06,
    ("farms", "health_overwet_penalty"): 0.02, ("reward", "w_essential"): 8.0, ("reward", "w_urban"): 1.5,
    ("reward", "w_stress"): 2.0, ("reward", "w_release"): 0.05, ("reward", "release_normalizer"): 800,
    ("reward", "w_spill"): 0.1, ("reward", "spill_normalizer"): 1200, ("reward", "terminal_health"): 4.0,
    ("reward", "terminal_storage"): 0.5, ("reward", "terminal_storage_normalizer"): 1200,
    ("actions", "release_fractions"): [0.35, 0.65, 1.0], ("state_bins", "reservoir"): [350, 750],
    ("state_bins", "soil"): [0.4, 0.75], ("state_bins", "health"): [0.6],
    ("state_bins", "day_phase_starts"): [0, 10, 20, 27], ("state_bins", "urban_optional_pressure"): [120],
}
PROFILE_FACTS = [("balanced", [1, 1, 1, 1]), ("urban_priority", [4, 4, 1, 1]), ("agriculture_priority", [1, 1, 3, 3]),
                 ("farm_A_priority", [1, 1, 4, 1]), ("farm_B_priority", [1, 1, 1, 4])]
SCENARIO_FACTS = {"drought": ("inflow_offset", -120), "heatwave": ("force_weather", "hot"),
                  "urban_demand_spike": ("town_demand_offset", 60)}


def check_diagram_facts(res: Results) -> dict[str, Any]:
    cfg, scen = res.json(DEFAULT_CONFIG), res.json(SCENARIO_CONFIG)
    bad = {f"{a}.{b}": cfg.get(a, {}).get(b) for (a, b), v in DIAGRAM_FACTS.items() if cfg.get(a, {}).get(b) != v}
    bad.update({f"scenarios.{s}.{k}": scen[s].get(k) for s, (k, v) in SCENARIO_FACTS.items() if scen[s].get(k) != v})
    profiles = [(p["name"], p["weights"]) for p in cfg["actions"]["profiles"]]
    if profiles != PROFILE_FACTS or cfg["episode_days"] != DAYS:
        bad["actions.profiles/episode_days"] = (profiles, cfg["episode_days"])
    if bad:
        raise InputError(f"A01 would misstate the configuration: {bad}")
    return {"values_checked": len(DIAGRAM_FACTS) + len(SCENARIO_FACTS) + len(PROFILE_FACTS) + 1,
            "all_match_configuration": True}


def fig_a01(res: Results) -> FigureResult:
    # docs/SPEC.md is the project's internal design specification and is not shipped with the submission
    # (docs/README.md maps its sections to the report), so it is hashed and cited only when present.
    sources = [rel for rel in (SPEC, MDP, DEFAULT_CONFIG, SCENARIO_CONFIG) if rel != SPEC or res.path(rel).is_file()]
    for rel in sources:
        res.sha(rel)
    facts = check_diagram_facts(res)
    fig, ax = plt.subplots(figsize=(15, 8.9), layout="constrained")
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 10)
    ax.axis("off")
    W, A, R, Q, S = COLOR["water"], COLOR["agriculture"], COLOR["warning"], COLOR["qlearning"], COLOR["sarsa"]
    top, h_top = 6.75, 2.85
    _box(ax, 0.2, top, 3.75, h_top, "Exogenous process (per episode seed)", [
        "pre-generated at reset (4 draws per day);",
        "the same for every policy on a given seed,",
        "independent of the agent's actions",
        "weather: Markov chain cool / normal / hot",
        "inflow, rain, evaporation from today's weather",
        "town demand = base + weather extra + noise",
        "scenarios: normal · drought (inflow − 120)",
        "heatwave (always hot) · urban spike (+60)"], W)
    _box(ax, 4.35, top, 3.75, h_top, r"Full environment state $X_t$", [
        "day t = 0 … 29; weather",
        "storage before inflow, inflow, spill",
        "available = min(1,200, storage + inflow)",
        "town A / B demand: total, essential, optional",
        "farm A / B demand (K = 700, cap = 700)",
        "soil moisture A / B, crop health A / B",
        "continuous values; the tabular agent",
        "does not observe them directly"], INK)
    _box(ax, 8.5, top, 3.55, h_top, r"Agent state $s_t = \varphi(X_t)$ (lossy)", [
        "8 binned features → 2,592 states",
        "available water: <350 · 350–749 · ≥750",
        "soil A, soil B: <0.40 · 0.40–0.75 · ≥0.75",
        "health A, health B: <0.60 · ≥0.60",
        "weather: cool · normal · hot",
        "day phase: 0–9 · 10–19 · 20–26 · 27–29",
        "optional demand A + B: <120 · ≥120",
        "only approximately Markov"], S, dashed=True)
    _box(ax, 12.45, top, 3.55, h_top, "Action selection", [
        "Q-table: 2,592 states × 15 actions",
        "training: ε-greedy, ε 0.50 → 0.05",
        "evaluation: greedy (ε = 0), frozen Q",
        r"$a_t$ = 5 · release + profile",
        "release fraction f ∈ {0.35, 0.65, 1.00}",
        "weights (town A, town B, farm A, farm B):",
        "balanced (1,1,1,1) · urban (4,4,1,1)",
        "agriculture (1,1,3,3) · farm A (1,1,4,1)",
        "farm B (1,1,1,4)"], Q, fs=9.2)
    _arrow(ax, (3.95, 8.3), (4.35, 8.3), W)
    _arrow(ax, (8.1, 8.3), (8.5, 8.3), S)
    ax.text(8.3, 8.52, r"$\varphi$", ha="center", fontsize=11, color=S)
    _arrow(ax, (12.05, 8.3), (12.45, 8.3), Q)
    # environment step (allocation, then transition)
    ax.add_patch(FancyBboxPatch((0.2, 0.25), 12.0, 5.55, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#f8fafc",
                                ec=INK_2, lw=1.2, zorder=0))
    ax.text(1.25, 5.7, r"Environment step for action $a_t$ (SPEC §4–6): allocation, then transition", fontsize=10.5,
            fontweight="bold", color=INK, va="top")
    _box(ax, 0.45, 2.05, 1.85, 2.9, "Reservoir", ["capacity 1,200", "available =", "storage + inflow",
                                                  "excess → spill"], W, fill="#e0f2fe", fs=9.2)
    _box(ax, 2.7, 3.3, 2.75, 1.95, "1 · Essential first (hard rule)", [
        "essential demand (≤ 120 A, ≤ 100 B)", "served before the agent's",
        "discretionary action takes effect;", "if water is short: rationed in",
        "proportion, no discretionary water"], R, fs=8.8)
    _box(ax, 2.7, 0.5, 2.75, 2.55, "2 · Discretionary (action)", [
        "remaining = available − essential", r"budget D = min($f$ · remaining,", "    discretionary demand)",
        "weighted water-filling with the", "profile's weights, capped at", "each recipient's demand"], Q, fs=8.8)
    for y, name, sub, col in ((4.3, "Town A", "essential + optional", INK_2), (3.2, "Town B", "essential + optional", INK_2),
                              (1.75, "Farm A", "irrigation", A), (0.5, "Farm B", "irrigation", A)):
        _box(ax, 5.85, y, 1.85, 0.95, name, [sub], col, fs=8.8)
    _arrow(ax, (2.3, 4.3), (2.7, 4.3), W)
    _arrow(ax, (2.3, 2.6), (2.7, 2.3), W)
    _arrow(ax, (5.45, 4.6), (5.85, 4.75), R)
    _arrow(ax, (5.45, 4.0), (5.85, 3.65), R)
    for y in (4.5, 3.4, 2.2, 0.95):
        _arrow(ax, (5.45, 1.75), (5.85, y), Q)
    _box(ax, 8.15, 0.5, 3.85, 4.75, "3 · Transition", [
        "storage after = available − Σ allocations",
        "soil' = clip(soil + x / K + rain − evap)",
        "stress = clip((0.40 − soil') / 0.40)",
        "overwet = clip((soil' − 0.90) / 0.10)",
        "health' = clip(health + 0.01",
        "      − 0.06 · stress − 0.02 · overwet)",
        "next day: pre-generated weather, inflow",
        "and demand noise; spill above capacity",
        "after day 29: terminal (30 decisions);",
        "the terminal state is never bootstrapped"], INK, fs=9.2)
    _arrow(ax, (7.7, 2.6), (8.15, 2.6), INK)
    _box(ax, 12.45, 3.2, 3.55, 2.6, r"Reward $r_t$ (six logged terms)", [
        "− 8 · essential shortfall fraction",
        "− 1.5 · optional urban shortfall fraction",
        "− 2 · mean crop stress",
        "− 0.05 · discretionary release / 800",
        "− 0.10 · spill / 1,200",
        "day 29: + 4 · mean final health",
        "            + 0.5 · final storage / 1,200"], R, fs=9.0)
    _box(ax, 12.45, 0.25, 3.55, 2.65, "Learning update (training only)", [
        r"$s_{t+1} = \varphi(X_{t+1})$",
        r"Q-Learning: $r_t + \gamma\,\mathrm{max}_{a'}\,Q(s_{t+1}, a')$",
        r"SARSA: $r_t + \gamma\, Q(s_{t+1}, a_{t+1})$",
        r"$Q(s_t, a_t) \leftarrow Q + \alpha\,(\mathrm{target} - Q)$",
        "α = 0.01; γ = 0.90 (Q-L.), 0.97 (SARSA)",
        "terminal: target = r (no bootstrap)"], S, fs=9.0)
    _arrow(ax, (12.0, 4.5), (12.45, 4.5), R)
    _arrow(ax, (14.2, 3.2), (14.2, 2.9), S)
    _arrow(ax, (13.0, top), (11.6, 5.8), Q, r"$a_t$ = (f, profile)", tx=(0.95, 0.12), ha="left")
    _arrow(ax, (9.0, 5.25), (7.4, top), INK, r"next day: $X_{t+1}$", tx=(-0.15, 0.1), ha="right")
    _arrow(ax, (0.9, top), (0.9, 4.95), W)
    ax.text(1.0, 6.3, "inflow, weather, demand", ha="left", va="center", fontsize=9.5, color=W)
    ax.plot([16.0, 16.25, 16.25], [1.55, 1.55, 7.6], color=S, lw=1.4, zorder=4)
    _arrow(ax, (16.25, 7.6), (16.0, 7.6), S)
    ax.text(16.33, 4.6, "updates Q", rotation=90, ha="left", va="center", fontsize=9.5, color=S)
    _title(fig, "A01 · SmartWater MDP: environment, agent representation and one decision step (SPEC §3–7, MDP.md)")
    _note(fig, [
        "Solid boxes: the environment, with continuous quantities. Dashed box: the agent's discrete, lossy view of it; "
        "the agent selects actions and learns only on s_t. Essential water is allocated by rule before the action takes "
        "effect; the action only sets the discretionary release fraction and the priority weights. Exogenous conditions "
        "are pre-generated per seed, so all policies face the same weather, inflow and town demand on a given seed. "
        f"Every number shown was checked against configs/default.json and configs/scenarios.json "
        f"({facts['values_checked']} values); the diagram adds no element that the implementation lacks.",
    ])
    return FigureResult(
        "A01_mdp_architecture", "MDP and architecture diagram",
        "Static explanatory diagram of the environment, the agent's state encoding, action selection, essential-priority "
        "and discretionary allocation, transition, reward and learning update.",
        fig, sources, [], list(SCENARIOS), list(ALGORITHMS), "none", "none",
        "none", "specification", tables={}, checks={"diagram_values_vs_configuration": facts})


# ----------------------------------------------------------------------------- orchestration


def check_output_dir(out: Path, root: Path = ROOT) -> Path:
    """Refuse the outputs of earlier phases (inside or above them) and an earlier visualisation run."""
    out = Path(out)
    if out.is_symlink():
        raise ValueError(f"refusing a symbolic link as output: {out}")
    resolved = out.resolve()
    for phase in PROTECTED_PHASES:
        protected = (Path(root) / "outputs" / phase).resolve()
        if resolved == protected or protected in resolved.parents or resolved in protected.parents:
            raise ValueError(f"refusing to write into or above the outputs of an earlier phase: {protected}")
    for name in ("figures", "figure_data", "visualisation_manifest.json"):
        if (resolved / name).exists():
            raise FileExistsError(f"{resolved / name} exists: refusing to overwrite an earlier visualisation run")
    return resolved


def hash_protected(root: Path) -> dict[str, dict[str, str]]:
    out = {}
    for phase in PROTECTED_PHASES:
        base = Path(root) / "outputs" / phase
        if base.is_dir():
            out[phase] = {p.relative_to(base).as_posix(): sha256_file(p) for p in sorted(base.rglob("*")) if p.is_file()}
    return out


def source_hash(root: Path) -> str:
    """The project source hash, computed exactly as ``smartwater.evaluate.source_hash`` (checked by a test)."""
    digest = hashlib.sha256()
    for path in sorted(list((root / "smartwater").glob("*.py")) + list((root / "configs").glob("*.json"))):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def original_sources(res: Results) -> dict[str, Any]:
    recorded = res.json(FROZEN)["source_files"]
    changed = {p: "missing" for p in recorded if not res.path(p).is_file()}
    changed.update({p: "changed" for p, h in recorded.items() if res.path(p).is_file() and sha256_text(res.path(p)) != h})
    now = sorted(p.relative_to(res.root).as_posix() for d in ("smartwater", "tests") for p in (res.root / d).glob("*.py"))
    return {"files_recorded_by_phase5": len(recorded), "unchanged": not changed, "changed_or_missing": changed,
            "added_since_phase5": [p for p in now if p not in recorded],
            "phase5_source_hash": res.json(FROZEN)["source_hash"], "source_hash_now": source_hash(res.root)}


def figure_builders(res: Results) -> list[tuple[str, Callable[[], FigureResult]]]:
    builders: list[tuple[str, Callable[[], FigureResult]]] = [
        ("F01", lambda: fig_f01(res)),
        ("F02a", lambda: fig_f02(res, PRIMARY, "a")),
        ("F02b", lambda: fig_f02(res, "undiscounted_return", "b")),
        ("F03a", lambda: fig_f03a(res)),
        ("F03b", lambda: fig_f03b(res)),
        ("F04", lambda: fig_f04(res)),
        ("F05", lambda: fig_f05(res)),
        ("F06a", lambda: fig_f06a(res)),
        ("F06b", lambda: fig_f06b(res)),
        ("F07a", lambda: fig_f07a(res)),
        ("F07b", lambda: fig_f07b(res)),
        ("F07c", lambda: fig_f07c(res)),
        ("F08a", lambda: fig_f08a(res)),
        ("F08b", lambda: fig_f08b(res)),
    ]
    traces: dict[str, dict[str, Any]] = {}

    def tr(sc: str) -> dict[str, Any]:
        if sc not in traces:
            traces[sc] = daily_traces(res, sc)
        return traces[sc]

    for sc in SCENARIOS:
        builders.append((f"F09a_{sc}", lambda sc=sc: fig_f09_mean(res, sc, tr(sc))))
    for sc in EXAMPLE_SCENARIOS:
        builders.append((f"F09b_{sc}", lambda sc=sc: fig_f09_example(res, sc, tr(sc))))
    builders.append(("A01", lambda: fig_a01(res)))
    return builders


def versions() -> dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform()}


def save_figure(fr: FigureResult, out: Path, res: Results) -> dict[str, Any]:
    fig_dir, data_dir = out / "figures", out / "figure_data"
    png, svg = fig_dir / f"{fr.fid}.png", fig_dir / f"{fr.fid}.svg"
    _finalize(fr.fig)
    fr.fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.15, metadata={"Software": None})
    fr.fig.savefig(svg, bbox_inches="tight", pad_inches=0.15, metadata={"Date": None, "Creator": None})
    plt.close(fr.fig)
    csvs = []
    for name, (header, rows) in fr.tables.items():
        path = data_dir / name
        write_csv(path, header, rows)
        csvs.append({"path": path.relative_to(out).as_posix(), "rows": len(rows), "sha256": sha256_file(path)})
    return {
        "id": fr.fid, "title": fr.title, "description": fr.description, "data_split": fr.data_split,
        "sources": [{"path": s, "sha256": res.sha(s)} for s in dict.fromkeys(fr.sources)],
        "metrics": fr.metrics, "scenarios": fr.scenarios, "policies": fr.policies, "filters": fr.filters,
        "aggregation": fr.aggregation, "interval": fr.interval, "episode_selection_rule": fr.episode_rule,
        "figure_data": csvs, "png": png.relative_to(out).as_posix(), "svg": svg.relative_to(out).as_posix(),
        "png_sha256": sha256_file(png), "svg_sha256": sha256_file(svg), "checks": fr.checks,
        "reproduce": COMMAND, "versions": versions(),
    }


def generate(out: Path, root: Path = ROOT, only: Sequence[str] | None = None) -> dict[str, Any]:
    out = check_output_dir(out, root)
    res = Results(root)
    before = hash_protected(root)
    inputs = validate_inputs(res)
    _style()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "figure_data").mkdir(parents=True, exist_ok=True)
    entries = []
    skipped = []
    for key, build in figure_builders(res):
        if only and not any(key == o or key.startswith(o) for o in only):
            continue
        if key.startswith("F09") and not (root / DAILY.format(key.split("_", 1)[1])).is_file():
            # The raw per-day traces (~42 MB) are not shipped with the submission. The F09 figures and the data behind
            # them are already saved in outputs/phase6; regenerate the traces with the Phase 5 evaluation to rebuild them.
            skipped.append(key)
            print(f"  {key}: skipped (daily trace {DAILY.format(key.split('_', 1)[1])} not present)")
            continue
        fr = build()
        entries.append(save_figure(fr, out, res))
        print(f"  {fr.fid}")
    after = hash_protected(root)
    if before != after:
        raise RuntimeError("the outputs of an earlier phase changed while the figures were generated")
    preflight = out / "preflight" / "hashes_before.json"
    matches_preflight = None
    if preflight.is_file():
        matches_preflight = json.loads(preflight.read_text(encoding="utf-8")) == after
    manifest = {
        "phase": "6A", "protocol": "PHASE6A_INSTRUCTIONS_HE.md v1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": COMMAND if not only else f"{COMMAND} --only {','.join(only)}", "partial": bool(only),
        "versions": versions(), "inputs": inputs,
        "no_training_or_simulation": ("smartwater.visualize reads saved files only; it imports no environment, agent, "
                                      "training or evaluation module of the package"),
        "original_sources": original_sources(res),
        "earlier_outputs": {"files": {k: len(v) for k, v in after.items()}, "unchanged_during_run": True,
                            "equal_to_preflight_record": matches_preflight},
        "figures": entries,
        "skipped_missing_daily_traces": skipped,
    }
    (out / "visualisation_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase 6A academic figures from saved results (no training, no simulation)")
    ap.add_argument("--out", default="outputs/phase6", help="output directory (default outputs/phase6)")
    ap.add_argument("--only", default="", help="comma-separated figure keys for a partial run (e.g. F01,F04)")
    args = ap.parse_args(argv)
    only = [o.strip() for o in args.only.split(",") if o.strip()] or None
    manifest = generate(Path(args.out), ROOT, only)
    print(f"{len(manifest['figures'])} figures written to {args.out}; earlier outputs unchanged; "
          f"original sources unchanged: {manifest['original_sources']['unchanged']}")
    if manifest["skipped_missing_daily_traces"]:
        print(f"{len(manifest['skipped_missing_daily_traces'])} F09 timeline figures skipped because the daily traces are "
              "not present; the saved versions are in outputs/phase6/figures and outputs/phase6/figure_data")


if __name__ == "__main__":
    main()
