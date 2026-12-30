"""Static Matplotlib figures for Phase 1.5 diagnostics (PNG, report-ready).

Palette: the validated default categorical order (blue, then orange); text in
neutral ink; recessive grid. At most two series per panel, each directly
labelled or titled, so identity never relies on colour alone.

Compare two diagnostic runs (e.g. original vs candidate)::

    python -m smartwater.plots compare --a outputs/diagnostics/original --label-a "K=250 (original)" \
        --b outputs/diagnostics/candidate_K700 --label-b "K=700 (candidate)" --out outputs/figures

Learning curves of trained agents::

    python -m smartwater.plots curves outputs/models/*_curve.csv --out outputs/figures/learning_curves.png
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import Config  # noqa: E402
from .evaluate import read_trace_csv  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e6e5e0"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # categorical slots 1-4 (validated; 3-4 need direct labels)

BASELINES = ("balanced_conservative", "urban_full", "random_policy", "heuristic_rule", "myopic_greedy")
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


# --------------------------------------------------------------------------- per-run figures


def mean_by_day(trace_path: Path, policy: str, column: str) -> list[float]:
    sums: dict[int, float] = defaultdict(float)
    counts: dict[int, int] = defaultdict(int)
    for row in read_trace_csv(trace_path):
        if row["policy"] == policy:
            day = int(row["day"])
            sums[day] += float(row[column])
            counts[day] += 1
    return [sums[d] / counts[d] for d in sorted(sums)]


def paired_bars(ax: Any, rows: Sequence[dict[str, Any]], scenario: str, labels: Sequence[str], colors: Sequence[str]) -> None:
    """Horizontal bars of mean paired return difference vs balanced_full (+/- 1 std err)."""
    n = len(rows)
    height = 0.8 / n
    for k, (table, label, color) in enumerate(zip(rows, labels, colors)):
        lookup = {r["policy"]: r for r in table if r["scenario"] == scenario}
        ys = [i + (k - (n - 1) / 2) * height for i in range(len(BASELINES))]
        means = [lookup[b]["mean_diff_vs_reference"] for b in BASELINES]
        errs = [lookup[b]["std_err"] for b in BASELINES]
        ax.barh(ys, means, height=height * 0.88, color=color, label=label, edgecolor=SURFACE, linewidth=1)
        ax.errorbar(means, ys, xerr=errs, fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(BASELINES)))
    ax.set_yticklabels(BASELINES)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(scenario)


def diagnostics_figures(cfg: Config, out: Path, result: dict[str, Any]) -> list[Path]:
    """Figures for one diagnostics run (written to ``out/figures``)."""
    _style()
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=False)
    for ax, scenario in zip(axes.flat, SCENARIOS):
        paired_bars(ax, [result["paired_vs_balanced_full"]], scenario, ["paired"], SERIES[:1])
        ax.set_xlabel("return difference vs balanced_full (mean ± 1 s.e.)")
    fig.suptitle("Baselines vs balanced_full on identical calibration seeds", color=INK, fontsize=12)
    fig.tight_layout()
    path = fig_dir / "paired_returns_vs_balanced_full.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    if all((out / f"daily_{s}.csv.gz").exists() for s in SCENARIOS):
        paths.append(scenario_trajectories(cfg, out, fig_dir))

    trace = out / "daily_normal.csv.gz"
    if trace.exists():
        fig, ax = plt.subplots(figsize=(8, 4))
        available = mean_by_day(trace, "balanced_full", "available")
        ax.plot(range(len(available)), available, color=SERIES[0], linewidth=2)
        ax.axhline(cfg.capacity, color=MUTED, linestyle="--", linewidth=1)
        ax.text(0, cfg.capacity, " capacity", va="bottom", color=INK_2, fontsize=8.5)
        essential = sum(cfg.essential)
        ax.axhline(essential, color=MUTED, linestyle=":", linewidth=1)
        ax.text(0, essential, " essential demand", va="bottom", color=INK_2, fontsize=8.5)
        ax.set_ylim(0, cfg.capacity * 1.08)
        ax.set_xlabel("day")
        ax.set_ylabel("available water (units)")
        ax.set_title("Mean available water by day — balanced_full, normal scenario")
        fig.tight_layout()
        path = fig_dir / "reservoir_by_day_normal.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def scenario_trajectories(cfg: Config, out: Path, fig_dir: Path, policy: str = "balanced_full") -> Path:
    """Mean daily storage, crop health and cumulative essential shortfall per scenario (one policy)."""
    panels = (
        ("available", "available water (units)", False),
        ("health_mean", "mean crop health (0-1)", False),
        ("essential_unmet", "cumulative essential shortfall (units)", True),
    )
    data: dict[str, dict[str, list[float]]] = {}
    for scenario in SCENARIOS:
        rows = [r for r in read_trace_csv(out / f"daily_{scenario}.csv.gz") if r["policy"] == policy]
        by_day: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_day[int(r["day"])].append(r)
        days = sorted(by_day)
        series = {
            "available": [sum(float(r["available"]) for r in by_day[d]) / len(by_day[d]) for d in days],
            "health_mean": [sum((float(r["health_after_A"]) + float(r["health_after_B"])) / 2 for r in by_day[d]) / len(by_day[d]) for d in days],
            "essential_unmet": [sum(float(r["essential_unmet"]) for r in by_day[d]) / len(by_day[d]) for d in days],
        }
        data[scenario] = series
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (key, label, cumulative) in zip(axes, panels):
        ends: list[tuple[float, str]] = []
        for scenario, color in zip(SCENARIOS, SERIES):
            values = data[scenario][key]
            if cumulative:
                running, acc = [], 0.0
                for v in values:
                    acc += v
                    running.append(acc)
                values = running
            ax.plot(range(len(values)), values, color=color, linewidth=2, label=scenario)
            ends.append((values[-1], scenario))
        # Direct end labels; endpoints closer than 4 % of the value range share one label.
        span = (max(v for v, _ in ends) - min(v for v, _ in ends)) or 1.0
        groups: list[list[tuple[float, str]]] = []
        for value, name in sorted(ends):
            if groups and value - groups[-1][-1][0] < 0.04 * max(span, 1.0 if key == "health_mean" else span):
                groups[-1].append((value, name))
            else:
                groups.append([(value, name)])
        last_day = len(data[SCENARIOS[0]][key]) - 1
        for group in groups:
            y = sum(v for v, _ in group) / len(group)
            ax.text(last_day + 0.4, y, ", ".join(n for _, n in group), color=INK_2, fontsize=8, va="center")
        if key == "available":
            ax.axhline(cfg.capacity, color=MUTED, linestyle="--", linewidth=1)
            ax.set_ylim(0, cfg.capacity * 1.05)
        if key == "health_mean":
            ax.set_ylim(0, 1.05)
        ax.set_xlim(0, 40)
        ax.set_xlabel("day")
        ax.set_title(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(f"{policy}: mean daily trajectories by scenario (calibration seeds)", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path = fig_dir / "scenario_trajectories.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- sensitivity sweep


def sensitivity_figure(rows: Sequence[dict[str, Any]], out: Path) -> Path:
    _style()
    ks = [r["K"] for r in rows]
    panels = [
        ("C3_low_value", "C3  scarcity days (share)", [(0.10, ">= 0.10"), (0.60, "<= 0.60")]),
        ("C4_value", "C4  spill days (share)", [(0.33, "<= 0.33")]),
        ("C5_value", "C5  days where actions differ (share)", [(0.25, ">= 0.25")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    passing = [r["K"] for r in rows if r["all_pass"]]
    for ax, (key, title, thresholds) in zip(axes, panels):
        values = [r[key] for r in rows]
        ax.plot(ks, values, color=SERIES[0], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        for threshold, label in thresholds:
            ax.axhline(threshold, color=MUTED, linestyle="--", linewidth=1)
            ax.text(ks[-1], threshold, f"{label} ", ha="right", va="bottom", color=INK_2, fontsize=8.5)
        if passing:
            ax.axvline(min(passing), color=INK_2, linestyle=":", linewidth=1)
        ax.set_ylim(0, 1)
        ax.set_xticks(ks)
        ax.set_xlabel("irrigation_to_moisture K (farm cap = K)")
        ax.set_title(title)
    if passing:
        axes[0].text(min(passing), 0.95, f"smallest K passing all: {min(passing):g} ", color=INK_2, fontsize=8.5,
                     va="top", ha="right")
    fig.suptitle("Pre-registered criteria vs K — balanced_full, normal scenario, calibration seeds", color=INK, fontsize=12)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sensitivity_criteria.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- two-run comparison


def compare_runs(a: Path, b: Path, label_a: str, label_b: str, out: Path) -> list[Path]:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    meta_a = json.loads((a / "run_metadata.json").read_text(encoding="utf-8"))
    capacity = meta_a["config"]["reservoir"]["capacity"]
    essential = sum(meta_a["config"]["towns"]["essential"])

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for run, label, color in ((a, label_a, SERIES[0]), (b, label_b, SERIES[1])):
        values = mean_by_day(run / "daily_normal.csv.gz", "balanced_full", "available")
        ax.plot(range(len(values)), values, color=color, linewidth=2, label=label)
        ax.text(len(values) - 1, values[-1], f" {label}", color=INK_2, fontsize=8.5, va="center")
    ax.axhline(capacity, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0, capacity, " capacity", va="bottom", color=INK_2, fontsize=8.5)
    ax.axhline(essential, color=MUTED, linestyle=":", linewidth=1)
    ax.text(0, essential, " essential demand", va="bottom", color=INK_2, fontsize=8.5)
    ax.set_ylim(0, capacity * 1.08)
    ax.set_xlim(0, 36)
    ax.set_xlabel("day")
    ax.set_ylabel("available water (units)")
    ax.set_title("Mean available water by day — balanced_full, normal scenario")
    ax.legend(loc="lower left")
    fig.tight_layout()
    path = out / "compare_reservoir_by_day.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    def paired(run: Path) -> list[dict[str, Any]]:
        from .evaluate import read_trace_csv as read

        rows = read(run / "paired_vs_balanced_full.csv")
        for r in rows:
            r["mean_diff_vs_reference"] = float(r["mean_diff_vs_reference"])
            r["std_err"] = float(r["std_err"])
        return rows

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, scenario in zip(axes.flat, SCENARIOS):
        paired_bars(ax, [paired(a), paired(b)], scenario, [label_a, label_b], SERIES)
        ax.set_xlabel("return difference vs balanced_full (mean ± 1 s.e.)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Baselines vs balanced_full on identical calibration seeds", color=INK, fontsize=12)
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out / "compare_paired_returns.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths


# --------------------------------------------------------------------------- learning curves


def learning_curves(curve_paths: Sequence[Path], labels: Sequence[str], out_path: Path, window: int | None = None) -> Path:
    """Training return (moving average, epsilon-greedy behaviour) and tabular states visited, up to 4 runs."""
    if len(curve_paths) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} curves per figure")
    _style()
    from .train import moving_average

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ends: list[list[tuple[float, str]]] = [[], []]
    n_max = 1
    for path, label, color in zip(curve_paths, labels, SERIES):
        rows = read_trace_csv(Path(path))
        returns = [float(r["undiscounted_return"]) for r in rows]
        states = [int(r["states_visited"]) for r in rows]
        w = window or max(1, min(100, len(returns) // 10))
        ma = moving_average(returns, w)
        x = list(range(1, len(returns) + 1))
        n_max = max(n_max, len(x))
        axes[0].plot(x[w - 1:], ma[w - 1:], color=color, linewidth=2, label=label)
        axes[1].plot(x, states, color=color, linewidth=2, label=label)
        ends[0].append((ma[-1], label))
        ends[1].append((float(states[-1]), label))
        axes[0].set_title(f"training return, {w}-episode moving average (ε-greedy behaviour)")
    for ax, panel_ends in zip(axes, ends):  # direct end labels; coinciding endpoints share one label
        lo, hi = ax.get_ylim()
        groups: list[list[tuple[float, str]]] = []
        for value, name in sorted(panel_ends):
            if groups and value - groups[-1][-1][0] < 0.04 * (hi - lo):
                groups[-1].append((value, name))
            else:
                groups.append([(value, name)])
        for group in groups:
            ax.text(n_max * 1.01, sum(v for v, _ in group) / len(group), " " + ", ".join(n for _, n in group),
                    color=INK_2, fontsize=8, va="center")
        ax.set_xlim(0, n_max * 1.22)
        ax.set_xlabel("training episode")
    axes[0].set_ylabel("undiscounted 30-day return")
    axes[1].set_title("distinct tabular states visited")
    axes[1].set_ylabel("states (of 2,592)")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=min(4, len(lbls)), bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- Phase 4A


AGENT_SERIES = {"qlearning": ("Q-Learning", SERIES[0]), "sarsa": ("SARSA", SERIES[1])}


def _f(value: Any) -> float:
    return float("nan") if value in ("", None) else float(value)


def _end_labels(ax: Any, ends: Sequence[tuple[float, str]], x: float, min_gap: float = 0.04) -> None:
    """Direct labels at the right end of lines; endpoints closer than ``min_gap`` of the y-range share a label."""
    lo, hi = ax.get_ylim()
    groups: list[list[tuple[float, str]]] = []
    for value, name in sorted(ends):
        if groups and value - groups[-1][-1][0] < min_gap * (hi - lo):
            groups[-1].append((value, name))
        else:
            groups.append([(value, name)])
    for group in groups:
        ax.text(x, sum(v for v, _ in group) / len(group), " " + ", ".join(n for _, n in group),
                color=INK_2, fontsize=8, va="center")


def _header(fig: Any, title: str, handles: Sequence[Any], labels: Sequence[str], ncol: int) -> None:
    """Title on top, legend directly below it, panels below both (fixed bands in inches)."""
    h = fig.get_figheight()
    fig.suptitle(title, color=INK, fontsize=12, y=1 - 0.1 / h, va="top")
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1 - 0.38 / h))
    fig.tight_layout()  # also keeps the panels clear of the suptitle and the figure legend
    top = fig.subplotpars.top
    if top > 1 - 0.95 / h:  # older Matplotlib ignores figure legends: reserve the bands explicitly
        fig.subplots_adjust(top=1 - 0.95 / h)


def _x_episodes(ax: Any, x_end: float, room: float) -> None:
    """x-axis from 0 with ticks only up to the last episode; ``room`` leaves space for end labels."""
    ax.set_xlim(0, x_end * room)
    ax.set_xticks([t for t in range(0, int(x_end) + 1, 2000)] or [0, x_end])


def _band(ax: Any, x: Sequence[float], mean: Sequence[float], se: Sequence[float], color: str, label: str) -> None:
    ax.fill_between(x, [m - s for m, s in zip(mean, se)], [m + s for m, s in zip(mean, se)], color=color, alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=2, label=label, marker="o", markersize=3.5,
            markeredgecolor=SURFACE, markeredgewidth=0.8)


def phase4a_figures(out: Path, window: int = 200) -> list[Path]:
    """All Phase 4A figures, rebuilt from the files written by ``smartwater.learning_diagnostics``."""
    from .train import moving_average

    _style()
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
    algos = [a for a in AGENT_SERIES if a in meta["models"]]
    curves = {a: read_trace_csv(out / "models" / f"{meta['models'][a]['name']}_curve.csv") for a in algos}
    periodic = read_trace_csv(out / "periodic_eval.csv")
    paths: list[Path] = []
    decay_end = round(meta["hyperparameters"]["decay_fraction"] * meta["episodes"])

    # 1. Training-policy curves, raw and normalised by balanced_full on the same seeds.
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    n_max = 1
    ends: list[list[tuple[float, str]]] = [[], []]
    for i, a in enumerate(algos):
        label, color = AGENT_SERIES[a]
        rows = curves[a]
        x = list(range(1, len(rows) + 1))
        n_max = max(n_max, len(x))
        w = min(window, len(rows))
        raw = moving_average([_f(r["discounted_return_ref"]) for r in rows], w)
        norm = moving_average([_f(r["normalized_discounted_return_ref"]) for r in rows], w)
        axes[0].plot(x[w - 1:], raw[w - 1:], color=color, linewidth=2, label=label)
        axes[1].plot(x[w - 1:], norm[w - 1:], color=color, linewidth=2, label=label)
        ends[0].append((raw[-1], label))
        ends[1].append((norm[-1], label))
        if i == 0:  # identical training seeds for both agents, so one reference curve
            ref = moving_average([_f(r["balanced_full_discounted_return_ref"]) for r in rows], w)
            axes[0].plot(x[w - 1:], ref[w - 1:], color=INK_2, linewidth=1.5, linestyle="--", label="balanced_full (same seeds)")
            ends[0].append((ref[-1], "balanced_full"))
    axes[1].axhline(0, color=INK_2, linewidth=1)
    axes[0].set_title(f"raw: discounted return (γ_ref), {window}-episode moving average")
    axes[1].set_title("normalised: agent − balanced_full on the same episode")
    axes[0].set_ylabel("discounted return (γ_ref = 0.97)")
    axes[1].set_ylabel("return difference")
    for ax, e in zip(axes, ends):
        ax.axvline(decay_end, color=MUTED, linestyle=":", linewidth=1)
        ax.text(decay_end, ax.get_ylim()[0], " ε reaches 0.05", color=INK_2, fontsize=8, va="bottom")
        _x_episodes(ax, n_max, 1.2)
        ax.set_xlabel("training episode")
        _end_labels(ax, e, n_max * 1.01)
    handles, labels = axes[0].get_legend_handles_labels()
    _header(fig, "Training policy (ε-greedy, Q updated online) — normal scenario, training seed 11", handles, labels, 3)
    paths.append(fig_dir / "training_curves.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    def series(a: str, scenario: str, key: str) -> tuple[list[float], list[float], list[float]]:
        rows = [r for r in periodic if r["algorithm"] == a and r["scenario"] == scenario]
        rows.sort(key=lambda r: int(r["episodes_trained"]))
        return ([int(r["episodes_trained"]) for r in rows], [_f(r[f"{key}_mean"]) for r in rows], [_f(r[f"{key}_se"]) for r in rows])

    # 2. Greedy-policy curves in normal, raw and normalised.
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ends = [[], []]
    x_end = 1
    for a in algos:
        label, color = AGENT_SERIES[a]
        x, m, s = series(a, "normal", "discounted_return_ref")
        _band(axes[0], x, m, s, color, label)
        ends[0].append((m[-1], label))
        x, m, s = series(a, "normal", f"diff_vs_balanced_full_discounted_return_ref")
        _band(axes[1], x, m, s, color, label)
        ends[1].append((m[-1], label))
        x_end = max(x_end, x[-1])
    ref_level = _f(next(r for r in periodic if r["scenario"] == "normal")["balanced_full_discounted_return_ref_mean"])
    axes[0].hlines(ref_level, 0, x_end, color=INK_2, linestyle="--", linewidth=1.5, label="balanced_full")
    ends[0].append((ref_level, "balanced_full"))
    axes[1].axhline(0, color=INK_2, linewidth=1)
    axes[0].set_title("raw: mean greedy return ± 1 s.e.")
    axes[1].set_title("normalised: agent − balanced_full, paired per seed ± 1 s.e.")
    axes[0].set_ylabel("discounted return (γ_ref = 0.97)")
    axes[1].set_ylabel("return difference")
    for ax, e in zip(axes, ends):
        _x_episodes(ax, x_end, 1.2)
        ax.set_xlabel("training episodes completed")
        _end_labels(ax, e, x_end * 1.01)
    handles, labels = axes[0].get_legend_handles_labels()
    _header(fig, "Greedy policy (ε = 0, frozen Q) every 250 episodes — normal, development seeds 50100–50199",
            handles, labels, 3)
    paths.append(fig_dir / "greedy_curves_normal.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 3. Normalised greedy curves in all four scenarios.
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6))
    for ax, scenario in zip(axes.flat, SCENARIOS):
        e = []
        for a in algos:
            label, color = AGENT_SERIES[a]
            x, m, s = series(a, scenario, "diff_vs_balanced_full_discounted_return_ref")
            _band(ax, x, m, s, color, label)
            e.append((m[-1], label))
        ax.axhline(0, color=INK_2, linewidth=1)
        _x_episodes(ax, x_end, 1.2)
        ax.set_title(scenario + (" (Extreme Stress Test)" if scenario == "heatwave" else ""))
        ax.set_xlabel("training episodes completed")
        ax.set_ylabel("agent − balanced_full")
        _end_labels(ax, e, x_end * 1.01)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    _header(fig, "Greedy policy vs balanced_full by scenario (discounted return, paired per seed ± 1 s.e.; trained on normal only)",
            handles, labels, 2)
    paths.append(fig_dir / "greedy_vs_balanced_full_by_scenario.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 4. Coverage: states visited in training; untried-action rate of the greedy policy by scenario.
    fig, axes = plt.subplots(1, 1 + len(algos), figsize=(5.2 * (1 + len(algos)), 4.3))
    e = []
    for a in algos:
        label, color = AGENT_SERIES[a]
        states = [int(r["states_visited"]) for r in curves[a]]
        axes[0].plot(range(1, len(states) + 1), states, color=color, linewidth=2, label=label)
        e.append((float(states[-1]), label))
    axes[0].set_title("distinct states visited in training")
    axes[0].set_ylabel("states (of 2,592)")
    axes[0].set_xlabel("training episode")
    _x_episodes(axes[0], n_max, 1.3)
    axes[0].legend(loc="lower right")
    _end_labels(axes[0], e, n_max * 1.01)
    for ax, a in zip(axes[1:], algos):
        e = []
        for scenario, color in zip(SCENARIOS, SERIES):
            x, m, _ = series(a, scenario, "untried_action_rate")
            ax.plot(x, m, color=color, linewidth=2, label=scenario)
            e.append((m[-1], scenario))
        ax.set_ylim(0, 1.02)
        _x_episodes(ax, x_end, 1.45)
        ax.set_title(f"{AGENT_SERIES[a][0]}: greedy decisions on never-tried actions")
        ax.set_ylabel("share of decisions")
        ax.set_xlabel("training episodes completed")
        _end_labels(ax, e, x_end * 1.01)
    handles, labels = axes[1].get_legend_handles_labels()
    _header(fig, "State-action coverage (zero-initialised Q; periodic greedy evaluation on seeds 50100–50199)",
            handles, labels, 4)
    paths.append(fig_dir / "coverage.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 5. End-of-training paired comparisons (discounted return), all four scenarios.
    comps = [r for r in read_trace_csv(out / "paired_comparisons.csv")
             if r["metric"] == "discounted_return_ref" and r["comparator_group"] != "other agent"]
    comparators = list(dict.fromkeys(r["comparator"] for r in comps))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    height = 0.8 / max(1, len(algos))
    for ax, scenario in zip(axes.flat, SCENARIOS):
        for k, a in enumerate(algos):
            label, color = AGENT_SERIES[a]
            lookup = {r["comparator"]: r for r in comps if r["scenario"] == scenario and r["agent"] == a}
            ys = [i + (k - (len(algos) - 1) / 2) * height for i in range(len(comparators))]
            means = [_f(lookup[c]["mean_diff"]) for c in comparators]
            errs = [_f(lookup[c]["se_diff"]) for c in comparators]
            ax.barh(ys, means, height=height * 0.88, color=color, label=label, edgecolor=SURFACE, linewidth=1)
            ax.errorbar(means, ys, xerr=errs, fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.set_yticks(range(len(comparators)))
        ax.set_yticklabels(comparators)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(scenario + (" (Extreme Stress Test)" if scenario == "heatwave" else ""))
        ax.set_xlabel("agent − baseline, discounted return (mean ± 1 s.e.)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    _header(fig, "After 8,000 episodes: agents vs baselines on development seeds 50000–50099 (right of 0 = agent better)",
            handles, labels, 2)
    paths.append(fig_dir / "final_paired_comparisons.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- Phase 4B

DIVERGING = ("#e34948", "#f0efec", "#2a78d6")  # red (agent worse) - neutral gray - blue (agent better)


def _luminance(rgb: Sequence[float]) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def phase4b_figures(out: Path) -> list[Path]:
    """Phase 4B figures, rebuilt from ``tuning_summary.csv`` and ``per_run_summary.csv``."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Rectangle

    _style()
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    configs = read_trace_csv(out / "tuning_summary.csv")
    runs = read_trace_csv(out / "per_run_summary.csv")
    algos = [a for a in AGENT_SERIES if any(c["algorithm"] == a for c in configs)]
    alphas = sorted({float(c["alpha"]) for c in configs})
    gammas = sorted({float(c["gamma"]) for c in configs})
    by_key = {(c["algorithm"], float(c["alpha"]), float(c["gamma"])): c for c in configs}
    has = lambda c, k: c.get(k) not in ("", None)  # noqa: E731
    paths: list[Path] = []

    # 1. α × γ grid per algorithm: mean greedy return − balanced_full (normal, validation).
    vals = [abs(_f(c["diff_vs_balanced_full_normal_mean"])) for c in configs if has(c, "diff_vs_balanced_full_normal_mean")]
    lim = max(vals) if vals else 1.0
    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    norm = Normalize(-lim, lim)
    fig, axes = plt.subplots(1, len(algos), figsize=(5.2 * len(algos) + 1.2, 4.6), squeeze=False)
    for ax, a in zip(axes[0], algos):
        for i, al in enumerate(alphas):
            for j, g in enumerate(gammas):
                c = by_key.get((a, al, g))
                if c is None or not has(c, "diff_vs_balanced_full_normal_mean"):
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor=GRID, edgecolor=SURFACE, linewidth=2))
                    reason = "not run" if c is None else "n/a: incomplete"
                    ax.text(j + 0.5, i + 0.5, reason, ha="center", va="center", fontsize=9, color=INK_2)
                    continue
                v, se = _f(c["diff_vs_balanced_full_normal_mean"]), _f(c["diff_vs_balanced_full_normal_se"])
                face = cmap(norm(v))
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=face, edgecolor=SURFACE, linewidth=2))
                rejected = c.get("gate_rejected") == "True"
                if rejected:
                    ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fill=False, hatch="///", edgecolor=INK_2, linewidth=0))
                if c.get("selected") == "True":
                    ax.add_patch(Rectangle((j + 0.05, i + 0.05), 0.9, 0.9, fill=False, edgecolor=INK, linewidth=2.6))
                status = "selected" if c.get("selected") == "True" else ("gate ✗" if rejected else "")
                ink = "#ffffff" if _luminance(face) < 0.33 else INK
                ax.text(j + 0.5, i + 0.42, f"{v:+.3f}", ha="center", va="center", fontsize=11, color=ink, fontweight="bold")
                ax.text(j + 0.5, i + 0.62, f"± {se:.3f}" + (f"\n{status}" if status else ""), ha="center", va="top",
                        fontsize=8.5, color=ink)
        ax.set_xlim(0, len(gammas))
        ax.set_ylim(len(alphas), 0)
        ax.set_xticks([j + 0.5 for j in range(len(gammas))])
        ax.set_xticklabels([f"{g:g}" for g in gammas])
        ax.set_yticks([i + 0.5 for i in range(len(alphas))])
        ax.set_yticklabels([f"{al:g}" for al in alphas])
        ax.set_xlabel("training γ")
        ax.set_ylabel("step size α")
        ax.set_title(AGENT_SERIES[a][0])
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Mean greedy return − balanced_full, normal, validation seeds (3 runs × 100 seeds; ± 1 s.e. over seeds)",
                 color=INK, fontsize=11.5, y=0.985)
    fig.text(0.5, 0.015, "blue = agent better, red = worse · hatched = rejected by the drought safety gate · "
             "outlined = selected · n/a = incomplete (no value)", ha="center", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 0.9, 0.93))
    cax = fig.add_axes((0.915, 0.18, 0.015, 0.6))
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax).set_label("return difference (γ_ref = 0.97)", color=INK_2)
    paths.append(fig_dir / "grid_alpha_gamma.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 2. Results per training seed (run means) with the configuration mean ± 1 s.e.
    fig, axes = plt.subplots(1, len(algos), figsize=(6.6 * len(algos), 4.6), squeeze=False, sharey=True)
    markers = {11: "o", 12: "s", 13: "^"}
    for ax, a in zip(axes[0], algos):
        _, color = AGENT_SERIES[a]
        cfgs = [by_key[(a, al, g)] for al in alphas for g in gammas if (a, al, g) in by_key]
        for k, c in enumerate(cfgs):
            for r in sorted((r for r in runs if r["config_id"] == c["config_id"]), key=lambda r: int(r["training_seed"])):
                seed = int(r["training_seed"])
                off = (seed - 12) * 0.12
                if has(r, "diff_vs_balanced_full_normal_mean"):
                    ax.scatter(k + off, _f(r["diff_vs_balanced_full_normal_mean"]), marker=markers.get(seed, "o"), s=30,
                               color=color, edgecolor=SURFACE, linewidth=0.8, zorder=3)
                else:
                    ax.text(k + off, 0, "×", ha="center", va="center", color=INK_2, fontsize=10)
            if has(c, "diff_vs_balanced_full_normal_mean"):
                m, se = _f(c["diff_vs_balanced_full_normal_mean"]), _f(c["diff_vs_balanced_full_normal_se"])
                ax.errorbar(k, m, yerr=se, fmt="_", markersize=20, color=INK, ecolor=INK, capsize=3, zorder=4)
            tag = "selected" if c.get("selected") == "True" else ("gate ✗" if c.get("gate_rejected") == "True" else
                                                                  ("" if has(c, "diff_vs_balanced_full_normal_mean") else "n/a"))
            if tag:
                ax.text(k, 1.01, tag, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
                        color=INK if tag == "selected" else INK_2, fontweight="bold" if tag == "selected" else "normal")
        ax.axhline(0, color=INK_2, linewidth=1)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([f"α={_f(c['alpha']):g}\nγ={_f(c['gamma']):g}" for c in cfgs], fontsize=8)
        ax.set_title(AGENT_SERIES[a][0], pad=16)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("run mean − balanced_full (normal)")
    handles = [plt.Line2D([], [], marker=markers[s], linestyle="", color=INK_2, label=f"training seed {s}") for s in markers]
    handles.append(plt.Line2D([], [], marker="_", markersize=14, linestyle="", color=INK, label="configuration mean ± 1 s.e."))
    _header(fig, "Greedy return per training run − balanced_full, normal, validation seeds", handles,
            [h.get_label() for h in handles], 4)
    fig.subplots_adjust(top=1 - 1.35 / fig.get_figheight())  # room for panel titles and the "selected" tags
    paths.append(fig_dir / "results_by_training_seed.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 3. Safety gate: D ± 2·SE per configuration (drought, validation).
    complete = [c for c in configs if has(c, "gate_D")]
    incomplete = [c["config_id"] for c in configs if not has(c, "gate_D")]
    fig, ax = plt.subplots(figsize=(9.5, 0.34 * max(1, len(complete)) + 1.9))
    for y, c in enumerate(complete):
        _, color = AGENT_SERIES.get(c["algorithm"], ("", INK_2))
        d, two_se = _f(c["gate_D"]), 2 * _f(c["gate_SE"])
        ax.errorbar(d, y, xerr=two_se, fmt="o", color=color, ecolor=color, markersize=5, capsize=3,
                    markeredgecolor=SURFACE)
        verdict = "✗ rejected" if c.get("gate_rejected") == "True" else "pass"
        ax.text(1.01, y, verdict, transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                color=INK if verdict != "pass" else INK_2, fontweight="bold" if verdict != "pass" else "normal")
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(complete)))
    ax.set_yticklabels([f"{AGENT_SERIES.get(c['algorithm'], (c['algorithm'],))[0]}  α={_f(c['alpha']):g}  γ={_f(c['gamma']):g}"
                        for c in complete], fontsize=8.5)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("D = mean over seeds of (avoidable essential shortfall: agent − balanced_full), units per episode, ± 2 SE")
    note = "Reject iff D > 0 and D > 2·SE. A non-degradation check against balanced_full, not proof of safety."
    if incomplete:
        note += " Incomplete (not shown): " + ", ".join(incomplete)
    fig.text(0.01, 0.01, note, color=INK_2, fontsize=8)
    ax.set_title("Safety gate — drought, validation seeds 20000–20099", loc="left")
    fig.tight_layout(rect=(0, 0.04, 0.93, 1))
    paths.append(fig_dir / "safety_gate.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- Phase 4C


def phase4c_figures(out: Path, window: int = 200) -> list[Path]:
    """Phase 4C figures from ``refinement_summary.csv`` and ``per_run_summary.csv`` (missing data shown as n/a)."""
    from .train import moving_average

    _style()
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    configs = read_trace_csv(out / "refinement_summary.csv")
    runs = read_trace_csv(out / "per_run_summary.csv")
    algos = [a for a in AGENT_SERIES if any(c["algorithm"] == a for c in configs)]
    has = lambda r, k: r.get(k) not in ("", None)  # noqa: E731
    markers = {11: "o", 12: "s", 13: "^"}
    paths: list[Path] = []

    # 1. Return vs α at the fixed training γ: configuration mean ± 1 s.e. and every training run.
    fig, axes = plt.subplots(1, len(algos), figsize=(6.0 * len(algos), 4.6), squeeze=False, sharey=True)
    for ax, a in zip(axes[0], algos):
        _, color = AGENT_SERIES[a]
        cfgs = sorted((c for c in configs if c["algorithm"] == a), key=lambda c: _f(c["alpha"]))
        for k, c in enumerate(cfgs):
            for r in (r for r in runs if r["config_id"] == c["config_id"]):
                seed = int(r["training_seed"])
                x = k + (seed - 12) * 0.1
                if has(r, "diff_vs_balanced_full_normal_mean"):
                    ax.scatter(x, _f(r["diff_vs_balanced_full_normal_mean"]), marker=markers.get(seed, "o"), s=32,
                               color=color, edgecolor=SURFACE, linewidth=0.8, zorder=3)
                else:
                    ax.text(x, 0, "×", ha="center", va="center", color=INK_2)
            if has(c, "diff_vs_balanced_full_normal_mean"):
                ax.errorbar(k, _f(c["diff_vs_balanced_full_normal_mean"]), yerr=_f(c["diff_vs_balanced_full_normal_se"]),
                            fmt="_", markersize=22, color=INK, ecolor=INK, capsize=3, zorder=4)
            tag = ("selected" if c.get("selected") == "True" else
                   "gate ✗" if c.get("gate_rejected") == "True" else "" if has(c, "diff_vs_balanced_full_normal_mean") else "n/a")
            if tag:
                ax.text(k, 1.01, tag, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5,
                        color=INK if tag == "selected" else INK_2, fontweight="bold" if tag == "selected" else "normal")
        ax.axhline(0, color=INK_2, linewidth=1)
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([f"α = {_f(c['alpha']):g}\n(Phase {c['source_phase']})" for c in cfgs], fontsize=8.5)
        ax.set_xlim(-0.6, len(cfgs) - 0.4)
        ax.set_title(f"{AGENT_SERIES[a][0]}, training γ = {_f(cfgs[0]['gamma']):g}" if cfgs else a, pad=16)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("greedy return − balanced_full (normal)")
    handles = [plt.Line2D([], [], marker=markers[s], linestyle="", color=INK_2, label=f"training seed {s}") for s in markers]
    handles.append(plt.Line2D([], [], marker="_", markersize=14, linestyle="", color=INK, label="configuration mean ± 1 s.e."))
    _header(fig, "Validation return vs step size α (normal, seeds 20000–20099; discounted, γ_ref = 0.97)", handles,
            [h.get_label() for h in handles], 4)
    fig.subplots_adjust(top=1 - 1.35 / fig.get_figheight())
    paths.append(fig_dir / "return_vs_alpha.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 2. Training curves: per α, the 3-run mean of the per-run moving average (same smoothing for every α).
    fig, axes = plt.subplots(1, len(algos), figsize=(6.2 * len(algos), 4.4), squeeze=False, sharey=True)
    n_max = 1
    for ax, a in zip(axes[0], algos):
        cfgs = sorted((c for c in configs if c["algorithm"] == a), key=lambda c: _f(c["alpha"]))
        ends: list[tuple[float, str]] = []
        for c, color in zip(cfgs, SERIES):
            curves = []
            for r in (r for r in runs if r["config_id"] == c["config_id"] and has(r, "curve_csv")):
                rows = read_trace_csv(Path(r["curve_csv"]))
                w = min(window, len(rows))
                curves.append(moving_average([_f(x["discounted_return_ref"]) for x in rows], w))
            if not curves:
                continue
            length = min(len(cv) for cv in curves)
            mean = [sum(cv[i] for cv in curves) / len(curves) for i in range(length)]
            w = min(window, length)
            xs = list(range(1, length + 1))
            label = f"α = {_f(c['alpha']):g}"
            ax.plot(xs[w - 1:], mean[w - 1:], color=color, linewidth=1.8, label=label)
            ends.append((mean[-1], label))
            n_max = max(n_max, length)
        ax.set_title(AGENT_SERIES[a][0])
        ax.set_xlabel("training episode")
        _x_episodes(ax, n_max, 1.22)
        _end_labels(ax, ends, n_max * 1.01)
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0][0].set_ylabel("discounted return (γ_ref), moving average")
    fig.suptitle(f"Training policy (ε-greedy), mean of 3 runs of the {window}-episode moving average — "
                 "all α share the same training-episode seeds", color=INK, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    paths.append(fig_dir / "training_curves_by_alpha.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 3. Safety gate for the focused configurations.
    complete = [c for c in configs if has(c, "gate_D")]
    fig, ax = plt.subplots(figsize=(9, 0.42 * max(1, len(complete)) + 1.8))
    for y, c in enumerate(complete):
        _, color = AGENT_SERIES.get(c["algorithm"], ("", INK_2))
        ax.errorbar(_f(c["gate_D"]), y, xerr=2 * _f(c["gate_SE"]), fmt="o", color=color, ecolor=color, capsize=3,
                    markersize=5, markeredgecolor=SURFACE)
        verdict = "✗ rejected" if c.get("gate_rejected") == "True" else "pass"
        ax.text(1.01, y, verdict, transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                color=INK if verdict != "pass" else INK_2, fontweight="bold" if verdict != "pass" else "normal")
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(complete)))
    ax.set_yticklabels([f"{AGENT_SERIES.get(c['algorithm'], (c['algorithm'],))[0]}  α={_f(c['alpha']):g}  γ={_f(c['gamma']):g}"
                        f"  ({c['source_phase']})" for c in complete], fontsize=8.5)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("D = mean over seeds of (avoidable essential shortfall: agent − balanced_full), units per episode, ± 2 SE")
    incomplete = [c["config_id"] for c in configs if not has(c, "gate_D")]
    note = "Reject iff D > 0 and D > 2·SE (SPEC §12.1). Non-degradation check against balanced_full, not proof of safety."
    if incomplete:
        note += " Incomplete (not shown): " + ", ".join(incomplete)
    fig.text(0.01, 0.01, note, color=INK_2, fontsize=8)
    ax.set_title("Safety gate — drought, validation seeds 20000–20099", loc="left")
    fig.tight_layout(rect=(0, 0.05, 0.92, 1))
    paths.append(fig_dir / "safety_gate.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p4c = sub.add_parser("phase4c", help="rebuild the Phase 4C figures from an output directory")
    p4c.add_argument("out", type=Path, nargs="?", default=Path("outputs/phase4c"))
    p4b = sub.add_parser("phase4b", help="rebuild the Phase 4B figures from an output directory")
    p4b.add_argument("out", type=Path, nargs="?", default=Path("outputs/phase4b"))
    p4a = sub.add_parser("phase4a", help="rebuild the Phase 4A figures from an output directory")
    p4a.add_argument("out", type=Path, nargs="?", default=Path("outputs/phase4a"))
    cmp_ = sub.add_parser("compare", help="compare two diagnostics runs")
    cmp_.add_argument("--a", required=True, type=Path)
    cmp_.add_argument("--b", required=True, type=Path)
    cmp_.add_argument("--label-a", default="A")
    cmp_.add_argument("--label-b", default="B")
    cmp_.add_argument("--out", default="outputs/figures", type=Path)
    cur = sub.add_parser("curves", help="plot training learning curves (up to 4 *_curve.csv files)")
    cur.add_argument("curves", nargs="+", type=Path)
    cur.add_argument("--labels", nargs="+", default=None)
    cur.add_argument("--window", type=int, default=None)
    cur.add_argument("--out", default="outputs/figures/learning_curves.png", type=Path)
    args = parser.parse_args(argv)
    if args.command == "phase4c":
        for p in phase4c_figures(args.out):
            print(f"wrote {p}")
    elif args.command == "phase4b":
        for p in phase4b_figures(args.out):
            print(f"wrote {p}")
    elif args.command == "phase4a":
        for p in phase4a_figures(args.out):
            print(f"wrote {p}")
    elif args.command == "compare":
        for p in compare_runs(args.a, args.b, args.label_a, args.label_b, args.out):
            print(f"wrote {p}")
    else:
        paths: list[Path] = []
        for p in args.curves:  # expand wildcards ourselves (PowerShell passes them through)
            paths += sorted(Path().glob(str(p))) if any(ch in str(p) for ch in "*?[") else [p]
        args.curves = paths
        labels = args.labels or [p.stem.removesuffix("_curve") for p in args.curves]
        print(f"wrote {learning_curves(args.curves, labels, args.out, args.window)}")


if __name__ == "__main__":
    main()
