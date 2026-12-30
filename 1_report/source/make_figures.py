"""Figures of the report (Matplotlib, static PNG files): Arial for the course format, Times New Roman for the compact format.

    python policy_behaviour.py      (once; writes data/behaviour.json)
    python make_figures.py          (writes figures/arial/ and figures/times/)

Every value is read from 3_code/outputs or from data/behaviour.json. Colours are fixed per object:
best rule = black, tables = grey and green, tile agent of Study 3 = blue, final agent (Study 4) = orange.
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from paths import HERE, code_dir  # noqa: E402

FIG, OUT = HERE / "figures", code_dir() / "outputs"
COLORS = {"rule": "#191919", "table": "#8a8a8a", "qlearning": "#00b894", "study3": "#257de0", "final": "#f47230"}
MUTED, GRID = "#666666", "#e3e3e3"
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
NAMES = {"normal": "normal", "drought": "drought", "heatwave": "heatwave", "urban_demand_spike": "demand spike"}

plt.rcParams.update({
    "mathtext.fontset": "stix", "axes.linewidth": 0.7, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.framealpha": 0.9, "legend.edgecolor": "#cccccc", "legend.fancybox": False,
    "text.color": "#111111", "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "savefig.dpi": 220, "figure.dpi": 100,
    "axes.unicode_minus": True})
FONTS = {"arial": ("sans-serif", ["Arial", "DejaVu Sans"], 0.92), "times": ("serif", ["Times New Roman", "DejaVu Serif"], 1.0)}
STYLE = {"folder": FIG / "times", "scale": 1.0}


def use_font(name):
    """Text to match the report format; Arial is wider than Times, so it is set slightly smaller."""
    family, fonts, k = FONTS[name]
    STYLE.update(folder=FIG / name, scale=k)
    STYLE["folder"].mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": family, f"font.{family}": fonts, "font.size": 9 * k, "axes.titlesize": 9.5 * k, "axes.labelsize": 9 * k,
                         "legend.fontsize": 8.5 * k, "xtick.labelsize": 8.5 * k, "ytick.labelsize": 8.5 * k})


def size(points):
    return points * STYLE["scale"]


def save(fig, name):
    fig.savefig(STYLE["folder"] / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: the agent and its environment (black and white)
# ---------------------------------------------------------------------------
def system_diagram():
    fig = plt.figure(figsize=(7.2, 2.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 144), ylim=(1, 55))
    ax.axis("off")
    ink, grey = "#111111", "#444444"

    def box(x, y, w, h, title, lines, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", lw=1.0 if dashed else 1.3, ec=ink,
                                    fc="white", ls=(0, (4, 3)) if dashed else "-"))
        n = lines.count("\n") + 1
        ax.text(x + w / 2, y + h / 2 + 1.45 * n, title, ha="center", va="center", fontsize=size(8.6), fontweight="bold")
        ax.text(x + w / 2, y + h / 2 - 1.5, lines, ha="center", va="center", fontsize=size(7.6), color=grey, linespacing=1.15)

    def arrow(*xy, dashed=False):
        ls = "--" if dashed else "-"
        for p, q in zip(xy[:-2], xy[1:-1]):
            ax.plot([p[0], q[0]], [p[1], q[1]], color=ink, lw=1.0, ls=ls, solid_capstyle="projecting")
        ax.annotate("", xy[-1], xy[-2], arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.0, ls=ls, shrinkA=0, shrinkB=0,
                                                        mutation_scale=8))

    def label(x, y, text, **kw):
        ax.text(x, y, text, fontsize=size(7.6), color=ink, linespacing=1.1, **{"ha": "center", "va": "bottom", **kw})

    box(1, 28, 26, 12, "Month (seed, scenario)", "weather, inflow and demand,\nfixed in advance")
    box(33, 28, 23, 12, "Observation", "8 values each morning,\nno forecast")
    box(63, 42, 33, 10.5, "Tables: Q-Learning, SARSA", "2,592 states × 15 actions")
    box(63, 28.75, 33, 10.5, "Tiles: SARSA", "sum of 24 or 32 weights per action")
    box(63, 15.5, 33, 10.5, "Six rules", "fixed, heuristic or one-step")
    box(103, 28, 23, 12, "Action", "release 35, 65 or 100 %,\n5 priorities")
    box(103, 4.5, 40, 12.5, "WaterEnv.step()", "households first, then the released share;\nreservoir, soil and crops; reward")
    box(1, 4.5, 45, 12.5, "Evaluation only", "frozen models and rules on new months,\npaired differences in the discounted return", dashed=True)
    arrow((27, 34), (33, 34))
    arrow((56, 34), (63, 34))
    arrow((59.5, 34), (59.5, 47.25), (63, 47.25))
    arrow((59.5, 34), (59.5, 20.75), (63, 20.75))
    ax.plot([96, 99.5], [47.25, 47.25], color=ink, lw=1.0)
    ax.plot([96, 99.5], [20.75, 20.75], color=ink, lw=1.0)
    ax.plot([99.5, 99.5], [20.75, 47.25], color=ink, lw=1.0)
    arrow((96, 34), (103, 34))
    arrow((114.5, 28), (114.5, 17))
    arrow((103, 12.8), (54, 12.8), (54, 22.5), (44.5, 22.5), (44.5, 28))
    label(79, 12.2, "next morning: storage, soil, crop health", va="top")
    arrow((137, 17), (137, 54), (79.5, 54), (79.5, 52.5))
    label(135.8, 46.5, "reward, used only to\ntrain the tables and tiles", ha="right", va="center")
    arrow((103, 6.8), (46, 6.8), dashed=True)
    label(79, 6.2, "reward of every day", va="top")
    fig.savefig(STYLE["folder"] / "system.png", facecolor="white", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: what the representation can tell apart, and what the agents do with it
# ---------------------------------------------------------------------------
def representation(b):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.05), layout="constrained")
    ax, x0 = axs[0], 468.0
    x = np.arange(0, 1201)
    ax.plot(x, np.where((x >= 350) & (x < 750), 100.0, 0.0), color=COLORS["table"], label="table (3 levels of water)")
    tiles = lambda w: np.stack([np.floor(np.round(6 * w / 1200 + t / 8, 9)) for t in range(8)])  # noqa: E731
    ax.plot(x, 100 * (tiles(x) == tiles(np.array([x0]))).mean(0), color=COLORS["study3"], label="tile coding (8 grids)")
    ax.axvline(x0, color=COLORS["rule"], lw=0.8, ls=(0, (6, 4)))
    ax.text(x0 - 14, 118, "468 units", ha="right", va="center")
    ax.set(xlabel="available water [units]", ylabel="shared features [%]", title="(a) what counts as similar to 468 units",
           xlim=(0, 1200), ylim=(-4, 162), yticks=(0, 50, 100))
    ax.legend(loc="upper right")
    ax, d = axs[1], b["day23"]
    for key, name in (("table", "tables"), ("study3", "tiles, Study 3"), ("final", "final agent")):
        ax.plot(d["water"], 100 * np.array(d["mean_release"][key]), color=COLORS[key], label=name)
    ax.axvline(x0, color=COLORS["rule"], lw=0.8, ls=(0, (6, 4)))
    ax.set(xlabel="available water [units]", ylabel="released share [%]", title="(b) decision on a hot drought morning (day 23)",
           xlim=(220, 1200), ylim=(20, 146), yticks=(35, 65, 100))
    ax.legend(loc="upper right", ncol=3, columnspacing=1.0, handlelength=1.3)
    save(fig, "representation.png")


# ---------------------------------------------------------------------------
# Figure 3: gap to the best rule in every study
# ---------------------------------------------------------------------------
def gaps_by_study():
    """[(study, method key, {scenario: (D, low, high)})], every D against the best rule on the test months of that study."""
    out = []
    ranks = {}
    with open(OUT / "phase5" / "baselines_summary.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "baseline" and r["rank_by_mean_discounted_return"] == "1":
                ranks[r["scenario"]] = r["policy"]
    rows = {}
    with open(OUT / "phase5" / "paired_comparisons.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["comparison"] == "algorithm_vs_baseline" and r["metric"] == "discounted_return_ref" and ranks[r["scenario"]] == r["right"]:
                rows.setdefault(r["left"], {})[r["scenario"]] = (float(r["D"]), float(r["ci95_low"]), float(r["ci95_high"]))
    out += [(1, a, rows[a]) for a in ("qlearning", "sarsa")]
    s2 = load(OUT / "study2" / "test" / "confirmatory_result.json")["scenarios"]
    for a in ("qlearning", "sarsa"):
        out.append((2, a, {sc: next((c["D"], c["ci95_low"], c["ci95_high"]) for c in v["comparisons"]
                                    if c["config"].startswith(a) and c["baseline"] == v["best_baseline"]) for sc, v in s2.items()}))
    s3 = load(OUT / "study3" / "gate_b" / "confirmatory_result.json")["scenarios"]
    out.append((3, "study3", {sc: next((c["D"], c["ci95_low"], c["ci95_high"]) for c in v["comparisons"]
                                       if c["versus"] == v["best_baseline_on_test"]) for sc, v in s3.items()}))
    s4 = load(OUT / "study4" / "result.json")["primary"]
    out.append((4, "final", {sc: tuple(v["versus"][v["best_rule"]][k] for k in ("D", "ci95_low", "ci95_high")) for sc, v in s4.items()}))
    return out


def progress():
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.25), layout="constrained", sharey=True)
    style = {"qlearning": (COLORS["qlearning"], "s", "Q-Learning, table", -0.13), "sarsa": (COLORS["table"], "o", "SARSA, table", 0.13),
             "study3": (COLORS["study3"], "D", "SARSA, tiles", 0.0), "final": (COLORS["final"], "D", "final agent", 0.0)}
    handles = {}
    for study, key, values in gaps_by_study():
        color, marker, label, dx = style[key]
        for ax, sc in zip(axs, SCENARIOS):
            d, lo, hi = values[sc]
            handles[label] = ax.errorbar(study + dx, d, yerr=[[d - lo], [hi - d]], color=color, marker=marker, ms=4.2, lw=0,
                                         elinewidth=1.2, zorder=3)
            if study >= 3:
                ax.annotate(f"{d:+.2f}".replace("-", "−"), (study, hi if d > 0 else lo), xytext=(0, 4 if d > 0 else -4),
                            textcoords="offset points", ha="center", va="bottom" if d > 0 else "top", fontsize=size(8.5))
    for i, (ax, sc) in enumerate(zip(axs, SCENARIOS)):
        ax.axhline(0, color=COLORS["rule"], lw=1.0, zorder=2)
        ax.set(title=f"({'abcd'[i]}) {NAMES[sc]}", xticks=(1, 2, 3, 4), xlim=(0.5, 4.5), xlabel="study", ylim=(-4.2, 2.3))
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("gap to the best rule")
    axs[0].text(0.6, 0.1, "best rule", va="bottom", fontsize=size(8.5))
    fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=4, handletextpad=0.2)
    save(fig, "progress.png")


# ---------------------------------------------------------------------------
# Figure 4: learning curves on development months
# ---------------------------------------------------------------------------
def curves(prefix, seeds, reference):
    runs = [load(OUT / "study4" / "models" / f"{prefix}__s{t}.json")["greedy_checkpoints_development"] for t in seeds]
    x = np.array([c["episodes_completed"] for c in runs[0]]) / 1000
    return x[1:], np.array([[c["greedy_return"] for c in r[1:]] for r in runs]) - reference


def learning(b):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.15), layout="constrained")
    ref = {sc: v["rule_returns"][b["best_rule"][sc]] for sc, v in b["scenarios"].items()}
    ax = axs[0]
    for prefix, color, label in (("longer__normal", COLORS["table"], "constant step"), ("longer_decreasing__normal", COLORS["final"], "decreasing step")):
        x, y = curves(prefix, range(71, 76), ref["normal"])
        for row in y:
            ax.plot(x, row, color=color, lw=0.6, alpha=0.45)
        ax.plot(x, y.mean(0), color=color, lw=1.8, label=f"{label} (mean of {len(y)} runs)")
    ax.set(title="(a) same training, two step-size schedules (normal)", ylabel="gap to the best rule", ylim=(-1.5, 0.75))
    ax.legend(loc="upper left")
    ax = axs[1]
    for sc, color, ls in zip(SCENARIOS, (COLORS["final"], COLORS["study3"], "#b3261e", COLORS["qlearning"]), ("-", "-", "-", "-")):
        x, y = curves(f"study4__{sc}", range(71, 81), ref[sc])
        ax.plot(x, y.mean(0), color=color, ls=ls, lw=1.6, label=NAMES[sc])
    ax.set(title="(b) final agent in its own scenario (mean of 10 runs)", ylim=(-2.6, 3.0))
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0)
    for ax in axs:
        ax.axhline(0, color=COLORS["rule"], lw=1.0)
        ax.axvline(0.3 * 256, color=MUTED, lw=0.9, ls=(0, (6, 4)))
        ax.set(xlabel="training months [thousands]", xlim=(0, 262))
    axs[1].text(0.3 * 256 + 3, -2.45, "step size starts to fall", fontsize=size(8.5), color=MUTED)
    save(fig, "learning.png")


# ---------------------------------------------------------------------------
# Figure 5: what the final agent does differently
# ---------------------------------------------------------------------------
def behaviour(b):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35), layout="constrained", gridspec_kw={"width_ratios": (1.15, 1, 1)})
    ax = axs[0]
    parts = (("households", ("r_essential",), "#7a4fa3"), ("towns, optional", ("r_urban",), "#8dbbea"),
             ("crop stress", ("r_stress",), "#6db874"), ("other terms", ("r_release", "r_spill", "r_terminal"), "#c9c9c9"))
    for i, sc in enumerate(SCENARIOS):
        r, f = b["scenarios"][sc]["rule"]["return_parts"], b["scenarios"][sc]["final"]["return_parts"]
        up = down = 0.0
        for name, keys, color in parts:
            d = sum(f[k] - r[k] for k in keys)
            ax.bar(i, d, 0.62, bottom=up if d > 0 else down, color=color, label=name if i == 0 else None, zorder=2)
            up, down = (up + d, down) if d > 0 else (up, down + d)
        total = sum(f.values()) - sum(r.values())
        ax.plot(i, total, marker="D", ms=5, color=COLORS["final"], mec="white", mew=0.8, zorder=4, label="total gain" if i == 0 else None, lw=0)
    ax.axhline(0, color="#191919", lw=0.9, zorder=3)
    ax.set_xticks(range(4), ["normal", "drought", "heat-\nwave", "demand\nspike"])
    ax.set(title="(a) gain over the best rule by reward term", ylim=(-4.3, 8.6), yticks=(-4, -2, 0, 2, 4))
    ax.grid(axis="x", visible=False)
    order = [4, 0, 1, 2, 3] if ax.get_legend_handles_labels()[1][0] == "households" else [0, 1, 2, 3, 4]
    h, l = ax.get_legend_handles_labels()
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.0,
              handletextpad=0.4, fontsize=size(8))
    day = np.arange(1, 31)
    ax, v = axs[1], b["scenarios"]["drought"]
    for key, label in (("rule", "best rule"), ("study3", "tiles, Study 3"), ("final", "final agent")):
        ax.plot(day, np.cumsum(v[key]["household_shortfall_by_day"]), color=COLORS[key], label=label)
    ax.set(title="(b) drought: household shortfall", xlabel="day", ylabel="missing so far [units]", xlim=(1, 30), ylim=(0, 235))
    ax.legend(loc="upper left")
    ax, v = axs[2], b["scenarios"]["heatwave"]
    ax.plot(day, v["rule"]["stress_A_by_day"], color=COLORS["rule"], label="rule, farm A")
    ax.plot(day, v["rule"]["stress_B_by_day"], color=COLORS["rule"], ls=(0, (4, 2)), label="rule, farm B")
    ax.plot(day, v["final"]["stress_A_by_day"], color=COLORS["final"], label="final, farm A")
    ax.plot(day, v["final"]["stress_B_by_day"], color=COLORS["final"], ls=(0, (4, 2)), label="final, farm B")
    ax.set(title="(c) heatwave: crop stress", xlabel="day", ylabel="stress (0 to 1)", xlim=(1, 30), ylim=(0, 1.04), yticks=(0, 0.5, 1))
    ax.legend(loc="lower right", handlelength=1.6)
    save(fig, "behaviour.png")


if __name__ == "__main__":
    data = load(HERE / "data" / "behaviour.json")
    for font in FONTS:
        use_font(font)
        system_diagram()
        representation(data)
        progress()
        learning(data)
        behaviour(data)
    print("figures written to", FIG)
