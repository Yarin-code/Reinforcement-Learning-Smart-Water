"""Study 2 figures (docs/STUDY2_PROTOCOL.md), in the style of the report figures (smartwater/visualize.py).

* S1: drought, Study 2 test seeds 60000-60199. (a) the 12 primary paired comparisons with 95 % and Bonferroni
  intervals; (b) each final model's D against the best drought baseline, with the E4 threshold.
* S2: room for improvement on validation seeds 21000-21199: perfect-foresight minus best baseline per scenario,
  with the selected Study 2 settings' D (screening runs) on the same seeds.

    python -m smartwater.study2_figures --out outputs/study2/figures
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .visualize import COLOR, GRID, INK, INK_2, MARKER  # noqa: E402

NAME = {"qlearning": "Q-Learning", "sarsa": "SARSA"}
BASE_LABEL = {"balanced_full": "balanced_full", "balanced_conservative": "balanced_conservative",
              "urban_full": "urban_full", "random_policy": "random_policy", "heuristic_rule": "heuristic_rule",
              "myopic_greedy": "myopic_greedy"}
SC_TITLE = {"normal": "Normal", "drought": "Drought", "heatwave": "Heatwave", "urban_demand_spike": "Urban demand spike"}


def style() -> None:
    plt.rcParams.update({"font.family": "Arial", "font.size": 9.5, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def alg(cfg: str) -> str:
    return cfg.split("_")[0]


def fig_s1(test: dict, out: Path) -> None:
    dr = test["scenarios"]["drought"]
    best = dr["best_baseline"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", width_ratios=(1.45, 1))
    y, ticks = 0.0, []
    for b in BASE_LABEL:
        for c in [c for c in dr["comparisons"] if c["baseline"] == b]:
            a = alg(c["config"])
            ci_cross = c["ci95_low"] <= 0 <= c["ci95_high"]
            bonf_cross = c["bonf_low"] <= 0 <= c["bonf_high"]
            ax.hlines(y, c["bonf_low"], c["bonf_high"], color=COLOR[a], lw=1.0, ls=":" if bonf_cross else "-")
            ax.hlines(y, c["ci95_low"], c["ci95_high"], color=COLOR[a], lw=3.2, alpha=0.55 if ci_cross else 1.0)
            ax.plot(c["D"], y, marker=MARKER[a], ms=6.5, color=COLOR[a], mfc="white" if ci_cross else COLOR[a], mew=1.3,
                    ls="none", zorder=4)
            y += 1
        ticks.append((y - 1.5, BASE_LABEL[b] + (" (best)" if b == best else "")))
        y += 0.7
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_yticks([t for t, _ in ticks], [s for _, s in ticks])
    ax.set_ylim(y + 1.0, -0.8)  # room below the last row for the note
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("D = RL − baseline, mean discounted return (γ_ref 0.97)\n← baseline higher    RL higher →")
    ax.set_title("(a) Drought: 12 primary comparisons", loc="left", fontweight="bold")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=COLOR[a], marker=MARKER[a], lw=3.2, label=NAME[a]) for a in NAME],
              loc="lower right", frameon=False, fontsize=8.5)
    ax.text(0.01, 0.01, "thick: 95 % CI · thin: Bonferroni (12 comparisons)\nopen marker / dotted: interval crosses 0",
            transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom", bbox=dict(fc="white", ec="none", pad=1.5))

    thr = None
    for i, (cfg, c) in enumerate(test["criteria"].items()):
        a = alg(cfg)
        ds = c["E3_models_beating_best"]["per_model_D"]
        thr = c["E4_meaningful"]["threshold"]
        xs = [i + (j - 4.5) * 0.06 for j in range(len(ds))]
        bx.scatter(xs, ds, marker=MARKER[a], s=34, color="white", edgecolor=COLOR[a], linewidth=1.2, zorder=3)
        m = sum(ds) / len(ds)
        bx.hlines(m, i - 0.36, i + 0.36, color=COLOR[a], lw=2.6, zorder=4)
        bx.text(i, 0.46, f"mean {m:+.2f}\n{sum(d > 0 for d in ds)} of {len(ds)} models > 0", ha="center",
                va="bottom", fontsize=8.5, color=INK)
    bx.axhline(0, color=INK, lw=1.0)
    bx.axhline(thr, color=INK_2, lw=1.0, ls="--")
    bx.text(1.58, thr - 0.01, f"E4 threshold {thr:.2f} (10 % of headroom)", fontsize=7.5, color=INK_2, va="top", ha="right")
    bx.set_xticks([0, 1], [NAME[alg(c)] for c in test["criteria"]])
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylim(None, 0.58)
    bx.set_ylabel(f"D against {best} (best drought baseline)")
    bx.set_title("(b) Each final model, drought", loc="left", fontweight="bold")
    bx.grid(axis="x", visible=False)
    fig.savefig(out / "S1_study2_drought_test.png", dpi=300)
    fig.savefig(out / "S1_study2_drought_test.svg")
    plt.close(fig)



def fig_slide(test: dict, out: Path) -> None:
    """Slide version: each final model's D against the best drought baseline (square, larger type)."""
    best = test["scenarios"]["drought"]["best_baseline"]
    with plt.rc_context({"font.size": 13}):
        fig, bx = plt.subplots(figsize=(6.2, 6.0), layout="constrained")
        thr = None
        for i, (cfg, c) in enumerate(test["criteria"].items()):
            a = alg(cfg)
            ds = c["E3_models_beating_best"]["per_model_D"]
            thr = c["E4_meaningful"]["threshold"]
            xs = [i + (j - 4.5) * 0.06 for j in range(len(ds))]
            bx.scatter(xs, ds, marker=MARKER[a], s=60, color="white", edgecolor=COLOR[a], linewidth=1.6, zorder=3)
            m = sum(ds) / len(ds)
            bx.hlines(m, i - 0.36, i + 0.36, color=COLOR[a], lw=3.2, zorder=4)
            bx.text(i, 0.46, f"mean {m:+.2f}\n{sum(d > 0 for d in ds)} of {len(ds)} > 0", ha="center", va="bottom",
                    color=INK)
        bx.axhline(0, color=INK, lw=1.2)
        bx.axhline(thr, color=INK_2, lw=1.2, ls="--")
        bx.text(1.58, thr - 0.01, f"E4 threshold {thr:.2f}", fontsize=11, color=INK_2, va="top", ha="right")
        bx.set_xticks([0, 1], [NAME[alg(c)] for c in test["criteria"]])
        bx.set_xlim(-0.6, 1.6)
        bx.set_ylim(None, 0.6)
        bx.set_ylabel(f"D against {best} (best drought baseline)")
        bx.set_title("Drought, fresh test seeds: each final model", loc="left", fontweight="bold", fontsize=13)
        bx.grid(axis="x", visible=False)
        fig.savefig(out / "S3_slide_per_model.png", dpi=200)
        plt.close(fig)


def fig_s2(headroom: dict, table: list[dict], selected: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    scs = list(SC_TITLE)
    rows = {r["config"]: r for r in table}
    for i, sc in enumerate(scs):
        h = headroom[sc]
        ax.barh(i, h["gap_D"], height=0.55, color=GRID, edgecolor=INK_2, lw=0.8, zorder=2)
        ax.text(h["gap_D"], i - 0.36, f" perfect foresight +{h['gap_D']:.2f}", fontsize=8, color=INK_2, va="center")
        for k, (a, cfg) in enumerate(selected.items()):
            d = float(rows[cfg][f"{sc}_D_vs_best"])
            ax.plot(d, i + (k - 0.5) * 0.22, marker=MARKER[a], color=COLOR[a], ms=7, ls="none", zorder=4,
                    label=NAME[a] if i == 0 else None)
    ax.axvline(0, color=INK, lw=1.0, zorder=3)
    ax.set_yticks(range(len(scs)), [f"{SC_TITLE[s]}\n(best: {headroom[s]['best_baseline']})" for s in scs])
    ax.set_ylim(len(scs) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean discounted return minus the best baseline in that scenario (validation seeds)")
    ax.set_title("Room for improvement: perfect foresight vs. the Study 2 agents", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.savefig(out / "S2_study2_headroom.png", dpi=300)
    fig.savefig(out / "S2_study2_headroom.svg")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("outputs/study2"))
    ap.add_argument("--out", type=Path, default=Path("outputs/study2/figures"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    test = json.loads((args.root / "test/confirmatory_result.json").read_text(encoding="utf-8"))
    head = json.loads((args.root / "oracle/headroom_and_E4_threshold.json").read_text(encoding="utf-8"))["headroom"]
    with open(args.root / "validation/selection_table.csv", encoding="utf-8") as fh:
        table = list(csv.DictReader(fh))
    selected = {a: c["config"] for a, c in json.loads((args.root / "validation/selection.json").read_text()).items()}
    fig_s1(test, args.out)
    fig_slide(test, args.out)
    fig_s2(head, table, selected, args.out)
    print("wrote", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
