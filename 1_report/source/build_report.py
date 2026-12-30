"""Build the project report as a PDF from the saved results.

    pip install reportlab pillow pymupdf matplotlib numpy
    python policy_behaviour.py                    (once; replays frozen models on development months)
    python make_figures.py
    python build_report.py                        the submitted report: Arial 12, 1.5 line spacing, one-inch margins
    python build_report.py --format compact       the same text as a dense document in Times 10

All numbers in text and tables are read from 3_code/outputs and data/behaviour.json. Tables and captions are set smaller than the text.
"""
import argparse
import csv
import gzip
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm, inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from make_figures import NAMES, SCENARIOS, gaps_by_study
from paths import HERE, code_dir

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--format", choices=("course", "compact"), default="course")
ap.add_argument("--out", type=Path, help="path of the PDF")
ARGS = ap.parse_args()
COURSE = ARGS.format == "course"

OUT, FIG = code_dir() / "outputs", HERE / "figures" / ("arial" if COURSE else "times")
PDF = ARGS.out or HERE.parent / ("SmartWater_Report.pdf" if COURSE else "SmartWater_Report_compact.pdf")

AUTHORS = [("Netanel Siso", ""), ("Yarin Azulay", ""), ("Niv Sofir", ""), ("Tomer Berkovich", "")]   # (name, ID); an empty ID is left out
TITLE = "SmartWater: Essential-First Water Allocation"


# ---------------------------------------------------------------- fonts
def _register_fonts():
    windir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    files = dict(r="arial.ttf", b="arialbd.ttf", i="ariali.ttf", bi="arialbi.ttf") if COURSE else \
        dict(r="times.ttf", b="timesbd.ttf", i="timesi.ttf", bi="timesbi.ttf")
    serif = {k: windir / v for k, v in files.items()}
    mono = windir / "consola.ttf"
    import matplotlib
    dv = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    if not all(p.exists() for p in serif.values()):
        serif = dict(r=dv / "DejaVuSerif.ttf", b=dv / "DejaVuSerif-Bold.ttf", i=dv / "DejaVuSerif-Italic.ttf",
                     bi=dv / "DejaVuSerif-BoldItalic.ttf")
    if not mono.exists():
        mono = dv / "DejaVuSansMono.ttf"
    for key, name in dict(r="Serif", b="Serif-B", i="Serif-I", bi="Serif-BI").items():
        pdfmetrics.registerFont(TTFont(name, str(serif[key])))
    pdfmetrics.registerFont(TTFont("Mono", str(mono)))
    registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")


_register_fonts()

# Times sets subscripts very low by default; use gentler offsets so lines with indices do not collide.
import reportlab.platypus.paraparser as _pp  # noqa: E402
_pp.subFraction, _pp.supFraction = 0.2, 0.36

# ---------------------------------------------------------------- styles (black and white)
BLACK = colors.black
GREY = colors.HexColor("#444444")
MARGIN = inch if COURSE else 2.2 * cm
VMARGIN = inch if COURSE else 1.9 * cm
W = A4[0] - 2 * MARGIN

if COURSE:                        # Arial 12 with 1.5 line spacing (1.5 x 13.8 pt, as in Word)
    SIZE = dict(body=(12, 20.7), title=(17, 22), sub=(12, 17), auth=(12, 16), aff=(11, 15), abs=(12, 20.7), h1=(14, 19), h2=(12, 17),
                cap=(10, 12.6), cell=(9, 11.2), eq=(11, 17), eql=(10, 17), small=(10, 13), code=10.2)
else:                             # compact format
    SIZE = dict(body=(10, 13.2), title=(17, 21), sub=(11.5, 15), auth=(10.5, 14), aff=(9.5, 12.5), abs=(9.5, 12.6), h1=(12, 15), h2=(10.3, 13),
                cap=(9, 11.6), cell=(9, 11.4), eq=(10, 14.6), eql=(9.2, 14.6), small=(8.8, 11.4), code=8.8)


def fs(key):
    return dict(zip(("fontSize", "leading"), SIZE[key]))


body = ParagraphStyle("body", fontName="Serif", **fs("body"), textColor=BLACK, alignment=TA_JUSTIFY, spaceAfter=5, allowWidows=0, allowOrphans=0)
runin = ParagraphStyle("runin", parent=body, spaceAfter=4)
title = ParagraphStyle("title", fontName="Serif-B", **fs("title"), alignment=TA_CENTER, spaceAfter=3)
subtitle = ParagraphStyle("subtitle", fontName="Serif-I", **fs("sub"), alignment=TA_CENTER, spaceAfter=9)
authors = ParagraphStyle("authors", fontName="Serif", **fs("auth"), alignment=TA_CENTER, spaceAfter=1)
affil = ParagraphStyle("affil", fontName="Serif", **fs("aff"), alignment=TA_CENTER, textColor=GREY)
abstract = ParagraphStyle("abstract", parent=body, **fs("abs"), leftIndent=0 if COURSE else 1.0 * cm,
                          rightIndent=0 if COURSE else 1.0 * cm, spaceAfter=0)
h1 = ParagraphStyle("h1", fontName="Serif-B", **fs("h1"), spaceBefore=11, spaceAfter=5)
h2 = ParagraphStyle("h2", fontName="Serif-B", **fs("h2"), spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("cap", parent=body, **fs("cap"), spaceBefore=3, spaceAfter=10)
tcap = ParagraphStyle("tcap", parent=cap, spaceBefore=2, spaceAfter=4, keepWithNext=1)
tcell = ParagraphStyle("tcell", fontName="Serif", **fs("cell"), alignment=TA_LEFT)
thead = ParagraphStyle("thead", parent=tcell, fontName="Serif-B")
eqs = ParagraphStyle("eqs", fontName="Serif", **fs("eq"))
eqlab = ParagraphStyle("eqlab", parent=eqs, fontName="Serif-I", **fs("eql"))
eqno = ParagraphStyle("eqno", parent=eqs, alignment=TA_RIGHT)
small = ParagraphStyle("small", parent=body, **fs("small"), textColor=GREY, spaceAfter=3)
reference = ParagraphStyle("reference", parent=body, fontSize=11, leading=15, alignment=TA_LEFT, leftIndent=22, firstLineIndent=-22, spaceAfter=6)

REFERENCES = (                    # (full entry, short entry)
    ("Kåge, L., Milić, V., Andersson, M., &amp; Wallén, M. (2025). Reinforcement learning applications in water resource management: A systematic literature review. <i>Frontiers in Water, 7</i>, 1537868. https://doi.org/10.3389/frwa.2025.1537868",
     "Kåge et al., Reinforcement learning applications in water resource management: a systematic literature review, Frontiers in Water 7, 2025."),
    ("Lazebnik, T. <i>Reinforcement learning, Lecture 6: Model-free control</i> [Lecture slides]. Introduction to Reinforcement Learning course.", "Lazebnik, Reinforcement Learning, Lecture 6: Model-free control."),
    ("Lazebnik, T. <i>Reinforcement learning, Lecture 7: Function approximation</i> [Lecture slides]. Introduction to Reinforcement Learning course.", "Lazebnik, Reinforcement Learning, Lecture 7: Function approximation."),
    ("Sutton, R. S., &amp; Barto, A. G. (2018). <i>Reinforcement learning: An introduction</i> (2nd ed.). MIT Press.", "Sutton, Barto, Reinforcement Learning: An Introduction, 2nd ed., MIT Press, 2018."),
    ("van Hasselt, H., Guez, A., &amp; Silver, D. (2016). Deep reinforcement learning with double Q-learning. <i>Proceedings of the AAAI Conference on Artificial Intelligence, 30</i>(1), 2094–2100. https://doi.org/10.1609/aaai.v30i1.10295",
     "van Hasselt, Guez, Silver, Deep reinforcement learning with double Q-learning, AAAI 2016."),
    ("Mullapudi, A., Lewis, M. J., Gruden, C. L., &amp; Kerkez, B. (2020). Deep reinforcement learning for the real time control of stormwater systems. <i>Advances in Water Resources, 140</i>, 103600. https://doi.org/10.1016/j.advwatres.2020.103600",
     "Mullapudi et al., Deep reinforcement learning for the real time control of stormwater systems, Advances in Water Resources 140, 2020."),
    ("Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., &amp; Meger, D. (2018). Deep reinforcement learning that matters. <i>Proceedings of the AAAI Conference on Artificial Intelligence, 32</i>(1), 3207–3214. https://doi.org/10.1609/aaai.v32i1.11694",
     "Henderson et al., Deep reinforcement learning that matters, AAAI 2018."),
    ("Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., &amp; Bellemare, M. (2021). Deep reinforcement learning at the edge of the statistical precipice. <i>Advances in Neural Information Processing Systems, 34</i>, 29304–29320.",
     "Agarwal et al., Deep reinforcement learning at the edge of the statistical precipice, NeurIPS 2021."),
    ("Singh, S., Jaakkola, T., Littman, M. L., &amp; Szepesvári, C. (2000). Convergence results for single-step on-policy reinforcement-learning algorithms. <i>Machine Learning, 38</i>(3), 287–308. https://doi.org/10.1023/A:1007678930559",
     "Singh et al., Convergence results for single-step on-policy reinforcement-learning algorithms, Machine Learning 38, 2000."),
)

_counters = {"fig": 0, "tab": 0, "eq": 0}


def greek(t):
    """No line break between a Greek parameter and its value."""
    return re.sub(r"(?<=[αγε]) (?=\d)", "\u00a0", t)


def P(t, s=body):
    """Paragraph; no line break between a number (or a relation sign) and what belongs to it."""
    t = re.sub(r"(?<=\d) (?=(?:%|units|months|days)(?![\w<]))|(?<=[≥≤≈±×=]) (?=[\d−+])|(?<=Table) (?=\d)|(?<=Figure) (?=\d)|(?<=Section) (?=\d)|(?<=Study) (?=\d)",
               "\u00a0", t)
    return Paragraph(greek(t), s)


def code(t):
    return f"<font face='Mono' size='{SIZE['code']}'>{t}</font>"


def RunIn(head, text):
    return P(f"<b>{head}</b> {text}", runin)


def fig(name, caption, width=1.0):
    _counters["fig"] += 1
    path = FIG / name
    w, h = PILImage.open(path).size
    return KeepTogether([Spacer(1, 3), Image(str(path), width=width * W, height=width * W * h / w),
                         P(f"<b>Figure {_counters['fig']}.</b> {caption}", cap)])


def table(rows, widths, caption, groups=None, rules=()):
    """Three-rule ('booktabs') table with the caption above it.

    ``widths``: shares of the text width. ``groups``: [(title, columns), ...] above the header. ``rules``: thin lines below these rows.
    """
    _counters["tab"] += 1
    data = [[Paragraph(greek(str(c)), thead if i == 0 else tcell) for c in r] for i, r in enumerate(rows)]
    head, extra = 0, []
    if groups:
        head, line, c = 1, [], 0
        for text, n in groups:
            line += [Paragraph(text, ParagraphStyle("group", parent=thead, alignment=TA_CENTER))] + [""] * (n - 1)
            extra.append(("SPAN", (c, 0), (c + n - 1, 0)))
            if text:
                extra.append(("LINEBELOW", (c, 0), (c + n - 1, 0), 0.4, BLACK))
            c += n
        data.insert(0, line)
    extra += [("LINEBELOW", (0, r + head), (-1, r + head), 0.3, colors.HexColor("#999999")) for r in rules]
    t = Table(data, colWidths=[x * W for x in widths], hAlign="CENTER", repeatRows=1 + head)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1.0, BLACK),
                           ("LINEBELOW", (0, head), (-1, head), 0.5, BLACK),
                           ("LINEBELOW", (0, -1), (-1, -1), 1.0, BLACK),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                           ("TOPPADDING", (0, head + 1), (-1, head + 1), 4.5), ("BOTTOMPADDING", (0, -1), (-1, -1), 4.5)] + extra))
    return KeepTogether([P(f"<b>Table {_counters['tab']}.</b> {caption}", tcap), t, Spacer(1, 9)])


def equations(rows):
    """Numbered display equations: label | formula | (n)."""
    data = []
    for lab, f in rows:
        if lab is None:                                    # continuation line, no number
            data.append([P("", eqlab), P(f, eqs), P("", eqno)])
            continue
        _counters["eq"] += 1
        data.append([P(lab, eqlab), P(f.replace("    ", "\u00a0\u00a0\u00a0\u00a0 "), eqs), P(f"({_counters['eq']})", eqno)])
    t = Table(data, colWidths=[3.0 * cm, W - 4.0 * cm, 1.0 * cm], hAlign="CENTER")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 0.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.8),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return KeepTogether([Spacer(1, 2), t, Spacer(1, 7)])


def authors_block(people):
    """Names in one centred row, each ID (if given) directly below its name."""
    idstyle = ParagraphStyle("ids", parent=authors, fontSize=authors.fontSize - 1, leading=12, textColor=GREY)
    rows = [[P(name, authors) for name, _ in people]]
    if any(i for _, i in people):
        rows.append([P(i, idstyle) for _, i in people])
    t = Table(rows, colWidths=[min(4.4 * cm, W / len(people))] * len(people), hAlign="CENTER")
    t.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return t


def glue_headings(story):
    """A heading never ends a page: it stays with the table or figure that follows it, or with the first lines of a paragraph."""
    out, pending = [], []
    for f in story:
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            pending.append(f)
            continue
        if pending and isinstance(f, Paragraph):
            room = sum(h.style.spaceBefore + h.style.leading + h.style.spaceAfter for h in pending) + 2.5 * f.style.leading
            for h in pending:
                h.keepWithNext = 0
            out += [CondPageBreak(room), *pending, f]
        elif pending:
            out.append(KeepTogether(pending + list(f._content if isinstance(f, KeepTogether) else [f])))
        else:
            out.append(f)
        pending = []
    return out + pending


def page_number(canv, doc):
    canv.saveState()
    canv.setFont("Serif", 9.5)
    canv.drawCentredString(A4[0] / 2, 1.15 * cm, str(doc.page))
    canv.restoreState()


# ---------------------------------------------------------------- results
def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def minus(t):
    return t.replace("-", "−")


def d(x, n=2):
    """A signed difference."""
    return minus(f"{x:+.{n}f}")


def v(x, n=2):
    return minus(f"{x:.{n}f}")


def ci(lo, hi, n=2):
    return f"[{d(lo, n)}, {d(hi, n)}]"


def pct(x, n=0):
    return f"{100 * x:.{n}f} %"


def bold(t):
    return f"<b>{t}</b>"


def single_months(best):
    """Normal scenario: shares of all run-month pairs that the final agent wins, ties and loses against the best rule.

    Descriptive only: the runs share the same test months. The tests average the runs within each month first (Section 3).
    """
    agent, rule = {}, {}
    with gzip.open(OUT / "study4" / "test" / "episodes.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["scenario"] != "normal":
                continue
            if r["policy"] == "study4" and r["trained_on"] == "normal":
                agent.setdefault(r["seed"], []).append(float(r["discounted_return_ref"]))
            elif r["policy"] == best["normal"]:
                rule[r["seed"]] = float(r["discounted_return_ref"])
    x = np.array([[a - rule[s] for a in runs] for s, runs in agent.items()])
    win, loss = x > 1e-9, x < -1e-9
    return dict(pairs=x.size, months=x.shape[0], win=win.mean(), tie=1 - win.mean() - loss.mean(), loss=loss.mean(), mean_win=x[win].mean(), mean_loss=-x[loss].mean())


RULE_NAMES = ("balanced_full", "balanced_conservative", "urban_full", "random_policy", "heuristic_rule", "myopic_greedy")
SHORT = dict(zip(SCENARIOS, ("normal", "drought", "heatwave", "demand spike")))


def main():
    s4, s3 = load(OUT / "study4" / "result.json"), load(OUT / "study3" / "gate_b" / "confirmatory_result.json")
    s2 = load(OUT / "study2" / "test" / "confirmatory_result.json")["scenarios"]
    head = load(OUT / "study2" / "oracle" / "headroom_and_E4_threshold.json")["headroom"]
    beh = load(HERE / "data" / "behaviour.json")
    prim, gain, cause, desc, phys, best = (s4[k] for k in ("primary", "gain_over_best_rule", "causes", "descriptive", "physical", "best_rule"))
    top = {sc: prim[sc]["versus"][best[sc]] for sc in SCENARIOS}                       # final agent against the best rule
    old = {sc: gain[f"study3_settings|trained on normal|tested in {sc}"] for sc in SCENARIOS}
    gaps = {(n, a): x for n, a, x in gaps_by_study()}
    b3 = s3["scenarios"]
    g3 = {sc: next(c for c in b3[sc]["comparisons"] if c["versus"] == b3[sc]["best_baseline_on_test"]) for sc in SCENARIOS}
    tile, tab = s3["tile"], s3["tabular_sarsa"]
    pol3 = {}
    with open(OUT / "study3" / "gate_b" / "policy_summary.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            pol3[(r["scenario"], r["policy_or_config"])] = r
    dr3 = lambda p, k: float(pol3[("drought", p)][k + "_mean"])                          # noqa: E731
    cover = []
    with open(OUT / "phase5" / "coverage.csv", encoding="utf-8", newline="") as f:
        cover = [float(r["training_share_states_visited"]) for r in csv.DictReader(f) if r["training_share_states_visited"]]
    beam_worse, beam_n = 0, 0
    with open(OUT / "study2" / "oracle" / "oracle_normal.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            beam_n += 1
            beam_worse += float(r["beam_value"]) < float(r["best_baseline_value_on_seed"]) - 1e-9
    closed = {sc: 1 - gain[f"own_scenario|trained on {sc}|tested in {sc}"]["D"] / old[sc]["D"] for sc in ("heatwave", "urban_demand_spike")}
    one = single_months(best)
    hot = {k: beh["scenarios"]["drought"][k]["release_by_weather"][2] for k in ("study3", "final")}
    day23 = beh["day23"]
    keep = {k: sum(x < 1 for x in r) for k, r in day23["release_at_468"].items()}
    obs = day23["observation"]
    demand23 = sum(obs["optional_demand"]) + sum(obs["farm_demand"])
    left = lambda water: max(0, water - 220 - demand23)                                  # storage after a 100 % release on that morning (Equation 2)   # noqa: E731
    table_share = dict(zip(day23["water"], day23["mean_release"]["table"]))
    full_from = min(w for w in table_share if all(x == 1 for u, x in table_share.items() if u >= w))
    assert 700 in table_share and left(468) == 0 and left(700) > 0
    half = lambda k: 1 + next(i for i, x in enumerate(beh["scenarios"]["heatwave"][k]["stress_B_by_day"]) if x >= 0.5)      # noqa: E731
    outside = min((x["D"], k) for k, x in gain.items() if k.startswith("study4|"))
    assert outside[1] == "study4|trained on urban_demand_spike|tested in heatwave"
    assert all(c["adj_low"] > 0 and c["boot_adj_low"] > 0 and c["runs_positive"] == c["runs"] for x in prim.values() for c in x["versus"].values())
    boot3 = s3["primary"]
    for sc in SCENARIOS:                                                               # claims made in words in Section 7
        versus = {c["versus"]: c["D"] for c in b3[sc]["comparisons"]}
        assert versus["random_policy"] > 0 and versus["balanced_conservative"] > 0
    heat = beh["scenarios"]["heatwave"]["final"]                                       # Section 5.5: the same strategy in all ten runs
    assert min(heat["priority_one_farm_days_3_to_8_per_run"]) > 0.5 and min(heat["priority_towns_days_15_to_30_per_run"]) > 0.9
    assert min(b - a for a, b in zip(heat["irrigation_A_per_run"], heat["irrigation_B_per_run"])) > 0

    s = []
    # ================================================================ title block
    s.append(P(TITLE, title))
    s.append(P("Tabular Q-Learning and SARSA, SARSA with tile coding, and six rule-based baselines", subtitle))
    s.append(authors_block(AUTHORS))
    s.append(Spacer(1, 5))
    s.append(P("Final Project · Introduction to Reinforcement Learning", affil))
    s.append(P("Dr. Teddy Lazebnik · University of Haifa", affil))
    s.append(Spacer(1, 11 if COURSE else 4.5))
    s.append(P(
        f"<b>Abstract.</b> A reservoir serves two towns and two farms for 30 days. Household water always comes first; every morning an agent "
        f"decides how much of the remaining water to release and who gets priority. We built the simulator and compared learned agents with six fixed "
        f"rules in four scenarios. Tabular Q-Learning and SARSA did not significantly beat the best rule in any of them. SARSA with tile coding beat all six rules in drought, "
        f"but not elsewhere. Controlled experiments traced the losses to the training: the agent had seen only normal months, and its "
        f"step size never decreased. With corrected training it beats, on average, <b>all six rules in all four scenarios</b> on 2,000 "
        f"new test months each, by <b>{d(top['normal']['D'])}</b> (normal), <b>{d(top['drought']['D'])}</b> (drought), <b>{d(top['heatwave']['D'])}</b> "
        f"(heatwave) and <b>{d(top['urban_demand_spike']['D'])}</b> (demand spike) over the best rule. There is one agent per scenario, the scenario is known in advance, and all "
        f"results come from simulation. The {code('README.md')} lists the steps to reproduce them.", abstract))
    s.append(Spacer(1, 11 if COURSE else 4.5))
    s.append(table(
        [["", *(SHORT[x] for x in SCENARIOS)],
         ["best of the six rules", *(best[x] for x in SCENARIOS)],
         ["mean return, best rule / final agent", *(f"{v(prim[x]['rule_mean'])} / {v(prim[x]['agent_mean'])}" for x in SCENARIOS)],
         [bold("gain of the final agent"), *(bold(d(top[x]["D"])) for x in SCENARIOS)],
         ["95 % confidence interval", *(ci(top[x]["ci95_low"], top[x]["ci95_high"]) for x in SCENARIOS)],
         ["interval corrected for 24 comparisons", *(ci(top[x]["adj_low"], top[x]["adj_high"]) for x in SCENARIOS)],
         ["training runs above the best rule", *(f"{top[x]['runs_positive']} of {top[x]['runs']}" for x in SCENARIOS)],
         ["gain before the corrected training", *(d(old[x]["D"]) for x in SCENARIOS)]],
        [0.33, 0.165, 0.165, 0.165, 0.175],
        "Main result on 2,000 new test months per scenario. Return: discounted reward of a month, higher is better. Gain: mean difference to the best "
        "rule on the same months. Last row: the agent of Study 3, trained again."))

    # ================================================================ 1
    s.append(P("1. Project overview", h1))
    s.append(RunIn("Motivation.",
        "The operator of a reservoir decides every day how much water to hand out and how much to keep. The cost of releasing too much may appear only days "
        "later: if a dry week begins with an empty reservoir, homes run short. Nobody can label the right action for a given morning in advance. This is the "
        "setting of reinforcement learning (RL), and water management is an active application, studied mostly in simulation [1]."))
    s.append(RunIn("Goal and scope.",
        "The research question is: <i>can an agent that learns from simulated experience allocate water better than transparent fixed rules, when household "
        "supply has absolute priority?</i> We formulated it as a Markov decision process (MDP), wrote the simulator and the learning algorithms from "
        "scratch, and compared the agents with six rules in planned statistical tests. The model is synthetic: we make no claim about a real reservoir."))
    s.append(RunIn("Hypotheses.",
        "Fixed before the first RL run: (H1) a trained agent has a higher mean return than the best rule; (H2) an agent can lower crop stress without "
        "increasing the household shortfall; (H3) performance depends on the step size, the discount, the exploration and the scenario, and no method is "
        "guaranteed to win everywhere."))
    q2 = gaps[(2, "qlearning")]["drought"]
    s.append(RunIn("Four studies.",
        "Each study (Table 2) had a written plan, its own training seeds and a dedicated test set for its original evaluation, after its models were frozen. An "
        "exploratory check that informed the design of Study 4 also examined the test months of Study 3 (seeds 61000–61999). Study 4 was then confirmed on separate, previously unused test months "
        "(seeds 63000–64999). One month of 30 days is one episode."))
    s.append(table(
        [["Study", "Method", "Test months", "Result against the best rule"],
         ["1", "Q-Learning and SARSA with tables", "4 × 200", "no significant win in any scenario"],
         ["2", "the same, tuned again, 4 times more training", "4 × 200", f"closer in drought ({d(q2[0])}), not significant"],
         ["3", "SARSA with tile coding", "4 × 1,000", f"beats all six rules in drought ({d(g3['drought']['D'])}), not elsewhere"],
         ["4", "the same method with corrected training", "4 × 2,000", bold("beats all six rules in all four scenarios")]],
        [0.09, 0.36, 0.14, 0.41] if COURSE else [0.07, 0.38, 0.13, 0.42], "The four studies. The agent of Study 4 is the final solution."))

    # ================================================================ 2
    s.append(P("2. Problem formulation", h1))
    s.append(P("The problem is a finite-horizon MDP (S, A, P, R, γ) with T\u00a0=\u00a030 daily decisions, t\u00a0=\u00a00,\u00a0…,\u00a029. All quantities are in synthetic units."))
    s.append(P("2.1 One day", h2))
    s.append(P(
        "Every morning (1) the inflow arrives, and water above the capacity of 1,200 units is spilled. (2) The essential household demand of 220 units "
        "is served first; if less than that is available, the households get all of it. (3) The action sets how much of the "
        "remaining water is released, and to whom. (4) The rest stays for the next day, and soil, crops and reward are updated. The agent cannot change step 2: "
        "household priority is a rule of the environment, not something the agent has to learn."))
    s.append(fig("system.png", "The agent and its environment. Every policy reads the same eight values and returns one of 15 actions. The reward trains the "
                 "learned agents; for frozen policies it is only recorded.", 0.93))
    s.append(P("2.2 States and observations", h2))
    s.append(P(
        "The full state holds the storage, the weather, all demands, and the soil moisture and crop health of both farms. The agent observes the eight values of Table 3 "
        "and gets no forecast."))
    s.append(table(
        [["Observed value", "Range", "Levels used by the tables"],
         ["available water, after the inflow", "0 to 1,200 units", "below 350; 350 to 750; 750 and above"],
         ["weather today", "cool, normal, hot", "the same three"],
         ["day of the month", "1 to 30", "1–10; 11–20; 21–27; 28–30"],
         ["optional demand of both towns", "0 to 310 units", "below 120; 120 and above"],
         ["soil moisture of each farm (two values)", "0 to 1", "below 0.40; 0.40 to 0.75; 0.75 and above"],
         ["crop health of each farm (two values)", "0 to 1", "below 0.60; 0.60 and above"]],
        [0.34, 0.22, 0.44], "What the agent observes. The levels turn the observation into one of 3·3·4·2·3·3·2·2 = 2,592 table states; tile coding uses the exact values."))
    s.append(P("2.3 Actions", h2))
    s.append(P(
        "An action pairs a release share f (35, 65 or 100 % of the water left after the households) with one of five priorities, given as weights for town A, "
        "town B, farm A and farm B: <i>balanced</i> (1, 1, 1, 1), <i>towns</i> (4, 4, 1, 1), <i>farms</i> (1, 1, 3, 3), <i>farm A</i> (1, 1, 4, 1) and <i>farm B</i> "
        "(1, 1, 1, 4). This gives 15 actions. The released water is divided in proportion to weight × unmet demand. Nobody gets more than their demand; what one user "
        "cannot take is offered to the others or stays in the reservoir."))
    s.append(P("2.4 Environment dynamics", h2))
    s.append(P(
        "The weather is a Markov chain, and the inflow is uniform in a range that depends on it (Table 4). Town demand is 180 units (A) and 160 (B), plus a weather term and "
        "noise of up to ±10; 120 and 100 of these units are essential. A month starts with 500 units, normal weather, soil moisture 0.55 and 0.40, and crop health 0.85. All "
        "random values of a month are drawn from its seed in advance, so every policy meets exactly the same month. Everything else follows Equations 1 to 6 (S: storage, I: inflow; for each farm m: soil "
        "moisture, c: stress, h: health, o: overwatering)."))
    s.append(equations([
        ("Reservoir", "W = min(1200, S + I),    S′ = W − (all water allocated today)"),
        ("Released water", "L = min( f · max(0, W − 220), total optional and farm demand )"),
        ("Farm demand", "700 · (0.75 − m − rain + evaporation), rounded up, limited to 0 … 700"),
        ("Soil moisture", "m′ = clip( m + irrigation / 700 + rain − evaporation, 0, 1 )"),
        ("Crop stress", "c = clip( (0.40 − m′) / 0.40, 0, 1 ),    o = clip( (m′ − 0.90) / 0.10, 0, 1 )"),
        ("Crop health", "h′ = clip( h + 0.01 − 0.06 c − 0.02 o, 0, 1 )"),
    ]))
    s.append(table(
        [["Today", "cool", "normal", "hot", "Inflow", "Rain", "Evaporation", "Extra demand A / B"],
         ["cool", "0.70", "0.25", "0.05", "550–700", "0.08", "0.06", "−10 / −10"],
         ["normal", "0.15", "0.70", "0.15", "430–600", "0.02", "0.10", "0 / 0"],
         ["hot", "0.05", "0.25", "0.70", "250–420", "0.00", "0.17", "+30 / +20"]],
        [0.11, 0.09, 0.10, 0.09, 0.14, 0.09, 0.16, 0.22], "Weather. A hot day tends to be followed by another hot day, with little inflow, no rain and more demand.",
        groups=[("", 1), ("probability tomorrow", 3), ("effect today", 4)]))
    s.append(P("2.5 Reward and objective", h2))
    s.append(equations([
        ("Daily reward", "r = −8 E − 1.5 O − 2 C − 0.05 L / 800 − 0.10 X / 1200"),
        ("Bonus on day 30", "+ 4 H + 0.5 S′ / 1200"),
        ("Return", "G = Σ<sub>t = 0…29</sub>  0.97<super>t</super> r<sub>t</sub>"),
    ]))
    s.append(P(
        "E and O are the unserved shares of the essential and of the optional town demand, C and H the mean stress and health of the two farms, and X the spilled water. "
        "Missing household water costs by far the most. The goal is the highest expected return G. Each episode ends after 30 daily decisions. With γ = 0.97, the day-30 reward "
        f"has a weight of 0.97<super>29</super> ≈ {0.97 ** 29:.2f} in the return computed from day 1. The weights of the reward terms are our own choice (Section 7)."))
    s.append(P("2.6 Scenarios", h2))
    s.append(table(
        [["Scenario", "Change", "What makes it difficult"],
         ["normal", "none", "optional demand and farms compete; spilled water is lost"],
         ["drought", "120 units less inflow every day", "the only scenario in which households can run short: inflow can fall to 130 units, below 220"],
         ["heatwave", "every day is hot", "far too little water for both farms; crop health falls to almost zero under every policy"],
         ["demand spike", "60 units more demand in each town", "optional demand is above everything seen in normal months"]],
        [0.15, 0.27, 0.58], f"The four scenarios. {code('urban_demand_spike')} in the code is called demand spike here."))

    # ================================================================ 3
    s.append(P("3. Environment, rules and evaluation", h1))
    s.append(RunIn("Simulator.",
        "We wrote the environment in Python and NumPy instead of using an existing platform, because household priority had to be part of the dynamics. The water balance and all value ranges are "
        "checked on every simulated day, and every run can be repeated from its seed. Before any RL run, the water that farms need was "
        "calibrated with the rules only. With the first value (250 instead of 700 in Equation 3), water was scarce on about 6 % of the normal days, and the choice of action mattered on about 21 %. With 700 these "
        "shares are 28 % and 55 %, so there is something to learn."))
    s.append(RunIn("Rules.", "The agents compete with six fixed policies (Table 6). They read the same observation and never see the future."))
    s.append(table(
        [["Rule", "Decision every morning"],
         ["balanced_full", "release 100 %, equal priority"],
         ["balanced_conservative", "release 65 %, equal priority"],
         ["urban_full", "release 100 %, priority to the towns"],
         ["random_policy", "a random action"],
         ["heuristic_rule", "release 65 % on a hot day with less than 350 units, otherwise 100 %; priority to the farms if the soil of one is below 0.40"],
         ["myopic_greedy", "the action with the best reward today, computed with the exact one-day model"]],
        [0.25, 0.75], "The six rule-based baselines. The best one is chosen separately in each scenario."))
    s.append(RunIn("Evaluation.",
        "Frozen agents act greedily (ε = 0). Agents and rules play the same months, so every comparison is paired: for each month we take the return of the agent, averaged "
        "over its training runs, minus the return of the rule. D is the mean of these differences, given with a 95 % confidence interval. When several rules or scenarios "
        "are tested together, the interval is widened (Bonferroni). In Studies 3 and 4 a second analysis, a crossed bootstrap, resamples the months and the training runs "
        "together, because another training run gives a slightly different agent. We claim a win only if both analyses agree. The best rule of a scenario is picked on the test months themselves, which favours the rules. We also report household shortfall, crop "
        "stress, crop health and the share of optional demand that was served."))

    # ================================================================ 4
    s.append(P("4. Methods", h1))
    s.append(P("4.1 Choice of algorithms", h2))
    s.append(P(
        "The actions are few and discrete, the month is short, simulated months are cheap, and the agent does not know the model. This suits model-free temporal-difference control [2]. We started "
        "with tables, where every learned value can be inspected, and moved to linear function approximation with tile coding [3, 4] when the tables fell "
        "short. Deep Q-networks are the most common choice in the water literature [1], but they are harder to tune and to inspect. We tried Double DQN [5] on validation months; it did "
        "not improve consistently, so it was not taken to a test."))
    s.append(P("4.2 Tabular Q-Learning and SARSA", h2))
    s.append(equations([
        ("Q-Learning", "Q(s, a) ← Q(s, a) + α [ r + γ max<sub>b</sub> Q(s′, b) − Q(s, a) ]"),
        ("SARSA", "Q(s, a) ← Q(s, a) + α [ r + γ Q(s′, a′) − Q(s, a) ]"),
    ]))
    s.append(P(
        "In SARSA, a′ is the action that the agent really chooses next. Q-Learning learns the value of the greedy policy; SARSA learns the value of the policy it follows, including its exploration. Both start from Q = 0. Actions are ε-greedy: ε "
        "falls linearly from 0.50 to 0.05 during the first 80 % of training and then stays there. After day 30 there is no next state, and the target is r alone."))
    s.append(P("4.3 SARSA with tile coding", h2))
    s.append(P(
        "A table cannot tell 468 from 700 units of water, because both are in the middle level, and what it learns at 749 units does not help at 751. Tile coding places eight overlapping grids on the "
        "exact values, each shifted by a fraction of a tile. A morning activates one tile in every grid. Mornings that are close share most of their tiles, so learning carries over; mornings that are "
        "far apart share none (Figure 2a). The inputs are combined in groups, and each group is kept separately for each kind of weather (Table 7)."))
    s.append(equations([
        ("Action value", "Q(s, a) = Σ<sub>i in F(s)</sub> w<sub>a,i</sub>    (F(s): the n active tiles of the morning)"),
        ("SARSA update", "w<sub>a,i</sub> ← w<sub>a,i</sub> + (α / n) [ r + γ Q(s′, a′) − Q(s, a) ]    for every i in F(s)"),
    ]))
    s.append(P("4.4 Corrected training (Study 4)", h2))
    s.append(P(
        "Study 4 keeps the simulator, the reward, the actions, the observed values, γ, ε and the update rule. It changes four things. <b>(1) Training months:</b> one agent per scenario, trained on "
        "months of that scenario, instead of one agent trained on normal months only. <b>(2) Step size:</b> α = 0.10 for the first 30 % of training, then decreased linearly toward zero, instead of a "
        "constant 0.10. The convergence results for SARSA and for linear value estimates need step sizes that shrink [2, 3, 9]; with a constant step, the values keep following the latest months. "
        "<b>(3) Length:</b> 256,000 training months instead of 32,000. <b>(4) Tiles:</b> slightly finer (Table 7). Besides the 40 final agents (ten per scenario) we trained 65 control agents that have only some of "
        "these changes, to see which change does what."))
    s.append(table(
        [["Group", "Study 3 (tiles per input)", "Final agent (tiles per input)"],
         ["G0", "water 6, soil A 6, soil B 6", "water 6, soil A 6, soil B 6, <b>day 4</b>"],
         ["G1", "water 6, health A 4, health B 4, day 4", "the same"],
         ["G2", "water 6, optional demand 6, day 4", "the same"],
         ["G3", "–", "<b>water 8, optional demand 4, soil A 4, soil B 4</b>"],
         ["active / all tiles", "24 of 35,112", "32 of 95,040"]],
        [0.16, 0.37, 0.47] if COURSE else [0.20, 0.37, 0.43], "Tile groups. Each group has eight shifted grids for each of the three kinds of weather. Every action has its own weight for every tile."))
    s.append(fig("representation.png",
                 f"(a) Water levels that count as similar to 468 units: one wide level in the table, a gradual decline with tile coding. (b) The same hot drought morning (day 23 of one month) with "
                 f"different amounts of water: mean release share chosen by ten models of each kind (final agent: trained on drought). The households take 220 of the 468 units; the other {468 - 220} face a demand of {demand23:.0f}."))
    s.append(P("4.5 Hyperparameters", h2))
    s.append(table(
        [["Study", "Compared", "Selected on", "Result"],
         ["1", "α 0.01 to 0.20, γ 0.90 / 0.97 / 0.99 (66 runs)", "100 validation months; drought shortfall not above balanced_full", "Q-Learning: α 0.01, γ 0.90; SARSA: α 0.01, γ 0.97"],
         ["2", "α, length (8,000 / 32,000), start of ε, mixed training scenarios, masking of untried actions (160 models)", "200 new validation months, drought; simplest setting within one standard error",
          "32,000 months, normal only, γ 0.97; α 0.005 (Q-Learning), 0.01 (SARSA)"],
         ["3", "tile coding with α 0.01, 0.05, 0.10 (3 runs each)", "200 new validation months, drought; shortfall limit", "α 0.10"],
         ["3b", "α 0.10, 0.15, 0.20 with 32,000, 64,000, 128,000 months, constant step", "200 new validation months", "gains within the noise of the training runs; not adopted"],
         ["4", "schedule of α, length, training months, tiles", "exploratory check on other months, including the test months of Study 3; then written down", "Section 4.4, confirmed on unused test months and by 65 controls"]],
        [0.09, 0.35, 0.28, 0.28] if COURSE else [0.07, 0.36, 0.29, 0.28], "Hyperparameter search. Validation months are never test months. The exploratory check before Study 4 is described in Section 1."))

    # ================================================================ 5
    s.append(P("5. Results", h1))
    s.append(P("5.1 Tables: not better than the rules (Studies 1 and 2)", h2))
    sa1 = {sc: gaps[(1, "sarsa")][sc] for sc in SCENARIOS}
    s.append(P(
        f"In Study 1 neither table beat the best rule in any scenario (Figure 3). SARSA was behind by {v(-sa1['normal'][0])} in normal months, {v(-sa1['heatwave'][0])} in the heatwave and {v(-sa1['urban_demand_spike'][0])} in the demand spike. In "
        f"drought it was slightly ahead ({d(sa1['drought'][0])}), but not significantly. Tuning and four times more training (Study 2) helped a little: Q-Learning reached {d(q2[0])} in drought, "
        f"95 % CI {ci(q2[1], q2[2])}, still not significant against the two strongest rules."))
    s.append(P(
        f"<b>Why the tables fell short.</b> Training visited only {100 * min(cover):.0f}–{100 * max(cover):.0f} % of the 2,592 states, and very different mornings share one row. In the sweep of Figure 2b, which "
        f"changes only the amount of water on one morning, all ten tabular SARSA models of Study 3 selected the 100 % release action at each tested level from {full_from} units upward. Actual delivery was capped by demand (Equation 2): at 468 "
        f"available units this emptied the reservoir, whereas at 700 units it left {left(700):.0f} in storage."))
    s.append(fig("progress.png", "Gap to the best rule in every study, with 95 % confidence intervals (most are smaller than the marker). Each study has its own test months; the best rule is the best one on those months."))
    s.append(P("5.2 Tile coding: a first win, in drought (Study 3)", h2))
    s.append(P(
        f"On 1,000 new months per scenario, SARSA with tile coding beat SARSA with a table in drought by D = {d(boot3['D'])}, 95 % CI {ci(boot3['ci95_low'], boot3['ci95_high'])}, bootstrap "
        f"{ci(boot3['boot_ci95_low'], boot3['boot_ci95_high'])}. It also beat each of the six rules after the correction for six comparisons, the best one by {d(g3['drought']['D'])}. Household shortfall fell from "
        f"{dr3(tab, 'essential_shortfall_volume'):.0f} to {dr3(tile, 'essential_shortfall_volume'):.0f} units per month ({pct(dr3(tile, 'essential_shortfall_volume') / dr3(tab, 'essential_shortfall_volume') - 1).replace('-', '−')}), at the price of slightly lower crop health "
        f"({dr3(tab, 'final_mean_health'):.3f} to {dr3(tile, 'final_mean_health'):.3f}). In the other scenarios the best rule stayed ahead, by {v(-g3['normal']['D'])} (normal), {v(-g3['heatwave']['D'])} (heatwave) and "
        f"{v(-g3['urban_demand_spike']['D'])} (demand spike)."))
    s.append(P("5.3 Why the agent lost outside drought", h2))
    s.append(P(
        f"Our first explanation was that the rules are already close to the optimum: a planner that knows the whole month in advance had gained only {v(head['heatwave']['gap_D'])} to {v(head['urban_demand_spike']['gap_D'])} over the best "
        f"rule outside drought (Study 2). This explanation was wrong. The planner is a limited beam search, and on {beam_worse} of {beam_n} normal months its own plan was worse than one of the six rules, so it is not an upper bound. The agent "
        f"also lost in normal months, the only ones it had trained on, to {code('urban_full')}, a rule that repeats one action and that the agent could represent exactly. This pointed to the training. "
        f"Table 9 changes it step by step."))
    g = lambda c, t, sc: gain[f"{c}|trained on {t}|tested in {sc}"]                       # noqa: E731
    cell = lambda x: f"{d(x['D'])} ({x['runs_positive']}/{x['runs']})"                    # noqa: E731
    s.append(table(
        [["Training", *(SHORT[x] for x in SCENARIOS)],
         ["1  as in Study 3 (new runs)", *(cell(old[x]) for x in SCENARIOS)],
         ["2  only longer (256,000 months)", *(cell(g("longer", "normal", x)) for x in SCENARIOS)],
         ["3  longer, decreasing step", *(cell(g("longer_decreasing", "normal", x)) for x in SCENARIOS)],
         ["4  only on its own scenario", "as row 1", *(cell(g("own_scenario", x, x)) for x in SCENARIOS[1:])],
         ["5  all changes except the finer tiles", cell(g("longer_decreasing", "normal", "normal")), *(cell(g("all_but_tiles", x, x)) for x in SCENARIOS[1:])],
         [bold("6  final agent"), *(bold(cell(g("study4", x, x))) for x in SCENARIOS)]],
        [0.32, 0.17, 0.17, 0.17, 0.17], "Gap to the best rule after each change, on the test months of Study 4 (in brackets: training runs above the best rule). Rows 1 to 3 were trained on normal months only."))
    c1, c2, c3 = (cause[k] for k in ("C1_training_scenario_heatwave", "C2_training_scenario_spike", "C3_decreasing_step_normal"))
    lng, own = desc["longer_training_alone_normal"], desc["own_scenario_alone_drought"]
    tiles_ = [desc[f"finer_tiles_{x}"]["D"] for x in SCENARIOS]
    s.append(RunIn("Heatwave and demand spike: the wrong training months.",
        f"In a heatwave every day is hot, and in a demand spike the optional demand is higher than anything seen in training, so 8 of the 24 active tiles were never trained. Training on the tested scenario, with nothing "
        f"else changed, closed {pct(closed['heatwave'])} and {pct(closed['urban_demand_spike'])} of the gap (rows 1 and 4: {d(c1['D'])} and {d(c2['D'])})."))
    s.append(RunIn("Normal: a step size that never decreases.",
        f"Eight times more training with a constant step did not help ({d(lng['D'])}, rows 1 and 2). The same training with a decreasing step did ({d(c3['D'])}, 95 % CI {ci(c3['ci95_low'], c3['ci95_high'])}, rows 2 and 3), and the curves separate "
        f"only after the step starts to fall (Figure 4a). This also explains why longer training had not helped in Study 3."))
    s.append(RunIn("Drought: only the combination.",
        f"Training on drought months alone made the result worse ({d(own['D'])}). Together with longer training and a decreasing step it gave the largest gain."))
    s.append(RunIn("Finer tiles: a small effect.",
        f"Without them the agent also beats the best rule in all four scenarios (row 5). They changed the result by only {d(min(tiles_))} to {d(max(tiles_))}."))
    s.append(fig("learning.png", "Learning curves on 200 development months: gap to the best rule during training. Dashed: the step size starts to fall. (a) Thin lines are single runs."))
    s.append(P("5.4 The final agent against all six rules", h2))
    s.append(table(
        [["Gain over", *(SHORT[x] for x in SCENARIOS)],
         *[[r, *(bold(d(prim[x]["versus"][r]["D"])) if best[x] == r else d(prim[x]["versus"][r]["D"]) for x in SCENARIOS)] for r in RULE_NAMES]],
        [0.30, 0.175, 0.175, 0.175, 0.175], "Mean gain of the final agent over each rule (bold: the best rule of the scenario). All 24 corrected lower bounds are above zero, in both analyses."))
    s.append(P(
        f"On average over the test months, the final agent beats every rule in every scenario, and so does each of its ten training runs. It does not win every month. In the normal scenario, individual trained policies scored above, equal to, or below {code(best['normal'])} in "
        f"approximately {pct(one['win'])}, {pct(one['tie'])} and {pct(one['loss'])} of the {one['pairs']:,} run–month comparisons, respectively. The average gain on wins was {v(one['mean_win'])} points and the average loss on losses was {v(one['mean_loss'])}. "
        f"These descriptive comparisons share the same {one['months']:,} test months, so they are not independent. For statistical inference, we first averaged the ten training runs within each month."))
    s.append(P("5.5 What the agent does differently", h2))
    N, D_, H, U = (phys[x] for x in SCENARIOS)
    s.append(P(
        f"We replayed the frozen agents on the 200 development months to see where the gain comes from (Figure 5; descriptive). <b>Normal:</b> {code('urban_full')} always puts the towns first. The agent gives them a little less "
        f"({pct(N['study4']['optional_served_frac'])} instead of {pct(N['urban_full']['optional_served_frac'])} of their optional demand, Table 11) and keeps the crops less stressed. "
        f"<b>Drought:</b> the best rule releases everything every day. The agent saves when it matters most: on hot days, when little water arrives and tomorrow is probably hot as well, it releases {pct(hot['final'])} of the water left after the households, while the Study 3 agent released "
        f"{pct(hot['study3'])}. On the morning of Figure 2b all ten final agents keep water back ({sum(x == 0.35 for x in day23['release_at_468']['final'])} of them release only 35 %), against {keep['study3']} of ten in Study 3 and none of the tables. "
        f"<b>Heatwave:</b> there is not enough water for both farms. All ten training runs found a strategy that none of the six rules contains: they first give priority to one farm, whose crops reach half of the maximum stress on day {half('final')} instead of day {half('rule')}, and switch to "
        f"the towns when the farm can no longer be saved. <b>Demand spike:</b> the agent serves slightly more optional demand than {code('heuristic_rule')} and still has less crop stress."))
    bc, short_ = s4["drought_screen"]["study4_minus_balanced_conservative"], {p: x["essential_shortfall_volume"] for p, x in D_.items()}
    assert bc["ci95_low"] < 0 < bc["ci95_high"]
    s.append(P(
        f"The physical outcomes on the test months point the same way (Table 11). In drought the final agent cuts the household shortfall by about {pct(1 - short_['study4'] / short_[best['drought']])} compared with {code(best['drought'])}, the rule with the best return ({short_['study4']:.1f} instead of {short_[best['drought']]:.1f} units per month), and has healthier crops. Its shortfall is similar to that of "
        f"{code('balanced_conservative')} ({short_['balanced_conservative']:.1f} units), the most careful rule: the 95 % CI of the difference, {ci(bc['ci95_low'], bc['ci95_high'], 1)}, includes zero, which does not prove that the two are equal. The return of the agent is much better ({d(prim['drought']['versus']['balanced_conservative']['D'])}). "
        f"Households are always served first, but they can still run short when too little water is available."))
    s.append(fig("behaviour.png", "The final agent on 200 development months. (a) Difference to the best rule, split by the terms of the reward. (b) Household water missing since the start of the month. (c) Mean crop stress per farm and day."))
    keys, names = ("mean_daily_stress", "final_mean_health", "optional_served_frac"), ("rule", "Study 3", bold("final"))
    rows = [["Scenario", *names, *names, *names]]
    for sc in SCENARIOS:
        row = [SHORT[sc]]
        for k in keys:
            values = [pct(phys[sc][p][k]) if k == "optional_served_frac" else f"{phys[sc][p][k]:.3f}" for p in (best[sc], "study3_settings", "study4")]
            row += [values[0], values[1], bold(values[2])]
        rows.append(row)
    assert all(phys[sc][p]["essential_shortfall_volume"] == 0 for sc in SCENARIOS if sc != "drought" for p in phys[sc])
    short = [f"{D_[p]['essential_shortfall_volume']:.1f}" for p in (best["drought"], "study3_settings", "study4")]
    s.append(table(rows, [0.145] + [0.095] * 9, f"Physical outcomes on the test months, mean per month: best rule, agent with the settings of Study 3 (trained again) and final agent. Households run short only in drought, by {short[0]} units per month with the best rule, "
                   f"{short[1]} with the settings of Study 3 and {short[2]} with the final agent.", groups=[("", 1), ("crop stress (0 to 1)", 3), ("crop health on day 30", 3), ("optional demand served", 3)]))

    # ================================================================ 6
    s.append(P("6. Implementation and reproduction", h1))
    s.append(P(
        f"<b>Code.</b> The package {code('3_code/smartwater')} uses only NumPy and Matplotlib; the simulator, both tabular algorithms, the tile coder and SARSA with tile coding are our own code. {code('environment.py')}, {code('actions.py')} and "
        f"{code('rewards.py')} are the MDP, {code('agents.py')}, {code('tile_coding.py')} and {code('tile_sarsa.py')} the agents, {code('baselines.py')} the rules and {code('study4.py')} the final study. "
        f"<b>Tests.</b> 316 automated tests cover the dynamics, the updates, the statistics and the separation of training and test months. <b>Reproduction.</b> {code('python -m smartwater.study4 analyze')} recomputes the results of Study 4 "
        f"from the saved test months in seconds; training its 105 models takes about 100 minutes on a 6-core computer. The models were frozen with SHA-256 hashes before the test, and the code refuses to use the test months a second time. With the settings of Study 3, "
        f"the training loop of Study 4 reproduces the earlier model bit for bit. An offline interactive demo is in {code('4_demo/')}."))

    # ================================================================ 7
    s.append(P("7. Discussion", h1))
    s.append(RunIn("The training decided, not the algorithm.",
        f"The same update rule, reward and simulator gave an agent that lost by {v(-old['heatwave']['D'])} in the heatwave and one that wins by {v(top['heatwave']['D'])}. Tile coding gave the first win, in drought, but the larger step came from the training months "
        f"and the step size. Without the controls we would have blamed the method, or accepted that the rules cannot be beaten."))
    s.append(RunIn("Strong rules are essential.",
        f"The Study 3 agent already beat {code('random_policy')} and {code('balanced_conservative')} in all four scenarios. Only the comparison with the strongest rules showed that its training was not good enough. These rules are probably strong because the hardest decision, water for "
        f"households, is made by the environment, and because the reward punishes unmet town demand directly, which suits {code('urban_full')}."))
    s.append(RunIn("The hypotheses.",
        f"H1 was not supported in Studies 1 and 2, was supported in drought in Study 3, and is supported in all four scenarios in Study 4. H2 holds for the final agent against the best rule of every scenario (Table 11), as a description and not as a "
        f"tested claim. H3 is supported for the step size and the scenario: they decided the outcome, and no single agent wins everywhere. The discount and the exploration were varied only in the early studies."))
    s.append(RunIn("Comparison with existing work.",
        "A review of 40 studies on RL in water management found that deep Q-networks are the most common method, that most agents are trained in simulators, and that constraints are mostly written into the reward [1]. In stormwater control, deep Q-learning was very "
        "sensitive to the design of the reward [6]. We put the household constraint into the dynamics, where no reward can trade it away, and use a linear model that can be inspected. RL results differ between training runs [7, 8], so every "
        "final agent was trained ten times and the bootstrap resamples the runs. Numbers from different simulators cannot be compared."))
    s.append(RunIn("Practical impact.",
        "A water authority could test a learned policy offline against its own rules in this way before any trial, with household supply protected by construction. It would also have to recognise the current scenario to choose the agent."))
    s.append(RunIn("Limitations.",
        f"(1) The agents are specialists. Outside its own scenario an agent can be far worse than the rules: the demand-spike agent loses by {v(-outside[0])} in the heatwave. (2) The gain is an average (Section 5.4). (3) The model is synthetic, and the reward weights are our choice; other weights could change the ranking. "
        f"(4) In the heatwave crop health ends near zero under every policy, so the gain there has little practical value. (5) The settings of Study 4 were chosen after the earlier results were known, in an exploratory check that included the test months of Study 3 (Section 1). The test on unused months confirms them, but the idea came from the data. "
        f"(6) We did not train the tables again with the corrected training, so we cannot say how much of the final gain needs tile coding. (7) A linear decrease of the step size is a practical choice; we do not claim convergence or an optimal policy."))
    s.append(RunIn("Future work.", "One agent that recognises the scenario from its observations, a study of how the reward weights change the ranking, and a calibration to a real reservoir."))

    # ================================================================ 8
    s.append(P("8. Conclusion", h1))
    s.append(P(
        f"We formulated daily water allocation with absolute household priority as an MDP and compared learned agents with six rules in four studies. Tables did not beat the best rule. Tile coding gave the first significant win, in drought. The other losses came from the training: "
        f"with months of the tested scenario, a step size that decreases linearly toward zero and enough training, SARSA with tile coding beats all six rules in all four scenarios, by {d(top['normal']['D'])} to {d(top['drought']['D'])} over the best one. The project contributes a benchmark with a hard constraint and strong "
        f"rules, a controlled explanation of why the agent first lost, and a correction confirmed on new months. The result holds in simulation, on average, with one agent per scenario and a scenario that is known in advance."))
    s.append(Spacer(1, 6))
    s.append(P(
        "<b>Parts of the assignment.</b> Project overview: Section 1. Problem formulation (states, actions, rewards, dynamics): Section 2. Methodology (algorithms, implementation, hyperparameters): Sections 3, 4, 6. "
        "Results: Section 5. Discussion: Section 7. Conclusion: Section 8.", small))
    tools = "Python 3.12, NumPy, Matplotlib; ReportLab for this document. No RL library is used. An AI coding assistant (Claude) was used for the code, the tests and this report."
    if COURSE:                                  # the reference list does not count towards the page limit
        s += [PageBreak(), P("References", h1)]
        for i, (full, _) in enumerate(REFERENCES, 1):
            s.append(P(f"[{i}] {full}", reference))
        s += [Spacer(1, 6), P(f"<b>Tools.</b> {tools}", ParagraphStyle("tools", parent=reference, leftIndent=0, firstLineIndent=0))]
    else:
        s.append(P("<b>References and tools.</b> " + " ".join(f"[{i}] {short_}" for i, (_, short_) in enumerate(REFERENCES, 1)) + " Tools: " + tools, small))

    s = glue_headings(s)
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=VMARGIN, bottomMargin=VMARGIN,
                            title=TITLE, author=", ".join(n for n, _ in AUTHORS))
    doc.build(s, onFirstPage=page_number, onLaterPages=page_number)
    import pymupdf
    pdf = pymupdf.open(str(PDF))
    refs = next(i + 1 for i, p in enumerate(pdf) if re.search(r"(?m)^References( and tools\.)?\s*$|References and tools\.", p.get_text()))
    print(f"wrote {PDF.name}: {pdf.page_count} pages, the references start on page {refs}")


if __name__ == "__main__":
    main()
