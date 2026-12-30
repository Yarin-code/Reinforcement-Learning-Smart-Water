# Study 3 — Gate A report: linear semi-gradient SARSA with tile coding

*2026-12-13. Scope: Gate A only (implementation, tests, smoke run, validation screening). No test seed was used, no
final model was trained, nothing was pushed, and the report and presentation were not touched.*
Protocol: `docs/STUDY3_PROTOCOL.md`, SHA-256 `d9d1c30b…35fc`, recorded in `outputs/study3/protocol_record.json` at
commit `f0ec721` before the first experiment.

## Bottom line

On the 200 validation episodes, the pre-registered rule selected **tile SARSA with α_eff = 0.10**. In **drought**
(the target) it beat matched tabular SARSA by **D = +0.340 (95 % CI +0.20 to +0.48)**. Each of the three
seed-matched pairs was positive (+0.50, +0.18, +0.34). It also beat all six rule-based baselines, with every
episode-level CI above zero, and it had the **lowest avoidable essential shortfall of any learned policy** (111.6
units per episode, against 137.9 for tabular and 145.0 for the reference baseline).

The result is **not a uniform improvement.** Tile SARSA was **worse than tabular in `normal`** (its own training
scenario: −0.29, CI −0.38 to −0.20) and in **`urban_demand_spike`** (−0.48). It was much better in `heatwave`
(+1.98), but still about 2 points below the best rule there. Only the largest step size worked: α_eff = 0.01 and
0.05 were *worse* than tabular in drought. All of this is validation evidence from 3 training runs per setting,
with selection done on the same episodes.

**Recommendation: Gate B is justified, but only as a test of the narrow drought hypothesis, and with the limits in
§7 stated in advance.** Details and the decisions needed before Gate B are in §8.

## 1. What was implemented, and how it maps to Lecture 7

Lecture 7 was re-read from `ACML_RL_Lecture07_Function_Approximation.pdf` (from `new mats.zip`). The cited pages
match the brief.

| Lecture 7 | Implementation |
|---|---|
| p. 15 linear values; p. 23 control with approximation, SARSA target | `tile_sarsa.py`: Q_w(s,a) = Σ_{i∈F(s)} W[a,i]; δ = r + γ Q_w(s′,a′) − Q_w(s,a); terminal δ = r − Q_w(s,a) |
| p. 24 action-out, only the chosen action's row moves | W has shape (15, 35,112); only W[a, F(s)] is updated |
| pp. 16–17 coarse and tile coding, one active tile per tiling | `tile_coding.py`: 3 groups × 8 offset tilings → exactly 24 active binary features |
| p. 26 step α split over the active tiles | per-feature step α_eff/24, so one update moves Q by exactly α_eff·δ (tested) |
| p. 25 zero initial weights are optimistic | kept, measured per decision, **not masked** |
| p. 18 aggregated features are not Markov | stated as a limitation; the attribution control probes it |

This is the textbook algorithm (one-step semi-gradient SARSA, episodic). It is not a new method. There are no
eligibility traces, replay or networks, and no other algorithm was added.

## 2. Studies 1–2 and the simulator were not modified (regression evidence)

* `outputs/study3/regression_vs_original_zip.json`: **261 of 263 files in the working copy are byte-identical** to
  `SmartWater_Submission.zip` (sha256 `c4914296…`). The two intended changes are 9 added lines in
  `smartwater/cli.py` (refuse 61000–61999 in `guard_seeds`) and one index row in `docs/README.md`. The report,
  presentation, demo, simulator, agents, baselines, every config, and every Study 1/2 model and output are unchanged.
* Configuration hashes are unchanged: default `b5d69a7a56654f39` (checked by the existing test), study2
  `13e553f5a383a2b9`. `configs/study3.json` differs from `default.json` only in `seeds.training` and an added
  `study3` block (checked by a test).
* All 196 pre-existing tests still pass.
* Git: the folder was not a repository. I extracted the zip into `work/SmartWater_Submission/`, made the
  unmodified submission the first commit (`64d7598`), and did all Study 3 work on the local branch
  `study3/sarsa-tile-coding`. There is no remote and nothing was pushed. The zip and the course PDFs are untouched.

## 3. Feature design, step sizes, tests, reproducibility, runtime

**Features (fixed before any result; protocol §4).** Inputs are the eight quantities the tabular encoder bins,
taken before binning: available/1200, soil A/B, health A/B, day/29, optional pressure/310, and weather as an exact
category.

The normaliser 310 is the config maximum: (180+30+10+60−120) + (160+20+10+60−100).

| Group | Inputs (bins) | Features |
|---|---|---|
| G0 | available (6), soil A (6), soil B (6) | 8,232 |
| G1 | available (6), health A (4), health B (4), day (4) | 21,000 |
| G2 | available (6), optional pressure (6), day (4) | 5,880 |
| | **total** (× 15 actions = 526,680 weights, 4.2 MB) | **35,112** |

Tilings are offset by ((t·odd_j) mod 8)/8 tile, with odd_j ∈ {1,3,5,7}. Indices are mixed-radix (no hashing,
no collisions). Invalid inputs raise an error instead of being clipped.

**Feature overlap** (`outputs/study3/diagnostics/feature_overlap.json`, development seeds):
* two observations in the *same* tabular state share on average only **9 of 24** features, and only 3.5 % of them
  are identical. Tile coding resolves a lot of what the tabular state aliases;
* observations ±10 units of water apart share 23/24 features; ±50 apart share 19.6; ±200 apart share 6.9.

**Tests: 64 new, all pass.** The full suite gives **260 passed, 95 skipped**. The 95 skips are exactly the
pre-existing ones. They need files that are not shipped with the submission: Phase 5 daily traces or the Phase 6A
manifest (52), Revision 1 evidence or scripts (23 + 10 + 8), the preflight mapping (1) and the visualiser's daily
traces (1). These skips are not passes.

The new tests cover:
* *Tile IDs:* deterministic; exactly 24 distinct per observation; boundaries at 0 and 1; the index is a bijection of
  an independent re-implementation of the tile formula (no collisions); weather categories share nothing;
  400 vs 700 water are fully distinguished although the tabular encoder aliases them; nearby observations share
  features; changing any non-input field (inflow, demands, …) leaves the features unchanged; invalid or terminal
  inputs are rejected.
* *Updates:* a hand-computed non-terminal update where the chosen next action is *not* the argmax; no bootstrap on a
  terminal step; only W[a, F(s)] changes; Q moves by exactly α_eff·δ; a neighbour learns in proportion to the
  features it shares, while disjoint states and other actions do not change; with one-hot features the update is
  identical to tabular `SarsaAgent` (500 random transitions).
* *Training loop:* the bootstrap action equals the next action executed; same-seed training is bit-identical;
  checkpoints do not change training.
* *Models:* save/load is exact; loaded weights are read-only; evaluation does not change the hash. Seven kinds of
  malformed model are rejected (NaN, shape, tampered weights, schema version, algorithm, extra array, input mode),
  and the tabular loader refuses tile models.
* *Seeds and conditions:* the seed guards (16 refusal cases, including boundary-crossing requests and the locked
  test range under every config); identical exogenous conditions for all policies; the essential-first invariant.

Unit tests use synthetic observations, unit-test seeds 9xxxx, and a test-only training seed 99. They never use a
reserved seed.

**Smoke run** (`outputs/study3/smoke/smoke_summary.json`; 500 episodes, seed 31, α_eff 0.05). Passed every check:
* finite weights (max |w| 0.29) and finite TD errors;
* no invariant violation (the environment checks every day);
* bit-identical re-training for both agents (tile `56845f74…`, tabular `fcca1456…`);
* weight hashes identical before and after evaluation;
* peak traced memory 14.5 MB for the tile agent (2.5 MB for tabular).

**Runtime** (Ryzen 5 3600, 6 cores / 12 threads, 16 GB; Python 3.13.0, NumPy 2.4.3; 4 workers):
* one 32k-episode run: about 130 s for tile, about 74 s for tabular (Study 2 logged 75 s);
* all 12 screening runs: 401 s wall;
* the 3 coarse-control runs: about 135 s;
* validation evaluation of 12 models and the baselines: 20 s.

Running `tracemalloc` slowed training about 5×, so it is used only in the smoke run.

## 4. Screening results (validation seeds 22000–22199, 200 episodes × 4 scenarios, all reported)

The reference drought baseline, fixed by the rule, is **`heuristic_rule`** (mean −21.325). On these seeds the six
baselines lie within 0.55 of each other. The best baseline is not the same one as on Study 2's validation seeds
(`myopic_greedy`).

**Selection table** (`outputs/study3/validation/selection.json`, `selection_table.csv`).
D is the drought difference against `heuristic_rule`, averaged over 3 runs and paired by episode.

| Config | D vs reference (SE) | Per-run D (seeds 31/32/33) | Avoidable shortfall (ref 145.0) | Eligible |
|---|---|---|---|---|
| tile α_eff 0.01 | −0.110 (0.080) | −0.58 / +0.04 / +0.21 | 116.9 | yes |
| tile α_eff 0.05 | −0.074 (0.109) | +0.21 / +0.01 / −0.45 | 114.5 | yes |
| **tile α_eff 0.10** | **+0.486 (0.098)** | **+0.63 / +0.40 / +0.43** | **111.6** | **yes → selected** |
| tabular SARSA α 0.01 (control) | +0.145 (0.062) | +0.13 / +0.22 / +0.08 | 137.9 | — |

How α = 0.10 was chosen: no other α was within one SE (0.098) of its score, so the smaller-α tie-break did not
apply. It shows no instability: weights stay finite and the largest |Q| at evaluation is 23, far below the
pre-set limit of 500.

**Paired comparisons for the selected setting** (`paired_comparisons.csv`; D with its 95 % CI).

| Scenario | vs matched tabular | vs best baseline of that scenario | vs balanced_conservative |
|---|---|---|---|
| **drought** | **+0.340 [+0.20, +0.48]** | +0.486 [+0.29, +0.68] (heuristic_rule) | +0.705 [+0.52, +0.89] |
| normal | **−0.288 [−0.38, −0.20]** | −0.600 [−0.78, −0.42] (urban_full) | +0.704 |
| heatwave | +1.981 [+1.92, +2.05] | −1.998 [−2.08, −1.92] (urban_full) | +1.811 |
| urban_demand_spike | **−0.484 [−0.60, −0.37]** | −1.216 [−1.38, −1.06] (heuristic_rule) | +0.069 [−0.08, +0.22] |

**Drought, against each of the six baselines.** D (95 % CI):

| Baseline | D (95 % CI) |
|---|---|
| balanced_full | +0.825 [+0.63, +1.02] |
| balanced_conservative | +0.705 [+0.52, +0.89] |
| urban_full | +0.532 [+0.32, +0.75] |
| random_policy | +1.025 [+0.82, +1.23] |
| heuristic_rule | +0.486 [+0.29, +0.68] |
| myopic_greedy | +0.636 [+0.38, +0.90] |

For comparison, matched tabular SARSA's CI crosses 0 against `urban_full` (+0.19, CI from −0.05). These are
ordinary 95 % CIs from screening, not the confirmatory family.

**Safety (drought).**
* Avoidable essential shortfall is 111.6 per episode, against 137.9 for tabular and 145.0 for the reference
  baseline. Only `balanced_conservative` (80.1) and `random_policy` (94.3) are lower.
* Every shortfall in this environment is avoidable: the essential-only counterfactual has none.
* Tile SARSA gives up crop health to achieve this: final health 0.712, against 0.731 for tabular and 0.775 for the
  reference baseline.
* Passing the +10 screen is not a proof of safety.

**Behaviour.** In drought, the selected tile agent chooses the 100 % release less often than tabular does (32 % vs
55 % of decisions) and prefers `urban_priority` (50 %). It holds water back. That is plausibly why its drought
shortfall is lower and why it does worse in the normal scenario.

**Learning curves** (`fig_learning_curves.png`; greedy checkpoints on development seeds, diagnostic only).
* The α = 0.10 drought checkpoint is still rising at 32k episodes; the others have levelled off or are noisy.
* Mean |TD| rises from the first to the last 1,000 episodes for *both* agents (tile 0.57 → 1.20, tabular
  0.53 → 0.73), and the weights stay bounded (max |w| about 2.1).
* So this looks like values growing away from the zero initialisation, not divergence.
* Training (ε-greedy) returns are similar for all agents. Greedy returns are reported separately.

## 5. Coverage diagnostics (different denominators: not comparable as percentages)

* **Training coverage**, raw tile at α 0.10: 29 % of features and 21 % of action–feature pairs were updated. By
  group: G0 35.7 %, G1 29.7 %, G2 17.4 % of features. Tabular visited 34 % of its states and 20 % of its
  state–action pairs.
* **The optimistic "untried action" effect disappeared.** No raw-tile decision in any scenario had an action whose
  active features were all untrained (Q exactly 0). Tabular SARSA met an unseen state in 5.4 % of drought decisions
  and chose an untried action in 5.9 %. The coarse control was in between (4.3 % of drought decisions had all
  features unseen).
* **Extrapolation in urban_demand_spike.** In 100 % of raw-tile spike decisions some features were never trained:
  about 8 of 24, i.e. the whole G2 group. The spike pushes optional pressure above anything seen in normal training,
  so G2 contributes Q = 0 there. This is a concrete reason for the spike regression.
* In drought, 30 % of decisions had at least one untrained feature and 9.5 % of active features were untrained for
  the chosen action.

## 6. Attribution control (run; diagnostic, no influence on selection)

The coarse-input tile control used the selected α = 0.10 and seeds 31–33
(`outputs/study3/validation/attribution_raw_vs_coarse.csv`, `with_coarse_control/`).

| Scenario | raw vs coarse (resolution) | coarse vs tabular (linear grouped architecture at tabular resolution) | raw vs tabular |
|---|---|---|---|
| drought | **+0.499** [+0.36, +0.64] | −0.159 [−0.28, −0.04] | +0.340 |
| normal | −0.037 [−0.11, +0.04] | **−0.251** [−0.34, −0.16] | −0.288 |
| heatwave | +0.368 | **+1.613** | +1.981 |
| urban_demand_spike | −0.277 | −0.207 | −0.484 |

How to read this (limited evidence: 3 runs, one α, validation only):
* the **drought gain comes from finer input resolution**, not from generalisation through the linear tile
  structure itself, which on its own was slightly *worse* than the table;
* the **normal regression comes from the grouped linear architecture**, which cannot represent interactions that no
  group contains (for example soil × health or soil × day). Finer resolution does not fix it;
* raw vs coarse in spike fits the out-of-support G2 explanation in §5.

## 7. Limitations

1. **Winner's curse.** α was chosen among three settings on the same 200 episodes that score it. The +0.34 is
   therefore optimistic. It rests on 3 training runs, and the episode-level CI is conditional on those 3 models: it
   does not include training-seed uncertainty. All three seed-matched pairs were positive, but n = 3.
2. **Non-monotone in α and at the grid edge.** Only the largest α worked, and its drought checkpoint was still
   rising at 32k. A larger α or a longer budget might do better (or worse). The protocol forbids extending the grid
   automatically, so this was not explored.
3. **Mixed effect across scenarios.** There are regressions in normal and urban_demand_spike. The method does not
   improve generalisation overall: it improves drought and heatwave and makes normal and spike worse.
4. **Representation, not the Markov property.** Tile coding reduces aliasing but still aggregates states, omits
   cross-group interactions, and does not share anything across weather categories. Nothing here shows convergence
   to an optimum.
5. **Effect size.** Drought D vs the best baseline is +0.49 on validation, compared with a perfect-foresight gap of
   about 1.9 in Study 2 (on different seeds; context only, and the E4 threshold of 0.194 is not re-derived here).
6. Study 2's test results come from different seeds and models. They are historical context, not a head-to-head
   comparison with Study 3.

## 8. Is Gate B justified?

The pre-registered rule says **yes**: the selected setting beats matched tabular SARSA on mean drought return, and
there is no serious instability. My recommendation is to **proceed only if the claim stays narrow**. Gate B would
test whether tile SARSA (α_eff 0.10) beats tabular SARSA in drought on 1,000 fresh episodes with 10 + 10 + 10 new
models. That is cheap: roughly 15–20 minutes of training and a few minutes of evaluation on this machine. It also
directly addresses limitation 1.

It should not be presented as "tile coding fixes the tabular representation". The normal and spike regressions are
large, they are explained by design limits, and they would be reported as secondary results.

Decisions for you before any Gate B run:
* (a) accept α_eff = 0.10 as frozen, despite it lying at the grid edge (the protocol says yes; any change needs a new
  documented validation stage *before* confirmation);
* (b) confirm the secondary-family method: Bonferroni normal approximation with z = 2.638 for 6 comparisons, as for
  Study 2;
* (c) decide whether the negative non-drought results fit the report's story, or whether you prefer to keep only
  Studies 1 and 2.

## 9. Files

New code:
* `smartwater/tile_coding.py`, `tile_sarsa.py`, `study3_train.py`, `study3.py`, `study3_report.py`;
* `configs/study3.json`;
* `tests/test_tile_coding.py`, `test_tile_sarsa.py`, `test_study3.py`.

Changed: `smartwater/cli.py` (+9 lines) and `docs/README.md` (+1 row). New docs: `docs/STUDY3_PROTOCOL.md` and this
report.

Outputs under `outputs/study3/`:
* `protocol_record.json` and `regression_vs_original_zip.json`;
* `smoke/`: `smoke_summary.json`, `smoke_table.csv`, `eval/`;
* `diagnostics/feature_overlap.json`;
* `validation/`:
  * `selection.json` and `selection_table.csv`;
  * `policy_summary.csv`, `paired_comparisons.csv` and `per_run_summary.csv`;
  * `attribution_raw_vs_coarse.csv`;
  * `training_coverage.csv`, `training_curve_summary.csv` and `greedy_checkpoints_development.csv`;
  * the `fig_*.png` figures;
  * the full unrounded per-episode results in `eval_screen/episodes.csv.gz` and `eval_coarse/episodes.csv.gz`,
    with their `run_metadata.json` (source hash, before/after model hashes, machine) and `action_counts.json`;
  * the same tables including the coarse control in `with_coarse_control/`;
* `models/**.json` (model metadata: hashes, schema, α values, seeds, schedule, config, protocol and source hashes).

The model weights (`*.npz`, 55 MB in total) and the per-episode training curves stay local and are excluded from
git. They regenerate bit-identically.

**Reproduce** (PowerShell, from `3_code/`): `outputs/study3/reproduce_gate_a.ps1` lists every command, in order.

**Omissions.** No Gate B code path exists, the confirm mode is refused, and no test-range evaluation was done. Daily
traces were not stored, only per-episode summaries. Greedy checkpoints cover 0/8k/16k/24k/32k episodes on
development seeds only.

**Confirmation of limits.** No seed from 30000–30199, 60000–60199 or 61000–61999 was used. No baseline was
evaluated on the Study 3 test range. Training seeds 41–50 were not used. No final models were trained. Nothing was
pushed. The report, presentation and demo are unchanged.

## 10. תקציר מנהלים (עברית)

**מה נעשה.** הוספנו ל-SmartWater את Study 3 כהרחבה נפרדת. הוא מממש את SARSA ליניארי חצי-גרדיאנטי עם Tile Coding,
לפי הרצאה 7. יש 24 מאפיינים פעילים בכל מצב, משקל נפרד לכל פעולה, וצעד α/24. לא שינינו את הסימולטור ולא את
Studies 1–2: ‏261 מתוך 263 הקבצים זהים בייט-לבייט לקובץ ה-ZIP המקורי. כל 196 הבדיקות הקיימות עוברות, ונוספו 64
בדיקות חדשות.

**התוצאה בשלב האימות** (200 אפיזודות, 3 ריצות לכל הגדרה). הכלל שנקבע מראש בחר ב-α=0.10.
* **בבצורת** הסוכן עקף את SARSA הטבלאי ב-0.34+ (רווח סמך 95%: 0.20+ עד 0.48+), ועקף את כל שישת כללי הבסיס.
* המחסור **הנמנע** במים חיוניים היה הנמוך ביותר מבין הסוכנים הלומדים, אבל במחיר של בריאות יבול נמוכה יותר.

**אבל השיפור אינו גורף:**
* בתרחיש **הרגיל** (שבו אומן הסוכן) ובתרחיש **קפיצת הביקוש העירוני** הסוכן גרוע מהטבלאי;
* רק α הגבוה ביותר הצליח;
* ניסוי הבקרה (קלט מעובה) מראה שהרווח בבצורת נובע מרזולוציה עדינה יותר. הנסיגה בתרחיש הרגיל נובעת ממבנה הקבוצות
  הליניארי, שאינו מייצג אינטראקציות בין הקבוצות.

**המלצה.** ניתן להמשיך ל-Gate B רק כבדיקה צרה של ההשערה "עדיף על הטבלאי בבצורת", על זרעי מבחן חדשים. בדיווח יש
לציין במפורש את הנסיגות. זרעי המבחן לא נוגעו. ההחלטה, כולל האפשרות להסתפק ב-Studies 1–2, היא שלך.
