# Study 3 Extension — training budget and learning rate: report

*2026-12-14. Protocol: `docs/STUDY3_EXTENSION_PROTOCOL.md` (SHA-256 `31a8a280…c648`), recorded at clean commit
`358ce13` before any training. Validation only. The reserved confirmatory ranges (training seeds 61–70, test seeds
62000–62999) were not used, and Study 3 Gate B is unchanged.*

## Bottom line

**The frozen screening rule selects α_eff = 0.10 trained for 64,000 episodes:**
* drought: D = **+0.140** over the 32k control (episode-level 95 % CI +0.040 to +0.239, conditional on 3 runs);
* 2 of 3 seed-paired runs positive;
* avoidable shortfall 102.0 vs the control's 105.8;
* stable.

Four other configurations also pass, all with gains between +0.118 and +0.134. Eligible means "passes the screen",
not "better".

**My recommendation: do not run a confirmatory experiment for it, and keep the original Study 3 model.** The
evidence says the gain is small and fragile:
* **It is inside training-seed noise.** Among the 10 Study 3 Gate B tile models (exactly the control's settings),
  two random groups of 3 runs differ by ≥ 0.10 in mean drought return **53 % of the time**. Within-run, the
  selected 64k snapshot beats its own 32k snapshot in only 2 of 3 runs (+0.29, −0.12, +0.25).
* **No dose-response.** More training does not help further (128k is no better than 64k at α 0.10). Larger α does
  not help either: α 0.20 at 128k is worse than its own 32k snapshot in **all 3 runs**. The pattern across the grid
  is not monotone. The development learning curves (52000–52099) are flat after about 24–32k episodes. The Study 3
  observation that drought "was still improving at 32k" is therefore not confirmed with these new seeds.
* **It trades scenarios.** The selected setting is worse in heatwave (−0.38 vs control) and better in urban spike
  (+0.38). Training longer mostly moves the policy between scenarios.
* **Selection bias.** The best of 8 comparisons on the same 200 episodes, with a threshold met by about 1 SE, will
  shrink on fresh data.

If a confirmation is still wanted, §8 gives the design that would be most informative.

## 1. What was run

| | |
|---|---|
| Algorithm | Unchanged Study 3 tile SARSA. The training loop in `smartwater/study3_ext.py` mirrors `train_tile_sarsa` statement by statement, adding only snapshot, resume and read-only checkpoint hooks |
| Grid | α_eff ∈ {0.10, 0.15, 0.20} × seeds {51, 52, 53}: 9 runs, each to 128,000 episodes, with frozen snapshots at 32k, 64k and 128k: **27 models** |
| ε schedule | 0.5 → 0.05 linearly over episodes 0–25,599, then 0.05, for every run: the original 32k schedule on an absolute horizon |
| Control | the 32k, α 0.10 snapshots of the same seeds |
| Historical reference | all 30 Study 3 Gate B models (tile, tabular SARSA, Q-Learning), read-only, checked against their SHA-256 manifest before and after |
| Evaluation | validation seeds 23000–23199, all four scenarios; the six baselines and the counterfactual; 57 models; identical episode seeds for every policy; no model hash changed |

**Equivalence checks.**
* *Tests:* ε equals the original at all 32,000 episodes. The extension trainer reproduces `train_tile_sarsa` bit for
  bit. A snapshot inside a longer run equals a separate short run. A run resumed from a snapshot equals the
  uninterrupted run. Checkpoints do not change training.
* *Full scale* (`outputs/study3_extension/control_equivalence.json`): the original Study 3 trainer (32k, seed 51,
  α 0.10) and the extension's 32k snapshot have the **same weight hash**, `c15df8ad…`.

**Sanity replication.** On these new validation seeds, the Gate B tile models (seeds 41–50) and the new control
(seeds 51–53), which share one configuration, have the same drought mean: −20.167 vs −20.166. Tile SARSA again beats
Gate B tabular SARSA in drought (+0.26 [+0.15, +0.37]).

## 2. Full hyperparameter table (drought selection metrics; other scenarios vs control)

`outputs/study3_extension/validation/hyperparameter_table.csv` and `selection.json`.

| α_eff | Episodes | Drought mean | D vs control (SE) | Runs > control | Avoidable shortfall | max \|Q\| | Criteria* | Normal | Heatwave | Spike |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 32k (control) | −20.166 | — | — | 105.8 | 22.4 | — | — | — | — |
| **0.10** | **64k** | **−20.026** | **+0.140 (0.051)** | **2/3** | 102.0 | 23.7 | ✔✔✔✔✔ **selected** | −0.039 | **−0.383** | +0.383 |
| 0.10 | 128k | −20.037 | +0.129 (0.053) | 2/3 | 99.7 | 25.6 | ✔✔✔✔✔ eligible | +0.049 | **−0.732** | +0.413 |
| 0.15 | 32k | −20.032 | +0.134 (0.050) | 3/3 | 105.5 | 25.3 | ✔✔✔✔✔ eligible | −0.206 | **−1.149** | +0.247 |
| 0.15 | 64k | −20.172 | −0.006 (0.064) | 2/3 | 103.8 | 26.2 | ✘✔✔✔✔ | −0.098 | −0.211 | +0.407 |
| 0.15 | 128k | −20.048 | +0.118 (0.070) | 2/3 | 107.9 | 26.6 | ✔✔✔✔✔ eligible | −0.003 | +0.080 | +0.405 |
| 0.20 | 32k | −20.034 | +0.132 (0.065) | 2/3 | 93.2 | 26.1 | ✔✔✔✔✔ eligible | **−0.371** | **−0.699** | +0.294 |
| 0.20 | 64k | −20.140 | +0.026 (0.062) | 2/3 | 101.4 | 27.8 | ✘✔✔✔✔ | −0.268 | **−1.099** | +0.308 |
| 0.20 | 128k | −20.335 | −0.169 (0.067) | 0/3 | 109.2 | 28.3 | ✘✘✔✔✔ | −0.072 | **−0.939** | +0.662 |

\*Criteria, in order:
1. gain ≥ +0.10;
2. at least 2 of 3 paired runs positive;
3. avoidable shortfall ≤ heuristic_rule (137.0) + 10;
4. avoidable shortfall ≤ control + 10;
5. stable.

The selected configuration is the eligible one with the highest drought mean. There was no exact tie.

Regressions are in bold. Every configuration other than the control is worse than the control in **heatwave**,
except α 0.15 at 128k (+0.08). Every configuration is better in urban spike. Normal is mostly slightly worse.

**Seed-paired drought differences vs control** (seeds 51, 52, 53):

| α_eff | 32k | 64k | 128k |
|---|---|---|---|
| 0.10 | — | +0.29, −0.12, +0.25 | +0.32, −0.22, +0.28 |
| 0.15 | +0.35, +0.05, +0.01 | +0.12, −0.30, +0.16 | +0.24, −0.07, +0.19 |
| 0.20 | +0.43, −0.16, +0.12 | +0.53, −0.60, +0.15 | −0.13, −0.26, −0.12 |

**Within-run budget effects** (each snapshot vs the same run at 32k, drought):

| α_eff | 64k | 128k |
|---|---|---|
| 0.10 | +0.29, −0.12, +0.25 | +0.32, −0.22, +0.28 |
| 0.15 | −0.23, −0.35, +0.16 | −0.11, −0.12, +0.18 |
| 0.20 | +0.10, −0.44, +0.03 | **−0.56, −0.10, −0.24** |

Longer training helps drought only at the smallest α. At α 0.20 it hurts.

## 3. Comparison with the historical Study 3 model (same validation seeds)

| Drought | Mean | vs Gate B tile (10 models) |
|---|---|---|
| Gate B tile SARSA (α 0.10, 32k, seeds 41–50) | −20.167 | — |
| Extension control (α 0.10, 32k, seeds 51–53) | −20.166 | −0.001 [−0.08, +0.08] |
| Selected (α 0.10, 64k, seeds 51–53) | −20.026 | +0.141 [+0.06, +0.22]† |
| Gate B tabular SARSA / Q-Learning | −20.429 / −20.315 | — |
| Best baseline: urban_full / heuristic_rule | −20.535 / −20.621 | — |

†This is an episode-level CI comparing 3 against 10 independent runs. Between-run variation adds roughly ±0.10 to
±0.12 at this sample size, so the difference is not distinguishable from training-seed luck.

## 4. Safety and physical metrics (drought, validation)

| Policy | Avoidable = actual shortfall | Final health | Stress | Final storage | Irrigation | Optional served |
|---|---|---|---|---|---|---|
| control (α 0.10, 32k) | 105.8 | 0.704 | 0.222 | 195 | 2,624 | 0.578 |
| **selected (α 0.10, 64k)** | **102.0** | 0.720 | 0.211 | 192 | 2,657 | 0.569 |
| α 0.10, 128k | 99.7 | 0.727 | 0.206 | 192 | 2,683 | 0.560 |
| α 0.20, 32k | 93.2 | 0.735 | 0.201 | 198 | 2,689 | 0.551 |
| Gate B tile SARSA | 105.8 | 0.709 | 0.219 | 194 | 2,627 | 0.577 |
| Gate B tabular SARSA | 122.5 | 0.730 | 0.203 | 211 | 2,700 | 0.558 |
| heuristic_rule | 137.0 | 0.779 | 0.171 | 204 | 2,845 | 0.524 |
| balanced_conservative | 74.4 | 0.740 | 0.197 | 254 | 2,758 | 0.510 |

What this shows:
* Every configuration passes both shortfall screens by a wide margin. The shortfall levels move within about ±10
  units.
* Longer training raises crop health slightly. The essential-supply vs crop-health trade-off reported in Study 3
  is unchanged.
* As before, passing the screens is not a proof of safety.

## 5. Stability, coverage and untrained features

`snapshot_coverage_stability.csv`, `fig_ext_learning_stability.png`.

**Stability.**
* No non-finite value and no invariant violation occurred.
* Weights grow slowly and stay bounded: max |w| at 128k was 2.38 for α 0.10 and 2.87 for α 0.20.
* Mean |TD| over the last 1,000 episodes settles at 1.21 (α 0.10) to 1.28 (α 0.20). It rises with α, which is
  expected for a constant step size under constant ε = 0.05.
* The largest |Q| at validation was 28.3, far below the limit of 500.

**Coverage.** It grows a little with training: features visited went from 29 % to 31.5 %, and action–feature pairs
from 21 % to 24 %. Group G2 (optional pressure) stays at 17.4 % for every run. The high-demand region is never
reached in normal training, so the urban-spike extrapolation problem found in Study 3 cannot be fixed by training
longer.

**Untrained features.** No decision in any scenario had a chosen action whose features were all untrained. In
heatwave, the share of decisions with at least one untrained feature falls with training (0.24 → 0.13 for α 0.10);
in drought it stays about 0.30.

## 6. Learning curves (development seeds, diagnostic)

Across all three α, greedy drought and normal returns rise steeply until about 24–32k episodes (where ε reaches 0.05)
and then fluctuate without a clear trend up to 128k. At α 0.20 the drought return drifts down after about 80k.

## 7. Resources

| Task | Wall time |
|---|---|
| Training: 9 runs × 128k episodes, 6 workers | 1,272 s (21.2 min) |
| One run (α 0.10, excluding checkpoints) | about 635 s, i.e. about 5 ms per episode |
| Full-scale equivalence re-train | 125 s |
| Validation evaluation: 57 models plus baselines, 4 workers | 74 s |

Resource use was sampled every 30 s (`resource_log.csv`): the Python processes peaked at 649 MB in total, free RAM
never fell below 6.2 GB, and mean CPU load was 60 % (Ryzen 5 3600, 6 cores / 12 threads).

The precision (float64) and the algorithm were not changed. Snapshots double as resume points: an interrupted run
continues bit-identically (tested).

## 8. If a confirmation is nevertheless wanted

The most informative and cheapest design is a **within-run** test on the reserved seeds 61–70:
* train 10 runs of α 0.10 to 64k, keeping the 32k snapshot of each;
* test 64k vs 32k in drought on 62000–62999, paired by run and by episode;
* include heatwave as a pre-declared secondary endpoint, to catch the regression.

Power is limited. The run-level SD of the within-run gain, estimated from only 3 runs, is about 0.22, so with 10 runs
the SE is about 0.07. If the true gain were +0.14, power would be about 50 %. If shrinkage halves it, power falls to
about 17 %. That is a weak investment for an optional result that does not change Study 3's conclusions.

## 9. Files, tests, reproduction

* **New files only:**
  * `configs/study3_extension.json` (differs from `default.json` only in `seeds.training` and its own block);
  * `smartwater/study3_ext.py`;
  * `tests/test_study3_ext.py` (26 tests);
  * `docs/STUDY3_EXTENSION_PROTOCOL.md` and this report.
* **Nothing older changed.** No file of Studies 1–3 changed. No tracked file has changed since the Gate B commit
  `01fca24`. All 30 Gate B models match their manifest. 261 of 263 original submission files are byte-identical to the
  zip (the 2 exceptions are the Study 3 additions reported earlier).
* **Post-protocol code changes:** only the layout of the figures (titles, ticks, label placement). No number is
  affected.
* **Tests:** **299 passed, 95 skipped.** The skips are the same pre-existing ones (historical evidence files not
  shipped).
* **Outputs** in `outputs/study3_extension/`:
  * `protocol_record.json`, `control_equivalence.json`, `train_log.json`, `resource_log.csv`;
  * `models/`: 27 snapshot JSONs (tracked) and NPZs (local, 55 MB);
  * `resume/`: state files and checkpoint JSONs (tracked); training curves as `*.csv.gz` (local);
  * `validation/`:
    * `selection.json` and `hyperparameter_table.csv`;
    * `paired_comparisons.csv`, `per_run_results.csv` and `policy_summary.csv` (all metrics, all policies,
      4 scenarios);
    * `within_run_budget_effects.json` and `snapshot_coverage_stability.csv`;
    * `action_counts.json` and `run_metadata.json`;
    * the two figures;
    * `episodes.csv.gz`, the full raw per-episode results (local, excluded from git for size).
* **Reproduce** (PowerShell, from `3_code/`): `outputs/study3_extension/reproduce_extension.ps1`.

**Confirmations.**
* No test seed of Studies 1–3 was used, and neither were the reserved 61–70 / 62000–62999.
* The grid was not expanded, and no new algorithm was introduced.
* The report and presentation were not modified.
* Nothing was pushed.
* The existing `smartwater.evaluate` guard was not modified, as instructed. It does not yet refuse 62000–62999; add
  that guard before any confirmation.

## 10. תקציר (עברית)

**מה נבדק.** הרחבה אופציונלית של Study 3: האם אימון ארוך יותר (64k ו-128k אפיזודות) או צעד למידה גדול יותר
(α=0.15 או 0.20) משפרים את SARSA עם Tile Coding?
* אומנו 9 ריצות עד 128 אלף אפיזודות, ונשמרו 27 צילומי מודל;
* כל המודלים נבדקו על זרעי ולידציה חדשים בלבד;
* זרעי המבחן השמורים לא נוגעו.

**התוצאה.** כלל הסינון שהוקפא מראש בחר ב-α=0.10 עם 64 אלף אפיזודות. השיפור בבצורת הוא 0.14+ בלבד, והוא חיובי רק
ב-2 מתוך 3 ריצות.

**הסיבות לזהירות:**
* שיפור בגודל כזה נמצא בתוך תחום הרעש בין ריצות אימון זהות: הפרש של 0.10 ומעלה מופיע ב-53% מההשוואות בין ריצות זהות;
* אימון ארוך יותר אינו משפר יותר. עם α=0.20 ו-128 אלף אפיזודות התוצאה אף ירדה בכל שלוש הריצות;
* יש נסיגה בגל חום (0.38−) ושיפור בקפיצת ביקוש עירוני: האימון הנוסף מעביר את הביצועים בין תרחישים;
* עקומות הלמידה מתייצבות כבר סביב 24–32 אלף אפיזודות.

**ההמלצה.** לא להריץ מבחן אישוש נוסף, ולהשאיר את המודל המקורי של Study 3 (α=0.10, 32 אלף אפיזודות) כמודל הסופי.
Study 3 נשאר קפוא וללא שינוי.
