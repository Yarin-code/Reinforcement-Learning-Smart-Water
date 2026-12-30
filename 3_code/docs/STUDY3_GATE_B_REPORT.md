# Study 3 — Gate B report: confirmatory test of tile-coded SARSA

*2026-12-13. Authorised by the independent reviewer after Gate A. Pre-registration:
`docs/STUDY3_GATE_B_PREREGISTRATION.md` (SHA-256 `a2f92319…496e`). Test seeds 61000–61999 were used once.
Nothing was pushed, and the academic report, presentation and submission were not modified.*

## Assessment of the hypotheses

| Hypothesis (pre-registered) | Episode-level | Crossed bootstrap (episodes × training seeds) | Verdict |
|---|---|---|---|
| **H1 (primary):** tile SARSA > matched tabular SARSA in drought | D = **+0.300**, 95 % CI [+0.251, +0.349] | [+0.137, +0.461] | **Supported**; both analyses agree |
| **H2 (secondary family):** tile SARSA > each of the six drought baselines, Bonferroni z = 2.638 | 6/6 adjusted lower bounds > 0 | 6/6 adjusted lower bounds > 0 | **Supported for all six**; both analyses agree |
| Safety screen: avoidable essential shortfall ≤ heuristic_rule + 10 | 96.3 vs 124.5 (limit 134.5) | — | **Passed** (a screen, not a proof of safety) |

These results hold for **drought only**. In the other scenarios, which are descriptive:
* tile SARSA is better than tabular SARSA in heatwave (+1.10);
* it is slightly worse in urban_demand_spike (−0.16; both analyses exclude 0);
* in normal it is slightly worse at episode level (−0.07), but the crossed bootstrap includes 0, so the two
  analyses disagree and normal counts as "no clear difference";
* in normal, heatwave and urban_demand_spike, the best rule-based baseline still beats it.

Tile coding therefore improved the agent in the scenario it targeted. It did not remove the limits of the learned
approach in general.

## 1. Procedure and integrity

| Step | Evidence |
|---|---|
| Pre-registration written; hashes recorded before training | `outputs/study3/gate_b/freeze_record.json` at clean commit `80ab853`. Protocol `d9d1c30b…` and config `2f159ff6…` are identical to Gate A. Source `a237ed3d5691dfa5`. α_eff = 0.10 frozen from `validation/selection.json` |
| 30 models trained, all included | seeds 41–50; 10 tile SARSA (α_eff 0.10), 10 tabular SARSA (α 0.01), 10 tabular Q-Learning (α 0.005); 32,000 normal-only episodes; γ 0.97; ε 0.5 → 0.05 over 80 %; 767 s wall on 4 workers. The trainer refused to start unless the freeze verified |
| Models frozen before the test | `frozen_models.json`: SHA-256 of every `.npz`/`.json`, commit `f647582`, same source hash |
| One evaluation of 61000–61999 | `test_exposure.json`: started 21:27:03Z, completed 21:30:12Z. The run re-verified the pre-registration, config, source hash and every model file first. 148,000 episode rows (37 policies × 4 scenarios × 1,000); every policy faced the same episode seeds; no model hash changed. A second run is refused |
| Analysis | `confirmatory_result.json`, computed with the frozen code (`analysis_code_changed_since_freeze: false`) |

**One post-freeze change.** I moved one label in the drought safety figure (`study3_report.py`) to fix a text
collision. It changes no number, and it was made after `analyze` had run. Every other file used by the
training, evaluation and analysis is byte-identical to the frozen version.

## 2. Primary result (drought, tile SARSA − matched tabular SARSA)

| | Value |
|---|---|
| Mean return: tile / tabular SARSA | −19.672 / −19.971 |
| D (1,000 paired episodes; each value is the mean over 10 runs) | **+0.300**, SD 0.785, SE 0.0248 |
| Episode-level 95 % CI | [+0.251, +0.349] |
| Crossed bootstrap 95 % CI (5,000 replicates, seed 20261213) | [+0.137, +0.461] |
| Seed-matched pairs (k = 41…50) | +0.167, +0.208, +0.026, +0.580, +0.141, +0.610, +0.411, +0.598, +0.412, **−0.153** |
| Seed level: mean, t-interval (df 9) | +0.300, [+0.112, +0.488]; **9 of 10 pairs positive** |

The episode-level interval assumes the 10 trained models are fixed. The bootstrap also resamples them, so it is
about 3 times wider. It still excludes 0. Validation gave +0.340, and the fresh test gives +0.300: the estimate
shrank a little, as the selection bias predicted, but it held.

## 3. Secondary family (drought, tile SARSA − each baseline)

| Baseline | D | 95 % CI | Bonferroni CI (z = 2.638) | Bootstrap Bonferroni CI | Tile runs > baseline |
|---|---|---|---|---|---|
| balanced_full | +0.741 | [+0.659, +0.823] | [+0.631, +0.851] | [+0.553, +0.918] | 10/10 |
| balanced_conservative | +0.768 | [+0.696, +0.841] | [+0.671, +0.866] | [+0.595, +0.938] | 10/10 |
| urban_full | +0.367 | [+0.268, +0.465] | [+0.234, +0.499] | [+0.174, +0.552] | 10/10 |
| random_policy | +1.261 | [+1.173, +1.349] | [+1.143, +1.379] | [+1.069, +1.446] | 10/10 |
| **heuristic_rule** (validation reference) | +0.435 | [+0.355, +0.516] | [+0.327, +0.544] | [+0.245, +0.614] | **10/10** |
| myopic_greedy | +0.439 | [+0.323, +0.554] | [+0.283, +0.594] | [+0.233, +0.641] | 10/10 |

The reference baseline was fixed on validation as `heuristic_rule`. On these test seeds the strongest drought
baseline happened to be `urban_full` (−20.038). Tile SARSA beats both.

Context only, not a criterion:
* D vs `heuristic_rule` is 2.2 times Study 2's historical E4 threshold of 0.194. That threshold was set on
  different seeds; Study 2's E1–E5 are not re-applied here, and no new beam search was run.
* All 10 of 10 tile models beat the reference baseline. Study 2's test had 10/10 for Q-Learning and 6/10 for
  SARSA, on different seeds.

## 4. Descriptive comparisons: tile vs Q-Learning, and the other scenarios

D is tile SARSA minus the comparator. Episode-level 95 % CI, then the crossed-bootstrap 95 % CI.

| Scenario | vs tabular SARSA | vs tabular Q-Learning | vs best baseline on test |
|---|---|---|---|
| normal | −0.073 [−0.103, −0.044]; boot [−0.269, +0.088]; 5/10 | −0.134 [−0.167, −0.100]; boot [−0.278, −0.001]; 3/10 | −0.537 vs urban_full |
| **drought** | **+0.300** [+0.251, +0.349]; boot [+0.137, +0.461]; 9/10 | +0.201 [+0.153, +0.249]; boot [+0.045, +0.348]; 8/10 | +0.367 vs urban_full |
| heatwave | +1.103 [+1.084, +1.121]; boot [+0.251, +1.931]; 7/10 | +1.442; boot [+0.809, +2.051]; 9/10 | −1.833 vs urban_full |
| urban_demand_spike | −0.156 [−0.199, −0.113]; boot [−0.265, −0.045]; 2/10 | −0.106; boot [−0.281, +0.077]; 3/10 | −1.094 vs heuristic_rule |

How to read the table:
* **Normal:** the episode-level and bootstrap conclusions **disagree**. The episode-level interval excludes 0, the
  bootstrap includes it, and the seed-level interval [−0.29, +0.14] includes it too. Following the pre-registered
  rule, the conservative reading is the headline: no clear difference from tabular SARSA. The Gate A estimate on
  validation was −0.29; on test it is much smaller.
* **Heatwave:** the gain over both tabular agents is large, but the bootstrap interval is wide because training
  runs vary a lot there.
* **Urban demand spike:** a consistent small regression.
* For comparison, the tabular agents tested here beat `heuristic_rule` in drought too: SARSA +0.136, Q-Learning
  +0.234.

## 5. Safety and physical metrics (drought, test seeds)

| Policy | Avoidable = actual essential shortfall* | Shortfall days | Severe episodes (≥ 220 units) | p99 / max shortfall | Final health | Mean stress | Final storage | Irrigation | Optional served |
|---|---|---|---|---|---|---|---|---|---|
| **tile SARSA** | **96.3** | 2.30 | **12.9 %** | 452 / 683 | 0.719 | 0.210 | 198 | 2,640 | 0.586 |
| tabular SARSA | 112.1 | 2.65 | 16.3 % | 474 / 682 | 0.738 | 0.196 | 221 | 2,709 | 0.567 |
| tabular Q-Learning | 110.4 | 2.63 | 15.9 % | 468 / 683 | 0.731 | 0.201 | 220 | 2,689 | 0.574 |
| heuristic_rule (reference) | 124.5 | 2.93 | 20.5 % | 521 / 666 | **0.785** | 0.165 | 218 | 2,846 | 0.534 |
| balanced_conservative | **67.9** | 1.82 | **7.2 %** | 397 / 502 | 0.745 | 0.191 | 267 | 2,769 | 0.518 |
| urban_full | 145.0 | 3.24 | 26.1 % | 561 / 712 | 0.667 | 0.243 | 169 | 2,546 | 0.642 |
| myopic_greedy | 136.2 | 3.03 | 24.2 % | 556 / 712 | 0.648 | 0.258 | 178 | 2,485 | 0.653 |

\*The essential-only counterfactual has no shortfall in drought, so every shortfall is avoidable.

Paired avoidable-shortfall differences, tile SARSA minus each comparator:
* vs heuristic_rule: **−28.2** [−30.5, −25.9];
* vs tabular SARSA: **−15.8** [−17.5, −14.1];
* vs balanced_conservative: **+28.4** [+26.5, +30.2], i.e. worse.

What this means:
* The screen is passed with a wide margin.
* `balanced_conservative`, which always releases 65 %, has much less shortfall than tile SARSA, but a lower return.
* The worst episodes are about as bad as for the tabular agents: the maximum is 683 units for both.
* **The trade-off is real.** Tile SARSA reaches less shortfall and a higher return by irrigating less: final crop
  health 0.719, against 0.738 for tabular and 0.785 for the reference rule, with more crop stress.

None of this is a proof of safety.

## 6. Diagnostics

**Learning curves** (`fig_learning_curves.png`; greedy checkpoints on development seeds).
* In drought, tile SARSA is still improving at 32k episodes. The tabular agents levelled off by about 8k.
* In normal, tile SARSA learns more slowly and ends close to tabular SARSA.
* So the 32k budget favours the tabular agents early on. A longer budget was not tested (pre-registered).

**Coverage** (different denominators, not comparable as percentages).
* Tile models updated 29 % of features (G0 35.6 %, G1 29.6 %, G2 17.4 %) and 21 % of action–feature pairs.
* The tabular agents visited 33–34 % of states and 19–20 % of state–action pairs.

**Optimistic untried actions.**
* No tile decision on the test seeds had a chosen action whose active features were all untrained.
* The tabular agents met unseen states in 4.5–4.7 % of drought decisions.
* In urban_demand_spike, 100 % of tile decisions included some untrained features (the whole optional-pressure
  group G2, out of the range seen in training).

## 7. Interpretation (the distinctions the review asked for)

* **Improved input resolution.** On validation, the Gate A coarse-input control at the same α put the drought gain
  mainly on finer inputs: raw vs coarse tiles +0.50, while coarse tiles vs the table were −0.16. This control was
  not repeated on the test seeds, so it remains validation-level evidence. Gate B confirms the drought gain itself.
* **Generalisation through overlapping tiles.** The overlap removes the "all features unseen" case: 0 % of tile
  decisions, against 4.7 % unseen states for tabular in drought. It also lets values spread between nearby states.
  On its own, at tabular resolution, it did not improve drought on validation.
* **Limits of the grouped linear architecture.**
  * Interactions that no group contains cannot be represented. On validation, this was the likely cause of the
    normal-scenario gap (the coarse control matched the raw one).
  * Inputs outside the training range (spike optional pressure, group G2) have no learned values. This is the
    concrete reason for the spike regression.
  * Weather categories share nothing with each other.
* **Remaining state aliasing.** About 30 % of drought decisions still include untrained features, and each feature
  still pools many states. Tile coding gives a finer approximation of the state, but the agent state is still not
  Markov.
* **Validation selection bias.** α was chosen among three values on validation. On fresh seeds, D vs tabular went
  from +0.340 to +0.300, and D vs heuristic_rule from +0.486 to +0.435. The estimates shrank, but the conclusion did
  not change.
* **Training-seed uncertainty.** 9 of 10 seed pairs are positive, and one is negative (−0.15). The crossed bootstrap
  is the honest interval, [+0.14, +0.46]. It is about 3 times wider than the episode-only interval and still
  excludes 0.
* **Essential water vs crop health.** The drought gain is mostly about *when* water is released: less essential
  shortfall and more optional supply, paid for with crop health. The reward's weights (essential shortfall at 8.0)
  decide that this trade is worth it. A different weighting could reverse the ranking.

**What this does *not* show.** It does not show that tile coding solves tabular RL's limitations in general: two of
four scenarios are not better, and three of four still trail a simple rule. It says nothing about convergence or
optimality. H1 and H2 are separate from Study 2's E1–E5 criteria and should not be merged with them.

## 8. Limitations

* There is one environment and one feature design. α comes from a grid of three values, and the chosen value is at
  the grid edge; a 32k budget was not shown to be enough for tile SARSA.
* All results come from 10 training runs per agent.
* The attribution evidence is validation-only.
* The safety screen compares means. The worst cases are no better than the tabular agents'.

## 9. Files and reproduction

* **Gate B code:** `smartwater/study3_gate_b.py` (freeze, verification, single-use evaluation, analysis). Changes
  to `study3.py` (confirm mode with verification), `study3_train.py` (`final` stage and Q-Learning) and
  `study3_report.py` (Gate B figures).
* **Tests:** `tests/test_study3_gate_b.py` (13 tests). The full suite gives **273 passed, 95 skipped**. The skips are
  the same pre-existing ones as before: historical evidence files that are not shipped.
* **Outputs** in `outputs/study3/gate_b/`:
  * `freeze_record.json`, `frozen_models.json`, `test_exposure.json`;
  * `confirmatory_result.json` (every statistic), `comparisons.csv`, `per_run_results.csv`, `policy_summary.csv`
    (all metrics × policies × scenarios);
  * `training_coverage.csv`, `training_curve_summary.csv`, `greedy_checkpoints_development.csv`;
  * the four figures `fig_gate_b_*.png` and `fig_learning_curves.png`;
  * `test/`: `episodes_compact.csv.gz` (148,000 rows, key columns, tracked), `run_metadata.json`,
    `action_counts.json`, and `episodes_manifest.json`. The manifest records the SHA-256 of the full per-episode
    file, which stays local (30 MB).
* **Models:** `outputs/study3/models/final/*.json` holds the metadata of all 30 models (tracked). The weights
  (`*.npz`, 103 MB) stay local; their SHA-256 values are in `frozen_models.json`.
* **Reproduce** (PowerShell, from `3_code/`): `outputs/study3/reproduce_gate_b.ps1`.

**Confirmations.**
* The test seeds 61000–61999 were evaluated exactly once, after the freeze.
* No Study 1/2 test seed was used.
* No model was changed or selected after the test.
* No DQN or other study was started.
* Nothing was pushed.
* The report, presentation and original submission are unchanged.

## 10. תקציר מנהלים (עברית)

**מה נבדק.** Gate B הוא מבחן אישוש חד-פעמי:
* אומנו 30 מודלים חדשים: ‏10 של SARSA עם Tile Coding (α=0.10), ‏10 של SARSA טבלאי ו-10 של Q-Learning טבלאי;
* כל המודלים נבחנו פעם אחת על 1,000 אפיזודות מבחן חדשות (61000–61999) בכל ארבעת התרחישים;
* הפרוטוקול, ההגדרות וגיבובי (hash) המודלים הוקפאו לפני השימוש בזרעי המבחן.

**תוצאות בבצורת (המטרה):**
* **ההשערה הראשית אוששה.** הסוכן עם Tile Coding עדיף על SARSA הטבלאי ב-0.300+ (רווח סמך 95%: 0.251+ עד 0.349+).
  גם ב-Bootstrap המשלב אי-ודאות של אפיזודות ושל זרעי אימון הרווח חיובי (0.137+ עד 0.461+), ו-9 מתוך 10 זוגות
  הריצות חיוביים.
* **ההשערה המשנית אוששה.** הסוכן עדיף על כל ששת כללי הבסיס, גם לאחר תיקון בונפרוני, וגם ב-Bootstrap.
* **בטיחות.** המחסור הנמנע במים חיוניים נמוך יותר: 96 יחידות, לעומת 112 בטבלאי ו-124 בכלל המנחה. המחיר הוא בריאות
  יבול נמוכה יותר (0.719 לעומת 0.785). עמידה בסף אינה הוכחה לבטיחות.

**ההסתייגויות:**
* בתרחיש הרגיל אין הבדל ברור מהטבלאי;
* בקפיצת ביקוש עירוני הסוכן מעט גרוע יותר;
* בגל חום הוא טוב יותר מהסוכנים הטבלאיים;
* בשלושת התרחישים שאינם בצורת, כלל בסיס פשוט עדיין עדיף.

לכן Tile Coding שיפר את הסוכן בתרחיש שאליו כוון. הוא לא פתר את מגבלות הייצוג הטבלאי באופן כללי.

**המלצה.** Study 3 ראוי להיכנס לעבודה כהרחבה, עם הניסוח המדויק הזה, לאחר ביקורת בלתי תלויה. לא בוצעו שינויים בדוח,
במצגת או בהגשה המקורית, ולא בוצע push.
