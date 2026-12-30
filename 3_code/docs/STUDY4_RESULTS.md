# Study 4 results: why the agent lost outside drought, and corrected training

Protocol: `STUDY4_PROTOCOL.md`, SHA-256 `0afd1949…7f43`, recorded 2026-12-29 before any training. All numbers are mean
discounted return (γ_ref = 0.97) on the 2,000 test months 63000–64999, used once. D is a paired difference on the same
months. Every number below is in `outputs/study4/result.json`.

## Bottom line

**The Study 4 agent beat all six rules in all four scenarios**, after correction for 24 comparisons, in both the
month-level analysis and the crossed bootstrap. The Study 3 agent had lost outside drought because of how it was trained,
not because the rules were near the ceiling. Two limits matter: there is one specialist agent per scenario, and the
advantage is an average, not a win in every month.

## 1. Main result: against the best rule of each scenario

| | normal | drought | heatwave | urban_demand_spike |
|---|---|---|---|---|
| Best rule | urban_full (−4.958) | urban_full (−21.444) | urban_full (−54.129) | heuristic_rule (−11.283) |
| Study 4 agent | −4.724 | −20.237 | −53.503 | −10.709 |
| **D** | **+0.234** | **+1.207** | **+0.627** | **+0.574** |
| 95 % CI | [+0.172, +0.296] | [+1.095, +1.319] | [+0.603, +0.651] | [+0.524, +0.624] |
| Bonferroni CI (z = 3.078) | [+0.137, +0.331] | [+1.031, +1.383] | [+0.589, +0.664] | [+0.495, +0.652] |
| Crossed bootstrap, 95 % | [+0.168, +0.302] | [+1.077, +1.336] | [+0.575, +0.679] | [+0.494, +0.644] |
| Crossed bootstrap, Bonferroni | [+0.136, +0.333] | [+1.009, +1.402] | [+0.543, +0.704] | [+0.441, +0.681] |
| Runs above the best rule | 10/10 | 10/10 | 10/10 | 10/10 |
| Single months above the best rule | 42 % | 63 % | 86 % | 64 % |

D against each of the six rules (all with an adjusted lower bound above 0 in both analyses: yes):

| Rule | normal | drought | heatwave | urban_demand_spike |
|---|---|---|---|---|
| balanced_full | +0.625 | +1.594 | +3.694 | +0.798 |
| balanced_conservative | +1.604 | +1.459 | +4.434 | +1.824 |
| urban_full | +0.234 | +1.207 | +0.627 | +2.675 |
| random_policy | +2.251 | +1.987 | +4.056 | +2.105 |
| heuristic_rule | +0.710 | +1.258 | +4.891 | +0.574 |
| myopic_greedy | +0.309 | +1.268 | +0.787 | +3.011 |

## 2. Why the Study 3 agent lost: one change at a time

D against the best rule of each scenario, with the number of training runs above it:

| Agent | normal | drought | heatwave | urban_demand_spike |
|---|---|---|---|---|
| Study 3 settings, new training seeds | −0.459 (0/10) | +0.583 (10/10) | −1.733 (0/10) | −1.028 (0/10) |
| Longer only (256,000 months, constant step) | −0.699 (0/5) | +0.546 (5/5) | −2.690 (0/5) | −0.798 (0/5) |
| Longer, decreasing step, still trained on normal | +0.129 (5/5) | +1.011 (5/5) | −1.016 (0/5) | −0.779 (0/5) |
| Own scenario only (32,000 months, constant step) | as above | +0.178 (8/10) | −0.684 (0/10) | −0.479 (0/10) |
| Everything except the finer tiles | +0.129 (5/5) | +1.155 (5/5) | +0.714 (5/5) | +0.480 (5/5) |
| **Study 4 agent** | **+0.234** (10/10) | **+1.207** (10/10) | **+0.627** (10/10) | **+0.574** (10/10) |

The three pre-set cause tests (D ± 2.394 SE, and the crossed bootstrap):

| Test | D | 95 % CI | Adjusted CI | Bootstrap, adjusted | Supported |
|---|---|---|---|---|---|
| C1: training on heatwave months, tested in heatwave | +1.050 | [+1.025, +1.074] | [+1.020, +1.080] | [+0.563, +1.575] | yes |
| C2: training on spike months, tested in urban_demand_spike | +0.549 | [+0.511, +0.587] | [+0.503, +0.596] | [+0.371, +0.721] | yes |
| C3: decreasing against constant step, normal, 256,000 months | +0.828 | [+0.806, +0.849] | [+0.802, +0.854] | [+0.667, +1.075] | yes |

* **Heatwave and urban_demand_spike: the training months.** Changing only the training scenario closed 61 % and 53 %
  of the gap to the best rule.
* **Normal: the constant step size.** Eight times more training with a constant step changed the result by −0.255
  (95 % CI [−0.290, −0.220]). The same training with a decreasing step closed the gap. This also explains why the
  Study 3 Extension found that longer training did not help: it was tested only with a constant step.
* **Drought: own-scenario training alone did not help.** It changed the result by −0.405 (95 % CI
  [−0.457, −0.353]). It paid off only together with longer training and a decreasing step.
* **The finer tiles were not essential.** Without them the agent was also above the best rule in all four scenarios, in every
  run. Their effect was small and not in one direction, and in heatwave the simpler tiles did better. The exploratory check,
  with half the training, had suggested a larger role for them. D against the same training with Study 3's tiles (seeds 71–75): normal +0.094 [+0.081, +0.107], drought +0.116 [+0.087, +0.144], heatwave −0.101 [−0.111, −0.091], urban_demand_spike +0.059 [+0.039, +0.080].
* `fig_study4_step_size.png` shows the two learning curves in normal; `fig_study4_scenarios.png` compares the agents.

## 3. Physical outcomes

| Scenario | Policy | Household shortfall | Crop health | Crop stress | Optional demand served |
|---|---|---|---|---|---|
| normal | urban_full (best rule) | 0.0 | 0.896 | 0.086 | 0.870 |
| normal | Study 3 settings | 0.0 | 0.936 | 0.058 | 0.816 |
| normal | **Study 4 agent** | 0.0 | 0.946 | 0.050 | 0.826 |
| drought | urban_full (best rule) | 161.0 | 0.652 | 0.256 | 0.620 |
| drought | balanced_conservative | 76.4 | 0.733 | 0.201 | 0.494 |
| drought | Study 3 settings | 105.0 | 0.706 | 0.221 | 0.562 |
| drought | **Study 4 agent** | 75.8 | 0.745 | 0.195 | 0.533 |
| heatwave | urban_full (best rule) | 0.0 | 0.000 | 0.875 | 0.274 |
| heatwave | Study 3 settings | 0.0 | 0.000 | 0.824 | 0.149 |
| heatwave | **Study 4 agent** | 0.0 | 0.004 | 0.790 | 0.185 |
| urban_demand_spike | heuristic_rule (best rule) | 0.0 | 0.919 | 0.076 | 0.643 |
| urban_demand_spike | Study 3 settings | 0.0 | 0.879 | 0.105 | 0.651 |
| urban_demand_spike | **Study 4 agent** | 0.0 | 0.933 | 0.063 | 0.653 |

Household shortfall occurs only in drought. There the agent passes the safety screen (75.8 units per month against a limit
of 148.4: yes). Its difference from `balanced_conservative`, the rule with the least shortfall, is −0.6 units
(95 % CI [−1.8, +0.7]). Passing the screen is not a proof of safety.

## 4. Limits

* **Specialists.** Each agent was trained for one scenario. D against the best rule when an agent is used elsewhere:

  | Trained on | tested in normal | tested in drought | tested in heatwave | tested in urban_demand_spike |
  |---|---|---|---|---|
  | normal | **+0.23** | +0.84 | −1.26 | −0.62 |
  | drought | −1.33 | **+1.21** | −2.79 | −0.99 |
  | heatwave | −1.80 | −0.67 | **+0.63** | −1.33 |
  | urban_demand_spike | −1.31 | +0.13 | −3.24 | **+0.57** |

* **An average, not every month.** See the last row of the first table. In normal, a month above the best rule is won by 1.32 on
  average, and a month below it is lost by 0.65.
* **Settings from exploration.** They were chosen in an exploratory check on other months (protocol §5); this test confirms
  them. A linear step-size decrease is practical and does not prove convergence, and nothing here shows optimality.
* **The Study 2 planner is not an upper bound.** Its own plan was worse than one of the six rules on 49 (normal), 46
  (drought), 17 (heatwave) and 76 (urban_demand_spike) of its 200 months (`outputs/study2/oracle/*.csv`, `beam_value` against
  `best_baseline_value_on_seed`). The statement "outside drought even perfect foresight gains little" is withdrawn.
* **Study 3 is unchanged.** Its confirmed drought result (Gate B) stands as reported.

## 5. Procedure and integrity

* **Trainer check.** With Study 3's settings and seed 41, the Study 4 training loop reproduced the frozen Study 3 model bit for
  bit (hash `b852f735781f9ee4bca706c1`).
* **Models.** 105 models, all used, frozen by SHA-256 (2026-12-29T13:03 UTC) before the test (2026-12-29T13:03 UTC). A second use of the
  test months is refused.
* **Evaluation.** 618,000 simulated months with every water-balance check on. Analysis code changed after the freeze:
  no.
* **Seed guard.** `smartwater/study4.py` guards 63000–64999. The older evaluators do not know this range, because no file of
  Studies 1–3 was changed.

## 6. Files and reproduction

`configs/study4.json`, `smartwater/study4.py`, `tests/test_study4.py`, and `outputs/study4/`: protocol record, trainer check,
training log, frozen-model manifest, `test/episodes.csv.gz`, `result.json`, three CSV tables and two figures. From `3_code/`:

```
python -m smartwater.study4 analyze      # recomputes every number above from the saved test months (seconds)
python -m smartwater.study4 figures
```

The full pipeline is in `outputs/study4/reproduce_study4.ps1` (training took 102 minutes with 10 parallel processes on a 6-core
desktop). It refuses to overwrite the records above: to repeat it, use a fresh copy without `outputs/study4/`.
