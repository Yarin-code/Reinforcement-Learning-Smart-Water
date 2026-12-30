# Study 2 results

Protocol: `STUDY2_PROTOCOL.md` (its SHA-256 is in `outputs/study2/protocol_record.json`). All numbers are mean discounted return (γ_ref = 0.97); D = algorithm − baseline, paired on seeds.

## 1. Exploration on validation seeds 21000–21199

160 screening models (training seeds 16–20) and the 10 Study 1 models, each in three evaluation modes; full table in `outputs/study2/validation/selection_table.csv`.

| Finding | Evidence (drought D against myopic_greedy, the best validation baseline) |
|---|---|
| Masking untried actions changed little | always within about one SE of the unmasked variant (e.g. Study 1 SARSA +0.185 → +0.230, SE 0.127) |
| Mixed-scenario training hurt drought and normal | SARSA 32k: +0.138 (normal only) vs −0.144 (mixed); normal D fell by about 0.4–0.8 |
| Longer training and smaller α helped Q-Learning | α 0.005, 32k, ε from 1.0: +0.339 (the highest raw score) |
| Training-run luck is large | the same SARSA setting: +0.185 (seeds 11–15) vs +0.024 (seeds 16–20) |

**Selected by the pre-set rule** (`outputs/study2/validation/selection.json`). Both choices came from the simplicity tie-break, i.e. among variants within one SE of the best:
- Q-Learning: α = 0.005, 32,000 episodes, ε from 0.5, normal-only training, unmasked.
- SARSA: α = 0.01, 32,000 episodes, ε from 0.5, normal-only training, unmasked.

## 2. Headroom (perfect foresight, validation seeds)

`outputs/study2/oracle/headroom_and_E4_threshold.json`; beam width 50, a lower bound of the true optimum.

| Scenario | Best baseline | Perfect foresight − best baseline |
|---|---|---|
| Normal | urban_full | +0.38 |
| Drought | myopic_greedy | +1.94 |
| Heatwave | urban_full | +0.12 |
| Urban demand spike | heuristic_rule | +0.67 |

The E4 threshold (10 % of the drought gap) was recorded as 0.194 before the test.

## 3. Confirmatory test (seeds 60000–60199, used once; 10 frozen models per algorithm)

`outputs/study2/test/confirmatory_result.json`, figure `outputs/study2/figures/S1_study2_drought_test.png`.

| Drought | Q-Learning | SARSA |
|---|---|---|
| D vs myopic_greedy (best) | +0.206, 95 % CI [−0.034, 0.445] | +0.075, [−0.182, 0.331] |
| D vs urban_full | +0.206, [0.011, 0.402]; Bonferroni crosses 0 | +0.076, crosses 0 |
| Bonferroni lower bound > 0 | 4 of 6 baselines | 3 of 6 |
| Avoidable essential shortfall (best baseline 118.2) | 101.5 | 100.3 |
| Models with D > 0 vs best | 10 of 10 | 6 of 10 |

| Criterion | Q-Learning | SARSA |
|---|---|---|
| E1 beats all six, Bonferroni | no | no |
| E2 avoidable shortfall ≤ best + 10 | yes | yes |
| E3 ≥ 8 of 10 models positive | yes | no |
| E4 D ≥ 0.194 | yes (0.206) | no |
| E5 fresh seeds, once, frozen | yes | yes |
| **Effective by the protocol** | **no** (E1 fails) | **no** |

In the secondary scenarios, both agents trailed the best baseline: normal −0.60/−0.71 against myopic_greedy, heatwave about −3.1 against urban_full, and urban_demand_spike −1.01/−0.81 against heuristic_rule.

**Bottom line.** Q-Learning had the highest drought mean of all policies and every one of its ten models beat the best baseline. However, the advantage is not significant against the two strongest rules, so the claim stays "closer, not proven". The headroom check explains the other scenarios: even perfect knowledge of the future gains little over the best rule there.

## Reproduce

From `3_code/`:

```
python -m smartwater.study2_train --stage B --seeds 16 17 18 19 20 --out outputs/study2/models
python -m smartwater.study2_train --stage C --seeds 16 17 18 19 20 --out outputs/study2/models
python -m smartwater.study2_train --stage D --algo qlearning --scenario normal --seeds 16 17 18 19 20 --out outputs/study2/models
python -m smartwater.study2_train --stage D --algo sarsa --scenario normal --seeds 16 17 18 19 20 --out outputs/study2/models
bash outputs/study2/run_validation.sh <label> "<model pattern>"   # three evaluation modes on 21000-21199
python -m smartwater.oracle --config configs/study2.json --scenario all --episodes 200 --seed-start 21000
python -m smartwater.study2 select --inputs "outputs/study2/validation/*/episodes.csv" --out outputs/study2/validation
python -m smartwater.study2_train --stage final --algo qlearning --alpha 0.005 --episodes 32000 --eps 0.5 --scenario normal --seeds 21 22 23 24 25 26 27 28 29 30 --out outputs/study2/final_models
python -m smartwater.study2_train --stage final --algo sarsa --alpha 0.01 --episodes 32000 --eps 0.5 --scenario normal --seeds 21 22 23 24 25 26 27 28 29 30 --out outputs/study2/final_models
python -m smartwater.evaluate --config configs/study2.json --scenario all --episodes 200 --seed-start 60000 --allow-study2-test-seeds --include-baselines --models "outputs/study2/final_models/*.npz" --out <new folder> --no-traces
python -m smartwater.study2 confirm --inputs <new folder>/episodes.csv --e4-threshold 0.1935 --out <new folder>
python -m smartwater.study2_figures
```
