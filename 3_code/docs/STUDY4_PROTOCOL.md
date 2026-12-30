# Study 4 protocol: why the agent lost outside drought, and whether corrected training fixes it

*Written on 2026-12-29, after Study 3 was complete and before any Study 4 model was trained with this package. Its
SHA-256 is recorded in `outputs/study4/protocol_record.json` before training. Nothing below may be changed after the
test months are used.*

## 1. Why Study 4 exists

Study 3's tile-coded SARSA beat every rule in drought but trailed the best rule in the other three scenarios (normal
−0.54, heatwave −1.83, urban_demand_spike −1.09). Study 2 suggested an explanation: outside drought a perfect-foresight
planner gained little, so the rules may already be near the ceiling. A re-check raised four problems with that account:

1. **The agent lost in `normal`, its own training scenario**, to `urban_full`, a constant action. A constant action can
   be represented exactly by the agent, so neither the scenario nor the representation alone explains the loss.
2. **The planner is not a ceiling.** It is a beam search of width 50 that ranks partial plans by the reward collected
   so far. In the saved Study 2 files its own plan is worse than one of the six rules on 49 (normal), 46 (drought), 17
   (heatwave) and 76 (urban_demand_spike) of 200 months, although a perfect planner could copy that rule.
3. **The step size was constant in every study.** The convergence results for SARSA and for linear value estimates
   assume step sizes that decrease (Lecture 6, slide 15; Lecture 7, slides 31 and 33). Longer training was tested only
   with a constant step (Study 3 Extension).
4. **Tile-coded agents were trained on normal months only.** Mixed-scenario training was tested only with the table.

## 2. What stays fixed

The simulator, the reward, the 15 actions, the eight observed quantities, the scenarios, the six rules, γ = 0.97, the
ε-greedy schedule (0.5 → 0.05 over the first 80 % of training, then 0.05), the one-step semi-gradient SARSA update, zero
initialisation, greedy evaluation without masking, and the evaluation metric (discounted return, γ_ref = 0.97) are those
of Study 3. `configs/study4.json` differs from `configs/default.json` only in `seeds.training` and a `study4` block (a
test checks this). No file of Studies 1–3 is changed.

## 3. The Study 4 agent: four changes

| Change | Study 3 | Study 4 |
|---|---|---|
| Training months | normal only, one agent for every scenario | the scenario the agent is tested in: one agent per scenario |
| Step size α_eff | 0.10, constant | 0.10 for the first 30 % of training, then linearly down to 0 |
| Training length | 32,000 months | 256,000 months |
| Tile groups (8 tilings each, crossed with the weather) | 3 groups, 24 active of 35,112 features | 4 groups, 32 active of 95,040 features |

Study 4 tile groups (tiles per input): G0 water 6, soil A 6, soil B 6, **day 4**; G1 water 6, health A 4, health B 4, day
4 (unchanged); G2 water 6, optional town demand 6, day 4 (unchanged); **G3 (new)** water 8, optional town demand 4, soil
A 4, soil B 4. The added interactions are those Study 3 named as missing (`STUDY3_GATE_A_REPORT.md` §6–7).

A linear decrease to 0 is a practical schedule motivated by the theory. It does not prove convergence.

## 4. Controls: one change at a time

| Name | Tiles | Trained on | Months | Step | Runs | Tested on |
|---|---|---|---|---|---|---|
| `study3_settings` | Study 3 | normal | 32,000 | constant | 10 | all four |
| `own_scenario` | Study 3 | drought / heatwave / spike | 32,000 | constant | 10 each | its own scenario |
| `longer` | Study 3 | normal | 256,000 | constant | 5 | all four |
| `longer_decreasing` | Study 3 | normal | 256,000 | decreasing | 5 | all four |
| `all_but_tiles` | Study 3 | drought / heatwave / spike | 256,000 | decreasing | 5 each | its own scenario |
| `study4` | Study 4 | each of the four | 256,000 | decreasing | 10 each | all four |

In total 105 new models. `study3_settings` repeats Study 3's agent with new training seeds, so every comparison below is
matched by training seed.

## 5. Seeds

| Use | Seeds |
|---|---|
| Training | 71–80 (runs of five use 71–75); environment seeds 1,000,000 · t + i |
| Learning curves only | development months 53000–53199 |
| **Test, used once** | **63000–64999 (2,000 months), the same months for every policy** |

**Exploration, disclosed.** The Study 4 settings were chosen beforehand in an exploratory check with a separate fast
re-implementation of the simulator and the agent (it matched `environment.py` on 18,000 simulated days to 2·10⁻¹⁵; it is
not part of this package). That check used months 700000–703999, 800000–800999 and 900000–903999 and also looked at
Study 3's test months 61000–61999. None of those months, and none of its models or numbers, are used here. Study 4 is
the confirmation of those settings with this package's own code, new training seeds and unused test months.

## 6. Hypotheses and analysis

The unit is a test month. An agent's value on a month is the mean over its runs; D is the mean paired difference over the
2,000 months. Runs are never treated as independent months.

**H4 (primary family, 24 comparisons).** In each scenario, the Study 4 agent trained on it has a higher mean discounted
return than each of the six rules. Intervals are D ± 3.078 · SE, where 3.078 = Φ⁻¹(1 − 0.05/48). "Beats every rule in all
four scenarios" requires all 24 adjusted lower bounds above 0. Each scenario is also reported alone.

**C1–C3 (causes, 3 comparisons, D ± 2.394 · SE).**
* C1: `own_scenario` − `study3_settings` in heatwave > 0.
* C2: `own_scenario` − `study3_settings` in urban_demand_spike > 0.
* C3: `longer_decreasing` − `longer` in normal > 0 (seeds 71–75).

**Sensitivity.** A crossed bootstrap (10,000 replicates, `default_rng(20261229)`) resamples the months and the training
seeds together, jointly for all policies. If it disagrees with the month-level interval, the more conservative reading is
the headline.

**Descriptive.** `longer` − `study3_settings` in normal; the effect of the new tiles (`study4` against
`longer_decreasing` in normal and `all_but_tiles` elsewhere, seeds 71–75); every agent in scenarios it was not trained
on; the number of runs above the best rule; the share of single months won; and, for drought, the household shortfall
(screen: at most `heuristic_rule` + 10 units per month), crop health, stress and optional supply.

## 7. Interpretation rules

* Report all four scenarios and every control, including negative results.
* The Study 4 agents are **specialists**: each is trained for one scenario. This is matched by the comparison, which also
  uses the best rule of each scenario, but it is not a claim about one agent for all conditions.
* Study 3's confirmed result, and its test, stay as reported. Study 4 is a follow-up.
* Nothing here shows optimality or convergence, or says anything about a real reservoir.

## 8. Order of operations (enforced in `smartwater/study4.py`)

1. `record-protocol`: SHA-256 of this file and of the configuration, before training.
2. `verify-trainer`: with Study 3's settings and seed 41, the Study 4 training loop must reproduce the frozen Study 3
   model bit for bit.
3. `train`: 105 models.
4. `freeze-models`: SHA-256 of every model file.
5. `evaluate`: checks 1–4, writes `test_exposure.json` first, uses 63000–64999 once and refuses a second run.
6. `analyze` and `figures`.
