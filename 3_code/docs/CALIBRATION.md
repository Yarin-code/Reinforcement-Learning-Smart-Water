# Phase 1.5 — Environment calibration

> **Note for readers of the submission (added 2026-12-10).** The files under `outputs/diagnostics/` cited below are not shipped, to keep the submission small. They are regenerated deterministically by the commands given below. `configs/default.json` now holds the adopted K = 700, so to regenerate the original-configuration run (`outputs/diagnostics/original`), add `--override farms.irrigation_to_moisture=250 --override farms.farm_demand_cap=250` to its command. Nothing in this document was changed after the fact apart from this note.

## Part A — Pre-registered criteria

*Written on 2026-11-20, after the Phase 1 simulator and tests were complete and **before** any Phase 1.5 diagnostic code was written or run.*

**Prior information disclosed.** Before writing these criteria the author had seen (i) a back-of-envelope water balance of the v1.0 numbers (suggesting a mean surplus of roughly +100 units/day in normal weather) and (ii) one random-action 30-day printout on unit-test seed 90000 (normal scenario: the reservoir reached capacity and spilled on most days from day 5). No baseline statistics on calibration seeds had been computed.

### Purpose

The criteria test whether the environment poses a **meaningful sequential allocation problem**. None of them refers to RL performance, and no learned agent is used anywhere in calibration. They describe the environment as seen by simple, transparent policies.

### Measurement setup

- Seeds: calibration seeds 40000–40099 (100 episodes) per scenario; never reused for validation or testing.
- Reference policy: `balanced_full` (release everything that is demanded, balanced). It represents "meet as much demand as possible today".
- Essential-only counterfactual: same seeds, essential water only, zero discretionary release (SPEC §8.3).
- "Scarcity day": water left after essential allocation is smaller than total discretionary demand (towns' optional plus farms), i.e. even a 100 % release cannot satisfy everyone.
- "Distinct outcomes" on a day: the number of different discretionary allocation vectors (rounded to 1e-6) produced by the 15 actions in that day's observation, computed with the pure one-step model along the reference trajectory.

### Pass/fail criteria

| ID | Criterion | Threshold | Rationale |
|---|---|---|---|
| C1 | Essential feasibility in normal conditions: emergency days under the essential-only counterfactual, normal scenario | ≤ 1 % of days | The hard household rule should be physically satisfiable in ordinary conditions; otherwise the environment is too harsh. |
| C2 | The safety metric is exercised: emergency days under `balanced_full` in at least one of `drought` / `heatwave` | ≥ 1 % of days | Otherwise essential-shortfall comparisons are vacuous in every scenario. |
| C3 | Discretionary scarcity is common but not universal: scarcity days under `balanced_full`, normal scenario | between 10 % and 60 % of days | Below 10 % the allocation trade-off almost never exists; above 60 % the system is permanently rationed and storage decisions matter little. |
| C4 | Stored water has value: days with spill > 0 under `balanced_full`, normal scenario | ≤ 33 % of days | If the reservoir overflows on most days, water withheld today is usually lost, so there is no reason to save. |
| C5 | Action choice matters: days with ≥ 2 distinct outcomes among the 15 actions, along `balanced_full` trajectories, normal scenario | ≥ 25 % of days | If all actions are equivalent on most days, the agent has little to learn. |

Thresholds are judgement calls fixed here before measurement. They will not be changed after seeing results; if one proves ill-posed, that will be reported as such rather than silently adjusted.

### Descriptive diagnostics (reported, no pass/fail)

- Reservoir utilisation (mean available water, share of days in each reservoir bin), spill volume, final storage.
- Agricultural share of discretionary demand and irrigation delivered per farm.
- Activity of each reward component (share of days non-zero, mean contribution per episode) across baselines and scenarios; overwet and health-weak activation.
- Occupancy of every state-feature bin and the number of distinct tabular states visited (random policy, seeds 40000–40999, all scenarios).
- All six baselines and all 15 constant actions per scenario: mean ± std undiscounted return, final health, essential shortfall, optional service, release, spill, final storage.
- Avoidable essential shortfall per policy (counterfactual diagnostic, not causal proof).

### Decision rule

1. If C1–C5 all pass, no calibration is recommended; the v1.1 configuration is proposed as is.
2. If any of C3, C4 or C5 fails (environment too easy), run a **one-parameter sensitivity sweep** of `farms.irrigation_to_moisture` K ∈ {250, 400, 550, 700, 800}, with `farms.farm_demand_cap` set equal to K (as in the original design where cap = K = 250). Recommend the **smallest** K for which C1–C5 all pass. Evidence comes from baselines and the counterfactual only.
3. If no K in the sweep satisfies all criteria, report this and propose alternatives for discussion; adopt nothing.
4. If C1 fails (environment too harsh), report it and propose relaxing supply/demand for discussion.
5. Nothing is adopted into `configs/default.json` without the user's approval.

---

## Part B — Results (2026-11-20)

All numbers below come from the generated files listed with each table. Calibration seeds 40000–40099 (100 episodes per scenario); random-policy coverage on 40000–40999. No RL agent was trained or used. `myopic_greedy` uses the one-step simulation model. Avoidable essential shortfall is a counterfactual diagnostic, not causal proof.

Reproduce:

```bash
python -m smartwater.diagnostics --config configs/default.json --out outputs/diagnostics/original
python -m smartwater.sensitivity --config configs/default.json --values 250 400 550 700 800 --out outputs/diagnostics/sensitivity_K
python -m smartwater.diagnostics --config configs/default.json --override farms.irrigation_to_moisture=700 --override farms.farm_demand_cap=700 --out outputs/diagnostics/candidate_K700
```

Determinism check: re-running the original diagnostics reproduced `episodes.csv` byte for byte (identical SHA-256).

### B1. Pre-registered criteria — original configuration (K = 250)

Source: `outputs/diagnostics/original/summary.md`.

| ID | Measure | Rule | Value | Result |
|---|---|---|---:|---|
| C1 | essential-only emergency days, normal | ≤ 0.01 | 0.000 | PASS |
| C2 | `balanced_full` emergency days, max(drought, heatwave) | ≥ 0.01 | 0.076 (drought) | PASS |
| C3 | `balanced_full` scarcity days, normal | 0.10–0.60 | **0.055** | **FAIL** |
| C4 | `balanced_full` spill days, normal | ≤ 0.33 | **0.532** | **FAIL** |
| C5 | days with ≥ 2 distinct action outcomes, normal | ≥ 0.25 | **0.205** | **FAIL** |

The original environment is **too easy in the normal scenario**, the scenario RL is trained on. This confirms the concern raised before implementation.

### B2. Original-environment diagnostics (normal scenario, `balanced_full`)

- **Reservoir mostly full.** Available water is in the high bin (≥ 750) on 86 % of days. Mean available is 1,042 of 1,200 (figure `compare_reservoir_by_day.png`). Spill occurs on 16 of 30 days, about 2,960 units per episode, compared with 686 units left at the end.
- **Scarcity is rare.** On average 1.6 days per episode cannot satisfy all discretionary demand.
- **Agriculture is a minor water user.** Farms account for 27 % of discretionary demand. Full irrigation needs only about 20 units per farm per day in normal weather.
- **Crops are almost always healthy.** Final health is 0.999. Soil sits at or above target 91 % of the time. The `health_weak` state bin is **never** visited under any baseline in the normal scenario.
- **Actions rarely matter.** On 79.5 % of days all 15 actions give the same allocation. The release fraction matters on 20.5 % of days, and the profile matters at 100 % release on 5.5 %.
- **Baselines are indistinguishable.** Paired with `balanced_full` on the same seeds: `myopic_greedy` +0.09 ± 0.03, `heuristic_rule` 0.00 ± 0.03, `balanced_conservative` −0.25 ± 0.03. **No constant policy that withholds water beats full release** (best withholding constant −0.25).
- **The terminal bonus dominates the return.** It contributes +4.3 of the +2.2 episode return and barely varies between policies.

### B3. Baseline comparison across scenarios (original configuration)

Mean undiscounted return ± std across 100 episodes. Source: `outputs/diagnostics/original/summary.md`.

| policy | normal | drought | heatwave | urban spike |
|---|---:|---:|---:|---:|
| balanced_full | 2.24 ± 3.50 | −12.35 ± 18.28 | −49.48 ± 9.96 | −3.46 ± 8.08 |
| balanced_conservative | 1.98 ± 3.74 | −12.08 ± 17.90 | −50.96 ± 10.25 | −4.06 ± 8.19 |
| urban_full | 1.88 ± 5.21 | −13.53 ± 19.69 | −70.09 ± 2.53 | −6.59 ± 12.48 |
| random_policy | 1.47 ± 4.37 | −12.48 ± 17.78 | −44.25 ± 9.45 | −4.70 ± 8.03 |
| heuristic_rule | 2.24 ± 3.31 | −11.99 ± 17.67 | −35.49 ± 6.62 | −3.00 ± 6.81 |
| myopic_greedy | 2.33 ± 3.55 | −13.49 ± 19.59 | −41.54 ± 6.64 | −2.98 ± 7.13 |

The large standard deviations come from the exogenous variation between seeds. Because all policies share the same seeds, the paired differences in `paired_vs_balanced_full.csv` are the meaningful comparison.

Observations:

- **Drought: every essential shortfall is avoidable.** The essential-only counterfactual has zero shortfall on the same seeds. Withholding water roughly halves it: 106.9 units/episode under `balanced_full` against 58.8 under `balanced_conservative`. This is the clearest reservoir-saving (sequential) trade-off in the environment.
- **Heatwave: profile choice dominates.** `agriculture_priority` constants beat `balanced_full` by about +19. `heuristic_rule` scores +14.0 and `myopic_greedy` +7.9, while `urban_full` collapses (−20.6, final health 0). `myopic_greedy` is beaten by fixed rules, which is evidence of delayed crop consequences it cannot see.

### B4. Identified weaknesses

1. **The normal scenario is nearly trivial (C3, C4, C5 fail).** The reservoir is usually full, so saving water has no value. Allocation conflicts are rare, and the 15 actions are equivalent on most days.
2. **Little state variety in the training scenario.**
   - The random policy visits only **201 of 2,592** tabular states in normal, and 612 across all scenarios.
   - Under `balanced_full`, the health-weak bins are never entered in normal.
   - An agent trained on normal will see few states and many drought/heatwave states it has never visited. This makes unseen-state rates important in Phase 3 and Phase 5.
3. **The reservoir-saving trade-off appears mainly in drought.** No scenario rewards a *constant* withholding policy except drought; this was checked at every K. A state-dependent policy might still benefit, but that is a question for RL, not calibration. Training on normal only may therefore never teach the agent to save water.
4. **Near-inactive reward components.**
   - Overwet is active on about 1 % of days.
   - The release penalty (about −0.3 per episode) and the spill penalty (about −0.25 per episode) are tiny next to the other terms.
   - The essential term is non-zero only in drought.
   - Recommendation: no reweighting; report as is. Tuning reward weights to make learning look better is outside the approved scope.
5. **Spill timing (assumption A8).** Spill charged to day t is caused partly by day t − 1's release. Its magnitude is negligible (above), so no change is recommended; the report should mention it.
6. **Soil-bin labelling.** The soil target (0.75) equals the "wet" threshold, so a fully irrigated farm is binned "wet". Functionally the bin means "at or above target". A label-only clarification in the docs is recommended; no threshold change.
7. **The heatwave is extreme.** At K = 250 the heatwave is already the harshest scenario: `balanced_full` final health 0.53, scarcity on 28 of 30 days.

### B5. Sensitivity sweep of K (`farms.irrigation_to_moisture`, farm cap = K)

Source: `outputs/diagnostics/sensitivity_K/sensitivity.csv` and `sensitivity_criteria.png`.

| K | C2 | C3 scarcity | C4 spill | C5 actions differ | all pass | agri share (normal) | final health (normal, `balanced_full`) | avoidable ess. shortfall (drought, `balanced_full`) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 250 | 0.076 | 0.055 ✗ | 0.532 ✗ | 0.205 ✗ | no | 0.27 | 0.999 | 106.9 |
| 400 | 0.093 | 0.117 | 0.447 ✗ | 0.335 | no | 0.40 | 0.992 | 125.9 |
| 550 | 0.105 | 0.193 | 0.376 ✗ | 0.445 | no | 0.50 | 0.977 | 142.3 |
| **700** | 0.114 | 0.278 | 0.299 | 0.554 | **yes** | 0.59 | 0.953 | 155.1 |
| 800 | 0.119 | 0.339 | 0.257 | 0.608 | yes | 0.64 | 0.931 | 163.1 |

C1 is 0.000 for every K. The essential-only replay does not depend on K, because it releases no discretionary water.

### B6. Recommendation (decision rule 2)

**Adopt K = 700 with `farm_demand_cap` = 700**, the smallest swept value that passes all pre-registered criteria. Everything else stays unchanged. The grid was fixed in advance. No finer search between 550 and 700 was made, to avoid tuning to the thresholds.

Effects at K = 700. Source: `outputs/diagnostics/candidate_K700/summary.md` and `outputs/figures/compare_*.png`.

- **Normal scenario:**
  - Scarcity on 8.3 of 30 days, spill on 9.0 days, and actions differ on 55 % of days.
  - Agriculture is 59 % of discretionary demand.
  - The health-weak bin becomes reachable: 19 % of days under the random policy across scenarios.
  - Random-policy coverage in normal rises from 201 to 438 states.
- **Baselines now separate (normal, paired with `balanced_full`).** `urban_full` +0.41 ± 0.25, `myopic_greedy` +0.28 ± 0.26, `heuristic_rule` −0.11 ± 0.03, `balanced_conservative` −1.38 ± 0.08, `random_policy` −2.30 ± 0.14 (mean ± standard error of the paired difference). The top two are within about 1.5 standard errors of `balanced_full`. Returns become negative on average (`balanced_full` −7.31 ± 13.70), because shortfalls and stress now occur.
- **Delayed consequences are visible.** In the urban-demand spike, `myopic_greedy` is −5.15 ± 0.67 below `balanced_full`. It maximises same-day reward, serves towns and starves farms, and loses crop health (final health 0.70 against 0.91).
- **Drought safety trade-off is stronger.** Avoidable essential shortfall is 155 units/episode under `balanced_full` against 76 under `balanced_conservative`.

**Trade-off to accept or reject.** At K = 700 the **heatwave saturates**: every baseline ends with final health 0.000, there is scarcity on all 30 days, and the random policy reaches only 40 states. Heatwave comparisons then differ only in urban service. This already happens from K = 400; `balanced_full`'s heatwave final health is 0.003 there.

### B7. Open decisions for the user

1. **Calibration.** Adopt K = 700 / cap = 700 (recommended under the decision rule)? Alternatively keep K = 250 and accept a near-trivial normal scenario, or choose another K from the sweep.
2. **Heatwave scenario.** Keep it as defined (recommended: report it as an extreme stress test where crops cannot be saved), or approve a softer variant. One option is hot weather with probability 0.7 each day instead of always.
3. **Training distribution.** Keep the main experiment trained on normal only (as specified). The approved spec already allows an optional mixed-scenario training run, which must be labelled separately; it would expose the agent to drought, where saving water matters. Recommendation: plan it as the labelled secondary experiment.
4. **Documentation-only clarifications.** Rename the soil bin "wet" to "at/above target" (B4.6), and keep spill timing as is with a note in the report (B4.5).

Until these are approved, `configs/default.json` keeps K = 250 and no RL agent is trained.

---

## Part C — Robustness check of K = 700 (pre-registered)

*Written on 2026-11-20 after the user approved K = 700 (decisions 1–4 of §B7), **before** the robustness runs.*

The approval asked for one more reproducibility check, because K = 700 passes C4 (spill days ≤ 0.33) with a small margin (0.299).

- **Configuration:** the approved one. K = 700 and farm cap = 700; everything else is unchanged.
- **Seeds:** calibration-range seeds **40100–40999** (900 episodes per scenario), split into nine blocks of 100. These seeds have never been used to measure any criterion. They were used only for random-policy state-coverage statistics, which do not enter C1–C5.
- **Measures:** C1–C5 exactly as defined in Part A, with the same thresholds, for every block and pooled over all 900 episodes.
- **Decision rule:** robustness is confirmed if the **pooled** values pass all five criteria. Block-level results are reported to show sampling variability; a failing block does not change the decision on its own. If the pooled values fail any criterion, work stops and the result goes to the user. Thresholds and K are not adjusted in either case.

### Results

Source: `outputs/diagnostics/robustness_K700/robustness.csv`. Reproduce with:

```bash
python -m smartwater.robustness --config configs/default.json --start 40100 --blocks 9 --block-size 100 --out outputs/diagnostics/robustness_K700
```

| Block (seeds) | C1 | C2 | C3 | C4 spill | C5 | All pass |
|---|---:|---:|---:|---:|---:|---|
| 40100–40199 | 0.000 | 0.092 | 0.244 | 0.340 ✗ | 0.501 | no |
| 40200–40299 | 0.000 | 0.119 | 0.303 | 0.313 | 0.551 | yes |
| 40300–40399 | 0.000 | 0.120 | 0.293 | 0.313 | 0.539 | yes |
| 40400–40499 | 0.000 | 0.116 | 0.264 | 0.334 ✗ | 0.513 | no |
| 40500–40599 | 0.000 | 0.112 | 0.278 | 0.344 ✗ | 0.515 | no |
| 40600–40699 | 0.000 | 0.127 | 0.323 | 0.294 | 0.558 | yes |
| 40700–40799 | 0.000 | 0.105 | 0.274 | 0.335 ✗ | 0.518 | no |
| 40800–40899 | 0.000 | 0.094 | 0.256 | 0.325 | 0.523 | yes |
| 40900–40999 | 0.000 | 0.108 | 0.282 | 0.320 | 0.544 | yes |
| **Pooled (900 episodes)** | **0.000** | **0.110** | **0.280** | **0.324** | **0.529** | **yes** |

**Verdict under the pre-registered rule: robustness confirmed.** The pooled values pass all five criteria.

**What it means.** C1, C2, C3 and C5 pass with wide margins in every block. C4 does not: K = 700 sits essentially **on** the C4 boundary. Spill occurs on about 32 % of normal-scenario days (block range 0.294–0.344), and four of nine blocks are individually above 0.33. The original calibration block (0.299) was on the favourable side of this spread. As pre-registered, neither K nor the threshold is changed. The report should describe spill as "about one day in three", not as comfortably below the threshold.
