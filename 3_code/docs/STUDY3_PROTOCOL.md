# Study 3 protocol: linear semi-gradient SARSA with tile coding

*Written on 2026-12-13, after Studies 1 and 2 were complete and before any Study 3 experiment was run.* Its SHA-256 is
recorded in `outputs/study3/protocol_record.json` before the first smoke run. **Authorised scope: Gate A only**
(implementation, tests, smoke run, validation screening). Gate B (confirmatory test) is a proposal in §9 and is not
authorised; the code refuses the Study 3 test seeds.

Study 3 is an **experimental extension**. It does not replace, re-run or re-interpret Studies 1 and 2, and it does not
change the simulator, the reward, the scenarios, the actions, the baselines, the tabular state encoding or any
existing configuration, model or output.

## 1. Course basis (Lecture 7, `ACML_RL_Lecture07_Function_Approximation.pdf`, re-read on 2026-12-13)

| PDF page | Concept used here |
|---|---|
| 15 | Linear value function v_w(s) = wᵀx(s); update Δw = α · error · x(s) |
| 16 | Coarse coding: overlapping receptive fields; learning in one state generalises to states that share features |
| 17 | Tile coding: several offset grids, exactly one active tile per tiling, constant number of active features |
| 18 | Coarse features aggregate states; the agent state is usually not Markov; features fix what the learner can notice |
| 23 | Control with approximation; SARSA target R + γ q_w(S′, A′); no promise of the optimum with linear features |
| 24 | Action-out representation: q_w(s, a) = x(s)ᵀw_a, only the chosen action's row moves |
| 25–27 | Mountain Car: linear SARSA with 8 tilings, zero initial weights (optimistic), step size 0.5/8 split over active tiles |

These pages motivate the *method*. The SmartWater-specific feature groups, resolutions, step sizes, seeds and
decision rules below are **our engineering and experimental decisions**, not settings prescribed by the lecturer.

## 2. Research question and what stays fixed

**RQ.** Does replacing the coarse tabular state (8 binned features, 2,592 states) with overlapping linear tile
features improve SARSA's held-out discounted return, in particular in drought after normal-only training, while
keeping essential water supply at least as safe?

This is a hypothesis, not an expected result. Negative and null results are reported in full.

Fixed (identical to Studies 1–2): 30-day horizon; capacity 1200, initial storage 500, K = 700, farm demand cap 700;
all weather / inflow / demand dynamics; essential-first rule; the 15 actions; the four scenarios
(`normal`, `drought`, `heatwave`, `urban_demand_spike`); the six baselines (`balanced_full`,
`balanced_conservative`, `urban_full`, `random_policy`, `heuristic_rule`, `myopic_greedy`) and the essential-only
counterfactual; reward with terminal bonus; primary metric `discounted_return_ref` with γ_ref = 0.97; training on
`normal` only with γ = 0.97; zero initialisation; no action masking and no heuristic fallback; greedy evaluation
(ε = 0) with seeded random tie-breaking and no learning during evaluation. The agent sees only today's
`Observation`: no future exogenous values, no scenario label.

`configs/study3.json` differs from `configs/default.json` only in its `seeds` section and an added `study3` section
(a test checks this). The simulator code is not modified.

**Honest limits of the method.** Tile coding reduces aliasing and shares learned values between nearby states, but it
still aggregates states and restricts which interactions can be represented. It does not make the agent state
Markov, does not guarantee convergence to the optimal policy, and need not improve performance.

## 3. Algorithm: one-step linear semi-gradient SARSA (not SARSA(λ))

Action-out linear model, one weight row per action: `W` has shape (15, n_features), float64, initialised to 0.
For binary features with active index set F(s) (|F(s)| = 24), `Q_w(s, a) = Σ_{i∈F(s)} W[a, i]`.

Per transition (s, a, r, s′):

```
q = Q_w(s, a)                                   # before any change
if terminal:      delta = r - q                 # no bootstrap
else:
    a' = epsilon_greedy(Q_w(s', ·), epsilon)    # the next action actually executed; chosen BEFORE the update
    delta = r + gamma * Q_w(s', a') - q         # both Q values computed before modifying W
W[a, i] += (alpha_effective / 24) * delta   for every i in F(s)
carry (s', a') into the next step (a' is not re-sampled)
```

No max target, no eligibility traces, no replay, no neural networks. Because the 24 active features are distinct and
binary, one update changes Q_w(s, a) by exactly `alpha_effective · delta` (the Lecture 7 p. 26 convention). Both
`alpha_effective` and `alpha_per_feature = alpha_effective / 24` are recorded. ε-greedy draws and ties use the
agent's own generator `default_rng(training_seed)` (the tabular agents' convention); the environment's randomness
is generated separately from the episode seed. Episode i of training run t uses environment seed
`1,000,000 · t + i` (the existing convention), so tile and tabular runs with the same t see identical training
conditions. ε decays linearly 0.5 → 0.05 over the first 80 % of episodes, then stays at 0.05.

Zero initial weights make Q = 0 for any action whose active features were never updated; since learned values are
mostly negative, such actions look optimistic. This is **reported** (per decision, see §7), not masked.

## 4. Inputs and features (fixed pilot architecture)

Inputs are the same eight observable quantities as the tabular encoding, before binning, all from today's
`Observation`:

| Input | Normalisation u ∈ [0, 1] |
|---|---|
| available water | available / capacity (1200) |
| soil A, soil B, health A, health B | as is (already in [0, 1]) |
| day | day / (episode_days − 1) = day / 29; the terminal observation is rejected |
| optional urban pressure | (optional_A + optional_B) / 310 |
| weather | categorical key {cool, normal, hot}, not ordinal |

The constant 310 is the theoretical maximum of total optional town demand from the configuration (no fitted
statistics): Σ_i max(0, base_i + max_w weather_extra_i(w) + noise_high + max(0, max_scenario town_demand_offset) −
essential_i) = (180 + 30 + 10 + 60 − 120) + (160 + 20 + 10 + 60 − 100) = 160 + 150 = 310. It is computed from the
config in code and checked by a test.

Inputs are validated: non-finite values, or values outside their physical range by more than 1e-6, raise an error;
only excursions within 1e-6 are snapped to the boundary.

**Tile groups** (weather is an exact categorical key in every group, so values are learned *within* a weather
category; nothing is shared across categories):

| Group | Numeric inputs | Bins per dimension B_j | Tiles per tiling (×3 weather) | Features (×8 tilings) |
|---|---|---|---|---|
| G0 | available, soil A, soil B | 6, 6, 6 | 7·7·7 = 343 → 1,029 | 8,232 |
| G1 | available, health A, health B, day | 6, 4, 4, 4 | 7·5·5·5 = 875 → 2,625 | 21,000 |
| G2 | available, optional pressure, day | 6, 6, 4 | 7·7·5 = 245 → 735 | 5,880 |
| | | | **total** | **35,112** |

8 shifted tilings per group, one active tile per tiling: **24 distinct active binary features** for every
nonterminal observation. Tile coordinate of dimension j in tiling t = 0..7:
`c_j = floor(round(B_j · u_j + ((t · odd_j) mod 8) / 8, 9))`, odd_j = (1, 3, 5, 7)[j]. Coordinates run 0..B_j
inclusive (the extra tile is the margin for the offsets; u = 1 is therefore encoded safely). The feature index is a
deterministic mixed-radix number over (group offset, tiling, weather, coordinates): no hashing, no collisions, all
indices in 0..35,111, and no allocation of new features at evaluation time. Weights: 15 × 35,112 = 526,680 float64
(4.2 MB).

The grouping is a deliberate trade-off: finer resolution and local generalisation without a dense Cartesian grid
over seven numeric inputs, at the cost of omitting interactions that no group contains (e.g. soil × health, or soil ×
day). The design is fixed now and will not be changed after looking at validation results. If the smoke run reveals
a bug or infeasibility, work stops and a documented change is proposed before screening.

## 5. Attribution control (diagnostic only, not a selection candidate)

"Coarse-input tile control": identical tile architecture and training settings, but each continuous input is first
replaced by a fixed representative of its **original tabular bin** (weather unchanged):

| Input | Tabular bins | Representative |
|---|---|---|
| available | [0, 350), [350, 750), [750, 1200] | 175, 550, 975 |
| soil A/B | [0, 0.40), [0.40, 0.75), [0.75, 1] | 0.20, 0.575, 0.875 |
| health A/B | [0, 0.60), [0.60, 1] | 0.30, 0.80 |
| day | phases 0–9, 10–19, 20–26, 27–29 | 4.5, 14.5, 23, 28 |
| optional pressure | [0, 120), [120, 310] | 60, 215 |

Its features are a function of the tabular state, so it keeps the tile architecture's generalisation (overlap
between neighbouring bins) but has the tabular resolution. It is trained after the tile setting is selected, with the
selected α and training seeds 31–33, evaluated on the same validation seeds, labelled `diagnostic`, and has no
influence on selection. Raw vs coarse isolates resolution only partly; it is limited evidence, not proof.

## 6. Seeds

Audit (2026-12-13): every seed range in `configs/default.json`, `configs/study2.json`, all docs, all logs and all
output CSV/JSON files of the submission was checked. Used so far: training seeds 11–30; Study 1 validation
20000–20099 and test 30000–30199; Study 2 validation 21000–21199 and test 60000–60199; calibration 40000–40999;
development 50000–50999; unit tests 90000–90999. None of the ranges below occurs anywhere, and all are disjoint from
these ranges and from the training-episode seeds (1,000,000 · t + i).

| Purpose | Seeds |
|---|---|
| Smoke / development evaluation and learning-curve checkpoints | 51000–51099 |
| Screening training seeds | 31, 32, 33 |
| Validation episodes (all selection) | 22000–22199 (200) |
| Confirmatory training seeds (Gate B only) | 41–50 |
| Confirmatory test episodes (Gate B only; locked) | 61000–61999 |

Guards: Study 3 entry points accept only allow-listed seeds per mode (smoke: 51000–51099; validation:
22000–22199) and refuse every Study 1/2 test seed, the Study 3 test range, and any request that crosses a range
boundary. Training is allowed only on seeds 31–33 in Gate A. The existing `guard_seeds` (used by
`smartwater.evaluate` and `smartwater.oracle`) additionally refuses 61000–61999 unconditionally, so the old
evaluator cannot open the locked range. A confirm mode is not implemented in Gate A. Unit tests use synthetic
observations or unit-test seeds 90000–90999 only.

## 7. Gate A procedure

1. Write this protocol and record its SHA-256, the source hash and the feature schema in
   `outputs/study3/protocol_record.json`. Check CPU/RAM/disk; at most 4 parallel local workers.
2. Tests (in addition to all existing tests): tile IDs, update semantics, generalisation, persistence,
   reproducibility, seed guards, input hygiene (see `tests/test_tile_coding.py`, `test_tile_sarsa.py`,
   `test_study3.py`).
3. **Smoke run** (not selection): tile SARSA, 500 episodes, training seed 31, α_eff = 0.05, γ = 0.97, ε 0.5 → 0.05
   over 80 %, normal. Matched tabular SARSA smoke run (α = 0.01, same seed/episodes/schedule). Frozen greedy
   evaluation on 51000–51099 in normal and drought with the six baselines. Record finite weights, TD error,
   feature coverage, runtime, memory, action frequencies, returns, shortfall and the weight hash before/after
   evaluation. Any invariant violation, NaN/Inf, broken reproducibility or wrong update semantics stops the study.
4. **Screening** (fresh training, not continued from the smoke run):
   * tile SARSA: α_eff ∈ {0.01, 0.05, 0.10} × training seeds {31, 32, 33}, 32,000 episodes, γ = 0.97,
     ε 0.5 → 0.05 over 80 %, normal only — 9 runs;
   * matched tabular SARSA (the Study 2 selection: α = 0.01, 32,000 episodes, same γ, ε schedule, normal only,
     unmasked) on seeds 31–33 — 3 runs, trained by the unchanged `train.train_agent`;
   * greedy checkpoints at 0, 8k, 16k, 24k, 32k episodes on development seeds 51000–51099 (normal and drought),
     diagnostic only; training behaviour return is reported separately from greedy return;
   * final frozen greedy evaluation on validation seeds 22000–22199, all four scenarios, all six baselines and the
     essential-only counterfactual, same episode seeds for every policy. No checkpoint picking.
5. Optional attribution control (§5) after selection.

### Selection rule (fixed now)

1. **Reference baseline:** the baseline with the highest mean drought `discounted_return_ref` on the validation
   seeds (exact ties broken by lexicographic name order). Its identity is recorded.
2. For each tile α: per validation episode e, D_e = (mean over the 3 training runs of the tile return on e) − (the
   reference baseline's return on e). Score = mean D_e; SE = sd(D_e)/√200 (episode-level, conditional on the 3
   trained models; it does not measure training-seed uncertainty, which is reported separately per run).
3. **Eligibility:** all weights finite, no invariant violation, and mean drought avoidable essential shortfall at most
   10 units per episode above the reference baseline's (Study 2's δ; a screen, not a safety proof). The comparison
   with `balanced_conservative` is also reported.
4. **Choice:** the eligible α with the highest score; if a smaller α is within one SE (the SE of the top
   configuration) of the top score, the smallest such α is chosen (conservative stability tie-break).
5. If no α is eligible: stop; no confirmation is proposed.
6. **Recommendation:** if the selected tile setting does not beat matched tabular SARSA on mean drought validation
   return, or shows serious instability — non-finite values, or |Q| above 500 on any evaluated decision (returns
   are of order −10 to −60) — Gate B is not recommended unless a clear academic rationale for a negative-result
   extension is given. No further grids are run automatically.

## 8. Reported metrics

`discounted_return_ref` (primary) and undiscounted return; `HEADLINE_METRICS` (avoidable and actual essential
shortfall, crop health and stress, storage, spill, optional served, fairness, ...). Paired drought differences vs
matched tabular SARSA and each baseline (mean, SD, SE, 95 % CI, per training run). Non-drought scenarios in full,
including regressions. Learning curves (training behaviour return and greedy checkpoint return). Feature
diagnostics: active features, unique visited features and action–feature pairs per group, share of active features
never updated for the chosen action, share of decisions whose chosen action's active features were all never updated
(Q exactly 0: the optimistic unseen-action effect), share of decisions with all 24 features never visited, feature
overlap of nearby observations, |Q| and |TD error|, action distribution, and the tabular state index for both agents
as a common diagnostic. Feature visitation and tabular state visitation have different denominators and are not
compared as percentages. Runtime, configuration, model IDs and hashes, seed lists, source hash, machine and
dependencies, commands and omissions.

## 9. Gate B (proposal only; NOT authorised)

Only after explicit approval: freeze this protocol and the selected setting; train 10 tile SARSA, 10 tabular SARSA
and 10 tabular Q-Learning (α = 0.005, Study 2 selection) models on seeds 41–50 with the same budget; record hashes;
evaluate once on 61000–61999 in all four scenarios with the six baselines and the counterfactual. Primary hypothesis:
tile SARSA > matched tabular SARSA in drought (paired over episodes, averaged over training runs; two-sided 95 % CI).
Secondary family: tile SARSA vs the six drought baselines, Bonferroni z = Φ⁻¹(1 − 0.05/12) ≈ 2.638. Sensitivity:
crossed bootstrap over episodes and matched training-seed indices (5,000 deterministic replicates). Q-Learning and
the other scenarios are secondary/descriptive. Safety screen as in §7. The historical E4 threshold 0.194 is context
only.

## 10. Deviations from the implementation brief

* Module names follow the brief (`tile_coding.py`, `tile_sarsa.py`, `study3_train.py`, `study3.py`).
* The working tree was not a git repository; the submission was extracted from `SmartWater_Submission.zip` into a
  working copy, a local repository was created with the unmodified submission as its first commit, and Study 3 work
  is on the local branch `study3/sarsa-tile-coding`. Nothing is pushed.
* Existing files changed: `smartwater/cli.py` (refuse 61000–61999 in `guard_seeds`) and `docs/README.md` (index row).
  Nothing else existing is modified.
