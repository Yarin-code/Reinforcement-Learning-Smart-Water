# Study 3 Extension — training budget and learning rate: protocol

*Written 2026-12-13, after Study 3 Gate B was completed and before any extension experiment. Its SHA-256 is recorded in
`outputs/study3_extension/protocol_record.json` before training; the runner refuses to train or evaluate if this file
or `configs/study3_extension.json` changes afterwards.*

**Scope.** This is an optional validation-only screening. It stops after the validation experiments. The reserved
confirmatory ranges (training seeds 61–70, test seeds 62000–62999) are not used. Study 3 Gate B stays frozen and
unchanged, and its models are only read.

## 1. Motivation

In Study 3, tile SARSA's greedy drought return on the development seeds was still rising at 32,000 episodes. Its
selected α_eff = 0.10 was also the largest value in the original grid. This extension asks whether **longer
training** or a **larger effective step size** improves the *same* algorithm.

## 2. What does not change

* The simulator, reward, actions, scenarios and baselines.
* The tile-coding feature map (`study3-tiles-v1`, raw inputs, 3 groups × 8 tilings, 24 active features).
* The one-step semi-gradient SARSA update, with per-feature step α_eff/24.
* γ = 0.97, zero initialisation, normal-only training, greedy evaluation with seeded ties, no masking.
* Every earlier configuration, model, output and protocol.

No code of Studies 1–3 is changed. The extension adds `configs/study3_extension.json`, `smartwater/study3_ext.py`,
`tests/test_study3_ext.py` and the outputs under `outputs/study3_extension/`.

The config differs from `default.json` only in `seeds.training` and its own `study3_extension` block (a test checks
this).

## 3. Design

| Factor | Levels |
|---|---|
| α_eff | 0.10, 0.15, 0.20 |
| Training budget (snapshot) | 32,000, 64,000, 128,000 episodes |
| Screening training seeds | 51, 52, 53 |

Training and snapshots:
* There are **nine independent runs** (3 α × 3 seeds), each trained to 128,000 episodes.
* Frozen snapshots are saved at exactly 32k, 64k and 128k episodes: **27 models**. A snapshot is taken from inside
  the same run, so the three budgets of one (α, seed) share their first 32k (or 64k) episodes. Budget comparisons
  are therefore *within-run*.
* Each snapshot is saved in the Study 3 model format (NPZ + JSON, model hash), together with a resume state: the
  agent's generator state, the training curve and the checkpoints so far. A run resumed from a snapshot continues
  bit-identically (tested).

**Epsilon schedule (fixed horizon).** Every run uses ε(e) = 0.5 + (0.05 − 0.5) · e / 25,600 for e < 25,600, and
0.05 afterwards. This is exactly `EpsilonSchedule(0.5, 0.05, 0.8, 32000)`, the original schedule, used with an
absolute horizon. The decay is *not* stretched to 80 % of 128k. Equivalence is checked twice:
* in the tests: equality at every episode 0–31,999, and the extension trainer reproducing the Study 3 trainer bit
  for bit;
* at full scale: `verify-control` retrains α 0.10 / seed 51 / 32k with the *original* Study 3 trainer and checks that
  it matches the extension's 32k snapshot bit for bit.

**Control.** The primary optimisation control is the **32k, α_eff 0.10** snapshot of the same three seeds. That is the
Study 3 setting, trained on the new seeds.

**Learning curves.** Greedy checkpoints every 8,000 episodes (0…128k), on development seeds 52000–52099, in all four
scenarios. They also record |Q|, max |w|, mean and max |TD error| over the last 1,000 episodes, and feature coverage.
Checkpoints only read the weights and use their own generator, so training is unchanged (tested).

## 4. Seeds (audited 2026-12-13)

Every range in `configs/default.json`, `study2.json` and `study3.json`, and every seed and training-seed value in
`outputs/`, was checked. None of the new values occurs, and the new ranges are disjoint from all earlier ranges
and from each other.

| Purpose | Seeds |
|---|---|
| Screening training | 51, 52, 53 (environment seeds 51,000,000–53,127,999) |
| Development (learning curves) | 52000–52099 |
| Validation (all screening decisions) | 23000–23199 (200) |
| Reserved confirmatory training (not used) | 61–70 |
| Reserved confirmatory test (locked, not used) | 62000–62999 |

The extension guard refuses everything outside development/validation, including the Study 1/2/3 test ranges
(30000–30199, 60000–60199, 61000–61999) and 62000–62999. It has no confirmation mode. Training seeds 61–70 are
refused.

The existing `smartwater.evaluate` CLI is not modified, as instructed. Its guard therefore does not yet know about
62000–62999. If a confirmation is ever approved, that guard should be added first.

## 5. Evaluation (validation seeds 23000–23199, all four scenarios)

The following policies are evaluated greedily (frozen, ε = 0), on identical episode seeds:
* the 27 snapshots;
* the six baselines and the essential-only counterfactual;
* the **30 Study 3 Gate B models**, as a frozen historical reference: 10 tile SARSA, 10 tabular SARSA and
  10 tabular Q-Learning. Their files are checked against the Gate B SHA-256 manifest before and after the
  evaluation, and their weight hashes are checked around each evaluation.

Reported:
* mean discounted return (γ_ref = 0.97) and undiscounted return;
* paired differences with episode-level 95 % CIs, which are conditional on the 3 runs;
* per-run results;
* learning curves;
* feature and action–feature coverage and untrained-feature decision rates;
* actual and avoidable essential shortfall;
* crop health and stress, storage, spill, irrigation, discretionary release and optional service;
* stability (|Q|, |w|, |TD|).

## 6. Screening rule (frozen now)

A configuration (α, budget), other than the control itself, is **eligible** for a possible later confirmation
only if all of the following hold. "Drought" means the validation seeds; each run-level value is the mean over the
3 seeds.

1. **Gain:** its mean drought return is at least **+0.10** above the control's (paired over episodes).
2. **Consistency:** at least **2 of the 3** seed-paired runs (same training seed, candidate snapshot vs control
   snapshot) have a positive mean drought difference.
3. **Original safety screen:** its mean drought avoidable essential shortfall is ≤ `heuristic_rule`'s + 10 units per
   episode.
4. **No worse than the control on water safety:** its mean drought avoidable shortfall is ≤ the control's + 10 units
   per episode.
5. **Stability:** all evaluation returns and weights are finite; |Q| ≤ 500 at every validation decision (the Study 3
   limit); training raised no non-finite TD error and no invariant violation (the simulator raises on any).

**Selection.** Among the eligible configurations, the one with the highest mean drought validation return is
selected. Ties are exact equalities of that mean. They are broken by the shorter training budget first, then by the
lower α. There is no SE band.

If nothing is eligible, the original Study 3 model (α_eff 0.10, 32k) is retained and the recommendation is to
stop.

All differences in the other scenarios (normal, heatwave, urban_demand_spike) are reported for every configuration,
and every regression is named. This is a screening rule: meeting it is **not** confirmatory evidence of
superiority. The 9 comparisons are made on the same validation episodes, so the winner's estimate is biased upward.

## 7. Resources and stop

* All runs are local, with up to 6 parallel workers (6 physical cores; 16 GB RAM). Actual runtimes are recorded. The
  algorithm and float64 precision are not changed for speed.
* The study stops after validation. There is no confirmatory run, no report or presentation change, no grid
  expansion, no new algorithm and no push.
