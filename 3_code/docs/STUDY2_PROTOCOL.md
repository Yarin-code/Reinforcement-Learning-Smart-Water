# Study 2 protocol: giving the tabular agents a fair best shot

*Written on 2026-12-10, after Study 1 (Phases 1–6) was complete and before any Study 2 experiment was run.* Its SHA-256 is recorded in `outputs/study2/protocol_record.json` before the first validation run. Nothing below may be changed after the fresh test seeds are used.

## Why Study 2 exists

Study 1 found that neither algorithm beat the strongest rule-based baseline. Its diagnostics suggested three avoidable weaknesses:

1. **Untried actions win the greedy choice.** Q starts at 0 and most learned values are negative, so an action never tried in training looks better than every tried action (optimistic initial values; Lecture 7, question 10, p. 28). This affected 6.1–6.4% of drought decisions and 9.4–10.3% of urban-spike decisions.
2. **Agents never saw the stress scenarios in training.** They were trained on `normal` only.
3. **The algorithm comparison was confounded.** Q-Learning used γ = 0.90 and SARSA γ = 0.97.

Study 2 is **motivated by Study 1's results**, which is why it is tuned on new validation seeds and tested once on fresh test seeds. Study 1's results, configuration and outputs are not changed.

## What stays fixed

The environment, reward, scenarios, actions, state encoding, baselines and evaluation metric (discounted return with γ_ref = 0.97) are identical to Study 1. `configs/study2.json` differs from `configs/default.json` only in the `seeds` section, and a test checks this.

## Seeds

| Use | Seeds |
|---|---|
| Screening training runs | training seeds 16–20 (5 runs per configuration) |
| Final Study 2 models | training seeds 21–30 (10 runs per algorithm, fresh) |
| Validation (all exploration and selection) | 21000–21199 (200 seeds, never used before) |
| Fresh test (used once) | 60000–60199 (200 seeds, never used before) |

## Exploration on validation seeds

Every variant is evaluated on validation seeds 21000–21199 in all four scenarios, together with the six baselines.

**Evaluation modes** (how the greedy policy treats the learned table):
- `allow / random`: Study 1 behaviour.
- `mask / random`: choose only among actions tried in training; in states never seen in training, act uniformly at random.
- `mask / heuristic`: as above, but in states never seen in training, use `heuristic_rule`'s action.

**Training variants**, for both algorithms, γ = 0.97 for both (Study 2 compares the algorithms at equal γ), α = 0.01, ε from 0.50 to 0.05 over the first 80% of episodes unless stated:

- Stage A: the Study 1 models (no training), in all three evaluation modes.
- Stage B: training scenario {normal only, all four scenarios in rotation} × episodes {8,000, 32,000}.
- Stage C (reported, not selectable): Q-Learning at γ = 0.90 against 0.97 under the Stage B settings, to show the effect of the discount.
- Stage D: on the better training scenario from Stage B per algorithm, α ∈ {0.005, 0.01, 0.02} × episodes {8,000, 32,000} × starting ε ∈ {0.5, 1.0}.

Every trained variant is evaluated in all three evaluation modes. Every variant tried is reported in `outputs/study2/validation/selection_table.csv`.

**Perfect-foresight reference.** A beam search (width 50) that knows each seed's future weather, inflow and demand is run on the same validation seeds. It is a ceiling indicator, not a policy.

## Selection rule (fixed now)

For each algorithm, among all trained variants × evaluation modes from Stages B and D (γ = 0.97):

1. **Score:** mean over the 200 validation seeds of the paired difference D in drought between the variant (mean over its 5 runs) and the best drought baseline on validation, i.e. the baseline with the highest mean drought return.
2. **Safety gate:** exclude a variant whose mean avoidable essential shortfall in drought exceeds that baseline's by more than δ = 10 units per episode.
3. **Choice:** the highest score. If another variant is within one standard error of the best, choose the simpler one (fewer changes from Study 1: count one change each for mixed training, a different number of episodes, α ≠ 0.01, ε start ≠ 0.5, and masking).

## Confirmatory test (once)

1. Train 10 models per algorithm with the selected settings (training seeds 21–30), save them, record their hashes in `outputs/study2/frozen_models.json`, and only then use the test seeds.
2. Evaluate the 20 models, the six baselines and the essential-only counterfactual greedily on 60000–60199 in all four scenarios, **once**.
3. Statistics as in Study 1: unit of analysis is an algorithm's mean over its models on a seed; D = mean paired difference over the 200 seeds.

**Primary family:** drought, 2 algorithms × 6 baselines = 12 comparisons, Bonferroni z = 2.865. The other scenarios are reported in full as secondary results.

## Success criteria (all must hold for an algorithm to count as effective in drought)

| # | Criterion |
|---|---|
| E1 | D > 0 against all six baselines in drought, every Bonferroni lower bound > 0 |
| E2 | Mean avoidable essential shortfall at most δ = 10 units per episode above the best drought baseline's |
| E3 | At least 8 of the 10 models individually have a mean D > 0 against the best drought baseline |
| E4 | D against the best drought baseline is at least 10% of the gap between the perfect-foresight reference and that baseline on validation seeds (the threshold is computed and recorded before the test) |
| E5 | Measured once on fresh test seeds 60000–60199 with frozen models |

## If Study 2 fails

The report states this in the abstract and the conclusion: the improved agents still did not beat the best rule in drought, and the headroom check and diagnostics are given as evidence of why.
