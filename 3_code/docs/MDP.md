# SmartWater — MDP at a glance

A short formal summary for the report. **`docs/SPEC.md` is authoritative**; section numbers below refer to it.

## Tuple

The underlying problem is a finite-horizon MDP (S, A, P, R, γ, T) with T = 30 daily decisions.

- **True state** X_t (§3, §6.1): day, storage before inflow, today's inflow and spill, available water, soil (A, B), health (A, B), weather, town total/essential/optional demands, farm demands. Together with the weather Markov chain this determines the distribution of X_{t+1} given the action.
- **Agent state** s_t = φ(X_t) (§6.2): eight binned features, 2,592 states. φ discards information, so s_t is an approximation of a Markov state (Lecture 1: agent state vs. environment state; Lecture 7: aliasing).
- **Actions** A = {0, …, 14} (§5): release fraction f ∈ {0.35, 0.65, 1.00} × five priority profiles.
- **Transition** P (§3.4, §4, §6.3): essential rule → discretionary water-filling → storage update → crop update → next day's exogenous weather/inflow/noise (sampled independently of the action).
- **Reward** R (§6.4): penalties for essential shortfall, optional urban shortfall, crop stress, discretionary release and spill; terminal bonus for crop health and stored water on day 29.
- **Discount** γ = 0.97 by default (tuned over {0.90, 0.97, 0.99} in Phase 4B).
- **Objective**: maximise E[Σ_t γ^t r_t]. The primary evaluation metric is the discounted return with a **fixed reference γ_ref = 0.97** for every policy (SPEC §10.1); the undiscounted 30-day return is always reported alongside.
- **Calibrated constant**: K = 700 water units per +1.0 soil moisture (SPEC §3.2; `docs/CALIBRATION.md`).

## Why the problem is sequential

Water not released today is stored for tomorrow (minus spill when the reservoir is full), and irrigation today changes tomorrow's soil moisture and future crop health. A policy that is best for one day can therefore differ from the best 30-day policy. **Phase 1.5 measures how strong this coupling actually is in the configured environment.**

## Hard constraint

Essential household water is not part of the agent's choice: it is allocated first by rule (§4), and the rule rations proportionally when water is physically insufficient. The agent only controls water left after essential needs. Whether a shortfall could have been avoided by earlier restraint is measured by the counterfactual essential-only replay (§8.3).

## One day (§4)

```
storage_before_inflow ──+ inflow──► available (spill above capacity)
        │
        ▼
 essential allocation (hard rule; proportional rationing if available < essential)
        │
        ▼
 discretionary budget = min(f · remaining, discretionary demand) ─► weighted water-filling
        │
        ▼
 storage_after = available − allocations ; soil / stress / health update ; reward
        │
        ▼
 next day: weather ~ P(·|weather), inflow, town noise  (pre-generated per seed)
```
