"""Baselines, counterfactual replay and metric recomputation (SPEC §8, §10)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from smartwater.actions import action_parameters
from smartwater.baselines import (
    BASELINE_NAMES,
    HeuristicRulePolicy,
    MyopicGreedyPolicy,
    RandomPolicy,
    make_baselines,
    make_constant_policies,
)
from smartwater.config import HOT, NORMAL
from smartwater.environment import WaterEnv, simulate_day
from smartwater.evaluate import (
    ESSENTIAL_ONLY,
    evaluate_policies,
    read_trace_csv,
    run_episode,
    run_essential_only,
    write_csv,
)
from smartwater.metrics import summarize_episode

from .conftest import SCENARIOS, SEED, make_obs


def test_baseline_set_and_action_ids(cfg):
    baselines = make_baselines(cfg)
    assert tuple(baselines) == BASELINE_NAMES
    assert baselines["balanced_full"].action_id == 10
    assert baselines["balanced_conservative"].action_id == 5
    assert baselines["urban_full"].action_id == 11
    assert baselines["myopic_greedy"].uses_model
    assert len(make_constant_policies(cfg)) == 15


def test_heuristic_rule(cfg):
    policy = HeuristicRulePolicy(cfg)
    assert policy.act(make_obs(weather=HOT, available=349.0, soil=(0.5, 0.5))) == 5  # 65 % balanced
    assert policy.act(make_obs(weather=HOT, available=350.0, soil=(0.5, 0.5))) == 10  # 100 % balanced
    assert policy.act(make_obs(weather=NORMAL, available=200.0, soil=(0.5, 0.5))) == 10
    assert policy.act(make_obs(weather=NORMAL, available=800.0, soil=(0.39, 0.5))) == 12  # 100 % agriculture
    assert policy.act(make_obs(weather=HOT, available=300.0, soil=(0.5, 0.2))) == 7  # 65 % agriculture


def test_myopic_greedy_picks_best_immediate_reward(cfg):
    policy = MyopicGreedyPolicy(cfg)
    policy.reset(SEED)
    obs = make_obs(available=420.0, farm_demand=(100.0, 120.0), soil=(0.2, 0.2))
    rewards = policy.immediate_rewards(obs)
    action = policy.act(obs)
    assert rewards[action] == pytest.approx(max(rewards))
    f, p = action_parameters(cfg, action)
    assert simulate_day(cfg, obs, f, p.weights).reward.total == pytest.approx(max(rewards))


def test_myopic_greedy_does_not_touch_environment(cfg):
    """The one-step model leaves the environment, its exogenous data and its future untouched."""
    env_a, env_b = WaterEnv(cfg), WaterEnv(cfg)
    obs = env_a.reset(SEED, "normal")
    env_b.reset(SEED, "normal")
    policy = MyopicGreedyPolicy(cfg)
    policy.reset(SEED)
    exo_before = env_a.exogenous
    state_before = (env_a._storage, env_a._soil, env_a._health, env_a._day, env_a.observe_full())
    for _ in range(5):
        policy.act(obs)  # repeated queries of the model
    assert env_a.exogenous is exo_before
    assert (env_a._storage, env_a._soil, env_a._health, env_a._day, env_a.observe_full()) == state_before
    # Following the same actions afterwards gives exactly the same trajectory as an untouched env.
    for a in (3, 10, 14, 0):
        assert env_a.step(a)[3] == env_b.step(a)[3]


def test_policies_reproducible_and_order_independent(cfg):
    env = WaterEnv(cfg)
    for name in ("random_policy", "myopic_greedy"):
        policy = make_baselines(cfg)[name]
        first = run_episode(env, policy, SEED + 5, "drought")
        run_episode(env, policy, SEED + 6, "drought")  # another episode in between
        again = run_episode(env, policy, SEED + 5, "drought")
        assert first == again


def test_random_policy_uniform(cfg):
    policy = RandomPolicy(cfg)
    policy.reset(SEED)
    counts = np.bincount([policy.act(make_obs()) for _ in range(15000)], minlength=15)
    assert counts.min() > 850 and counts.max() < 1150


def test_essential_only_is_lower_bound(cfg):
    """Essential-only storage is never lower, so its essential shortfall is a lower bound (SPEC §8.3)."""
    env = WaterEnv(cfg)
    baselines = make_baselines(cfg)
    hits = 0
    for scenario in ("drought", "heatwave"):
        for seed in range(SEED, SEED + 15):
            cf = run_essential_only(env, seed, scenario)
            for policy in baselines.values():
                rows = run_episode(env, policy, seed, scenario)
                for r, c in zip(rows, cf):
                    assert c["storage_before_inflow"] >= r["storage_before_inflow"] - 1e-9
                    assert c["essential_unmet"] <= r["essential_unmet"] + 1e-9
                    hits += r["essential_unmet"] > 1e-6
    assert hits > 0  # the property was exercised on real shortfalls


def test_counterfactual_uses_identical_exogenous_conditions(cfg):
    res = evaluate_policies(cfg, make_baselines(cfg), "normal", [SEED, SEED + 1])
    by = {}
    for r in res.traces:
        by.setdefault((r["seed"], r["day"]), set()).add((r["weather"], r["inflow"], r["town_demand_A"], r["town_demand_B"]))
    assert all(len(v) == 1 for v in by.values())  # all 7 runs agree day by day
    assert {s["policy"] for s in res.summaries} == set(BASELINE_NAMES) | {ESSENTIAL_ONLY}
    for s in res.summaries:
        assert s["avoidable_essential_shortfall_volume"] <= s["essential_shortfall_volume"] + 1e-9


def test_metrics_recomputed_from_raw_csv(cfg, tmp_path):
    res = evaluate_policies(cfg, make_baselines(cfg), "heatwave", [SEED, SEED + 1])
    path = tmp_path / "daily.csv.gz"
    write_csv(path, res.traces)
    loaded = read_trace_csv(path)
    episodes: dict[tuple, list] = {}
    for r in loaded:
        episodes.setdefault((r["policy"], int(r["seed"])), []).append(r)
    recomputed = {k: summarize_episode(v, cfg) for k, v in episodes.items()}
    for s in res.summaries:
        again = recomputed[(s["policy"], s["seed"])]
        for key, value in s.items():
            if key in ("policy", "scenario", "seed"):
                continue
            assert float(again[key]) == pytest.approx(float(value), rel=1e-9, abs=1e-9), key


def test_summary_values(cfg):
    env = WaterEnv(cfg)
    rows = run_episode(env, make_baselines(cfg)["balanced_full"], SEED, "normal")
    s = summarize_episode(rows, cfg)
    assert s["days"] == 30
    assert s["undiscounted_return"] == pytest.approx(sum(r["reward"] for r in rows))
    assert s["discounted_return_ref"] == pytest.approx(
        sum(cfg.reference_gamma**t * r["reward"] for t, r in enumerate(rows))
    )
    assert s["final_storage"] == rows[-1]["storage_after"]
    assert 0.0 <= s["optional_served_frac"] <= 1.0
