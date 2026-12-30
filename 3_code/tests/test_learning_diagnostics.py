"""Phase 4A: seed sub-ranges, checkpoint neutrality, paired baselines, coverage analysis (SPEC §12)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from smartwater.agents import SarsaAgent
from smartwater.baselines import make_baselines
from smartwater.config import ConfigError, build_config
from smartwater.evaluate import evaluate_policies
from smartwater.learning_diagnostics import (
    REQUIRED_BASELINES,
    add_paired_training_baseline,
    build_reference_set,
    day_phase,
    effective_deviation,
    evaluate_greedy,
    frozen_copy,
    paired,
    run_phase4a,
    zero_init_analysis,
)
from smartwater.state_encoding import FEATURE_NAMES, encode_features, n_states
from smartwater.train import train_agent

from .conftest import CONFIG_PATH


def _raw():
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    scenarios = json.loads((CONFIG_PATH.parent / "scenarios.json").read_text(encoding="utf-8"))
    return raw, scenarios


# --------------------------------------------------------------------------- seeds


def test_development_subranges(cfg):
    s = cfg.seeds
    assert s.development_seeds("periodic_evaluation") == list(range(50100, 50200))
    assert s.development_seeds("evaluation") == list(range(50000, 50100))
    assert not set(s.development_seeds("periodic_evaluation")) & set(s.development_seeds("evaluation"))
    for seed in (50100, 50199, 50000, 50099):
        assert s.classify(seed) == "development"  # hence not calibration, validation, test or unit tests
    training_episode_seeds = {s.training_episode_seed(t, i) for t in s.training for i in (0, 7999)}
    assert not training_episode_seeds & set(s.development_seeds("periodic_evaluation"))
    with pytest.raises(ConfigError):
        s.development_seeds("no_such_range")


@pytest.mark.parametrize("subranges", [
    {"evaluation": [50000, 50099], "periodic_evaluation": [50050, 50199]},  # overlap
    {"periodic_evaluation": [49950, 50050]},  # leaves the development range (calibration side)
    {"periodic_evaluation": [30100, 30150]},  # inside the test range
    {"periodic_evaluation": [50200, 50100]},  # empty
])
def test_invalid_development_subranges_rejected(subranges):
    raw, scenarios = _raw()
    raw["seeds"]["development_subranges"] = subranges
    with pytest.raises(ConfigError):
        build_config(raw, scenarios)


# --------------------------------------------------------------------------- checkpoints


@pytest.mark.parametrize("algorithm,episodes,every,expected", [
    ("sarsa", 30, 10, [0, 10, 20, 30]),
    ("qlearning", 25, 10, [0, 10, 20, 25]),
])
def test_checkpoints_do_not_change_training(cfg, algorithm, episodes, every, expected):
    plain = train_agent(cfg, algorithm, episodes, 11)
    refset = build_reference_set(cfg, ["normal", "heatwave"], [90300, 90301])
    calls = []

    def on_checkpoint(k, agent):
        calls.append(k)
        evaluate_greedy(cfg, frozen_copy(agent), f"{algorithm}@{k}", refset)  # what Phase 4A does

    hooked = train_agent(cfg, algorithm, episodes, 11, checkpoint_every=every, on_checkpoint=on_checkpoint)
    assert calls == expected
    assert np.array_equal(plain.agent.q, hooked.agent.q)
    assert np.array_equal(plain.agent.sa_visits, hooked.agent.sa_visits)
    assert plain.curve == hooked.curve
    assert plain.agent.rng.bit_generator.state == hooked.agent.rng.bit_generator.state


def test_frozen_copy_is_independent(cfg):
    run = train_agent(cfg, "sarsa", 10, 11)
    snap = frozen_copy(run.agent)
    assert isinstance(snap, SarsaAgent) and np.array_equal(snap.q, run.agent.q)
    snap.q[:] = 99.0
    snap.state_visits[:] = 0
    assert not np.array_equal(snap.q, run.agent.q) and run.agent.state_visits.sum() == 10 * 30


# --------------------------------------------------------------------------- paired baseline


def test_paired_training_baseline_matches_independent_evaluation(cfg):
    run = train_agent(cfg, "qlearning", 6, 11)
    q_before = run.agent.q.copy()
    add_paired_training_baseline(cfg, run.curve)
    assert np.array_equal(run.agent.q, q_before)  # computing the reference touches nothing in the agent
    seeds = [r["env_seed"] for r in run.curve]
    res = evaluate_policies(cfg, {"balanced_full": make_baselines(cfg)["balanced_full"]}, "normal", seeds,
                            include_essential_only=False)
    by_seed = {s["seed"]: s for s in res.summaries}
    for r in run.curve:
        ref = by_seed[r["env_seed"]]
        assert r["balanced_full_discounted_return_ref"] == pytest.approx(ref["discounted_return_ref"])
        assert r["balanced_full_undiscounted_return"] == pytest.approx(ref["undiscounted_return"])
        assert r["normalized_discounted_return_ref"] == pytest.approx(r["discounted_return_ref"] - ref["discounted_return_ref"])


def test_paired_statistics():
    p = paired([1.0, -1.0, 0.0, 2.0])
    assert p["mean"] == pytest.approx(0.5) and p["n"] == 4
    assert p["share_positive"] == 0.5 and p["share_negative"] == 0.25
    assert p["se"] == pytest.approx(np.std([1, -1, 0, 2], ddof=1) / 2)


# --------------------------------------------------------------------------- metrics and coverage


def test_shortage_metrics(cfg):
    res = evaluate_policies(cfg, make_baselines(cfg), "urban_demand_spike", [90400, 90401])
    for s in res.summaries:
        assert s["optional_urban_shortfall_volume"] >= -1e-9 and s["farm_irrigation_shortfall_volume"] >= -1e-9
        assert s["farm_irrigation_shortfall_volume"] == pytest.approx(s["farm_demand_total"] - s["irrigation_total"])
        assert s["optional_urban_shortfall_volume"] == pytest.approx(s["optional_demand_total"] * (1 - s["optional_served_frac"]))


def test_day_phase(cfg):
    assert [day_phase(cfg, d) for d in (0, 9, 10, 19, 20, 26, 27, 29)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_zero_init_analysis_hand_built(cfg):
    agent = SarsaAgent(n_states(cfg), cfg.n_actions, 0.1, 0.97, seed=1)
    phase = FEATURE_NAMES.index("day_phase")

    def state(p):  # first state of day phase p
        f = [0] * len(FEATURE_NAMES)
        f[phase] = p
        return encode_features(cfg, f)

    s0, s1, s2 = state(0), state(1), state(3)
    agent.state_visits[[s0, s1, s2]] = [5, 15, 2]
    agent.sa_visits[s0, 0] = 5
    agent.q[s0, 0] = -1.0  # only tried action is negative -> an untried action (Q = 0) wins the argmax
    agent.sa_visits[s1, :] = 1
    agent.q[s1, :] = -0.5  # every action tried -> no optimism possible
    agent.sa_visits[s2, 3] = 2
    agent.q[s2, 3] = 1.5  # tried action beats the untried zeros
    rows = {r["day_phase"]: r for r in zero_init_analysis(cfg, "sarsa", agent)}
    assert rows["all"]["visited_states"] == 3
    assert rows["all"]["share_visited_states_greedy_is_untried"] == pytest.approx(1 / 3)
    assert rows["all"]["share_visited_states_all_actions_tried"] == pytest.approx(1 / 3)
    assert rows["all"]["share_visited_states_best_tried_q_positive"] == pytest.approx(1 / 3)
    assert rows["all"]["share_training_visits_in_greedy_untried_states"] == pytest.approx(5 / 22)
    assert rows["0-9"]["share_visited_states_greedy_is_untried"] == 1.0
    assert rows["27-29"]["share_visited_states_greedy_is_untried"] == 0.0


def test_effective_deviation(cfg):
    agent = SarsaAgent(n_states(cfg), cfg.n_actions, 0.1, 0.97, seed=1)
    agent.q[:, 10] = 1.0  # greedy = balanced_full's action everywhere -> never deviates
    rows = effective_deviation(cfg, "sarsa", agent, ["normal", "drought"], [90700, 90701], reference_action=10)
    assert [r["deviation_rate"] for r in rows] == [0.0, 0.0] and rows[0]["days"] == 60
    agent.q[:, 10] = 0.0
    agent.q[:, 0] = 1.0  # f = 0.35, balanced: withholds water whenever 35 % of the remainder is not enough
    rows = effective_deviation(cfg, "sarsa", agent, ["drought"], [90700, 90701], reference_action=10)
    assert 0 < rows[0]["deviation_rate"] <= 1
    assert rows[0]["share_deviation_days_withholding"] == 1.0
    assert rows[0]["water_withheld_vs_reference_mean_on_deviation_days"] > 0


# --------------------------------------------------------------------------- end to end


def test_run_phase4a_small_end_to_end(cfg, tmp_path):
    kwargs = dict(episodes=20, training_seed=11, checkpoint_every=10, periodic_seeds=[90500, 90501],
                  final_seeds=[90600, 90601], log=lambda _: None)
    result = run_phase4a(cfg, out=tmp_path, **kwargs)
    assert len(result["periodic"]) == 2 * 3 * 4  # algorithms x checkpoints (0, 10, 20) x scenarios
    assert {r["episodes_trained"] for r in result["periodic"]} == {0, 10, 20}
    comparators = {r["comparator"] for r in result["paired_comparisons"]}
    assert set(REQUIRED_BASELINES) <= comparators
    assert len(result["drought_safety_checks"]) == 4  # 2 agents x (balanced_full, balanced_conservative)
    assert {r["scenario"] for r in result["coverage"]} == {"normal", "drought", "heatwave", "urban_demand_spike"}
    for name in ("periodic_eval.csv", "paired_comparisons.csv", "coverage.csv", "zero_init.csv", "effective_deviation.csv",
                 "drought_safety_checks.csv", "run_metadata.json", "final_eval/daily.csv.gz",
                 "figures/training_curves.png", "figures/greedy_curves_normal.png", "figures/coverage.png",
                 "figures/greedy_vs_balanced_full_by_scenario.png", "figures/final_paired_comparisons.png"):
        assert (tmp_path / name).exists(), name
    assert len(list((tmp_path / "checkpoints").glob("*.npz"))) == 6
    meta = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["config"]["config_label"] == "calibrated-K700"
    assert meta["hyperparameters"]["alpha"] == 0.10 and meta["hyperparameters"]["q_init"] == 0.0
    # Deterministic: a second run gives identical numbers (NaN compares equal to NaN here).
    again = run_phase4a(cfg, out=None, **kwargs)
    for key in ("periodic", "final_episodes", "paired_comparisons", "coverage", "zero_init", "effective_deviation",
                "drought_safety_checks"):
        assert _same(again[key], result[key]), key


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b
