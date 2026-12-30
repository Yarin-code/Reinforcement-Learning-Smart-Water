"""Study 2 set-up (docs/STUDY2_PROTOCOL.md): configuration, seed guards and evaluation modes."""
from __future__ import annotations

import json

import numpy as np
import pytest

from smartwater.agents import GreedyAgentPolicy, make_agent
from smartwater.baselines import HeuristicRulePolicy
from smartwater.cli import guard_seeds
from smartwater.config import load_config
from smartwater.environment import WaterEnv
from smartwater.state_encoding import encode_state, n_states
from smartwater.train import config_hash

from .conftest import ROOT

STUDY2 = ROOT / "configs" / "study2.json"


@pytest.fixture(scope="module")
def cfg2():
    return load_config(STUDY2)


def test_study2_config_differs_from_default_only_in_seeds():
    d = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    s = json.loads(STUDY2.read_text(encoding="utf-8"))
    assert {k: v for k, v in d.items() if k != "seeds"} == {k: v for k, v in s.items() if k not in ("seeds", "study")}
    assert d["seeds"]["training"] == [11, 12, 13, 14, 15]
    assert s["seeds"]["training"] == list(range(11, 31))
    assert {k: v for k, v in d["seeds"].items() if k != "training"} == \
        {k: v for k, v in s["seeds"].items() if k not in ("training", "validation_2", "test_2")}


def test_study1_configuration_hash_is_unchanged(cfg):
    assert config_hash(cfg) == "b5d69a7a56654f39"
    assert cfg.seeds.validation_2 is None and cfg.seeds.test_2 is None


def test_study2_ranges_are_fresh_and_disjoint(cfg, cfg2):
    assert cfg2.seeds.validation_2 == (21000, 21199) and cfg2.seeds.test_2 == (60000, 60199)
    for name, (lo, hi) in cfg.seeds.ranges().items():
        for new in (cfg2.seeds.validation_2, cfg2.seeds.test_2):
            assert hi < new[0] or new[1] < lo, name
    assert cfg2.seeds.classify(21000) == "validation_2" and cfg2.seeds.classify(60199) == "test_2"


def test_study2_test_seeds_are_guarded(cfg, cfg2):
    with pytest.raises(SystemExit):
        guard_seeds(cfg, [60000], allow_test=True)  # unknown to Study 1's config: always refused
    with pytest.raises(SystemExit):
        guard_seeds(cfg2, [60000], allow_test=True)  # Study 1's flag does not open Study 2's range
    with pytest.raises(SystemExit):
        guard_seeds(cfg2, [30000], allow_test=False, allow_study2_test=True)  # and vice versa
    guard_seeds(cfg2, [60000, 60199], allow_test=False, allow_study2_test=True)
    guard_seeds(cfg2, [21000], allow_test=False)


def _partly_trained_agent(cfg):
    """A Q-table where state 0 has two tried actions with negative values and the rest untried (Q = 0)."""
    agent = make_agent("qlearning", n_states(cfg), cfg.n_actions, 0.1, 0.97, 1)
    agent.q[:, :] = 0.0
    agent.state_visits[0] = 5
    agent.sa_visits[0, 3] = 3
    agent.sa_visits[0, 7] = 2
    agent.q[0, 3] = -2.0
    agent.q[0, 7] = -1.0
    return agent


def test_default_mode_keeps_study1_behaviour_and_picks_untried_actions(cfg):
    agent = _partly_trained_agent(cfg)
    pol = GreedyAgentPolicy(cfg, agent, "x")
    pol.reset(1)
    picks = {agent.greedy_action(0, rng=pol.rng) for _ in range(50)}
    assert 3 not in picks and 7 not in picks  # the optimistic Q = 0 of untried actions wins


def test_mask_mode_only_picks_tried_actions(cfg, env):
    agent = _partly_trained_agent(cfg)
    env.reset(90000, "normal")
    obs = env.observe_full()
    state = encode_state(cfg, obs)
    agent.state_visits[state] = 4
    agent.sa_visits[state, 5] = 4
    agent.q[state, 5] = -3.0
    pol = GreedyAgentPolicy(cfg, agent, "x", untried="mask")
    pol.reset(90000)
    assert pol.act(obs) == 5
    assert pol.decision_info()["action_tried_in_training"] == 1


def test_heuristic_fallback_in_unseen_states(cfg):
    agent = make_agent("sarsa", n_states(cfg), cfg.n_actions, 0.1, 0.97, 1)
    env = WaterEnv(cfg)
    rule = HeuristicRulePolicy(cfg)
    for scenario in ("normal", "drought", "heatwave"):
        obs = env.reset(90001, scenario)
        pol = GreedyAgentPolicy(cfg, agent, "x", untried="mask", unseen="heuristic")
        pol.reset(90001)
        while True:
            a = pol.act(obs)
            assert a == rule.act(obs) and pol.decision_info()["fallback_used"] == 1
            obs, _, done, _ = env.step(a)
            if done:
                break


def test_unknown_mode_is_rejected(cfg):
    agent = make_agent("sarsa", n_states(cfg), cfg.n_actions, 0.1, 0.97, 1)
    with pytest.raises(ValueError):
        GreedyAgentPolicy(cfg, agent, "x", untried="never")


# --- Study 2 analysis helpers (smartwater/study2.py)
from smartwater import study2 as s2  # noqa: E402


def test_config_of_strips_the_training_seed_and_keeps_the_mode():
    assert s2.config_of("sarsa_a0.01_g0.97_e32000_eps0.5_normal_s21") == ("sarsa_a0.01_g0.97_e32000_eps0.5_normal", 21)
    assert s2.config_of("qlearning_a0.01_g0.9_s14_e8000_normal|mask_random") == \
        ("qlearning_a0.01_g0.9_e8000_normal|mask_random", 14)
    assert s2.config_of("heuristic_rule") == ("heuristic_rule", None)


def test_changes_from_study1_counts_each_change_once():
    assert s2.changes_from_study1("sarsa_a0.01_g0.97_e8000_eps0.5_normal") == 0
    assert s2.changes_from_study1("qlearning_a0.005_g0.97_e32000_eps1_mixed|mask_heuristic") == 5


def test_paired_differences_and_selection_rule():
    p = s2.paired({1: 1.0, 2: 3.0}, {1: 0.0, 2: 1.0})
    assert p["n"] == 2 and p["D"] == pytest.approx(1.5) and p["SE"] == pytest.approx(0.5)
    rows = [
        {"config": "sarsa_a", "algorithm": "sarsa", "drought_gate_pass": True, "drought_D_vs_best": 0.30,
         "drought_SE": 0.10, "changes_from_study1": 3},
        {"config": "sarsa_b", "algorithm": "sarsa", "drought_gate_pass": True, "drought_D_vs_best": 0.25,
         "drought_SE": 0.10, "changes_from_study1": 1},  # within one SE and simpler: chosen
        {"config": "sarsa_c", "algorithm": "sarsa", "drought_gate_pass": False, "drought_D_vs_best": 0.90,
         "drought_SE": 0.10, "changes_from_study1": 0},  # fails the safety gate
    ]
    assert s2.select(rows)["sarsa"]["config"] == "sarsa_b"
