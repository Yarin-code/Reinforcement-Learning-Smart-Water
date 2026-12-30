"""Determinism, seed separation and the Phase 1 invariant gate (SPEC §12)."""

from __future__ import annotations

import numpy as np
import pytest

from smartwater.config import ConfigError, build_config, load_config
from smartwater.environment import WaterEnv, check_invariants, simulate_day
from smartwater.actions import action_parameters

from .conftest import CONFIG_PATH, SCENARIOS, SEED


def _trajectory(cfg, seed, scenario, actions):
    env = WaterEnv(cfg)
    env.reset(seed, scenario)
    rows = []
    for a in actions:
        _, _, done, info = env.step(a)
        rows.append(info)
        if done:
            break
    return rows


def test_seed_reproducibility(cfg):
    actions = list(np.random.default_rng(1).integers(0, 15, size=30))
    for scenario in SCENARIOS:
        assert _trajectory(cfg, SEED, scenario, actions) == _trajectory(cfg, SEED, scenario, actions)
    # Different seeds give different exogenous conditions.
    a = _trajectory(cfg, SEED, "normal", actions)
    b = _trajectory(cfg, SEED + 1, "normal", actions)
    assert [r["inflow"] for r in a] != [r["inflow"] for r in b]


def test_reset_restores_initial_conditions(cfg):
    env = WaterEnv(cfg)
    first = env.reset(SEED, "normal")
    for _ in range(10):
        env.step(14)
    assert env.reset(SEED, "normal") == first


def test_seed_ranges_disjoint(cfg):
    s = cfg.seeds
    assert s.classify(20000) == "validation" and s.classify(30199) == "test"
    assert s.classify(40000) == "calibration" and s.classify(90000) == "unit_tests"
    assert s.classify(50000) == "development"
    assert s.classify(11) is None
    # Training-episode seeds sit far above every evaluation range.
    assert s.training_episode_seed(11, 0) == 11_000_000 and s.training_episode_seed(15, 7999) == 15_007_999
    assert all(s.classify(s.training_episode_seed(t, i)) is None for t in s.training for i in (0, 7999))
    import json

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    scenarios = json.loads((CONFIG_PATH.parent / "scenarios.json").read_text(encoding="utf-8"))
    raw["seeds"]["calibration"] = [30100, 30500]  # overlaps test
    with pytest.raises(ConfigError):
        build_config(raw, scenarios)


def test_config_override_recorded(cfg):
    over = load_config(CONFIG_PATH, ["farms.irrigation_to_moisture=400"])
    assert over.irrigation_to_moisture == 400 and cfg.irrigation_to_moisture == 700
    assert over.overrides == ("farms.irrigation_to_moisture=400",)
    with pytest.raises(ConfigError):
        load_config(CONFIG_PATH, ["farms.no_such_key=1"])


def test_random_episodes_invariants_gate(cfg):
    """Phase 1 gate: 1,000 random 30-day episodes (250 per scenario), no invariant failure.

    The environment checks every invariant internally on each step (``check=True``);
    this test re-checks the cross-day balance independently.
    """
    rng = np.random.default_rng(SEED)
    env = WaterEnv(cfg, check=True)
    episodes = 0
    emergencies = 0
    for scenario in SCENARIOS:
        for k in range(250):
            env.reset(SEED + k, scenario)
            storage = cfg.initial_storage
            done = False
            while not done:
                _, reward, done, info = env.step(int(rng.integers(15)))
                assert np.isfinite(reward)
                assert abs(info["storage_before_inflow"] - storage) < 1e-6
                storage = info["storage_after"]
                emergencies += info["emergency_shortfall"]
            episodes += 1
    assert episodes == 1000
    assert emergencies > 0  # the stress scenarios do exercise the rationing rule


def test_simulate_day_is_pure(cfg):
    env = WaterEnv(cfg)
    obs = env.reset(SEED, "normal")
    before = (env.observe_full(), env.exogenous, env._storage, env._soil, env._health, env._day)
    for a in range(15):
        f, p = action_parameters(cfg, a)
        res = simulate_day(cfg, obs, f, p.weights)
        check_invariants(cfg, obs, res)
    after = (env.observe_full(), env.exogenous, env._storage, env._soil, env._health, env._day)
    assert before == after
