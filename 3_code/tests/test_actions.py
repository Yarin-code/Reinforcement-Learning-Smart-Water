"""Action decoding and weighted water-filling (SPEC §5)."""

from __future__ import annotations

import itertools

import pytest

from smartwater.actions import action_parameters, decode_action, encode_action, weighted_water_filling
from smartwater.environment import simulate_day

from .conftest import make_obs


def test_action_decoding_15(cfg):
    assert cfg.n_actions == 15
    seen = set()
    for action_id in range(15):
        r, p = decode_action(cfg, action_id)
        assert action_id == 5 * r + p == encode_action(cfg, r, p)
        fraction, profile = action_parameters(cfg, action_id)
        assert fraction == cfg.release_fractions[r]
        assert profile is cfg.profiles[p]
        seen.add((fraction, profile.name))
    assert len(seen) == 15  # every ID maps to a different (fraction, profile) pair
    # Spec-mandated baseline IDs.
    assert action_parameters(cfg, 10)[0] == 1.00 and action_parameters(cfg, 10)[1].name == "balanced"
    assert action_parameters(cfg, 5)[0] == 0.65 and action_parameters(cfg, 5)[1].name == "balanced"
    assert action_parameters(cfg, 11)[0] == 1.00 and action_parameters(cfg, 11)[1].name == "urban_priority"
    for bad in (-1, 15, 2.5, True):
        with pytest.raises(ValueError):
            decode_action(cfg, bad)


def test_actions_distinguishable_in_shortage_state(cfg):
    """In a constructed shortage state all 15 actions give different allocations."""
    obs = make_obs(available=420.0, optional_demand=(60.0, 60.0), farm_demand=(100.0, 120.0))
    # remaining after essential = 200 < discretionary demand 340, so every fraction binds.
    outcomes = set()
    for action_id in range(15):
        fraction, profile = action_parameters(cfg, action_id)
        res = simulate_day(cfg, obs, fraction, profile.weights)
        outcomes.add(tuple(round(x, 6) for x in res.optional_alloc + res.irrigation))
    assert len(outcomes) == 15


def test_actions_may_coincide_in_surplus_state(cfg):
    """With ample water, full-release actions are equivalent (allowed by SPEC §5)."""
    obs = make_obs(available=1200.0)
    outcomes = {
        tuple(round(x, 6) for x in simulate_day(cfg, obs, 1.0, p.weights).optional_alloc
              + simulate_day(cfg, obs, 1.0, p.weights).irrigation)
        for p in cfg.profiles
    }
    assert len(outcomes) == 1


def test_weighted_allocation_caps():
    demands = (60.0, 60.0, 10.0, 200.0)
    weights = (4.0, 4.0, 1.0, 1.0)
    alloc = weighted_water_filling(demands, weights, 200.0)
    assert sum(alloc) == pytest.approx(200.0)
    assert all(0.0 <= a <= d + 1e-12 for a, d in zip(alloc, demands))
    # Budget above total demand: everyone is satisfied, surplus stays unallocated.
    full = weighted_water_filling(demands, weights, 1000.0)
    assert full == pytest.approx(demands)
    # Zero budget and zero demand.
    assert weighted_water_filling(demands, weights, 0.0) == (0.0, 0.0, 0.0, 0.0)
    assert weighted_water_filling((0.0, 0.0, 0.0, 0.0), weights, 50.0) == (0.0, 0.0, 0.0, 0.0)


def test_weighted_allocation_proportional_and_redistributes():
    # Balanced weights: everybody receives the same fraction of demand.
    alloc = weighted_water_filling((100.0, 50.0, 30.0, 20.0), (1, 1, 1, 1), 100.0)
    assert [a / d for a, d in zip(alloc, (100.0, 50.0, 30.0, 20.0))] == pytest.approx([0.5] * 4)
    # A heavily weighted small demand saturates; its excess is redistributed.
    alloc = weighted_water_filling((10.0, 100.0), (100.0, 1.0), 50.0)
    assert alloc[0] == pytest.approx(10.0)
    assert alloc[1] == pytest.approx(40.0)


def test_weighted_allocation_randomised_properties():
    import numpy as np

    rng = np.random.default_rng(90001)
    for _ in range(2000):
        demands = tuple(float(x) for x in rng.integers(0, 300, size=4))
        weights = tuple(float(x) for x in rng.integers(1, 6, size=4))
        budget = float(rng.uniform(0, 1000))
        alloc = weighted_water_filling(demands, weights, budget)
        assert all(-1e-12 <= a <= d + 1e-12 for a, d in zip(alloc, demands))
        assert sum(alloc) == pytest.approx(min(budget, sum(demands)), abs=1e-6)


def test_every_action_never_overallocates(cfg):
    for available, farms in itertools.product((150.0, 220.0, 400.0, 800.0, 1200.0), ((0.0, 0.0), (250.0, 250.0))):
        obs = make_obs(available=available, farm_demand=farms)
        for action_id in range(15):
            fraction, profile = action_parameters(cfg, action_id)
            res = simulate_day(cfg, obs, fraction, profile.weights)
            assert res.total_allocated <= available + 1e-9
            assert all(a <= d + 1e-9 for a, d in zip(res.optional_alloc, obs.optional_demand))
            assert all(a <= d + 1e-9 for a, d in zip(res.irrigation, obs.farm_demand))
