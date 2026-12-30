"""Simulator behaviour, physical rules and reward (SPEC §3–§6)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from smartwater.config import HOT, NORMAL, WEATHER_NAMES, load_config
from smartwater.environment import (
    InvariantViolation,
    WaterEnv,
    check_invariants,
    crop_update,
    farm_demand,
    generate_exogenous,
    simulate_day,
)
from smartwater.state_encoding import encode_state, n_states

from .conftest import CONFIG_PATH, SCENARIOS, SEED, make_obs


# --------------------------------------------------------------------------- reset / episode


def test_reset_observation(cfg, env):
    obs = env.reset(SEED, "normal")
    assert obs.day == 0 and not obs.terminal
    assert obs.weather == cfg.start_weather == NORMAL
    assert obs.storage_before_inflow == cfg.initial_storage
    lo, hi = cfg.inflow_range[NORMAL]
    assert lo <= obs.inflow <= hi
    assert obs.available == min(cfg.capacity, cfg.initial_storage + obs.inflow)
    assert obs.soil == cfg.initial_soil and obs.health == cfg.initial_health
    assert obs.essential_demand == (120.0, 100.0)
    assert 0 <= env.observe() < n_states(cfg)
    # Farm demand from the spec formula: ceil(K * (0.75 - soil - 0.02 + 0.10)).
    k = cfg.irrigation_to_moisture
    expected = tuple(float(math.ceil(round(k * (0.75 - s - 0.02 + 0.10), 9))) for s in (0.55, 0.40))
    assert obs.farm_demand == expected
    if k == 700:
        assert obs.farm_demand == (196.0, 301.0)


def test_30_step_episode(cfg, env):
    env.reset(SEED, "normal")
    days = []
    done = False
    while not done:
        obs, reward, done, info = env.step(10)
        days.append(info["day"])
        assert np.isfinite(reward)
    assert days == list(range(30))
    assert obs.terminal and obs.day == 30
    assert obs.inflow == 0.0 and obs.farm_demand == (0.0, 0.0)  # day 31 is never generated
    with pytest.raises(RuntimeError):
        env.step(10)


def test_terminal_bonus_only_on_last_day(cfg, env):
    env.reset(SEED, "normal")
    done = False
    while not done:
        obs, _, done, info = env.step(10)
        if done:
            expected = 4.0 * (info["health_after_A"] + info["health_after_B"]) / 2 + 0.5 * info["storage_after"] / 1200
            assert info["r_terminal"] == pytest.approx(expected)
            assert obs.storage_before_inflow == pytest.approx(info["storage_after"])
        else:
            assert info["r_terminal"] == 0.0


def test_step_rejects_invalid_action(env):
    env.reset(SEED, "normal")
    for bad in (-1, 15):
        with pytest.raises(ValueError):
            env.step(bad)


# --------------------------------------------------------------------------- exogenous process


def test_weather_rows_sum_to_one(cfg):
    for row in cfg.transition:
        assert sum(row) == pytest.approx(1.0)
        assert all(p >= 0 for p in row)


def test_bad_transition_rejected(tmp_path):
    import json

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["weather"]["transition"]["hot"] = [0.5, 0.5, 0.5]
    (tmp_path / "bad.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "scenarios.json").write_text((CONFIG_PATH.parent / "scenarios.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(tmp_path / "bad.json")


def test_realizations_within_bounds(cfg):
    for scenario in SCENARIOS:
        sc = cfg.scenario(scenario)
        for seed in range(SEED, SEED + 50):
            exo = generate_exogenous(cfg, sc, seed)
            assert len(exo.weather) == len(exo.inflow) == len(exo.town_noise) == 30
            for w, inflow, noise in zip(exo.weather, exo.inflow, exo.town_noise):
                lo, hi = cfg.inflow_range[w]
                assert max(0, lo + sc.inflow_offset) <= inflow <= hi + sc.inflow_offset or inflow == 0
                assert inflow >= 0
                assert all(-10 <= n <= 10 for n in noise)


def test_weather_chain_frequencies(cfg):
    """Empirical transition frequencies match the configured matrix."""
    sc = cfg.scenario("normal")
    counts = np.zeros((3, 3))
    for seed in range(SEED, SEED + 600):
        w = generate_exogenous(cfg, sc, seed).weather
        for a, b in zip(w[:-1], w[1:]):
            counts[a, b] += 1
    freq = counts / counts.sum(axis=1, keepdims=True)
    assert np.allclose(freq, np.array(cfg.transition), atol=0.02)


def test_scenarios_configurable(cfg):
    normal = generate_exogenous(cfg, cfg.scenario("normal"), SEED)
    drought = generate_exogenous(cfg, cfg.scenario("drought"), SEED)
    heat = generate_exogenous(cfg, cfg.scenario("heatwave"), SEED)
    spike = generate_exogenous(cfg, cfg.scenario("urban_demand_spike"), SEED)
    # Same draws in every scenario (aligned common random numbers).
    assert drought.weather == normal.weather == spike.weather
    assert drought.inflow == tuple(max(0.0, x - 120) for x in normal.inflow)
    assert spike.town_noise == normal.town_noise
    assert set(heat.weather) == {HOT}
    # Demand spike adds exactly 60 to each town's total demand.
    env = WaterEnv(cfg)
    a = env.reset(SEED, "normal")
    b = env.reset(SEED, "urban_demand_spike")
    assert b.town_demand[0] == a.town_demand[0] + 60 and b.town_demand[1] == a.town_demand[1] + 60
    # Unknown scenario names are rejected.
    with pytest.raises(ValueError):
        env.reset(SEED, "flood")


def test_exogenous_independent_of_policy(cfg):
    """Weather, inflow and town demand do not depend on the actions taken."""
    traces = []
    for action in (0, 10, 14):
        env = WaterEnv(cfg)
        env.reset(SEED, "normal")
        rows = []
        done = False
        while not done:
            _, _, done, info = env.step(action)
            rows.append((info["weather"], info["inflow"], info["town_demand_A"], info["town_demand_B"]))
        traces.append(rows)
    assert traces[0] == traces[1] == traces[2]


def test_observation_reveals_no_future(cfg, env):
    """Changing future exogenous values never changes today's observation."""
    obs0 = env.reset(SEED, "normal")
    exo = env.exogenous
    altered = dataclasses.replace(
        exo,
        weather=exo.weather[:1] + (HOT,) * 29,
        inflow=exo.inflow[:1] + (0.0,) * 29,
        town_noise=exo.town_noise[:1] + ((10, 10),) * 29,
    )
    env._exo = altered  # simulate a different future
    assert env._prepare_day() == obs0
    field_names = {f.name for f in dataclasses.fields(obs0)}
    assert not any("next" in name or "future" in name for name in field_names)


# --------------------------------------------------------------------------- physical rules


def _run(cfg, scenario, seed, policy):
    env = WaterEnv(cfg)
    obs = env.reset(seed, scenario)
    rows = []
    done = False
    while not done:
        obs, _, done, info = env.step(policy(obs))
        rows.append(info)
    return rows


def test_mass_conservation(cfg):
    rng = np.random.default_rng(SEED)
    for scenario in SCENARIOS:
        rows = _run(cfg, scenario, SEED + 1, lambda _o: int(rng.integers(15)))
        storage = cfg.initial_storage
        for r in rows:
            assert r["storage_before_inflow"] == pytest.approx(storage)
            assert r["available"] + r["spill"] == pytest.approx(r["storage_before_inflow"] + r["inflow"])
            assert r["storage_after"] == pytest.approx(r["available"] - r["total_allocated"])
            storage = r["storage_after"]
        # Whole-episode balance: initial + inflow = allocated + spill + final.
        total_in = cfg.initial_storage + sum(r["inflow"] for r in rows)
        total_out = sum(r["total_allocated"] + r["spill"] for r in rows) + rows[-1]["storage_after"]
        assert total_in == pytest.approx(total_out)


def test_no_negative_storage(cfg):
    rng = np.random.default_rng(SEED + 2)
    for scenario in ("drought", "heatwave"):
        for seed in range(SEED, SEED + 20):
            for r in _run(cfg, scenario, seed, lambda _o: int(rng.integers(15))):
                for key in ("storage_before_inflow", "available", "storage_after"):
                    assert -1e-9 <= r[key] <= cfg.capacity + 1e-9


def test_no_overallocation(cfg):
    rng = np.random.default_rng(SEED + 3)
    for scenario in SCENARIOS:
        for r in _run(cfg, scenario, SEED + 4, lambda _o: int(rng.integers(15))):
            assert r["total_allocated"] <= r["available"] + 1e-9
            for town in "AB":
                assert 0 <= r[f"essential_alloc_{town}"] <= r[f"essential_demand_{town}"] + 1e-9
                assert 0 <= r[f"optional_alloc_{town}"] <= r[f"optional_demand_{town}"] + 1e-9
                assert 0 <= r[f"irrigation_{town}"] <= r[f"farm_demand_{town}"] + 1e-9


def test_essential_priority(cfg):
    """When feasible, essential demand is met in full before any discretionary water."""
    for available in (220.0, 221.0, 300.0, 1200.0):
        obs = make_obs(available=available)
        for action_id in range(15):
            from smartwater.actions import action_parameters

            fraction, profile = action_parameters(cfg, action_id)
            res = simulate_day(cfg, obs, fraction, profile.weights)
            assert res.essential_alloc == (120.0, 100.0)
            assert res.essential_unmet == 0.0 and not res.emergency
            assert res.discretionary_allocated <= fraction * (available - 220.0) + 1e-9
    # Exactly-feasible day: nothing left for discretionary use.
    res = simulate_day(cfg, make_obs(available=220.0), 1.0, (1, 1, 1, 1))
    assert res.discretionary_allocated == 0.0 and res.storage_after == 0.0


def test_emergency_rationing(cfg):
    obs = make_obs(available=110.0)  # essential demand is 120 + 100 = 220
    res = simulate_day(cfg, obs, 1.0, (4, 4, 1, 1))
    assert res.emergency
    assert res.essential_alloc == pytest.approx((60.0, 50.0))  # proportional to 120:100
    assert res.discretionary_allocated == 0.0
    assert res.storage_after == pytest.approx(0.0)
    assert res.essential_unmet == pytest.approx(110.0)
    assert res.reward.essential == pytest.approx(-8.0 * 110.0 / 220.0)
    assert res.reward.urban == pytest.approx(-1.5)  # all optional demand unmet
    # The environment flags it in info as well.
    env = WaterEnv(load_config(CONFIG_PATH, ["reservoir.initial_storage=0"]))
    env.reset(SEED, "drought")
    env._obs = dataclasses.replace(env._obs, available=110.0, storage_before_inflow=0.0, inflow=110.0)
    _, _, _, info = env.step(10)
    assert info["emergency_shortfall"] == 1


def test_invariant_checker_catches_bugs(cfg):
    obs = make_obs()
    res = simulate_day(cfg, obs, 1.0, (1, 1, 1, 1))
    broken = dataclasses.replace(res, storage_after=res.storage_after + 5.0)
    with pytest.raises(InvariantViolation):
        check_invariants(cfg, obs, broken)
    broken = dataclasses.replace(res, irrigation=(obs.farm_demand[0] + 1.0, res.irrigation[1]))
    with pytest.raises(InvariantViolation):
        check_invariants(cfg, obs, broken)


# --------------------------------------------------------------------------- crops and reward


def test_farm_demand_formula_and_rounding():
    cfg = load_config(CONFIG_PATH, ["farms.irrigation_to_moisture=250", "farms.farm_demand_cap=250"])
    assert farm_demand(cfg, 0.55, NORMAL) == 70.0
    # Cool weather, soil 0.57: 250 * (0.75 - 0.57 - 0.08 + 0.06) evaluates to 40.00000000000001;
    # a naive ceil would give 41. The spec's rounding rule gives 40.
    raw = 250 * (0.75 - 0.57 - 0.08 + 0.06)
    assert raw > 40.0 and math.ceil(raw) == 41
    assert farm_demand(cfg, 0.57, 0) == 40.0
    assert farm_demand(cfg, 0.40, NORMAL) == 108.0  # ceil(107.5)
    assert farm_demand(cfg, 0.95, 0) == 0.0  # cool, wet soil: clipped at 0
    assert farm_demand(cfg, 0.0, HOT) == 230.0  # ceil(250 * 0.92)
    capped = load_config(CONFIG_PATH, ["farms.irrigation_to_moisture=250", "farms.farm_demand_cap=100"])
    assert farm_demand(capped, 0.0, HOT) == 100.0


def test_calibrated_farm_demand(cfg):
    """Approved configuration (K = 700, cap = 700): the cap never binds."""
    assert cfg.irrigation_to_moisture == 700 and cfg.farm_demand_cap == 700
    assert farm_demand(cfg, 0.0, HOT) == 644.0  # ceil(700 * 0.92)
    assert farm_demand(cfg, 0.75, NORMAL) == 56.0  # steady state in normal weather: 700 * 0.08


def test_full_irrigation_reaches_target(cfg):
    for w in range(3):
        for soil in np.linspace(0.0, 0.74, 20):
            demand = farm_demand(cfg, float(soil), w)
            soil_after, stress, _, _ = crop_update(cfg, float(soil), 0.8, demand, w)
            if demand > 0:
                assert soil_after >= cfg.soil_target - 1e-12
                assert stress == 0.0


def test_crop_dynamics(cfg):
    # No irrigation in hot weather from soil 0.2: soil 0.03, stress (0.4-0.03)/0.4.
    soil, stress, overwet, health = crop_update(cfg, 0.20, 0.80, 0.0, HOT)
    assert soil == pytest.approx(0.03)
    assert stress == pytest.approx(0.925)
    assert overwet == 0.0
    assert health == pytest.approx(0.80 + 0.01 - 0.06 * 0.925)
    # Overwet: cool weather, soil 0.95 -> 0.97, overwet 0.7.
    soil, stress, overwet, health = crop_update(cfg, 0.95, 0.80, 0.0, 0)
    assert soil == pytest.approx(0.97) and overwet == pytest.approx(0.7) and stress == 0.0
    assert health == pytest.approx(0.80 + 0.01 - 0.02 * 0.7)


def test_reward_components(cfg):
    obs = make_obs(available=300.0, spill=60.0, day=7)
    res = simulate_day(cfg, obs, 0.35, (1, 1, 1, 1))
    r = res.reward
    disc = res.discretionary_allocated
    assert r.essential == 0.0
    assert r.urban == pytest.approx(-1.5 * res.optional_unmet / 120.0)
    assert r.stress == pytest.approx(-2.0 * (res.stress[0] + res.stress[1]) / 2)
    assert r.release == pytest.approx(-0.05 * disc / 800.0)  # discretionary only (v1.1)
    assert r.spill == pytest.approx(-0.10 * 60.0 / 1200.0)
    assert r.terminal == 0.0
    assert r.total == pytest.approx(r.essential + r.urban + r.stress + r.release + r.spill + r.terminal)
    # v1.0 reading ('total' basis) penalises essential water too.
    total_cfg = load_config(CONFIG_PATH, ["reward.release_penalty_basis=\"total\""])
    r_total = simulate_day(total_cfg, obs, 0.35, (1, 1, 1, 1)).reward
    assert r_total.release == pytest.approx(-0.05 * (disc + 220.0) / 800.0)


def test_info_contains_required_fields(env):
    env.reset(SEED, "normal")
    _, _, _, info = env.step(3)
    required = {
        "day", "weather", "storage_before_inflow", "inflow", "spill", "available", "town_demand_A",
        "essential_demand_A", "optional_demand_A", "farm_demand_A", "essential_alloc_A", "optional_alloc_A",
        "irrigation_A", "storage_after", "soil_before_A", "soil_after_A", "health_before_A", "health_after_A",
        "r_essential", "r_urban", "r_stress", "r_release", "r_spill", "r_terminal", "reward",
        "emergency_shortfall", "action_id", "done",
    }
    assert required <= set(info)
    assert info["weather"] in WEATHER_NAMES
    assert all(np.isscalar(v) for v in info.values())


def test_state_index_in_range_during_episode(cfg, env):
    env.reset(SEED, "heatwave")
    done = False
    while not done:
        assert 0 <= env.observe() < n_states(cfg)
        _, _, done, _ = env.step(0)
