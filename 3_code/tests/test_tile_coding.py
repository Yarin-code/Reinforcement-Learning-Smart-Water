"""Study 3 tile coding (docs/STUDY3_PROTOCOL.md §4): IDs, boundaries, categorical weather, collisions, inputs."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from smartwater.state_encoding import encode_state
from smartwater.tile_coding import GROUPS, INPUT_NAMES, N_TILINGS, ODD_OFFSETS, TileCoder, optional_pressure_max

from .conftest import SCENARIOS, make_obs


@pytest.fixture(scope="module")
def coder(cfg):
    return TileCoder(cfg)


def random_obs(rng: np.random.Generator, opt_max: float, edge: bool = False):
    """A synthetic valid observation; ``edge`` draws every input from its boundary values."""
    pick = (lambda lo, hi: float(rng.choice([lo, hi]))) if edge else (lambda lo, hi: float(rng.uniform(lo, hi)))
    opt_a = pick(0.0, 160.0)
    opt_b = min(pick(0.0, 150.0), opt_max - opt_a)
    return make_obs(
        day=int(rng.choice([0, 29])) if edge else int(rng.integers(0, 30)),
        weather=int(rng.integers(0, 3)),
        available=pick(0.0, 1200.0),
        soil=(pick(0.0, 1.0), pick(0.0, 1.0)),
        health=(pick(0.0, 1.0), pick(0.0, 1.0)),
        optional_demand=(opt_a, opt_b),
    )


def spec_key(coder: TileCoder, obs) -> list[tuple]:
    """Independent re-implementation of the protocol's tile formula: (group, tiling, weather, coords...) keys."""
    u, w = coder.normalized(obs)
    keys = []
    for g, group in enumerate(GROUPS):
        for t in range(N_TILINGS):
            coords = tuple(
                math.floor(round(b * u[INPUT_NAMES.index(name)] + ((t * ODD_OFFSETS[j]) % 8) / 8, 9))
                for j, (name, b) in enumerate(zip(group.inputs, group.bins))
            )
            keys.append((g, t, w, *coords))
    return keys


def test_sizes_and_normaliser(cfg, coder):
    assert optional_pressure_max(cfg) == 310.0  # (180+30+10+60-120) + (160+20+10+60-100)
    assert coder.group_sizes == [8232, 21000, 5880]
    assert coder.n_features == 35112 and coder.n_active == 24
    assert coder.schema()["n_features"] == 35112


def test_exactly_24_distinct_in_range_and_deterministic(cfg, coder):
    rng = np.random.default_rng(90000)
    other = TileCoder(cfg)
    for i in range(3000):
        obs = random_obs(rng, coder.opt_max, edge=i % 3 == 0)
        x = coder.active(obs)
        assert x.dtype == np.int64 and len(x) == 24 and len(set(x.tolist())) == 24
        assert x.min() >= 0 and x.max() < coder.n_features
        assert np.array_equal(x, coder.active(obs)) and np.array_equal(x, other.active(obs))
        # one feature per (group, tiling) block, in the block's own index range
        for k, idx in enumerate(x):
            g, t = divmod(k, N_TILINGS)
            block = coder.group_sizes[g] // N_TILINGS
            lo = coder.group_offsets[g] + t * block
            assert lo <= idx < lo + block


def test_no_collisions_index_is_a_bijection_of_the_tile_key(coder):
    rng = np.random.default_rng(90001)
    seen: dict[int, tuple] = {}
    for i in range(4000):
        obs = random_obs(rng, coder.opt_max, edge=i % 4 == 0)
        for key, idx in zip(spec_key(coder, obs), coder.active(obs).tolist()):
            assert seen.setdefault(idx, key) == key  # one index never stands for two different tiles
    keys = list(seen.values())
    assert len(set(keys)) == len(keys)  # and two different indices never share a tile


def test_coordinates_cover_0_to_B_inclusive_at_the_boundaries(coder):
    lo = make_obs(day=0, weather=0, available=0.0, soil=(0.0, 0.0), health=(0.0, 0.0), optional_demand=(0.0, 0.0))
    hi = make_obs(day=29, weather=2, available=1200.0, soil=(1.0, 1.0), health=(1.0, 1.0),
                  optional_demand=(160.0, 150.0))
    keys_lo, keys_hi = spec_key(coder, lo), spec_key(coder, hi)
    for (g, t, _w, *coords) in keys_lo:
        assert all(c == 0 for c in coords)  # u = 0 plus an offset below one tile stays in tile 0
    for (g, t, _w, *coords) in keys_hi:
        assert list(coords) == list(GROUPS[g].bins)  # u = 1 lands in the margin tile B_j, never beyond
    assert len(set(coder.active(lo).tolist()) | set(coder.active(hi).tolist())) == 48


def test_weather_is_categorical(coder):
    base = make_obs()
    sets = [set(coder.active(replace(base, weather=w)).tolist()) for w in range(3)]
    for a, b in itertools.combinations(sets, 2):
        assert not a & b  # nothing is shared across weather categories


def test_400_vs_700_available_are_distinguished_although_tabular_aliases_them(cfg, coder):
    a, b = make_obs(available=400.0), make_obs(available=700.0)
    assert encode_state(cfg, a) == encode_state(cfg, b)  # same tabular bin [350, 750)
    shared = set(coder.active(a).tolist()) & set(coder.active(b).tolist())
    assert len(shared) == 0


def test_nearby_observations_share_features(coder):
    base = make_obs(available=500.0)
    near = set(coder.active(replace(base, available=510.0)).tolist())
    assert len(near & set(coder.active(base).tolist())) >= 20
    far = set(coder.active(replace(base, available=900.0)).tolist())
    assert len(far & set(coder.active(base).tolist())) < len(near & set(coder.active(base).tolist()))


def test_only_the_eight_current_inputs_matter(coder):
    """No future values or scenario labels: changing any other Observation field leaves the features unchanged."""
    base = make_obs()
    x = coder.active(base)
    for change in ({"inflow": 1.0}, {"spill": 50.0}, {"storage_before_inflow": 10.0}, {"town_demand": (1.0, 2.0)},
                   {"essential_demand": (50.0, 60.0)}, {"farm_demand": (0.0, 700.0)}, {"rain": 0.08},
                   {"evaporation": 0.17}):
        assert np.array_equal(coder.active(replace(base, **change)), x)


@pytest.mark.parametrize("change", [
    {"available": float("nan")}, {"available": -1.0}, {"available": 1200.01}, {"soil": (1.1, 0.5)},
    {"health": (0.5, -0.01)}, {"day": 30}, {"day": -1}, {"weather": 3}, {"optional_demand": (200.0, 150.0)},
    {"soil": (float("inf"), 0.5)}, {"terminal": True},
])
def test_invalid_inputs_are_rejected_not_clipped(coder, change):
    with pytest.raises(ValueError):
        coder.active(make_obs(**change))


def test_sub_tolerance_excursions_are_snapped(coder):
    x = coder.active(make_obs(available=1200.0 + 1e-9, soil=(-1e-9, 1.0)))
    assert np.array_equal(x, coder.active(make_obs(available=1200.0, soil=(0.0, 1.0))))


def test_real_episodes_encode_in_every_scenario(cfg, coder, env):
    for sc in SCENARIOS:
        obs = env.reset(90002, sc)
        done = False
        while not done:
            assert len(set(coder.active(obs).tolist())) == 24
            obs, _, done, _ = env.step(14)
        with pytest.raises(ValueError):
            coder.active(obs)  # terminal


def test_coarse_mode_is_a_function_of_the_tabular_state(cfg):
    coarse = TileCoder(cfg, "coarse")
    rng = np.random.default_rng(90003)
    by_state: dict[int, np.ndarray] = {}
    for _ in range(3000):
        obs = random_obs(rng, coarse.opt_max)
        s, x = encode_state(cfg, obs), coarse.active(obs)
        assert np.array_equal(by_state.setdefault(s, x), x)
    assert len({tuple(v.tolist()) for v in by_state.values()}) == len(by_state)  # distinct states stay distinct
    assert coarse.schema_hash() != TileCoder(cfg).schema_hash()
