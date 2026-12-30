"""Tabular state encoding (SPEC §6.2, v1.1)."""

from __future__ import annotations

import itertools

import pytest

from smartwater.state_encoding import (
    FEATURE_NAMES,
    bin_index,
    decode_state,
    encode_features,
    encode_state,
    n_states,
    state_dims,
    state_features,
)

from .conftest import make_obs


def test_state_space_size(cfg):
    assert state_dims(cfg) == (3, 3, 3, 2, 2, 3, 4, 2)
    assert n_states(cfg) == 2592
    assert n_states(cfg) * cfg.n_actions == 38880
    assert len(FEATURE_NAMES) == 8 and "inflow" not in " ".join(FEATURE_NAMES)


def test_state_bins_boundaries(cfg):
    b = cfg.bins
    assert [bin_index(v, b.reservoir) for v in (0, 349.999, 350, 749.99, 750, 1200)] == [0, 0, 1, 1, 2, 2]
    assert [bin_index(v, b.soil) for v in (0.0, 0.3999, 0.40, 0.7499, 0.75, 1.0)] == [0, 0, 1, 1, 2, 2]
    assert [bin_index(v, b.health) for v in (0.0, 0.5999, 0.60, 1.0)] == [0, 0, 1, 1]
    assert [bin_index(v, b.urban_optional_pressure) for v in (0, 119, 119.999, 120, 300)] == [0, 0, 0, 1, 1]
    # Floating-point noise does not flip a boundary.
    noisy = 0.7 - 0.3  # evaluates to 0.39999999999999997
    assert noisy < 0.40
    assert bin_index(noisy, b.soil) == 1  # treated as 0.40 -> adequate, not dry


def test_day_phase_bins(cfg):
    phases = [state_features(cfg, make_obs(day=d))[6] for d in range(30)]
    assert phases == [0] * 10 + [1] * 10 + [2] * 7 + [3] * 3


def test_features_from_observation(cfg):
    obs = make_obs(available=349.0, soil=(0.39, 0.75), health=(0.59, 0.60), weather=2, day=27,
                   optional_demand=(70.0, 50.0))
    assert state_features(cfg, obs) == (0, 0, 2, 0, 1, 2, 3, 1)


def test_encoding_is_bijective(cfg):
    dims = state_dims(cfg)
    seen = set()
    for features in itertools.product(*(range(d) for d in dims)):
        index = encode_features(cfg, features)
        assert decode_state(cfg, index) == features
        seen.add(index)
    assert seen == set(range(n_states(cfg)))
    with pytest.raises(ValueError):
        encode_features(cfg, (3, 0, 0, 0, 0, 0, 0, 0))
    assert 0 <= encode_state(cfg, make_obs()) < n_states(cfg)
