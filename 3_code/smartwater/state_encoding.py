"""Tabular state encoding (SPEC §6.2, v1.1: 8 features, 2,592 states by default)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

from .config import WEATHER_NAMES, Config

if TYPE_CHECKING:  # avoid an import cycle at runtime
    from .environment import Observation

FEATURE_NAMES: tuple[str, ...] = (
    "reservoir",
    "soil_A",
    "soil_B",
    "health_A",
    "health_B",
    "weather",
    "day_phase",
    "urban_optional_pressure",
)


def bin_index(value: float, thresholds: Sequence[float], decimals: int = 9) -> int:
    """Number of thresholds that ``value`` reaches (``value >= threshold``).

    With thresholds (0.40, 0.75): 0.39 -> 0, 0.40 -> 1, 0.7499 -> 1, 0.75 -> 2.
    The value is rounded first so that floating-point noise cannot flip a boundary.
    """
    v = round(float(value), decimals)
    return sum(1 for t in thresholds if v >= t)


def state_dims(cfg: Config) -> tuple[int, ...]:
    b = cfg.bins
    return (
        len(b.reservoir) + 1,
        len(b.soil) + 1,
        len(b.soil) + 1,
        len(b.health) + 1,
        len(b.health) + 1,
        len(WEATHER_NAMES),
        len(b.day_phase_starts),
        len(b.urban_optional_pressure) + 1,
    )


def n_states(cfg: Config) -> int:
    return math.prod(state_dims(cfg))


def state_features(cfg: Config, obs: "Observation") -> tuple[int, ...]:
    b, d = cfg.bins, cfg.rounding_decimals
    return (
        bin_index(obs.available, b.reservoir, d),
        bin_index(obs.soil[0], b.soil, d),
        bin_index(obs.soil[1], b.soil, d),
        bin_index(obs.health[0], b.health, d),
        bin_index(obs.health[1], b.health, d),
        int(obs.weather),
        bin_index(obs.day, b.day_phase_starts[1:], d),
        bin_index(obs.optional_demand[0] + obs.optional_demand[1], b.urban_optional_pressure, d),
    )


def encode_features(cfg: Config, features: Sequence[int]) -> int:
    """Mixed-radix encoding of a feature tuple into ``0 .. n_states - 1``."""
    dims = state_dims(cfg)
    if len(features) != len(dims):
        raise ValueError("wrong number of features")
    index = 0
    for value, size in zip(features, dims):
        if not 0 <= value < size:
            raise ValueError(f"feature value {value} outside 0..{size - 1}")
        index = index * size + int(value)
    return index


def decode_state(cfg: Config, index: int) -> tuple[int, ...]:
    dims = state_dims(cfg)
    if not 0 <= index < math.prod(dims):
        raise ValueError("state index out of range")
    values = []
    for size in reversed(dims):
        index, value = divmod(index, size)
        values.append(value)
    return tuple(reversed(values))


def encode_state(cfg: Config, obs: "Observation") -> int:
    return encode_features(cfg, state_features(cfg, obs))
