"""Grouped tile coding of today's observation (Study 3, docs/STUDY3_PROTOCOL.md §4; Lecture 7 pp. 16-18).

Three overlapping tile groups over normalised observation values, each with 8 shifted tilings and the current
weather as an exact categorical key. Every nonterminal observation activates exactly one tile per tiling, i.e.
``N_ACTIVE = 24`` distinct binary features. Feature indices are deterministic mixed-radix numbers (no hashing,
no collisions), so the whole feature space is allocated up front and nothing is created at evaluation time.

Inputs are the eight quantities the tabular encoding bins (``state_encoding.state_features``), taken *before*
binning. ``input_mode="coarse"`` is the attribution control of protocol §5: each continuous input is replaced by a
fixed representative of its original tabular bin before tile coding.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import WEATHER_NAMES, Config
from .state_encoding import bin_index

if TYPE_CHECKING:
    from .environment import Observation

SCHEMA_VERSION = "study3-tiles-v1"
N_TILINGS = 8
ODD_OFFSETS = (1, 3, 5, 7)
INPUT_NAMES: tuple[str, ...] = ("available", "soil_A", "soil_B", "health_A", "health_B", "day", "optional_pressure")
INPUT_MODES: tuple[str, ...] = ("raw", "coarse")
BOUND_TOL = 1e-6
ROUND_DECIMALS = 9


@dataclass(frozen=True)
class TileGroup:
    name: str
    inputs: tuple[str, ...]
    bins: tuple[int, ...]


#: The fixed pilot architecture (protocol §4). Do not change after validation results are seen.
GROUPS: tuple[TileGroup, ...] = (
    TileGroup("G0", ("available", "soil_A", "soil_B"), (6, 6, 6)),
    TileGroup("G1", ("available", "health_A", "health_B", "day"), (6, 4, 4, 4)),
    TileGroup("G2", ("available", "optional_pressure", "day"), (6, 6, 4)),
)


def optional_pressure_max(cfg: Config) -> float:
    """Theoretical maximum of optional_A + optional_B from the configuration (no fitted statistics).

    Per town: base + largest weather extra + highest noise + largest non-negative scenario town-demand offset,
    minus the essential demand, floored at zero (``environment.town_demands``).
    """
    offset = max([0.0] + [sc.town_demand_offset for sc in cfg.scenarios.values()])
    total = 0.0
    for i in range(2):
        extra = max(row[i] for row in cfg.town_weather_extra)
        peak = cfg.town_base_demand[i] + extra + cfg.town_noise[1] + offset
        total += max(0.0, peak - cfg.essential[i])
    if total <= 0:
        raise ValueError("optional-pressure normaliser must be positive")
    return float(total)


def _bin_midpoints(thresholds: tuple[float, ...], low: float, high: float) -> tuple[float, ...]:
    edges = (low, *thresholds, high)
    return tuple((a + b) / 2.0 for a, b in zip(edges[:-1], edges[1:]))


class TileCoder:
    """Maps an :class:`Observation` to 24 active feature indices in ``0 .. n_features - 1``."""

    def __init__(self, cfg: Config, input_mode: str = "raw") -> None:
        if input_mode not in INPUT_MODES:
            raise ValueError(f"unknown input_mode {input_mode!r}; choose from {INPUT_MODES}")
        self.cfg = cfg
        self.input_mode = input_mode
        self.capacity = float(cfg.capacity)
        self.last_day = cfg.episode_days - 1
        if self.last_day < 1:
            raise ValueError("tile coding needs at least two decision days")
        self.opt_max = optional_pressure_max(cfg)
        self.n_weather = len(WEATHER_NAMES)

        # ---- static layout: one block of features per (group, tiling); inside it (weather, coords...) mixed radix
        self.group_sizes: list[int] = []
        self.group_offsets: list[int] = []
        flat_input, flat_bins, flat_offset, flat_radix, seg_starts = [], [], [], [], []
        base, wstride = [], []
        offset = 0
        k = 0
        for g in GROUPS:
            if len(g.inputs) > len(ODD_OFFSETS) or len(g.inputs) != len(g.bins):
                raise ValueError(f"bad tile group {g}")
            radices = [b + 1 for b in g.bins]  # coordinates 0..B inclusive (margin for the offsets)
            tiles = math.prod(radices)
            per_tiling = self.n_weather * tiles
            self.group_offsets.append(offset)
            self.group_sizes.append(per_tiling * N_TILINGS)
            # radix weights of the coordinates (last dimension fastest)
            weights = [math.prod(radices[j + 1:]) for j in range(len(radices))]
            for t in range(N_TILINGS):
                seg_starts.append(k)
                base.append(offset + t * per_tiling)
                wstride.append(tiles)
                for j, (name, b) in enumerate(zip(g.inputs, g.bins)):
                    flat_input.append(INPUT_NAMES.index(name))
                    flat_bins.append(float(b))
                    flat_offset.append(((t * ODD_OFFSETS[j]) % N_TILINGS) / N_TILINGS)
                    flat_radix.append(weights[j])
                    k += 1
            offset += per_tiling * N_TILINGS
        self.n_features = offset
        self.n_active = len(GROUPS) * N_TILINGS
        self._input = np.array(flat_input, dtype=np.intp)
        self._bins = np.array(flat_bins, dtype=np.float64)
        self._offset = np.array(flat_offset, dtype=np.float64)
        self._radix = np.array(flat_radix, dtype=np.int64)
        self._seg = np.array(seg_starts, dtype=np.intp)
        self._base = np.array(base, dtype=np.int64)
        self._wstride = np.array(wstride, dtype=np.int64)
        self._max_coord = self._bins.astype(np.int64)

        b = cfg.bins
        self._coarse = {
            "available": (b.reservoir, _bin_midpoints(b.reservoir, 0.0, self.capacity)),
            "soil": (b.soil, _bin_midpoints(b.soil, 0.0, 1.0)),
            "health": (b.health, _bin_midpoints(b.health, 0.0, 1.0)),
            "optional_pressure": (b.urban_optional_pressure, _bin_midpoints(b.urban_optional_pressure, 0.0, self.opt_max)),
        }
        starts = (*b.day_phase_starts, cfg.episode_days)
        self._day_mid = tuple((starts[i] + starts[i + 1] - 1) / 2.0 for i in range(len(starts) - 1))

    # ------------------------------------------------------------------ inputs

    def _check(self, name: str, value: float, low: float, high: float) -> float:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"{name} is not finite: {value!r}")
        if v < low - BOUND_TOL or v > high + BOUND_TOL:
            raise ValueError(f"{name} = {v} outside its physical range [{low}, {high}]")
        return min(high, max(low, v))  # snap only sub-tolerance excursions

    def raw_inputs(self, obs: "Observation") -> tuple[tuple[float, ...], int]:
        """Validated physical inputs (available, soils, healths, day, optional pressure) and the weather id."""
        if obs.terminal:
            raise ValueError("the terminal observation has no features (it is never bootstrapped)")
        weather = int(obs.weather)
        if weather != obs.weather or not 0 <= weather < self.n_weather:
            raise ValueError(f"unknown weather id {obs.weather!r}")
        day = obs.day
        if int(day) != day or not 0 <= int(day) <= self.last_day:
            raise ValueError(f"day {day!r} outside 0..{self.last_day}")
        values = (
            self._check("available", obs.available, 0.0, self.capacity),
            self._check("soil_A", obs.soil[0], 0.0, 1.0),
            self._check("soil_B", obs.soil[1], 0.0, 1.0),
            self._check("health_A", obs.health[0], 0.0, 1.0),
            self._check("health_B", obs.health[1], 0.0, 1.0),
            float(int(day)),
            self._check("optional_pressure", obs.optional_demand[0] + obs.optional_demand[1], 0.0, self.opt_max),
        )
        return values, weather

    def _coarsen(self, values: tuple[float, ...]) -> tuple[float, ...]:
        d = self.cfg.rounding_decimals

        def rep(kind: str, v: float) -> float:
            thresholds, mids = self._coarse[kind]
            return mids[bin_index(v, thresholds, d)]

        day_phase = bin_index(values[5], self.cfg.bins.day_phase_starts[1:], d)
        return (
            rep("available", values[0]),
            rep("soil", values[1]),
            rep("soil", values[2]),
            rep("health", values[3]),
            rep("health", values[4]),
            self._day_mid[day_phase],
            rep("optional_pressure", values[6]),
        )

    def normalized(self, obs: "Observation") -> tuple[np.ndarray, int]:
        """u in [0, 1]^7 in the order of :data:`INPUT_NAMES`, plus the weather id."""
        values, weather = self.raw_inputs(obs)
        if self.input_mode == "coarse":
            values = self._coarsen(values)
        u = np.array(
            [values[0] / self.capacity, values[1], values[2], values[3], values[4], values[5] / self.last_day,
             values[6] / self.opt_max],
            dtype=np.float64,
        )
        np.clip(u, 0.0, 1.0, out=u)  # values were range-checked above; this only removes division round-off
        return u, weather

    # ------------------------------------------------------------------ features

    def active_from_normalized(self, u: np.ndarray, weather: int) -> np.ndarray:
        scaled = np.round(self._bins * u[self._input] + self._offset, ROUND_DECIMALS)
        coords = np.floor(scaled).astype(np.int64)
        if coords.min() < 0 or np.any(coords > self._max_coord):
            raise ValueError("tile coordinate out of range (bug)")
        local = np.add.reduceat(coords * self._radix, self._seg)
        return self._base + weather * self._wstride + local

    def active(self, obs: "Observation") -> np.ndarray:
        """The 24 active feature indices (int64, ascending by group and tiling, all distinct)."""
        u, weather = self.normalized(obs)
        return self.active_from_normalized(u, weather)

    def group_of(self, index: np.ndarray | int) -> np.ndarray:
        """Group number (0..2) of feature indices."""
        return np.searchsorted(np.array(self.group_offsets[1:]), np.asarray(index), side="right")

    # ------------------------------------------------------------------ provenance

    def schema(self) -> dict[str, Any]:
        """Everything needed to rebuild the same feature map (stored with every model)."""
        return {
            "schema_version": SCHEMA_VERSION,
            "input_mode": self.input_mode,
            "n_tilings": N_TILINGS,
            "odd_offsets": list(ODD_OFFSETS),
            "offset_formula": "c_j = floor(round(B_j*u_j + ((t*odd_j) % 8)/8, 9)), coords 0..B_j",
            "groups": [{"name": g.name, "inputs": list(g.inputs), "bins": list(g.bins),
                        "offset": o, "size": s} for g, o, s in zip(GROUPS, self.group_offsets, self.group_sizes)],
            "weather_categories": list(WEATHER_NAMES),
            "n_features": self.n_features,
            "n_active": self.n_active,
            "normalisation": {
                "available": f"available / capacity ({self.capacity:g})",
                "soil_health": "as is, [0, 1]",
                "day": f"day / {self.last_day} (terminal observation rejected)",
                "optional_pressure": f"(optional_A + optional_B) / {self.opt_max:g} (config maximum)",
            },
            "bounds": {"available": [0.0, self.capacity], "soil": [0.0, 1.0], "health": [0.0, 1.0],
                       "day": [0, self.last_day], "optional_pressure": [0.0, self.opt_max], "tolerance": BOUND_TOL},
            "coarse_representatives": {
                **{k: list(v[1]) for k, v in self._coarse.items()}, "day": list(self._day_mid)}
            if self.input_mode == "coarse" else None,
        }

    def schema_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.schema(), sort_keys=True).encode("utf-8")).hexdigest()[:16]
