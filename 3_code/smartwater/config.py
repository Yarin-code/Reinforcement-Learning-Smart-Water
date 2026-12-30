"""Configuration loading and validation (SPEC §3.2, §11).

Every number used by the simulator comes from ``configs/default.json`` and
``configs/scenarios.json``. This module turns the JSON into frozen, validated
dataclasses so the rest of the code never reads raw dictionaries.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

WEATHER_NAMES: tuple[str, ...] = ("cool", "normal", "hot")
COOL, NORMAL, HOT = 0, 1, 2

_PROB_TOL = 1e-9


class ConfigError(ValueError):
    """Raised when a configuration file is inconsistent."""


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    inflow_offset: float = 0.0
    force_weather: int | None = None
    town_demand_offset: float = 0.0


@dataclass(frozen=True)
class Profile:
    name: str
    weights: tuple[float, float, float, float]  # (town A optional, town B optional, farm A, farm B)


@dataclass(frozen=True)
class RewardWeights:
    w_essential: float
    w_urban: float
    w_stress: float
    w_release: float
    release_normalizer: float
    release_penalty_basis: str  # "discretionary" (v1.1) or "total" (v1.0 reading)
    w_spill: float
    spill_normalizer: float
    terminal_health: float
    terminal_storage: float
    terminal_storage_normalizer: float


@dataclass(frozen=True)
class BinThresholds:
    reservoir: tuple[float, ...]
    soil: tuple[float, ...]
    health: tuple[float, ...]
    day_phase_starts: tuple[int, ...]
    urban_optional_pressure: tuple[float, ...]


@dataclass(frozen=True)
class SeedRanges:
    training: tuple[int, ...]
    validation: tuple[int, int]  # inclusive range
    test: tuple[int, int]
    calibration: tuple[int, int]
    development: tuple[int, int]
    unit_tests: tuple[int, int]
    baseline_policy_seed: int
    evaluation_policy_seed: int
    training_episode_stride: int
    # Named slices of the development range (SPEC §11, v1.3), e.g. Phase 4A's
    # "evaluation" (50000-50099) and "periodic_evaluation" (50100-50199).
    development_subranges: dict[str, tuple[int, int]] = field(default_factory=dict)
    # Study 2 (docs/STUDY2_PROTOCOL.md): fresh validation and test ranges. Only configs/study2.json sets them;
    # configs/default.json (Study 1) is unchanged, so its configuration hash is unchanged too.
    validation_2: tuple[int, int] | None = None
    test_2: tuple[int, int] | None = None

    def development_seeds(self, name: str) -> list[int]:
        """All seeds of one named development sub-range, in order."""
        try:
            lo, hi = self.development_subranges[name]
        except KeyError as exc:
            raise ConfigError(f"unknown development sub-range '{name}'; known: {sorted(self.development_subranges)}") from exc
        return list(range(lo, hi + 1))

    def ranges(self) -> dict[str, tuple[int, int]]:
        out = {
            "validation": self.validation,
            "test": self.test,
            "calibration": self.calibration,
            "development": self.development,
            "unit_tests": self.unit_tests,
        }
        if self.validation_2 is not None:
            out["validation_2"] = self.validation_2
        if self.test_2 is not None:
            out["test_2"] = self.test_2
        return out

    def training_episode_seed(self, training_seed: int, episode_index: int) -> int:
        """Environment seed of training episode ``i`` of run ``training_seed`` (SPEC §11).

        ``stride * training_seed + i``: e.g. run 11 uses 11,000,000 ... 11,007,999. The
        configuration check guarantees these never overlap the evaluation ranges.
        """
        if not 0 <= episode_index < self.training_episode_stride:
            raise ValueError("episode index exceeds training_episode_stride")
        return self.training_episode_stride * int(training_seed) + int(episode_index)

    def classify(self, seed: int) -> str | None:
        """Return the name of the episode-seed range containing ``seed`` (or None)."""
        for name, (lo, hi) in self.ranges().items():
            if lo <= seed <= hi:
                return name
        return None

    def episode_seeds(self, name: str, count: int | None = None) -> list[int]:
        lo, hi = self.ranges()[name]
        seeds = list(range(lo, hi + 1))
        if count is not None:
            if count > len(seeds):
                raise ConfigError(f"range '{name}' has only {len(seeds)} seeds, {count} requested")
            seeds = seeds[:count]
        return seeds


@dataclass(frozen=True)
class Config:
    """Validated simulator configuration. ``raw`` keeps the JSON for provenance."""

    raw: dict[str, Any]
    source: str
    episode_days: int
    gamma: float  # default training discount
    reference_gamma: float  # fixed discount of the primary evaluation metric (SPEC §10)
    primary_metric: str
    # reservoir
    capacity: float
    initial_storage: float
    # towns (index 0 = A, 1 = B)
    essential: tuple[float, float]
    town_base_demand: tuple[float, float]
    town_noise: tuple[int, int]
    town_weather_extra: tuple[tuple[float, float], ...]  # indexed by weather
    # farms
    initial_soil: tuple[float, float]
    initial_health: tuple[float, float]
    soil_target: float
    soil_stress_threshold: float
    overwet_threshold: float
    overwet_range: float
    irrigation_to_moisture: float
    farm_demand_cap: float
    health_daily_growth: float
    health_stress_penalty: float
    health_overwet_penalty: float
    # weather (all indexed by weather id)
    start_weather: int
    transition: tuple[tuple[float, ...], ...]
    inflow_range: tuple[tuple[int, int], ...]
    rain: tuple[float, ...]
    evaporation: tuple[float, ...]
    # actions
    release_fractions: tuple[float, ...]
    profiles: tuple[Profile, ...]
    # reward / state / seeds / numerics
    reward: RewardWeights
    bins: BinThresholds
    seeds: SeedRanges
    allocation_tolerance: float
    invariant_tolerance: float
    rounding_decimals: int
    scenarios: dict[str, Scenario]
    overrides: tuple[str, ...] = ()

    @property
    def n_actions(self) -> int:
        return len(self.release_fractions) * len(self.profiles)

    def scenario(self, name: str) -> Scenario:
        try:
            return self.scenarios[name]
        except KeyError as exc:
            raise ConfigError(f"unknown scenario '{name}'; known: {sorted(self.scenarios)}") from exc


# --------------------------------------------------------------------------- loading


def parse_override(text: str) -> tuple[str, Any]:
    """Parse ``a.b.c=value``; the value is read as JSON when possible, else as a string."""
    if "=" not in text:
        raise ConfigError(f"override '{text}' must look like key.path=value")
    key, value = text.split("=", 1)
    try:
        parsed: Any = json.loads(value)
    except json.JSONDecodeError:
        parsed = value
    return key.strip(), parsed


def _apply_override(raw: dict[str, Any], key: str, value: Any) -> None:
    node = raw
    parts = key.split(".")
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise ConfigError(f"override path '{key}' does not exist in the config")
        node = node[part]
    if parts[-1] not in node:
        raise ConfigError(f"override path '{key}' does not exist in the config")
    node[parts[-1]] = value


def load_config(path: str | Path = "configs/default.json", overrides: Iterable[str] = ()) -> Config:
    """Load, override and validate a configuration file."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    override_list = tuple(overrides)
    for item in override_list:
        key, value = parse_override(item)
        _apply_override(raw, key, value)
    scenarios_path = path.parent / raw.get("scenarios_file", "scenarios.json")
    scenarios_raw = json.loads(scenarios_path.read_text(encoding="utf-8"))
    return build_config(raw, scenarios_raw, source=str(path), overrides=override_list)


def build_config(
    raw: dict[str, Any],
    scenarios_raw: dict[str, Any],
    source: str = "<dict>",
    overrides: tuple[str, ...] = (),
) -> Config:
    raw = copy.deepcopy(raw)
    w = raw["weather"]
    names = tuple(w["states"])
    if names != WEATHER_NAMES:
        raise ConfigError(f"weather.states must be {WEATHER_NAMES}, got {names}")

    def by_weather(table: dict[str, Any]) -> tuple:
        missing = set(WEATHER_NAMES) - set(table)
        if missing:
            raise ConfigError(f"missing weather keys {sorted(missing)}")
        return tuple(table[n] for n in WEATHER_NAMES)

    transition = tuple(tuple(float(p) for p in row) for row in by_weather(w["transition"]))
    for name, row in zip(WEATHER_NAMES, transition):
        if len(row) != 3 or any(p < 0 for p in row) or abs(sum(row) - 1.0) > _PROB_TOL:
            raise ConfigError(f"transition row '{name}' must be 3 non-negative probabilities summing to 1")
    inflow_range = tuple((int(lo), int(hi)) for lo, hi in by_weather(w["inflow_range"]))
    for lo, hi in inflow_range:
        if lo > hi or lo < 0:
            raise ConfigError("inflow ranges must satisfy 0 <= low <= high")

    res, towns, farms = raw["reservoir"], raw["towns"], raw["farms"]
    capacity = float(res["capacity"])
    initial_storage = float(res["initial_storage"])
    if capacity <= 0 or not 0 <= initial_storage <= capacity:
        raise ConfigError("need capacity > 0 and 0 <= initial_storage <= capacity")

    noise = (int(towns["noise_range"][0]), int(towns["noise_range"][1]))
    if noise[0] > noise[1]:
        raise ConfigError("towns.noise_range must be [low, high]")

    actions = raw["actions"]
    fractions = tuple(float(f) for f in actions["release_fractions"])
    if not fractions or any(not 0 < f <= 1 for f in fractions):
        raise ConfigError("release fractions must lie in (0, 1]")
    profiles = tuple(
        Profile(p["name"], tuple(float(x) for x in p["weights"]))  # type: ignore[arg-type]
        for p in actions["profiles"]
    )
    for p in profiles:
        if len(p.weights) != 4 or any(x <= 0 for x in p.weights):
            raise ConfigError(f"profile '{p.name}' needs four positive weights")

    r = raw["reward"]
    reward = RewardWeights(
        w_essential=float(r["w_essential"]),
        w_urban=float(r["w_urban"]),
        w_stress=float(r["w_stress"]),
        w_release=float(r["w_release"]),
        release_normalizer=float(r["release_normalizer"]),
        release_penalty_basis=str(r["release_penalty_basis"]),
        w_spill=float(r["w_spill"]),
        spill_normalizer=float(r["spill_normalizer"]),
        terminal_health=float(r["terminal_health"]),
        terminal_storage=float(r["terminal_storage"]),
        terminal_storage_normalizer=float(r["terminal_storage_normalizer"]),
    )
    if reward.release_penalty_basis not in ("discretionary", "total"):
        raise ConfigError("reward.release_penalty_basis must be 'discretionary' or 'total'")

    b = raw["state_bins"]
    bins = BinThresholds(
        reservoir=tuple(float(x) for x in b["reservoir"]),
        soil=tuple(float(x) for x in b["soil"]),
        health=tuple(float(x) for x in b["health"]),
        day_phase_starts=tuple(int(x) for x in b["day_phase_starts"]),
        urban_optional_pressure=tuple(float(x) for x in b["urban_optional_pressure"]),
    )
    for name in ("reservoir", "soil", "health", "urban_optional_pressure"):
        values = getattr(bins, name)
        if list(values) != sorted(values) or len(set(values)) != len(values):
            raise ConfigError(f"state_bins.{name} must be strictly increasing")
    starts = bins.day_phase_starts
    if not starts or starts[0] != 0 or list(starts) != sorted(set(starts)):
        raise ConfigError("state_bins.day_phase_starts must start at 0 and be strictly increasing")

    s = raw["seeds"]
    seeds = SeedRanges(
        training=tuple(int(x) for x in s["training"]),
        validation=(int(s["validation"][0]), int(s["validation"][1])),
        test=(int(s["test"][0]), int(s["test"][1])),
        calibration=(int(s["calibration"][0]), int(s["calibration"][1])),
        development=(int(s["development"][0]), int(s["development"][1])),
        unit_tests=(int(s["unit_tests"][0]), int(s["unit_tests"][1])),
        baseline_policy_seed=int(s["baseline_policy_seed"]),
        evaluation_policy_seed=int(s["evaluation_policy_seed"]),
        training_episode_stride=int(s["training_episode_stride"]),
        development_subranges={
            str(name): (int(lo_hi[0]), int(lo_hi[1])) for name, lo_hi in s.get("development_subranges", {}).items()
        },
        validation_2=(int(s["validation_2"][0]), int(s["validation_2"][1])) if "validation_2" in s else None,
        test_2=(int(s["test_2"][0]), int(s["test_2"][1])) if "test_2" in s else None,
    )
    _check_disjoint(seeds)
    _check_development_subranges(seeds)

    scenarios: dict[str, Scenario] = {}
    for name, sc in scenarios_raw.items():
        force = sc.get("force_weather")
        if force is not None and force not in WEATHER_NAMES:
            raise ConfigError(f"scenario '{name}': unknown force_weather '{force}'")
        scenarios[name] = Scenario(
            name=name,
            description=str(sc.get("description", "")),
            inflow_offset=float(sc.get("inflow_offset", 0)),
            force_weather=None if force is None else WEATHER_NAMES.index(force),
            town_demand_offset=float(sc.get("town_demand_offset", 0)),
        )
    if "normal" not in scenarios:
        raise ConfigError("scenarios must include 'normal'")

    episode_days = int(raw["episode_days"])
    if episode_days < 1 or starts[-1] >= episode_days:
        raise ConfigError("episode_days must exceed the last day-phase start")
    num = raw["numerics"]
    evaluation = raw["evaluation"]
    reference_gamma = float(evaluation["reference_gamma"])
    if not 0.0 < reference_gamma <= 1.0:
        raise ConfigError("evaluation.reference_gamma must lie in (0, 1]")

    return Config(
        raw=raw,
        source=source,
        episode_days=episode_days,
        gamma=float(raw["gamma"]),
        reference_gamma=reference_gamma,
        primary_metric=str(evaluation["primary_metric"]),
        capacity=capacity,
        initial_storage=initial_storage,
        essential=(float(towns["essential"][0]), float(towns["essential"][1])),
        town_base_demand=(float(towns["base_demand"][0]), float(towns["base_demand"][1])),
        town_noise=noise,
        town_weather_extra=tuple(
            (float(a), float(b_)) for a, b_ in by_weather(towns["weather_extra"])
        ),
        initial_soil=(float(farms["initial_soil"][0]), float(farms["initial_soil"][1])),
        initial_health=(float(farms["initial_health"][0]), float(farms["initial_health"][1])),
        soil_target=float(farms["soil_target"]),
        soil_stress_threshold=float(farms["soil_stress_threshold"]),
        overwet_threshold=float(farms["overwet_threshold"]),
        overwet_range=float(farms["overwet_range"]),
        irrigation_to_moisture=float(farms["irrigation_to_moisture"]),
        farm_demand_cap=float(farms["farm_demand_cap"]),
        health_daily_growth=float(farms["health_daily_growth"]),
        health_stress_penalty=float(farms["health_stress_penalty"]),
        health_overwet_penalty=float(farms["health_overwet_penalty"]),
        start_weather=WEATHER_NAMES.index(w["start_weather"]),
        transition=transition,
        inflow_range=inflow_range,
        rain=tuple(float(x) for x in by_weather(w["rain"])),
        evaporation=tuple(float(x) for x in by_weather(w["evaporation"])),
        release_fractions=fractions,
        profiles=profiles,
        reward=reward,
        bins=bins,
        seeds=seeds,
        allocation_tolerance=float(num["allocation_tolerance"]),
        invariant_tolerance=float(num["invariant_tolerance"]),
        rounding_decimals=int(num["rounding_decimals"]),
        scenarios=scenarios,
        overrides=overrides,
    )


def _check_disjoint(seeds: SeedRanges) -> None:
    intervals = [(name, lo, hi) for name, (lo, hi) in seeds.ranges().items()]
    intervals += [("training", t, t) for t in seeds.training]
    # Training-episode seeds: stride * t ... stride * (t + 1) - 1 for each training seed t.
    stride = seeds.training_episode_stride
    highest_evaluation_seed = max(hi for _, hi in seeds.ranges().values())
    if stride <= highest_evaluation_seed or min(seeds.training) < 1:
        raise ConfigError("training_episode_stride must exceed every evaluation seed and training seeds must be >= 1")
    intervals += [("training_episodes", stride * t, stride * (t + 1) - 1) for t in seeds.training]
    for i, (n1, lo1, hi1) in enumerate(intervals):
        if lo1 > hi1:
            raise ConfigError(f"seed range '{n1}' is empty")
        for n2, lo2, hi2 in intervals[i + 1:]:
            if n1 == n2:
                continue
            if lo1 <= hi2 and lo2 <= hi1:
                raise ConfigError(f"seed ranges '{n1}' and '{n2}' overlap")


def _check_development_subranges(seeds: SeedRanges) -> None:
    """Sub-ranges must be non-empty, inside the development range and mutually disjoint.

    Lying inside ``development`` makes them disjoint from calibration, validation, test,
    unit-test and training-episode seeds, which :func:`_check_disjoint` already guarantees.
    """
    dev_lo, dev_hi = seeds.development
    items = list(seeds.development_subranges.items())
    for i, (name, (lo, hi)) in enumerate(items):
        if lo > hi:
            raise ConfigError(f"development sub-range '{name}' is empty")
        if not (dev_lo <= lo and hi <= dev_hi):
            raise ConfigError(f"development sub-range '{name}' {lo}-{hi} lies outside development {dev_lo}-{dev_hi}")
        for other, (lo2, hi2) in items[i + 1:]:
            if lo <= hi2 and lo2 <= hi:
                raise ConfigError(f"development sub-ranges '{name}' and '{other}' overlap")
