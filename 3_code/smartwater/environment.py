"""SmartWater Israel water-allocation simulator (SPEC §3–§6).

Design notes
------------
* All exogenous randomness (weather, inflow, town-demand noise) for the whole
  episode is generated at :meth:`WaterEnv.reset` from ``default_rng(seed)``.
  After reset the environment holds no random generator, so no policy can
  consume or perturb environmental randomness, and every policy evaluated on the
  same seed faces identical exogenous conditions (SPEC §3.4).
* :func:`simulate_day` is a *pure* one-step model: given today's observation and
  a release fraction / priority profile it returns allocations, crop updates and
  the reward without touching any state. ``WaterEnv.step`` uses it, and so does
  the ``myopic_greedy`` baseline.
* Observations only contain values of the current day (SPEC §6.1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .actions import action_parameters, weighted_water_filling
from .config import WEATHER_NAMES, Config, Scenario
from .rewards import RewardBreakdown, compute_reward
from .state_encoding import encode_state


class InvariantViolation(RuntimeError):
    """A physical or accounting invariant was broken (this is always a bug)."""


# --------------------------------------------------------------------------- data types


@dataclass(frozen=True)
class Exogenous:
    """Policy-independent conditions of one episode (pre-generated at reset)."""

    seed: int
    scenario: str
    weather: tuple[int, ...]
    inflow: tuple[float, ...]
    town_noise: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Observation:
    """Everything known on the morning of ``day`` (after inflow, before the decision)."""

    day: int
    weather: int
    storage_before_inflow: float
    inflow: float
    spill: float
    available: float
    town_demand: tuple[float, float]
    essential_demand: tuple[float, float]
    optional_demand: tuple[float, float]
    farm_demand: tuple[float, float]
    soil: tuple[float, float]
    health: tuple[float, float]
    rain: float
    evaporation: float
    terminal: bool = False

    @property
    def essential_total(self) -> float:
        return self.essential_demand[0] + self.essential_demand[1]

    @property
    def discretionary_demand(self) -> tuple[float, float, float, float]:
        return (self.optional_demand[0], self.optional_demand[1], self.farm_demand[0], self.farm_demand[1])


@dataclass(frozen=True)
class DayResult:
    """Outcome of one day's allocation (output of :func:`simulate_day`)."""

    release_fraction: float
    weights: tuple[float, float, float, float]
    emergency: bool
    essential_alloc: tuple[float, float]
    discretionary_budget: float
    optional_alloc: tuple[float, float]
    irrigation: tuple[float, float]
    storage_after: float
    soil_after: tuple[float, float]
    stress: tuple[float, float]
    overwet: tuple[float, float]
    health_after: tuple[float, float]
    essential_unmet: float
    optional_unmet: float
    is_last_day: bool
    reward: RewardBreakdown

    @property
    def discretionary_allocated(self) -> float:
        return sum(self.optional_alloc) + sum(self.irrigation)

    @property
    def total_allocated(self) -> float:
        return sum(self.essential_alloc) + self.discretionary_allocated


# --------------------------------------------------------------------------- exogenous process


def _sample_weather(row: Sequence[float], u: float) -> int:
    cumulative = 0.0
    for index, p in enumerate(row):
        cumulative += p
        if u < cumulative:
            return index
    return len(row) - 1


def _uniform_int(u: float, low: int, high: int) -> int:
    n = high - low + 1
    return low + min(int(u * n), n - 1)


def generate_exogenous(cfg: Config, scenario: Scenario, seed: int) -> Exogenous:
    """Draw the whole episode's weather, inflow and town noise (SPEC §3.4).

    Exactly four uniforms are drawn per day, in the fixed order
    (weather, inflow, noise A, noise B), whatever the scenario. The same seed
    therefore yields aligned conditions in every scenario.
    """
    rng = np.random.default_rng(seed)
    u = rng.random((cfg.episode_days, 4))
    weather: list[int] = []
    inflow: list[float] = []
    noise: list[tuple[int, int]] = []
    low_n, high_n = cfg.town_noise
    for t in range(cfg.episode_days):
        if scenario.force_weather is not None:
            w = scenario.force_weather
        elif t == 0:
            w = cfg.start_weather
        else:
            w = _sample_weather(cfg.transition[weather[-1]], float(u[t, 0]))
        low, high = cfg.inflow_range[w]
        raw_inflow = _uniform_int(float(u[t, 1]), low, high)
        weather.append(w)
        inflow.append(float(max(0.0, raw_inflow + scenario.inflow_offset)))
        noise.append((_uniform_int(float(u[t, 2]), low_n, high_n), _uniform_int(float(u[t, 3]), low_n, high_n)))
    return Exogenous(seed, scenario.name, tuple(weather), tuple(inflow), tuple(noise))


# --------------------------------------------------------------------------- demand and crops


def town_demands(
    cfg: Config, scenario: Scenario, weather: int, noise: tuple[int, int]
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (total, essential, optional) demand per town (SPEC §3.5)."""
    totals, essential, optional = [], [], []
    for i in range(2):
        total = cfg.town_base_demand[i] + cfg.town_weather_extra[weather][i] + noise[i] + scenario.town_demand_offset
        total = max(0.0, total)
        ess = min(total, cfg.essential[i])
        totals.append(total)
        essential.append(ess)
        optional.append(total - ess)
    return (totals[0], totals[1]), (essential[0], essential[1]), (optional[0], optional[1])


def farm_demand(cfg: Config, soil: float, weather: int) -> float:
    """Maximum useful irrigation today (SPEC §3.5), rounded before ``ceil``."""
    raw = cfg.irrigation_to_moisture * (cfg.soil_target - soil - cfg.rain[weather] + cfg.evaporation[weather])
    units = math.ceil(round(raw, cfg.rounding_decimals))
    return float(min(max(units, 0), cfg.farm_demand_cap))


def crop_update(cfg: Config, soil: float, health: float, irrigation: float, weather: int) -> tuple[float, float, float, float]:
    """Return (soil_after, stress, overwet, health_after) for one farm (SPEC §6.3)."""
    soil_after = min(1.0, max(0.0, soil + irrigation / cfg.irrigation_to_moisture + cfg.rain[weather] - cfg.evaporation[weather]))
    threshold = cfg.soil_stress_threshold
    stress = min(1.0, max(0.0, (threshold - soil_after) / threshold))
    overwet = min(1.0, max(0.0, (soil_after - cfg.overwet_threshold) / cfg.overwet_range))
    health_after = min(
        1.0,
        max(0.0, health + cfg.health_daily_growth - cfg.health_stress_penalty * stress - cfg.health_overwet_penalty * overwet),
    )
    return soil_after, stress, overwet, health_after


# --------------------------------------------------------------------------- one-step model


def simulate_day(
    cfg: Config,
    obs: Observation,
    release_fraction: float,
    weights: Sequence[float],
) -> DayResult:
    """Pure one-step model of a day's allocation (SPEC §4 steps 3–7).

    Uses only today's observation; does not mutate anything and draws no random numbers.
    """
    if obs.terminal:
        raise ValueError("cannot simulate a day from the terminal observation")
    if not 0.0 <= release_fraction <= 1.0:
        raise ValueError("release_fraction must lie in [0, 1]")
    tol = cfg.allocation_tolerance
    weights_t = tuple(float(x) for x in weights)
    essential_total = obs.essential_total

    # Step 3-4: essential water first, proportional rationing if physically short.
    if obs.available >= essential_total:
        essential_alloc = obs.essential_demand
        emergency = False
        remaining = obs.available - essential_total
    else:
        scale = obs.available / essential_total if essential_total > 0 else 0.0
        essential_alloc = (obs.essential_demand[0] * scale, obs.essential_demand[1] * scale)
        emergency = (essential_total - obs.available) > tol
        remaining = 0.0

    # Step 5: discretionary water by weighted water-filling.
    disc_demand = obs.discretionary_demand
    budget = min(release_fraction * remaining, sum(disc_demand))
    disc = weighted_water_filling(disc_demand, weights_t, budget, tol)  # type: ignore[arg-type]
    optional_alloc = (disc[0], disc[1])
    irrigation = (disc[2], disc[3])

    # Step 6: reservoir.
    total_allocated = sum(essential_alloc) + sum(disc)
    storage_after = obs.available - total_allocated
    if -tol < storage_after < 0.0:
        storage_after = 0.0

    # Step 7: crops, shortfalls, reward.
    soil_after, stress, overwet, health_after = [], [], [], []
    for i in range(2):
        s, st, ow, h = crop_update(cfg, obs.soil[i], obs.health[i], irrigation[i], obs.weather)
        soil_after.append(s)
        stress.append(st)
        overwet.append(ow)
        health_after.append(h)

    essential_unmet = max(0.0, essential_total - sum(essential_alloc))
    optional_total = sum(obs.optional_demand)
    optional_unmet = max(0.0, optional_total - sum(optional_alloc))
    is_last_day = obs.day == cfg.episode_days - 1
    reward = compute_reward(
        cfg.reward,
        essential_demand=essential_total,
        essential_unmet=essential_unmet,
        optional_demand=optional_total,
        optional_unmet=optional_unmet,
        mean_stress=(stress[0] + stress[1]) / 2.0,
        discretionary_allocated=sum(disc),
        total_allocated=total_allocated,
        spill=obs.spill,
        is_last_day=is_last_day,
        final_mean_health=(health_after[0] + health_after[1]) / 2.0,
        final_storage=storage_after,
    )
    return DayResult(
        release_fraction=float(release_fraction),
        weights=weights_t,  # type: ignore[arg-type]
        emergency=emergency,
        essential_alloc=(float(essential_alloc[0]), float(essential_alloc[1])),
        discretionary_budget=budget,
        optional_alloc=optional_alloc,
        irrigation=irrigation,
        storage_after=storage_after,
        soil_after=(soil_after[0], soil_after[1]),
        stress=(stress[0], stress[1]),
        overwet=(overwet[0], overwet[1]),
        health_after=(health_after[0], health_after[1]),
        essential_unmet=essential_unmet,
        optional_unmet=optional_unmet,
        is_last_day=is_last_day,
        reward=reward,
    )


def build_info(obs: Observation, result: DayResult, action_id: int | None, profile_name: str) -> dict[str, Any]:
    """Flat per-day record (SPEC §14 'info' contents); every value is a scalar."""
    info: dict[str, Any] = {
        "day": obs.day,
        "weather": WEATHER_NAMES[obs.weather],
        "action_id": -1 if action_id is None else action_id,
        "release_fraction": result.release_fraction,
        "profile": profile_name,
        "storage_before_inflow": obs.storage_before_inflow,
        "inflow": obs.inflow,
        "spill": obs.spill,
        "available": obs.available,
        "town_demand_A": obs.town_demand[0],
        "town_demand_B": obs.town_demand[1],
        "essential_demand_A": obs.essential_demand[0],
        "essential_demand_B": obs.essential_demand[1],
        "optional_demand_A": obs.optional_demand[0],
        "optional_demand_B": obs.optional_demand[1],
        "farm_demand_A": obs.farm_demand[0],
        "farm_demand_B": obs.farm_demand[1],
        "essential_alloc_A": result.essential_alloc[0],
        "essential_alloc_B": result.essential_alloc[1],
        "discretionary_budget": result.discretionary_budget,
        "optional_alloc_A": result.optional_alloc[0],
        "optional_alloc_B": result.optional_alloc[1],
        "irrigation_A": result.irrigation[0],
        "irrigation_B": result.irrigation[1],
        "discretionary_allocated": result.discretionary_allocated,
        "total_allocated": result.total_allocated,
        "storage_after": result.storage_after,
        "soil_before_A": obs.soil[0],
        "soil_before_B": obs.soil[1],
        "soil_after_A": result.soil_after[0],
        "soil_after_B": result.soil_after[1],
        "health_before_A": obs.health[0],
        "health_before_B": obs.health[1],
        "health_after_A": result.health_after[0],
        "health_after_B": result.health_after[1],
        "stress_A": result.stress[0],
        "stress_B": result.stress[1],
        "overwet_A": result.overwet[0],
        "overwet_B": result.overwet[1],
        "essential_unmet": result.essential_unmet,
        "optional_unmet": result.optional_unmet,
        "emergency_shortfall": int(result.emergency),
    }
    info.update(result.reward.as_dict())
    info["reward"] = result.reward.total
    return info


def check_invariants(cfg: Config, obs: Observation, result: DayResult) -> None:
    """Raise :class:`InvariantViolation` if any accounting rule of SPEC §4 fails."""
    tol = cfg.invariant_tolerance
    problems: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    cap = cfg.capacity
    require(-tol <= obs.storage_before_inflow <= cap + tol, "storage before inflow out of [0, capacity]")
    require(-tol <= obs.available <= cap + tol, "available out of [0, capacity]")
    require(-tol <= result.storage_after <= cap + tol, "storage after allocation out of [0, capacity]")
    require(obs.spill >= -tol, "negative spill")
    require(
        abs(obs.available + obs.spill - (obs.storage_before_inflow + obs.inflow)) <= tol,
        "available + spill != storage_before_inflow + inflow",
    )
    pairs = list(zip(result.essential_alloc, obs.essential_demand))
    pairs += list(zip(result.optional_alloc, obs.optional_demand))
    pairs += list(zip(result.irrigation, obs.farm_demand))
    for alloc, demand in pairs:
        require(-tol <= alloc <= demand + tol, f"allocation {alloc} outside [0, demand {demand}]")
    require(result.total_allocated <= obs.available + tol, "allocated more than available")
    require(
        abs(result.storage_after - (obs.available - result.total_allocated)) <= tol,
        "storage_after != available - allocated",
    )
    if obs.available >= obs.essential_total:
        require(result.essential_unmet <= tol, "essential shortfall although essential demand was feasible")
        require(not result.emergency, "emergency flagged although essential demand was feasible")
    if result.emergency:
        require(result.discretionary_allocated <= tol, "discretionary water allocated during an emergency")
    remaining = max(0.0, obs.available - sum(result.essential_alloc))
    require(
        result.discretionary_allocated <= result.release_fraction * remaining + tol,
        "discretionary release exceeds the chosen fraction",
    )
    for value in result.soil_after + result.health_after + result.stress + result.overwet:
        require(-tol <= value <= 1.0 + tol, "soil/health/stress/overwet outside [0, 1]")
    r = result.reward
    parts = r.essential + r.urban + r.stress + r.release + r.spill + r.terminal
    require(abs(parts - r.total) <= 1e-12, "reward components do not sum to the reward")
    if problems:
        raise InvariantViolation(f"day {obs.day}: " + "; ".join(problems))


# --------------------------------------------------------------------------- environment


class WaterEnv:
    """30-day reservoir-allocation environment.

    ``reset(seed, scenario) -> Observation``
    ``step(action_id) -> (next_observation, reward, done, info)``
    ``observe_full() -> Observation`` (today's values only)
    ``observe() -> int`` (tabular state index, SPEC §6.2)
    """

    def __init__(self, cfg: Config, check: bool = True) -> None:
        self.cfg = cfg
        self.check = check
        self._exo: Exogenous | None = None
        self._scenario: Scenario | None = None
        self._obs: Observation | None = None
        self._day = 0
        self._storage = 0.0
        self._soil = (0.0, 0.0)
        self._health = (0.0, 0.0)
        self._done = True

    # ---------------------------------------------------------------- public API

    @property
    def scenario(self) -> Scenario:
        if self._scenario is None:
            raise RuntimeError("call reset() first")
        return self._scenario

    @property
    def exogenous(self) -> Exogenous:
        """Pre-generated episode conditions. For diagnostics/tests only; agents must not read it."""
        if self._exo is None:
            raise RuntimeError("call reset() first")
        return self._exo

    @property
    def done(self) -> bool:
        return self._done

    def reset(self, seed: int, scenario: str = "normal") -> Observation:
        cfg = self.cfg
        self._scenario = cfg.scenario(scenario)
        self._exo = generate_exogenous(cfg, self._scenario, int(seed))
        self._day = 0
        self._storage = cfg.initial_storage
        self._soil = cfg.initial_soil
        self._health = cfg.initial_health
        self._done = False
        self._obs = self._prepare_day()
        return self._obs

    def observe_full(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("call reset() first")
        return self._obs

    def observe(self) -> int:
        return encode_state(self.cfg, self.observe_full())

    def step(self, action_id: int) -> tuple[Observation, float, bool, dict[str, Any]]:
        fraction, profile = action_parameters(self.cfg, action_id)
        return self._advance(fraction, profile.weights, action_id, profile.name)

    def step_diagnostic(
        self, release_fraction: float, weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0), label: str = "diagnostic"
    ) -> tuple[Observation, float, bool, dict[str, Any]]:
        """Advance with an arbitrary release fraction (e.g. 0.0 for the essential-only replay).

        This is a diagnostic instrument **outside the 15-action MDP** (SPEC §8.3);
        agents and baselines must use :meth:`step`.
        """
        return self._advance(float(release_fraction), tuple(weights), None, label)

    # ---------------------------------------------------------------- internals

    def _advance(
        self, fraction: float, weights: Sequence[float], action_id: int | None, profile_name: str
    ) -> tuple[Observation, float, bool, dict[str, Any]]:
        if self._done or self._obs is None:
            raise RuntimeError("episode is over; call reset()")
        obs = self._obs
        result = simulate_day(self.cfg, obs, fraction, weights)
        if self.check:
            check_invariants(self.cfg, obs, result)
        info = build_info(obs, result, action_id, profile_name)

        self._storage = result.storage_after
        self._soil = result.soil_after
        self._health = result.health_after
        self._day += 1
        self._done = self._day >= self.cfg.episode_days
        info["done"] = int(self._done)
        self._obs = self._terminal_observation(obs.weather) if self._done else self._prepare_day()
        return self._obs, result.reward.total, self._done, info

    def _prepare_day(self) -> Observation:
        cfg, exo, scenario = self.cfg, self.exogenous, self.scenario
        t = self._day
        weather = exo.weather[t]
        inflow = exo.inflow[t]
        total = self._storage + inflow
        available = min(cfg.capacity, total)
        spill = max(0.0, total - cfg.capacity)
        town_total, essential, optional = town_demands(cfg, scenario, weather, exo.town_noise[t])
        farms = (farm_demand(cfg, self._soil[0], weather), farm_demand(cfg, self._soil[1], weather))
        return Observation(
            day=t,
            weather=weather,
            storage_before_inflow=self._storage,
            inflow=inflow,
            spill=spill,
            available=available,
            town_demand=town_total,
            essential_demand=essential,
            optional_demand=optional,
            farm_demand=farms,
            soil=self._soil,
            health=self._health,
            rain=cfg.rain[weather],
            evaporation=cfg.evaporation[weather],
        )

    def _terminal_observation(self, last_weather: int) -> Observation:
        """Documented terminal observation (SPEC §6.1); never used for bootstrapping."""
        return Observation(
            day=self.cfg.episode_days,
            weather=last_weather,
            storage_before_inflow=self._storage,
            inflow=0.0,
            spill=0.0,
            available=self._storage,
            town_demand=(0.0, 0.0),
            essential_demand=(0.0, 0.0),
            optional_demand=(0.0, 0.0),
            farm_demand=(0.0, 0.0),
            soil=self._soil,
            health=self._health,
            rain=0.0,
            evaporation=0.0,
            terminal=True,
        )
