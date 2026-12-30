from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from smartwater.config import Config, load_config
from smartwater.environment import Observation, WaterEnv

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.json"
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
SEED = 90000  # unit-test seed range 90000-90999


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(CONFIG_PATH)


@pytest.fixture()
def env(cfg: Config) -> WaterEnv:
    return WaterEnv(cfg)


def make_obs(**changes) -> Observation:
    """A hand-built normal-weather day; override any field with keyword arguments."""
    base = Observation(
        day=5,
        weather=1,
        storage_before_inflow=300.0,
        inflow=500.0,
        spill=0.0,
        available=800.0,
        town_demand=(180.0, 160.0),
        essential_demand=(120.0, 100.0),
        optional_demand=(60.0, 60.0),
        farm_demand=(70.0, 108.0),
        soil=(0.55, 0.40),
        health=(0.85, 0.85),
        rain=0.02,
        evaporation=0.10,
    )
    return replace(base, **changes)
