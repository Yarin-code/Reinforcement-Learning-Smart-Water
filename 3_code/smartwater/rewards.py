"""Reward function (SPEC §6.4). Every component is kept separately for logging."""

from __future__ import annotations

from dataclasses import dataclass

from .config import RewardWeights


@dataclass(frozen=True)
class RewardBreakdown:
    """Signed contributions; ``total`` is their exact sum."""

    essential: float
    urban: float
    stress: float
    release: float
    spill: float
    terminal: float

    @property
    def total(self) -> float:
        return self.essential + self.urban + self.stress + self.release + self.spill + self.terminal

    def as_dict(self, prefix: str = "r_") -> dict[str, float]:
        return {
            f"{prefix}essential": self.essential,
            f"{prefix}urban": self.urban,
            f"{prefix}stress": self.stress,
            f"{prefix}release": self.release,
            f"{prefix}spill": self.spill,
            f"{prefix}terminal": self.terminal,
        }


REWARD_COMPONENTS: tuple[str, ...] = ("essential", "urban", "stress", "release", "spill", "terminal")


def compute_reward(
    w: RewardWeights,
    *,
    essential_demand: float,
    essential_unmet: float,
    optional_demand: float,
    optional_unmet: float,
    mean_stress: float,
    discretionary_allocated: float,
    total_allocated: float,
    spill: float,
    is_last_day: bool,
    final_mean_health: float,
    final_storage: float,
) -> RewardBreakdown:
    essential_shortfall_frac = essential_unmet / max(1.0, essential_demand)
    urban_shortfall_frac = optional_unmet / max(1.0, optional_demand)
    released = discretionary_allocated if w.release_penalty_basis == "discretionary" else total_allocated
    terminal = 0.0
    if is_last_day:
        terminal = (
            w.terminal_health * final_mean_health
            + w.terminal_storage * final_storage / w.terminal_storage_normalizer
        )
    return RewardBreakdown(
        essential=-w.w_essential * essential_shortfall_frac,
        urban=-w.w_urban * urban_shortfall_frac,
        stress=-w.w_stress * mean_stress,
        release=-w.w_release * released / w.release_normalizer,
        spill=-w.w_spill * spill / w.spill_normalizer,
        terminal=terminal,
    )
