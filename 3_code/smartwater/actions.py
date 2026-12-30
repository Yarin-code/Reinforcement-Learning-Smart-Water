"""The 15-action space and deterministic weighted water-filling (SPEC §5)."""

from __future__ import annotations

from typing import Sequence

from .config import Config, Profile

RECIPIENTS: tuple[str, ...] = ("town_A_optional", "town_B_optional", "farm_A", "farm_B")


def n_actions(cfg: Config) -> int:
    return cfg.n_actions


def encode_action(cfg: Config, release_index: int, profile_index: int) -> int:
    """``action_id = n_profiles * release_index + profile_index`` (5 * r + p by default)."""
    n_p = len(cfg.profiles)
    if not 0 <= release_index < len(cfg.release_fractions):
        raise ValueError(f"release_index {release_index} out of range")
    if not 0 <= profile_index < n_p:
        raise ValueError(f"profile_index {profile_index} out of range")
    return n_p * release_index + profile_index


def decode_action(cfg: Config, action_id: int) -> tuple[int, int]:
    """Inverse of :func:`encode_action`; raises on invalid IDs."""
    if isinstance(action_id, bool) or int(action_id) != action_id:
        raise ValueError(f"action_id must be an integer, got {action_id!r}")
    action_id = int(action_id)
    if not 0 <= action_id < cfg.n_actions:
        raise ValueError(f"action_id {action_id} outside 0..{cfg.n_actions - 1}")
    return divmod(action_id, len(cfg.profiles))


def action_parameters(cfg: Config, action_id: int) -> tuple[float, Profile]:
    """Return (release fraction, profile) for an action ID."""
    r, p = decode_action(cfg, action_id)
    return cfg.release_fractions[r], cfg.profiles[p]


def action_label(cfg: Config, action_id: int) -> str:
    fraction, profile = action_parameters(cfg, action_id)
    return f"{int(round(fraction * 100))}%_{profile.name}"


def weighted_water_filling(
    demands: Sequence[float],
    weights: Sequence[float],
    budget: float,
    tol: float = 1e-8,
    max_passes: int = 50,
) -> tuple[float, ...]:
    """Split ``budget`` among recipients in proportion to ``weight * unmet demand``.

    Each recipient is capped at its demand; whatever a capped recipient cannot use
    is redistributed among the others with the same rule. Every pass either spends
    the whole remaining budget or saturates at least one recipient, so the loop
    ends after at most ``len(demands) + 1`` passes. Unused budget is simply not
    allocated (it stays in the reservoir).
    """
    if len(demands) != len(weights):
        raise ValueError("demands and weights must have the same length")
    if any(d < 0 for d in demands):
        raise ValueError("demands must be non-negative")
    if any(w <= 0 for w in weights):
        raise ValueError("weights must be positive")
    alloc = [0.0] * len(demands)
    remaining = min(max(0.0, float(budget)), float(sum(demands)))
    for _ in range(max_passes):
        if remaining <= tol:
            break
        unmet = [d - a for d, a in zip(demands, alloc)]
        scores = [w * u if u > tol else 0.0 for w, u in zip(weights, unmet)]
        total_score = sum(scores)
        if total_score <= 0.0:
            break
        given = 0.0
        for i, score in enumerate(scores):
            if score == 0.0:
                continue
            share = min(remaining * score / total_score, unmet[i])
            alloc[i] += share
            given += share
        remaining -= given
    # Guard against floating-point drift: never exceed demand, never go negative.
    return tuple(min(max(a, 0.0), float(d)) for a, d in zip(alloc, demands))
