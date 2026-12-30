"""Rule-based baselines (SPEC §8.1).

Every policy exposes ``reset(episode_seed)`` and ``act(observation) -> action_id``.
Policies only receive the current day's :class:`Observation`; they have no access
to the environment object, so they cannot read future exogenous values or
consume environmental randomness. Policies that need randomness own a separate
generator seeded by (``baseline_policy_seed``, episode seed).
"""

from __future__ import annotations

import numpy as np

from .actions import action_parameters, encode_action
from .config import HOT, Config
from .environment import Observation, simulate_day

_REWARD_TIE_TOL = 1e-12


class Policy:
    name: str = "policy"
    uses_model: bool = False  # True if the policy queries the one-step simulation model

    def reset(self, episode_seed: int) -> None:  # noqa: D401 - default: stateless
        """Prepare for a new episode."""

    def act(self, obs: Observation) -> int:
        raise NotImplementedError

    def decision_info(self) -> dict:
        """Extra per-decision columns for the daily trace (e.g. RL coverage flags)."""
        return {}


class FixedActionPolicy(Policy):
    def __init__(self, cfg: Config, name: str, action_id: int) -> None:
        action_parameters(cfg, action_id)  # validates the ID
        self.name = name
        self.action_id = action_id

    def act(self, obs: Observation) -> int:
        return self.action_id


class RandomPolicy(Policy):
    name = "random_policy"

    def __init__(self, cfg: Config, base_seed: int | None = None) -> None:
        self.n_actions = cfg.n_actions
        self.base_seed = cfg.seeds.baseline_policy_seed if base_seed is None else base_seed
        self.rng = np.random.default_rng([self.base_seed, 0])

    def reset(self, episode_seed: int) -> None:
        self.rng = np.random.default_rng([self.base_seed, int(episode_seed)])

    def act(self, obs: Observation) -> int:
        return int(self.rng.integers(self.n_actions))


class HeuristicRulePolicy(Policy):
    """Transparent rule (SPEC §8.1); thresholds re-use the state-bin thresholds.

    * release 65 % if the weather is hot and available water is in the lowest
      reservoir bin (< 350 by default), otherwise 100 %;
    * agriculture_priority if any farm's current soil is below the stress
      threshold (0.40), otherwise balanced.
    """

    name = "heuristic_rule"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        fractions = cfg.release_fractions
        self.full = fractions.index(1.0)
        self.conservative = fractions.index(0.65)
        names = [p.name for p in cfg.profiles]
        self.balanced = names.index("balanced")
        self.agriculture = names.index("agriculture_priority")
        self.low_reservoir = cfg.bins.reservoir[0]
        self.dry_soil = cfg.soil_stress_threshold

    def act(self, obs: Observation) -> int:
        release = self.conservative if (obs.weather == HOT and obs.available < self.low_reservoir) else self.full
        profile = self.agriculture if min(obs.soil) < self.dry_soil else self.balanced
        return encode_action(self.cfg, release, profile)


class MyopicGreedyPolicy(Policy):
    """Best *immediate* reward among the 15 actions, using the one-step model.

    Uses only today's observation and the pure function :func:`simulate_day`;
    it never sees future weather, inflow or demand and never mutates the
    environment. Ties are broken by its own seeded generator.
    """

    name = "myopic_greedy"
    uses_model = True

    def __init__(self, cfg: Config, base_seed: int | None = None) -> None:
        self.cfg = cfg
        self.base_seed = cfg.seeds.baseline_policy_seed if base_seed is None else base_seed
        self.rng = np.random.default_rng([self.base_seed, 1, 0])
        self._params = [action_parameters(cfg, a) for a in range(cfg.n_actions)]

    def reset(self, episode_seed: int) -> None:
        self.rng = np.random.default_rng([self.base_seed, 1, int(episode_seed)])

    def immediate_rewards(self, obs: Observation) -> list[float]:
        return [simulate_day(self.cfg, obs, f, p.weights).reward.total for f, p in self._params]

    def act(self, obs: Observation) -> int:
        rewards = self.immediate_rewards(obs)
        best = max(rewards)
        ties = [a for a, r in enumerate(rewards) if r >= best - _REWARD_TIE_TOL]
        return int(ties[0] if len(ties) == 1 else self.rng.choice(ties))


BASELINE_NAMES: tuple[str, ...] = (
    "balanced_full",
    "balanced_conservative",
    "urban_full",
    "random_policy",
    "heuristic_rule",
    "myopic_greedy",
)


def make_baselines(cfg: Config) -> dict[str, Policy]:
    """The six SPEC §8.1 baselines, keyed by name."""
    balanced = [p.name for p in cfg.profiles].index("balanced")
    urban = [p.name for p in cfg.profiles].index("urban_priority")
    full = cfg.release_fractions.index(1.0)
    conservative = cfg.release_fractions.index(0.65)
    policies: list[Policy] = [
        FixedActionPolicy(cfg, "balanced_full", encode_action(cfg, full, balanced)),
        FixedActionPolicy(cfg, "balanced_conservative", encode_action(cfg, conservative, balanced)),
        FixedActionPolicy(cfg, "urban_full", encode_action(cfg, full, urban)),
        RandomPolicy(cfg),
        HeuristicRulePolicy(cfg),
        MyopicGreedyPolicy(cfg),
    ]
    return {p.name: p for p in policies}


def make_constant_policies(cfg: Config) -> dict[str, Policy]:
    """All 15 constant-action policies, named ``const_XX_<label>`` (diagnostic, SPEC §8.2)."""
    from .actions import action_label

    return {
        f"const_{a:02d}_{action_label(cfg, a)}": FixedActionPolicy(cfg, f"const_{a:02d}_{action_label(cfg, a)}", a)
        for a in range(cfg.n_actions)
    }
