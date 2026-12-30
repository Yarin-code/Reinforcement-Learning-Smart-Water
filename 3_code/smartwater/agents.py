"""Tabular Q-Learning and SARSA, implemented from scratch (SPEC §7; course Lecture 6).

Both agents keep a Q-table ``Q[s, a]`` (initialised to zero), visit counts ``N(s)`` and
``N(s, a)``, and their own seeded random generator for exploration and tie-breaking.

* Q-Learning (off-policy TD control):
  ``Q[s,a] += alpha * (r + gamma * max_a' Q[s',a'] - Q[s,a])``
* SARSA (on-policy TD control):
  ``Q[s,a] += alpha * (r + gamma * Q[s',a'] - Q[s,a])`` with a' the next action actually
  chosen by the behaviour policy (the caller must carry it into the next step).
* On a terminal transition both use the target ``r`` (no bootstrapping).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import Policy
from .config import Config
from .environment import Observation
from .state_encoding import encode_state, n_states

ALGORITHMS: tuple[str, ...] = ("qlearning", "sarsa")


def model_base(path: str | Path) -> Path:
    """Model path without its ``.npz``/``.json`` extension.

    Model names contain dots (e.g. ``qlearning_a0.1_g0.97_s11``), so ``Path.with_suffix``
    must not be used: it would treat ``.1_g0.97_s11`` as an extension.
    """
    p = Path(path)
    return p.with_name(p.name[: -len(p.suffix)]) if p.suffix in (".npz", ".json") else p


def model_files(path: str | Path) -> tuple[Path, Path]:
    base = model_base(path)
    return base.with_name(base.name + ".npz"), base.with_name(base.name + ".json")


@dataclass(frozen=True)
class EpsilonSchedule:
    """Linear decay from ``start`` to ``end`` over the first ``decay_fraction`` of episodes, then constant."""

    start: float
    end: float
    decay_fraction: float
    episodes: int

    def __post_init__(self) -> None:
        if not (0.0 <= self.end <= self.start <= 1.0):
            raise ValueError("need 0 <= epsilon_end <= epsilon_start <= 1")
        if not 0.0 < self.decay_fraction <= 1.0 or self.episodes < 1:
            raise ValueError("decay_fraction must lie in (0, 1] and episodes >= 1")

    @property
    def decay_episodes(self) -> int:
        return max(1, round(self.decay_fraction * self.episodes))

    def value(self, episode: int) -> float:
        if episode >= self.decay_episodes:
            return self.end
        return self.start + (self.end - self.start) * episode / self.decay_episodes


class TabularAgent:
    algorithm = "tabular"

    def __init__(self, n_states: int, n_actions: int, alpha: float, gamma: float, seed: int) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must lie in (0, 1]")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.seed = int(seed)
        self.q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.state_visits = np.zeros(n_states, dtype=np.int64)
        self.sa_visits = np.zeros((n_states, n_actions), dtype=np.int64)
        self.updates = 0
        self.rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- acting

    def greedy_action(self, state: int, rng: np.random.Generator | None = None) -> int:
        """argmax_a Q[state, a]; ties are broken uniformly at random with ``rng`` (default: own RNG)."""
        row = self.q[state]
        ties = np.flatnonzero(row == row.max())
        if len(ties) == 1:
            return int(ties[0])
        return int((rng or self.rng).choice(ties))

    def select_action(self, state: int, epsilon: float) -> int:
        """epsilon-greedy (Lecture 2). With epsilon = 0 no exploratory draw is ever made."""
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(state)

    def record_visit(self, state: int, action: int) -> None:
        self.state_visits[state] += 1
        self.sa_visits[state, action] += 1

    # ---------------------------------------------------------------- learning

    def td_target(self, reward: float, next_state: int | None, done: bool, next_action: int | None) -> float:
        raise NotImplementedError

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int | None,
        done: bool,
        next_action: int | None = None,
    ) -> float:
        """Apply one TD update and return the TD error."""
        target = self.td_target(reward, next_state, done, next_action)
        error = target - self.q[state, action]
        self.q[state, action] += self.alpha * error
        self.updates += 1
        return float(error)

    # ---------------------------------------------------------------- coverage

    def coverage(self) -> dict[str, Any]:
        visited_states = int(np.count_nonzero(self.state_visits))
        visited_pairs = int(np.count_nonzero(self.sa_visits))
        return {
            "states_visited": visited_states,
            "share_states_visited": visited_states / self.n_states,
            "state_action_pairs_visited": visited_pairs,
            "share_state_action_pairs_visited": visited_pairs / (self.n_states * self.n_actions),
            "share_pairs_visited_within_visited_states": visited_pairs / max(1, visited_states * self.n_actions),
            "states_visited_at_least_30_times": int(np.count_nonzero(self.state_visits >= 30)),
            "total_decisions": int(self.state_visits.sum()),
        }

    # ---------------------------------------------------------------- persistence

    def save(self, path: str | Path, metadata: dict[str, Any]) -> tuple[Path, Path]:
        """Write ``<path>.npz`` (Q, N(s), N(s,a)) and ``<path>.json`` (metadata)."""
        npz, meta = model_files(path)
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, q=self.q, state_visits=self.state_visits, sa_visits=self.sa_visits)
        payload = {
            "algorithm": self.algorithm,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "agent_seed": self.seed,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "updates": self.updates,
            "coverage": self.coverage(),
            **metadata,
        }
        meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return npz, meta


class QLearningAgent(TabularAgent):
    algorithm = "qlearning"

    def td_target(self, reward: float, next_state: int | None, done: bool, next_action: int | None) -> float:
        if done:
            return float(reward)
        if next_state is None:
            raise ValueError("next_state is required for a non-terminal transition")
        return float(reward + self.gamma * self.q[next_state].max())


class SarsaAgent(TabularAgent):
    algorithm = "sarsa"

    def td_target(self, reward: float, next_state: int | None, done: bool, next_action: int | None) -> float:
        if done:
            return float(reward)
        if next_state is None or next_action is None:
            raise ValueError("SARSA needs the next state and the next action actually chosen")
        return float(reward + self.gamma * self.q[next_state, next_action])


def make_agent(algorithm: str, n_states: int, n_actions: int, alpha: float, gamma: float, seed: int) -> TabularAgent:
    if algorithm == "qlearning":
        return QLearningAgent(n_states, n_actions, alpha, gamma, seed)
    if algorithm == "sarsa":
        return SarsaAgent(n_states, n_actions, alpha, gamma, seed)
    raise ValueError(f"unknown algorithm '{algorithm}'; choose from {ALGORITHMS}")


def load_agent(path: str | Path, cfg: Config | None = None) -> tuple[TabularAgent, dict[str, Any]]:
    """Load ``<path>.npz`` + ``<path>.json``; checks table sizes against ``cfg`` if given."""
    npz_path, json_path = model_files(path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    arrays = np.load(npz_path)
    agent = make_agent(meta["algorithm"], meta["n_states"], meta["n_actions"], meta["alpha"], meta["gamma"], meta["agent_seed"])
    agent.q = arrays["q"].astype(np.float64)
    agent.state_visits = arrays["state_visits"].astype(np.int64)
    agent.sa_visits = arrays["sa_visits"].astype(np.int64)
    agent.updates = int(meta.get("updates", 0))
    if agent.q.shape != (agent.n_states, agent.n_actions):
        raise ValueError("Q-table shape does not match its metadata")
    if cfg is not None:
        if agent.n_states != n_states(cfg) or agent.n_actions != cfg.n_actions:
            raise ValueError("model was trained for a different state/action space than this config")
        label = cfg.raw.get("config_label")
        if meta.get("config_label") not in (None, label):
            raise ValueError(f"model trained with config '{meta.get('config_label')}', evaluating with '{label}'")
    return agent, meta


class GreedyAgentPolicy(Policy):
    """Primary RL evaluation policy (SPEC §7): greedy on the frozen Q-table, epsilon = 0.

    Ties are broken by a generator seeded with (``evaluation_policy_seed``, episode seed),
    independent of the agent's training RNG. Q and the visit counts are only read. For
    each decision it reports whether the state, and the chosen state-action pair, were
    ever visited during training (coverage diagnostics).
    """

    UNTRIED_MODES: tuple[str, ...] = ("allow", "mask")
    UNSEEN_MODES: tuple[str, ...] = ("random", "heuristic")

    def __init__(self, cfg: Config, agent: TabularAgent, name: str, untried: str = "allow", unseen: str = "random") -> None:
        """``untried`` and ``unseen`` are the Study 2 evaluation modes (docs/STUDY2_PROTOCOL.md).

        * ``untried="allow"`` (Study 1): argmax over all 15 actions. An action never tried in training keeps
          Q = 0, which beats every tried action whose learned value is negative (optimistic initial values).
        * ``untried="mask"``: argmax over the actions tried in training in this state only.
        * ``unseen`` applies to states never visited in training, where every action is untried:
          ``"random"`` keeps Study 1 behaviour (all Q = 0, so a seeded random tie-break);
          ``"heuristic"`` uses the ``heuristic_rule`` baseline's action instead.

        The defaults reproduce Study 1 exactly.
        """
        if untried not in self.UNTRIED_MODES or unseen not in self.UNSEEN_MODES:
            raise ValueError(f"unknown evaluation mode untried={untried!r}, unseen={unseen!r}")
        self.cfg = cfg
        self.agent = agent
        self.name = name
        self.untried = untried
        self.unseen = unseen
        self.base_seed = cfg.seeds.evaluation_policy_seed
        self.rng = np.random.default_rng([self.base_seed, 0])
        self._fallback = None
        if unseen == "heuristic":
            from .baselines import HeuristicRulePolicy

            self._fallback = HeuristicRulePolicy(cfg)
        self._last: dict[str, Any] = {}

    def reset(self, episode_seed: int) -> None:
        self.rng = np.random.default_rng([self.base_seed, int(episode_seed)])

    def act(self, obs: Observation) -> int:
        state = encode_state(self.cfg, obs)
        seen = bool(self.agent.state_visits[state] > 0)
        tried = self.agent.sa_visits[state] > 0
        fallback_used = False
        if not seen and self._fallback is not None:
            action = self._fallback.act(obs)
            fallback_used = True
        elif self.untried == "mask" and tried.any():
            row = np.where(tried, self.agent.q[state], -np.inf)
            ties = np.flatnonzero(row == row.max())
            action = int(ties[0]) if len(ties) == 1 else int(self.rng.choice(ties))
        else:
            action = self.agent.greedy_action(state, rng=self.rng)
        self._last = {
            "state_index": state,
            "state_seen_in_training": int(seen),
            "action_tried_in_training": int(self.agent.sa_visits[state, action] > 0),
        }
        if self.untried != "allow" or self.unseen != "random":
            self._last["fallback_used"] = int(fallback_used)
        return action

    def decision_info(self) -> dict[str, Any]:
        return self._last
