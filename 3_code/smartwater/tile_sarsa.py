"""Linear semi-gradient SARSA with tile coding (Study 3, docs/STUDY3_PROTOCOL.md §3; Lecture 7 pp. 23-26).

Action-out linear model: ``W`` has one weight row per action (shape ``(n_actions, n_features)``, float64, zeros)
and ``Q_w(s, a) = sum(W[a, F(s)])`` over the 24 active features F(s). One-step SARSA update::

    delta = r - Q_w(s, a)                              (terminal: no bootstrap)
    delta = r + gamma * Q_w(s', a') - Q_w(s, a)        (a' = the next action actually executed, chosen first)
    W[a, F(s)] += (alpha_effective / 24) * delta

so one update moves Q_w(s, a) by exactly ``alpha_effective * delta``. Only the chosen action's active weights change.

Models are stored as ``<base>.npz`` (weights and visit counts, no pickle) plus ``<base>.json`` (metadata); the
algorithm name ``tile_sarsa`` makes the tabular ``agents.load_agent`` refuse them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .agents import model_files
from .baselines import Policy
from .config import Config
from .environment import Observation
from .state_encoding import encode_state
from .tile_coding import SCHEMA_VERSION, TileCoder

ALGORITHM = "tile_sarsa"
MODEL_FORMAT = "study3-tile-sarsa-npz-v1"


class TileSarsaAgent:
    algorithm = ALGORITHM

    def __init__(self, coder: TileCoder, n_actions: int, alpha_effective: float, gamma: float, seed: int) -> None:
        if not 0.0 < alpha_effective <= 1.0:
            raise ValueError("alpha_effective must lie in (0, 1]")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        self.coder = coder
        self.n_actions = int(n_actions)
        self.n_features = coder.n_features
        self.n_active = coder.n_active
        self.alpha_effective = float(alpha_effective)
        self.alpha_per_feature = self.alpha_effective / self.n_active
        self.gamma = float(gamma)
        self.seed = int(seed)
        self.w = np.zeros((self.n_actions, self.n_features), dtype=np.float64)
        # number of updates each (action, feature) weight received / decisions in which a feature was active
        self.feature_action_visits = np.zeros((self.n_actions, self.n_features), dtype=np.int64)
        self.feature_visits = np.zeros(self.n_features, dtype=np.int64)
        self.updates = 0
        self.rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- values and acting

    def features(self, obs: Observation) -> np.ndarray:
        return self.coder.active(obs)

    def q_values(self, x: np.ndarray) -> np.ndarray:
        """Q_w(s, a) for all actions, given the active feature indices x."""
        return self.w[:, x].sum(axis=1)

    def greedy_from_q(self, q: np.ndarray, rng: np.random.Generator | None = None) -> int:
        ties = np.flatnonzero(q == q.max())
        if len(ties) == 1:
            return int(ties[0])
        return int((rng or self.rng).choice(ties))

    def select_action(self, q: np.ndarray, epsilon: float) -> int:
        """epsilon-greedy with the agent's own generator (same draw order as the tabular agents)."""
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_from_q(q)

    # ---------------------------------------------------------------- learning

    def td_error(self, x: np.ndarray, action: int, reward: float, done: bool,
                 x_next: np.ndarray | None = None, next_action: int | None = None) -> float:
        """delta computed from the current weights (call before :meth:`apply`)."""
        q = float(self.w[action, x].sum())
        if done:
            return float(reward) - q
        if x_next is None or next_action is None:
            raise ValueError("SARSA needs the next features and the next action actually chosen")
        return float(reward) + self.gamma * float(self.w[next_action, x_next].sum()) - q

    def apply(self, x: np.ndarray, action: int, delta: float) -> None:
        """W[a, x] += (alpha_effective / n_active) * delta; x must be the distinct active indices."""
        self.w[action, x] += self.alpha_per_feature * delta
        self.feature_action_visits[action, x] += 1
        self.updates += 1

    def update(self, x: np.ndarray, action: int, reward: float, done: bool,
               x_next: np.ndarray | None = None, next_action: int | None = None) -> float:
        delta = self.td_error(x, action, reward, done, x_next, next_action)
        self.apply(x, action, delta)
        return delta

    def record_visit(self, x: np.ndarray) -> None:
        self.feature_visits[x] += 1

    # ---------------------------------------------------------------- diagnostics

    def coverage(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "features": self.n_features,
            "features_visited": int(np.count_nonzero(self.feature_visits)),
            "action_feature_pairs_updated": int(np.count_nonzero(self.feature_action_visits)),
            "total_decisions": int(self.feature_visits.sum() // self.n_active),
            "groups": [],
        }
        offsets = list(self.coder.group_offsets) + [self.n_features]
        for g, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            out["groups"].append({
                "group": g,
                "features": hi - lo,
                "features_visited": int(np.count_nonzero(self.feature_visits[lo:hi])),
                "action_feature_pairs_updated": int(np.count_nonzero(self.feature_action_visits[:, lo:hi])),
            })
        return out

    def weights_hash(self) -> str:
        return array_hash(self.w, self.feature_action_visits, self.feature_visits)

    # ---------------------------------------------------------------- persistence

    def save(self, path: str | Path, metadata: dict[str, Any]) -> tuple[Path, Path]:
        npz, meta = model_files(path)
        npz.parent.mkdir(parents=True, exist_ok=True)
        if not np.isfinite(self.w).all():
            raise FloatingPointError("refusing to save non-finite weights")
        np.savez_compressed(npz, weights=self.w, feature_action_visits=self.feature_action_visits,
                            feature_visits=self.feature_visits)
        schema = self.coder.schema()
        payload = {
            "model_format": MODEL_FORMAT,
            "algorithm": self.algorithm,
            "alpha_effective": self.alpha_effective,
            "alpha_per_feature": self.alpha_per_feature,
            "gamma": self.gamma,
            "agent_seed": self.seed,
            "n_actions": self.n_actions,
            "n_features": self.n_features,
            "n_active": self.n_active,
            "weights_shape": list(self.w.shape),
            "weights_dtype": str(self.w.dtype),
            "feature_schema": schema,
            "feature_schema_hash": self.coder.schema_hash(),
            "updates": self.updates,
            "coverage": self.coverage(),
            "model_hash": self.weights_hash(),
            **metadata,
        }
        meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return npz, meta


def array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()[:24]


def load_tile_agent(path: str | Path, cfg: Config) -> tuple[TileSarsaAgent, dict[str, Any]]:
    """Load and validate a tile SARSA model; refuses anything malformed, corrupt or built for other features."""
    npz_path, json_path = model_files(path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if meta.get("model_format") != MODEL_FORMAT or meta.get("algorithm") != ALGORITHM:
        raise ValueError(f"{json_path} is not a Study 3 tile SARSA model")
    schema = meta.get("feature_schema") or {}
    if schema.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"feature schema {schema.get('schema_version')!r} != {SCHEMA_VERSION!r}")
    coder = TileCoder(cfg, schema.get("input_mode", "raw"))
    if coder.schema() != schema or coder.schema_hash() != meta.get("feature_schema_hash"):
        raise ValueError("stored feature schema does not match the feature map built from this config")
    if meta.get("n_actions") != cfg.n_actions or meta.get("n_features") != coder.n_features:
        raise ValueError("model sizes do not match this config")
    label = cfg.raw.get("config_label")
    if meta.get("config_label") not in (None, label):
        raise ValueError(f"model trained with config '{meta.get('config_label')}', evaluating with '{label}'")
    with np.load(npz_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"weights", "feature_action_visits", "feature_visits"}:
            raise ValueError(f"unexpected arrays in {npz_path}: {arrays.files}")
        w = arrays["weights"]
        fav = arrays["feature_action_visits"]
        fv = arrays["feature_visits"]
    shape = (cfg.n_actions, coder.n_features)
    if w.shape != shape or fav.shape != shape or fv.shape != (coder.n_features,):
        raise ValueError("stored arrays have the wrong shape")
    if w.dtype != np.float64 or fav.dtype != np.int64 or fv.dtype != np.int64:
        raise ValueError("stored arrays have the wrong dtype")
    if not np.isfinite(w).all():
        raise ValueError("stored weights are not finite")
    if (fav < 0).any() or (fv < 0).any():
        raise ValueError("negative visit counts")
    agent = TileSarsaAgent(coder, cfg.n_actions, meta["alpha_effective"], meta["gamma"], meta["agent_seed"])
    agent.w = w.copy()
    agent.feature_action_visits = fav.copy()
    agent.feature_visits = fv.copy()
    agent.updates = int(meta.get("updates", 0))
    if agent.weights_hash() != meta.get("model_hash"):
        raise ValueError("model hash mismatch: weights or counts were changed or corrupted")
    agent.w.setflags(write=False)  # a loaded model is frozen: evaluation cannot change it
    agent.feature_action_visits.setflags(write=False)
    agent.feature_visits.setflags(write=False)
    return agent, meta


class GreedyTilePolicy(Policy):
    """Greedy (epsilon = 0) on frozen tile weights; no masking, no fallback, no learning.

    Ties are broken by a generator seeded with (``evaluation_policy_seed``, episode seed), as for the tabular
    ``GreedyAgentPolicy``. Per decision it reports tile-coverage diagnostics (protocol §8) and, as a common
    diagnostic with the tabular agents, the tabular state index of the observation.
    """

    def __init__(self, cfg: Config, agent: TileSarsaAgent, name: str) -> None:
        self.cfg = cfg
        self.agent = agent
        self.name = name
        self.base_seed = cfg.seeds.evaluation_policy_seed
        self.rng = np.random.default_rng([self.base_seed, 0])
        self._last: dict[str, Any] = {}

    def reset(self, episode_seed: int) -> None:
        self.rng = np.random.default_rng([self.base_seed, int(episode_seed)])

    def act(self, obs: Observation) -> int:
        x = self.agent.features(obs)
        q = self.agent.q_values(x)
        action = self.agent.greedy_from_q(q, rng=self.rng)
        unseen_for_action = int(np.count_nonzero(self.agent.feature_action_visits[action, x] == 0))
        self._last = {
            "state_index": encode_state(self.cfg, obs),
            "tile_q_selected": float(q[action]),
            "tile_q_abs_max": float(np.abs(q).max()),
            "tile_n_ties": int(np.count_nonzero(q == q.max())),
            "tile_active_unseen_for_action": unseen_for_action,
            "tile_action_all_unseen": int(unseen_for_action == self.agent.n_active),
            "tile_all_features_unseen": int(not (self.agent.feature_visits[x] > 0).any()),
            "tile_any_feature_unseen": int((self.agent.feature_visits[x] == 0).any()),
        }
        return action

    def decision_info(self) -> dict[str, Any]:
        return self._last
