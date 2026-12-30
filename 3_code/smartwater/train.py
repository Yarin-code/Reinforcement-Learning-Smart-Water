"""Train a tabular Q-Learning or SARSA agent on the SmartWater environment (SPEC §7).

Training episode i of run ``--seed t`` uses environment seed ``1,000,000 * t + i``,
disjoint from every evaluation seed range. The primary experiment trains on
``normal``; ``--scenarios normal drought heatwave urban_demand_spike`` gives the
separately labelled mixed-scenario experiment (fixed rotation, episode i uses
scenario i mod 4).

Example::

    python -m smartwater.train --algo qlearning --episodes 8000 --seed 11 --config configs/default.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .agents import ALGORITHMS, EpsilonSchedule, TabularAgent, make_agent
from .cli import add_config_args, config_from_args
from .config import Config
from .environment import WaterEnv
from .evaluate import git_commit, write_csv
from .state_encoding import encode_state, n_states


@dataclass
class TrainingRun:
    agent: TabularAgent
    curve: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def experiment_label(scenarios: Sequence[str]) -> str:
    if list(scenarios) == ["normal"]:
        return "primary-normal"
    return "secondary-mixed-scenario" if len(scenarios) > 1 else f"single-{scenarios[0]}"


def config_hash(cfg: Config) -> str:
    return hashlib.sha256(json.dumps(cfg.raw, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def train_agent(
    cfg: Config,
    algorithm: str,
    episodes: int,
    training_seed: int,
    alpha: float = 0.10,
    gamma: float | None = None,
    epsilon_start: float = 0.50,
    epsilon_end: float = 0.05,
    decay_fraction: float = 0.80,
    scenarios: Sequence[str] = ("normal",),
    env: WaterEnv | None = None,
    agent: TabularAgent | None = None,
    checkpoint_every: int | None = None,
    on_checkpoint: Callable[[int, TabularAgent], None] | None = None,
) -> TrainingRun:
    """Run the TD-control training loop and return the agent and its per-episode learning curve.

    If ``on_checkpoint`` is given it is called as ``on_checkpoint(k, agent)`` before the first
    episode (k = 0), after every ``checkpoint_every`` completed episodes and after the last
    one. The callback must only *read* the agent (Phase 4A periodic evaluation); training is
    then bit-identical to a run without checkpoints. Its time is excluded from
    ``runtime_seconds``.
    """
    if training_seed not in cfg.seeds.training:
        raise ValueError(f"training seed {training_seed} is not one of the configured training seeds {cfg.seeds.training}")
    if on_checkpoint is not None and (checkpoint_every is None or checkpoint_every < 1):
        raise ValueError("checkpoint_every must be a positive integer when on_checkpoint is given")
    for name in scenarios:
        cfg.scenario(name)  # validates
    gamma = cfg.gamma if gamma is None else gamma
    schedule = EpsilonSchedule(epsilon_start, epsilon_end, decay_fraction, episodes)
    env = env or WaterEnv(cfg)
    agent = agent or make_agent(algorithm, n_states(cfg), cfg.n_actions, alpha, gamma, training_seed)
    is_sarsa = agent.algorithm == "sarsa"
    run = TrainingRun(agent)
    started = time.perf_counter()
    callback_seconds = 0.0

    def checkpoint(completed: int) -> None:
        nonlocal callback_seconds
        if on_checkpoint is None:
            return
        t0 = time.perf_counter()
        on_checkpoint(completed, agent)
        callback_seconds += time.perf_counter() - t0

    checkpoint(0)
    for episode in range(episodes):
        epsilon = schedule.value(episode)
        scenario = scenarios[episode % len(scenarios)]
        env_seed = cfg.seeds.training_episode_seed(training_seed, episode)
        obs = env.reset(env_seed, scenario)
        state = encode_state(cfg, obs)
        action = agent.select_action(state, epsilon)
        rewards: list[float] = []
        abs_td = 0.0
        done = False
        while not done:
            agent.record_visit(state, action)
            obs, reward, done, _ = env.step(action)
            rewards.append(reward)
            if done:
                abs_td += abs(agent.update(state, action, reward, None, True))
                break
            next_state = encode_state(cfg, obs)
            if is_sarsa:
                next_action = agent.select_action(next_state, epsilon)  # chosen once, carried forward
                abs_td += abs(agent.update(state, action, reward, next_state, False, next_action))
            else:
                abs_td += abs(agent.update(state, action, reward, next_state, False))
                next_action = agent.select_action(next_state, epsilon)
            state, action = next_state, next_action
        run.curve.append({
            "episode": episode,
            "scenario": scenario,
            "env_seed": env_seed,
            "epsilon": epsilon,
            "undiscounted_return": sum(rewards),
            "discounted_return_ref": sum(cfg.reference_gamma**t * r for t, r in enumerate(rewards)),
            "mean_abs_td_error": abs_td / len(rewards),
            "states_visited": int(np.count_nonzero(agent.state_visits)),
        })
        completed = episode + 1
        if on_checkpoint is not None and (completed % checkpoint_every == 0 or completed == episodes):
            checkpoint(completed)
    if not np.isfinite(agent.q).all():
        raise FloatingPointError("Q-table contains NaN or infinite values")

    run.metadata = {
        "experiment": experiment_label(scenarios),
        "training_scenarios": list(scenarios),
        "training_seed": training_seed,
        "episodes": episodes,
        "training_env_seeds": [cfg.seeds.training_episode_seed(training_seed, 0),
                               cfg.seeds.training_episode_seed(training_seed, episodes - 1)],
        "epsilon_schedule": {"start": epsilon_start, "end": epsilon_end, "decay_fraction": decay_fraction,
                             "decay_episodes": schedule.decay_episodes},
        "reference_gamma": cfg.reference_gamma,
        "config_label": cfg.raw.get("config_label"),
        "config_hash": config_hash(cfg),
        "config_source": cfg.source,
        "config_overrides": list(cfg.overrides),
        "git_commit": git_commit(),
        "runtime_seconds": round(time.perf_counter() - started - callback_seconds, 2),
    }
    if on_checkpoint is not None:
        run.metadata["checkpoint_every"] = checkpoint_every
        run.metadata["checkpoint_callback_seconds"] = round(callback_seconds, 2)
    return run


def moving_average(values: Sequence[float], window: int) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= window:
            acc -= values[i - window]
        out.append(acc / min(i + 1, window))
    return out


def default_name(algorithm: str, alpha: float, gamma: float, seed: int, episodes: int, scenarios: Sequence[str]) -> str:
    tag = "normal" if list(scenarios) == ["normal"] else "mixed"
    return f"{algorithm}_a{alpha:g}_g{gamma:g}_s{seed}_e{episodes}_{tag}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--algo", choices=ALGORITHMS, required=True)
    parser.add_argument("--episodes", type=int, default=8000)
    parser.add_argument("--seed", type=int, required=True, help="training seed (one of seeds.training)")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--gamma", type=float, default=None, help="default: config gamma (0.97)")
    parser.add_argument("--epsilon-start", type=float, default=0.50)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--decay-fraction", type=float, default=0.80)
    parser.add_argument("--scenarios", nargs="+", default=["normal"])
    parser.add_argument("--out-dir", default="outputs/models")
    parser.add_argument("--name", default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    gamma = cfg.gamma if args.gamma is None else args.gamma

    run = train_agent(cfg, args.algo, args.episodes, args.seed, args.alpha, gamma, args.epsilon_start,
                      args.epsilon_end, args.decay_fraction, args.scenarios)
    name = args.name or default_name(args.algo, args.alpha, gamma, args.seed, args.episodes, args.scenarios)
    out = Path(args.out_dir)
    npz, meta = run.agent.save(out / name, {"name": name, **run.metadata})
    write_csv(out / f"{name}_curve.csv", run.curve)
    returns = [r["undiscounted_return"] for r in run.curve]
    window = max(1, min(100, len(returns) // 10))
    ma = moving_average(returns, window)
    cov = run.agent.coverage()
    print(f"trained {name}: {args.episodes} episodes in {run.metadata['runtime_seconds']} s "
          f"({run.metadata['experiment']}, env seeds {run.metadata['training_env_seeds'][0]}-{run.metadata['training_env_seeds'][1]})")
    print(f"  moving-average return (window {window}): first {ma[window - 1]:.3f}, last {ma[-1]:.3f}")
    print(f"  states visited {cov['states_visited']} ({cov['share_states_visited']:.1%}); "
          f"state-action pairs {cov['state_action_pairs_visited']} ({cov['share_state_action_pairs_visited']:.1%})")
    print(f"  wrote {npz}, {meta}, {out / f'{name}_curve.csv'}")
    if not args.no_plot:
        from .plots import learning_curves

        path = learning_curves([out / f"{name}_curve.csv"], [name], out / f"{name}_curve.png")
        print(f"  wrote {path}")
    if math.isnan(ma[-1]):
        raise SystemExit("NaN in learning curve")


if __name__ == "__main__":
    main()
