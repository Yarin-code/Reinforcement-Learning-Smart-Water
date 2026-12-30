"""Print one 30-day water balance under uniformly random actions (Phase 1 check).

Example::

    python -m smartwater.water_balance --scenario drought --seed 90000
"""

from __future__ import annotations

import argparse

import numpy as np

from .actions import action_label
from .cli import add_config_args, config_from_args, guard_seeds
from .environment import WaterEnv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--scenario", default="normal")
    parser.add_argument("--seed", type=int, default=90000, help="episode seed (environment)")
    parser.add_argument("--action-seed", type=int, default=0, help="seed of the random action generator")
    parser.add_argument("--allow-test-seeds", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    guard_seeds(cfg, [args.seed], args.allow_test_seeds)

    env = WaterEnv(cfg)
    env.reset(args.seed, args.scenario)
    rng = np.random.default_rng(args.action_seed)
    header = (
        f"{'day':>3} {'weather':>7} {'store0':>7} {'inflow':>6} {'spill':>6} {'avail':>7} "
        f"{'ess':>6} {'opt':>6} {'farm':>6} {'store1':>7} {'soilA':>5} {'soilB':>5} {'emg':>3} "
        f"{'reward':>7}  action"
    )
    print(f"scenario={args.scenario} seed={args.seed} config={cfg.source} overrides={list(cfg.overrides)}")
    print(header)
    total = 0.0
    done = False
    while not done:
        action = int(rng.integers(cfg.n_actions))
        _, reward, done, i = env.step(action)
        total += reward
        print(
            f"{i['day']:>3} {i['weather']:>7} {i['storage_before_inflow']:>7.1f} {i['inflow']:>6.0f} "
            f"{i['spill']:>6.1f} {i['available']:>7.1f} "
            f"{i['essential_alloc_A'] + i['essential_alloc_B']:>6.1f} "
            f"{i['optional_alloc_A'] + i['optional_alloc_B']:>6.1f} "
            f"{i['irrigation_A'] + i['irrigation_B']:>6.1f} {i['storage_after']:>7.1f} "
            f"{i['soil_after_A']:>5.2f} {i['soil_after_B']:>5.2f} {i['emergency_shortfall']:>3} "
            f"{reward:>7.3f}  {action:>2} {action_label(cfg, action)}"
        )
    obs = env.observe_full()
    print(f"undiscounted return = {total:.4f}; final storage = {obs.storage_before_inflow:.1f}; "
          f"final health = ({obs.health[0]:.3f}, {obs.health[1]:.3f})")


if __name__ == "__main__":
    main()
