"""Perfect-foresight reference for Study 2 (docs/STUDY2_PROTOCOL.md): how much room for improvement exists?

For each seed, a beam search plans all 30 days **knowing the seed's future weather, inflow and demand** (it reads
the pre-generated exogenous inputs, like the essential-only counterfactual does). No real policy can do this, so the
result is a *ceiling indicator*, not a competitor.

Search: start from day 1; on each day expand every kept partial plan with all 15 actions, drop plans that reach the
same rounded state (storage, soil, health), and keep the ``beam`` best by discounted reward so far (gamma_ref = 0.97).
Beam search may miss the true optimum, so the reported value is a lower bound of the perfect-foresight optimum; it
is also never reported below the best of the six baselines on that seed (``max`` with their returns), because a
perfect-foresight planner could always copy a baseline.

Example::

    python -m smartwater.oracle --config configs/study2.json --scenario drought --episodes 200 --seed-start 21000 --out outputs/study2/oracle
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

from .baselines import make_baselines
from .cli import add_config_args, config_from_args, guard_seeds
from .config import Config
from .environment import WaterEnv
from .evaluate import run_episode


def plan_episode(cfg: Config, scenario: str, seed: int, beam: int = 50) -> tuple[float, list[int]]:
    """Best discounted return found with perfect foresight, and its action sequence."""
    gamma = cfg.reference_gamma
    root = WaterEnv(cfg, check=False)
    root.reset(seed, scenario)
    plans = [(0.0, [], root)]
    for day in range(cfg.episode_days):
        children: dict[tuple, tuple[float, list[int], WaterEnv]] = {}
        for value, actions, env in plans:
            for a in range(cfg.n_actions):
                child = copy.copy(env)
                _, reward, _, _ = child.step(a)
                v = value + gamma ** day * reward
                key = (round(child._storage, 3), round(child._soil[0], 4), round(child._soil[1], 4),
                       round(child._health[0], 4), round(child._health[1], 4))
                if key not in children or children[key][0] < v:
                    children[key] = (v, actions + [a], child)
        plans = sorted(children.values(), key=lambda p: p[0], reverse=True)[:beam]
    best = plans[0]
    return best[0], best[1]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--beam", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("outputs/study2/oracle"))
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    guard_seeds(cfg, seeds, allow_test=False)  # a diagnostic: never on test seeds
    scenarios = list(cfg.scenarios) if args.scenario == "all" else [args.scenario]
    args.out.mkdir(parents=True, exist_ok=True)
    baselines = make_baselines(cfg)
    env = WaterEnv(cfg)
    for sc in scenarios:
        rows = []
        t0 = time.time()
        for seed in seeds:
            beam_value, actions = plan_episode(cfg, sc, seed, args.beam)
            best_b, best_name = -float("inf"), ""
            for name, pol in baselines.items():
                ret = sum(cfg.reference_gamma ** r["day"] * r["reward"] for r in run_episode(env, pol, seed, sc))
                if ret > best_b:
                    best_b, best_name = ret, name
            rows.append({"scenario": sc, "seed": seed, "beam_value": beam_value, "best_baseline_on_seed": best_name,
                         "best_baseline_value_on_seed": best_b, "perfect_foresight_value": max(beam_value, best_b),
                         "actions": " ".join(map(str, actions))})
        with open(args.out / f"oracle_{sc}.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        mean = sum(r["perfect_foresight_value"] for r in rows) / len(rows)
        print(f"{sc}: perfect-foresight mean {mean:.3f} over {len(rows)} seeds ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
