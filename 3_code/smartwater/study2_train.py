"""Train Study 2 variants in parallel (docs/STUDY2_PROTOCOL.md).

Each variant is (algorithm, alpha, gamma, episodes, epsilon_start, training scenario) and is trained once per
training seed with ``train.train_agent`` (the same code as Study 1). Models are named
``{algo}_a{alpha}_g{gamma}_e{episodes}_eps{eps}_{normal|mixed}_s{seed}`` and saved with their learning curves.

Stages::

    python -m smartwater.study2_train --stage B --seeds 16 17 18 19 20 --out outputs/study2/models
    python -m smartwater.study2_train --stage C --seeds 16 17 18 19 20 --out outputs/study2/models
    python -m smartwater.study2_train --stage D --algo sarsa --scenario mixed --seeds 16 17 18 19 20 --out outputs/study2/models
    python -m smartwater.study2_train --stage final --algo sarsa --alpha 0.01 --episodes 32000 --eps 0.5 --scenario mixed --seeds 21 22 23 24 25 26 27 28 29 30 --out outputs/study2/final_models
"""
from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .config import load_config
from .evaluate import write_csv
from .train import train_agent

ALL = ("normal", "drought", "heatwave", "urban_demand_spike")
CONFIG = "configs/study2.json"


def name_of(algo: str, alpha: float, gamma: float, episodes: int, eps: float, scen: str, seed: int) -> str:
    return f"{algo}_a{alpha:g}_g{gamma:g}_e{episodes}_eps{eps:g}_{scen}_s{seed}"


def run_one(spec: tuple) -> str:
    algo, alpha, gamma, episodes, eps, scen, seed, out = spec
    cfg = load_config(CONFIG)
    name = name_of(algo, alpha, gamma, episodes, eps, scen, seed)
    path = Path(out) / name
    if path.with_suffix(".npz").exists():
        return f"{name} exists"
    scenarios = ALL if scen == "mixed" else ("normal",)
    run = train_agent(cfg, algo, episodes, seed, alpha, gamma, eps, 0.05, 0.80, scenarios)
    run.agent.save(path, {"name": name, "study": 2, **run.metadata})
    write_csv(Path(out) / f"{name}_curve.csv", run.curve)
    return f"{name} {run.metadata['runtime_seconds']} s"


def specs(args: argparse.Namespace) -> list[tuple]:
    out = []
    if args.stage == "B":  # training scenario x episodes, gamma 0.97 for both algorithms
        for algo, scen, ep in itertools.product(("qlearning", "sarsa"), ("normal", "mixed"), (8000, 32000)):
            out += [(algo, 0.01, 0.97, ep, 0.5, scen, s) for s in args.seeds]
    elif args.stage == "C":  # Q-Learning at Study 1's gamma 0.90, for the discount comparison (not selectable)
        for scen, ep in itertools.product(("normal", "mixed"), (8000, 32000)):
            out += [("qlearning", 0.01, 0.90, ep, 0.5, scen, s) for s in args.seeds]
    elif args.stage == "D":  # small search on the better training scenario of Stage B
        for alpha, ep, eps in itertools.product((0.005, 0.01, 0.02), (8000, 32000), (0.5, 1.0)):
            out += [(args.algo, alpha, 0.97, ep, eps, args.scenario, s) for s in args.seeds]
    else:  # final models with the selected settings
        out += [(args.algo, args.alpha, 0.97, args.episodes, args.eps, args.scenario, s) for s in args.seeds]
    return [(*s, args.out) for s in out]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("B", "C", "D", "final"), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--algo", choices=("qlearning", "sarsa"))
    ap.add_argument("--scenario", choices=("normal", "mixed"))
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--episodes", type=int, default=8000)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    todo = specs(args)
    with ProcessPoolExecutor(args.workers) as pool:
        for msg in pool.map(run_one, todo):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
