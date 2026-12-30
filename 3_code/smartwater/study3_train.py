"""Study 3 training (docs/STUDY3_PROTOCOL.md §3, §7): tile SARSA and the matched tabular SARSA control.

* Tile SARSA uses :func:`train_tile_sarsa` below. Its loop mirrors ``train.train_agent`` exactly (episode seeds
  ``1,000,000 * t + i``, epsilon schedule, order of the agent's random draws, next action chosen before the update
  and carried forward), so tile and tabular runs with the same training seed see identical training conditions.
* The matched tabular SARSA control is trained by the unchanged ``train.train_agent``.
* Optional greedy checkpoints are evaluated on development seeds 51000-51099 only (diagnostic; they only read the
  weights, so training is bit-identical with or without them).

Stages (from ``3_code/``)::

    python -m smartwater.study3_train smoke  --out outputs/study3/smoke/models
    python -m smartwater.study3_train screen --workers 4 --out outputs/study3/models/screen
    python -m smartwater.study3_train coarse --alpha 0.05 --workers 3 --out outputs/study3/models/coarse
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .agents import EpsilonSchedule, GreedyAgentPolicy
from .config import Config, load_config
from .environment import WaterEnv
from .evaluate import evaluate_policies, git_commit, source_hash, write_csv
from .tile_coding import TileCoder
from .tile_sarsa import GreedyTilePolicy, TileSarsaAgent
from .train import config_hash, train_agent

CONFIG = "configs/study3.json"
PROTOCOL_RECORD = Path("outputs/study3/protocol_record.json")


def study3_settings(cfg: Config) -> dict[str, Any]:
    s = cfg.raw.get("study3")
    if not s:
        raise SystemExit("this is not the Study 3 configuration (configs/study3.json)")
    return s


def check_training_seed(cfg: Config, seed: int, stage: str = "screen") -> None:
    """Gate A stages train only on seeds 31-33; the Gate B ``final`` stage trains only on the confirmatory seeds
    41-50, and only after the Gate B pre-registration has been frozen and verifies."""
    s3 = study3_settings(cfg)
    if stage == "final":
        if seed not in s3["confirmatory_training_seeds"]:
            raise SystemExit(f"final models use only the confirmatory seeds {s3['confirmatory_training_seeds']}")
        from .study3_gate_b import verify_freeze_record

        verify_freeze_record()
        return
    if seed not in s3["gate_a_training_seeds"]:
        raise SystemExit(f"training seed {seed} is not allowed in Gate A (allowed: {s3['gate_a_training_seeds']})")


def protocol_sha() -> str | None:
    if PROTOCOL_RECORD.exists():
        return json.loads(PROTOCOL_RECORD.read_text(encoding="utf-8")).get("sha256")
    return None


# --------------------------------------------------------------------------- tile SARSA training loop


def train_tile_sarsa(
    cfg: Config,
    episodes: int,
    training_seed: int,
    alpha_effective: float,
    gamma: float | None = None,
    epsilon_start: float = 0.50,
    epsilon_end: float = 0.05,
    decay_fraction: float = 0.80,
    input_mode: str = "raw",
    scenario: str = "normal",
    on_checkpoint: Callable[[int, TileSarsaAgent], None] | None = None,
    checkpoints: Sequence[int] = (),
    env: WaterEnv | None = None,
) -> tuple[TileSarsaAgent, list[dict[str, Any]], dict[str, Any]]:
    """Run one-step linear semi-gradient SARSA; return (agent, per-episode curve, metadata)."""
    if training_seed not in cfg.seeds.training:
        raise ValueError(f"training seed {training_seed} is not one of the configured training seeds {cfg.seeds.training}")
    if scenario != "normal":
        raise ValueError("Study 3 trains on the normal scenario only")
    gamma = cfg.gamma if gamma is None else gamma
    schedule = EpsilonSchedule(epsilon_start, epsilon_end, decay_fraction, episodes)
    env = env or WaterEnv(cfg)
    coder = TileCoder(cfg, input_mode)
    agent = TileSarsaAgent(coder, cfg.n_actions, alpha_effective, gamma, training_seed)
    curve: list[dict[str, Any]] = []
    marks = set(int(c) for c in checkpoints)
    callback_seconds = 0.0
    started = time.perf_counter()

    def checkpoint(done_episodes: int) -> None:
        nonlocal callback_seconds
        if on_checkpoint is not None and done_episodes in marks:
            t0 = time.perf_counter()
            on_checkpoint(done_episodes, agent)
            callback_seconds += time.perf_counter() - t0

    checkpoint(0)
    for episode in range(episodes):
        epsilon = schedule.value(episode)
        env_seed = cfg.seeds.training_episode_seed(training_seed, episode)
        obs = env.reset(env_seed, scenario)
        x = agent.features(obs)
        action = agent.select_action(agent.q_values(x), epsilon)
        rewards: list[float] = []
        abs_td = 0.0
        done = False
        while not done:
            agent.record_visit(x)
            obs, reward, done, _ = env.step(action)
            rewards.append(reward)
            if done:
                abs_td += abs(agent.update(x, action, reward, True))
                break
            x_next = agent.features(obs)
            next_action = agent.select_action(agent.q_values(x_next), epsilon)  # chosen once, before the update
            abs_td += abs(agent.update(x, action, reward, False, x_next, next_action))
            x, action = x_next, next_action
        row = {
            "episode": episode,
            "scenario": scenario,
            "env_seed": env_seed,
            "epsilon": epsilon,
            "undiscounted_return": sum(rewards),
            "discounted_return_ref": sum(cfg.reference_gamma**t * r for t, r in enumerate(rewards)),
            "mean_abs_td_error": abs_td / len(rewards),
        }
        if episode % 100 == 99 or episode == episodes - 1:
            row["features_visited"] = int(np.count_nonzero(agent.feature_visits))
            row["max_abs_weight"] = float(np.abs(agent.w).max())
        curve.append(row)
        if not np.isfinite(row["mean_abs_td_error"]):
            raise FloatingPointError(f"non-finite TD error in episode {episode}")
        checkpoint(episode + 1)
    if not np.isfinite(agent.w).all():
        raise FloatingPointError("weights contain NaN or infinite values")
    metadata = {
        "experiment": "study3-primary-normal",
        "input_mode": input_mode,
        "training_scenarios": [scenario],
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
        "source_hash": source_hash(),
        "protocol_sha256": protocol_sha(),
        "git_commit": git_commit(),
        "runtime_seconds": round(time.perf_counter() - started - callback_seconds, 2),
        "checkpoint_callback_seconds": round(callback_seconds, 2),
    }
    return agent, curve, metadata


# --------------------------------------------------------------------------- greedy checkpoints (development seeds)


def development_seeds(cfg: Config) -> list[int]:
    lo, hi = study3_settings(cfg)["development_smoke"]
    return list(range(lo, hi + 1))


def greedy_checkpoint(cfg: Config, policy, scenarios: Sequence[str] = ("normal", "drought")) -> dict[str, float]:
    """Mean greedy returns on the development seeds (no counterfactual needed)."""
    out: dict[str, float] = {}
    seeds = development_seeds(cfg)
    for sc in scenarios:
        res = evaluate_policies(cfg, {policy.name: policy}, sc, seeds, include_essential_only=False,
                                trace_sink=lambda rows: None)
        vals = [s["discounted_return_ref"] for s in res.summaries]
        out[f"{sc}_greedy_discounted_return_ref"] = float(np.mean(vals))
    return out


# --------------------------------------------------------------------------- jobs


def name_of(kind: str, alpha: float, episodes: int, eps: float, seed: int) -> str:
    if kind == "qlearning":
        return f"qlearning_a{alpha:g}_g0.97_e{episodes}_eps{eps:g}_normal_s{seed}"
    if kind == "tabular":
        return f"sarsa_a{alpha:g}_g0.97_e{episodes}_eps{eps:g}_normal_s{seed}"
    mode = "coarse" if kind == "tile_coarse" else "raw"
    return f"tile_sarsa_a{alpha:g}_g0.97_e{episodes}_eps{eps:g}_{mode}_s{seed}"


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Train one model (tile raw / tile coarse / tabular), with optional greedy checkpoints; save everything."""
    cfg = load_config(spec.get("config", CONFIG))
    s3 = study3_settings(cfg)
    check_training_seed(cfg, spec["seed"], spec.get("stage", "screen"))
    kind, alpha, episodes, seed = spec["kind"], spec["alpha"], spec["episodes"], spec["seed"]
    eps = s3["epsilon"]
    out = Path(spec["out"])
    name = name_of(kind, alpha, episodes, eps["start"], seed)
    if (out / f"{name}.npz").exists():
        return {"name": name, "status": "exists"}
    marks = [c for c in spec.get("checkpoints", []) if c <= episodes]
    ck_rows: list[dict[str, Any]] = []
    trace_memory = bool(spec.get("trace_memory"))  # tracemalloc slows Python ~5x: smoke runs only
    if trace_memory:
        tracemalloc.start()
    if kind in ("tabular", "qlearning"):
        def on_ck(k: int, agent) -> None:
            if k in marks:
                pol = GreedyAgentPolicy(cfg, agent, name)
                ck_rows.append({"name": name, "episodes_completed": k, **greedy_checkpoint(cfg, pol)})

        every = 8000 if episodes >= 8000 else episodes
        algo = "qlearning" if kind == "qlearning" else "sarsa"
        run = train_agent(cfg, algo, episodes, seed, alpha, cfg.gamma, eps["start"], eps["end"],
                          eps["decay_fraction"], ("normal",), checkpoint_every=every if marks else None,
                          on_checkpoint=on_ck if marks else None)
        role = "matched_tabular_control" if algo == "sarsa" else "secondary_qlearning_control"
        if spec.get("stage") == "final":
            role = f"gate_b_final_{algo}"
        meta = {"name": name, "study": 3, "role": role, "source_hash": source_hash(),
                "protocol_sha256": protocol_sha(), **run.metadata}
        if not np.isfinite(run.agent.q).all():
            raise FloatingPointError("non-finite Q-table")
        run.agent.save(out / name, meta)
        curve = run.curve
        summary = {"q_abs_max": float(np.abs(run.agent.q).max()), "coverage": run.agent.coverage()}
    else:
        mode = "coarse" if kind == "tile_coarse" else "raw"

        def on_ck(k: int, agent: TileSarsaAgent) -> None:
            pol = GreedyTilePolicy(cfg, agent, name)
            ck_rows.append({"name": name, "episodes_completed": k, **greedy_checkpoint(cfg, pol)})

        agent, curve, md = train_tile_sarsa(cfg, episodes, seed, alpha, cfg.gamma, eps["start"], eps["end"],
                                            eps["decay_fraction"], mode, on_checkpoint=on_ck if marks else None,
                                            checkpoints=marks)
        role = "diagnostic_coarse_control" if mode == "coarse" else ("smoke" if spec.get("smoke") else "screening")
        if spec.get("stage") == "final":
            role = "gate_b_final_tile_sarsa"
        meta = {"name": name, "study": 3, "role": role, **md}
        agent.save(out / name, meta)
        summary = {"max_abs_weight": float(np.abs(agent.w).max()), "coverage": agent.coverage(),
                   "model_hash": agent.weights_hash()}
    peak = 0
    if trace_memory:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    write_csv(out / f"{name}_curve.csv", curve)
    if ck_rows:
        write_csv(out / f"{name}_checkpoints.csv", ck_rows)
    last = curve[-1000:] if len(curve) >= 1000 else curve
    return {
        "name": name, "kind": kind, "alpha": alpha, "seed": seed, "episodes": episodes, "status": "trained",
        "runtime_seconds": meta["runtime_seconds"],
        "peak_traced_memory_mb": round(peak / 2**20, 1) if trace_memory else None,
        "last_episodes_mean_behaviour_return": float(np.mean([r["discounted_return_ref"] for r in last])),
        "last_episodes_mean_abs_td": float(np.mean([r["mean_abs_td_error"] for r in last])),
        **summary,
    }


def jobs_for(args: argparse.Namespace, cfg: Config) -> list[dict[str, Any]]:
    s3 = study3_settings(cfg)
    out = str(args.out)
    if args.stage == "smoke":
        n, a, seed = s3["smoke_episodes"], s3["smoke_alpha_effective"], 31
        mem = not args.no_trace_memory
        return [{"kind": "tile", "alpha": a, "episodes": n, "seed": seed, "out": out, "smoke": True, "trace_memory": mem},
                {"kind": "tabular", "alpha": s3["tabular_sarsa_alpha"], "episodes": n, "seed": seed, "out": out,
                 "trace_memory": mem}]
    seeds = s3["screening_training_seeds"]
    n = s3["episodes"]
    ck = s3["checkpoints"] if not args.no_checkpoints else []
    if args.stage == "screen":
        jobs = [{"kind": "tile", "alpha": a, "episodes": n, "seed": t, "out": out, "checkpoints": ck}
                for a in s3["screen_alpha_effective"] for t in seeds]
        jobs += [{"kind": "tabular", "alpha": s3["tabular_sarsa_alpha"], "episodes": n, "seed": t, "out": out,
                  "checkpoints": ck} for t in seeds]
        return jobs
    if args.stage == "final":
        from .study3_gate_b import verify_freeze_record

        rec = verify_freeze_record()
        fz = rec["frozen_settings"]
        seeds_f = s3["confirmatory_training_seeds"]
        jobs = []
        for kind, alpha in (("tile", fz["tile_alpha_effective"]), ("tabular", fz["tabular_sarsa_alpha"]),
                            ("qlearning", fz["tabular_qlearning_alpha"])):
            jobs += [{"kind": kind, "alpha": alpha, "episodes": fz["episodes"], "seed": t, "out": out,
                      "checkpoints": ck, "stage": "final"} for t in seeds_f]
        return jobs
    if args.stage == "coarse":
        if args.alpha is None:
            raise SystemExit("--alpha (the selected tile alpha) is required for the coarse control")
        return [{"kind": "tile_coarse", "alpha": args.alpha, "episodes": n, "seed": t, "out": out, "checkpoints": ck}
                for t in seeds]
    raise SystemExit(f"unknown stage {args.stage}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("smoke", "screen", "coarse", "final"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=None, help="coarse stage: the selected effective alpha")
    ap.add_argument("--workers", type=int, default=2, help="parallel local processes (default 2, at most 4)")
    ap.add_argument("--no-checkpoints", action="store_true")
    ap.add_argument("--no-trace-memory", action="store_true", help="smoke: skip tracemalloc (for timing)")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= 4:
        raise SystemExit("use 1-4 workers (protocol: bounded local CPU use)")
    if protocol_sha() is None:
        raise SystemExit(f"{PROTOCOL_RECORD} is missing: record the protocol before running experiments")
    cfg = load_config(CONFIG)
    jobs = jobs_for(args, cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for res in pool.map(run_job, jobs):
            print(json.dumps({k: v for k, v in res.items() if k != "coverage"}), flush=True)
            results.append(res)
    log = args.out / f"train_log_{args.stage}.json"
    previous = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    log.write_text(json.dumps(previous + [{"stage": args.stage, "workers": args.workers,
                                           "wall_seconds": round(time.perf_counter() - t0, 1),
                                           "results": results}], indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
