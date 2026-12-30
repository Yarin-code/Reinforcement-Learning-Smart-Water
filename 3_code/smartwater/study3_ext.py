"""Study 3 Extension: training budget and learning rate (docs/STUDY3_EXTENSION_PROTOCOL.md).

Same algorithm, features, simulator and reward as Study 3. Nine independent tile-SARSA runs (alpha_eff in
{0.10, 0.15, 0.20} x training seeds 51-53) are trained to 128,000 episodes with an *absolute* epsilon schedule
(0.5 -> 0.05 over episodes 0..25,599, then 0.05: exactly the original 32,000-episode schedule) and frozen snapshots at
32k, 64k and 128k episodes: 27 models. Every snapshot also stores the full resume state (weights, visit counts and the
agent's random-generator state), so an interrupted run continues bit-identically.

Nothing in Study 1-3 is modified: this module only *uses* ``TileCoder``, ``TileSarsaAgent``, ``load_tile_agent``,
``evaluate_policies`` and the Study 3 evaluation helpers.

Commands (from ``3_code/``)::

    python -m smartwater.study3_ext record-protocol
    python -m smartwater.study3_ext train --workers 5
    python -m smartwater.study3_ext verify-control
    python -m smartwater.study3_ext evaluate --workers 4
    python -m smartwater.study3_ext select
    python -m smartwater.study3_ext figures
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .baselines import BASELINE_NAMES, make_baselines
from .config import Config, load_config
from .environment import WaterEnv
from .evaluate import evaluate_policies, git_commit, source_hash, write_csv
from .tile_coding import TileCoder
from .tile_sarsa import GreedyTilePolicy, TileSarsaAgent, load_tile_agent
from .train import config_hash

CONFIG = "configs/study3_extension.json"
PROTOCOL = Path("docs/STUDY3_EXTENSION_PROTOCOL.md")
OUT = Path("outputs/study3_extension")
PROTOCOL_RECORD = OUT / "protocol_record.json"
MODELS = OUT / "models"
RESUME = OUT / "resume"
GATE_B_MANIFEST = Path("outputs/study3/gate_b/frozen_models.json")
SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
PRIMARY = "discounted_return_ref"
SHORTFALL = "avoidable_essential_shortfall_volume"
REFERENCE_BASELINE = "heuristic_rule"  # the original Study 3 safety reference

FORBIDDEN_RANGES: dict[str, tuple[int, int]] = {
    "study1_test": (30000, 30199),
    "study2_test": (60000, 60199),
    "study3_test": (61000, 61999),
    "extension_test_reserved": (62000, 62999),
}


class SeedGuardError(SystemExit):
    pass


def settings(cfg: Config) -> dict[str, Any]:
    s = cfg.raw.get("study3_extension")
    if not s:
        raise SystemExit("not the Study 3 Extension configuration (configs/study3_extension.json)")
    return s


def guard_seeds(cfg: Config, seeds: Sequence[int], mode: str) -> list[int]:
    """Only development (52000-52099) or validation (23000-23199) seeds; every test range is refused."""
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise SeedGuardError("empty or duplicated seed request")
    for name, (lo, hi) in FORBIDDEN_RANGES.items():
        if any(lo <= s <= hi for s in seeds):
            raise SeedGuardError(f"refusing seeds of the {name} range {lo}-{hi}")
    s = settings(cfg)
    if mode not in ("development", "validation"):
        raise SeedGuardError(f"unknown mode {mode!r}: the extension has no confirmation mode")
    lo, hi = s[mode]
    if any(not lo <= x <= hi for x in seeds):
        raise SeedGuardError(f"mode {mode!r} allows only {lo}-{hi}")
    return seeds


def mode_seeds(cfg: Config, mode: str) -> list[int]:
    lo, hi = settings(cfg)[mode]
    return guard_seeds(cfg, list(range(lo, hi + 1)), mode)


def check_training_seed(cfg: Config, seed: int) -> None:
    allowed = settings(cfg)["screening_training_seeds"]
    if seed not in allowed:
        raise SystemExit(f"training seed {seed} not allowed in the extension screening (allowed {allowed}; "
                         "61-70 are reserved for a possible confirmation)")


# --------------------------------------------------------------------------- fixed-horizon epsilon schedule


@dataclass(frozen=True)
class FixedHorizonEpsilon:
    """Linear decay from ``start`` to ``end`` over episodes ``0 .. decay_episodes - 1``, then ``end``.

    Same arithmetic as ``agents.EpsilonSchedule.value``, but the horizon is absolute instead of a fraction of the
    run length, so runs of any length share the first 32,000 episodes' exploration exactly.
    """

    start: float = 0.50
    end: float = 0.05
    decay_episodes: int = 25600

    def __post_init__(self) -> None:
        if not (0.0 <= self.end <= self.start <= 1.0) or self.decay_episodes < 1:
            raise ValueError("bad epsilon schedule")

    def value(self, episode: int) -> float:
        if episode >= self.decay_episodes:
            return self.end
        return self.start + (self.end - self.start) * episode / self.decay_episodes


# --------------------------------------------------------------------------- training with snapshots and resume


def run_name(alpha: float, seed: int) -> str:
    return f"tile_sarsa_a{alpha:g}_g0.97_fixeps_raw_s{seed}"


def snapshot_name(alpha: float, episodes: int, seed: int) -> str:
    return f"tile_sarsa_a{alpha:g}_g0.97_e{episodes}_fixeps_raw_s{seed}"


def protocol_sha() -> str | None:
    return json.loads(PROTOCOL_RECORD.read_text(encoding="utf-8"))["sha256"] if PROTOCOL_RECORD.exists() else None


def train_ext(
    cfg: Config,
    training_seed: int,
    alpha_effective: float,
    total_episodes: int,
    schedule: FixedHorizonEpsilon,
    snapshots: Sequence[int] = (),
    on_snapshot: Callable[[int, TileSarsaAgent, list[dict[str, Any]]], None] | None = None,
    checkpoint_every: int | None = None,
    on_checkpoint: Callable[[int, TileSarsaAgent, list[dict[str, Any]]], None] | None = None,
    resume: tuple[TileSarsaAgent, int, list[dict[str, Any]]] | None = None,
    env: WaterEnv | None = None,
) -> tuple[TileSarsaAgent, list[dict[str, Any]], dict[str, Any]]:
    """The Study 3 tile-SARSA loop (``study3_train.train_tile_sarsa``, statement for statement), with an absolute
    epsilon schedule, snapshot/resume hooks and read-only greedy checkpoints. ``resume`` = (agent, episodes done,
    curve so far). Callbacks only read the agent; their time is excluded from the runtime."""
    if training_seed not in cfg.seeds.training:
        raise ValueError(f"training seed {training_seed} is not one of the configured training seeds")
    scenario = "normal"
    env = env or WaterEnv(cfg)
    if resume is None:
        agent = TileSarsaAgent(TileCoder(cfg, "raw"), cfg.n_actions, alpha_effective, cfg.gamma, training_seed)
        start_episode, curve = 0, []
    else:
        agent, start_episode, curve = resume
        curve = list(curve)
        if agent.alpha_effective != alpha_effective or agent.seed != training_seed:
            raise ValueError("resume state belongs to another run")
    marks = set(int(s) for s in snapshots)
    callback_seconds = 0.0
    started = time.perf_counter()

    def hooks(done_episodes: int) -> None:
        nonlocal callback_seconds
        t0 = time.perf_counter()
        if on_checkpoint is not None and checkpoint_every and done_episodes % checkpoint_every == 0:
            on_checkpoint(done_episodes, agent, curve)
        if on_snapshot is not None and done_episodes in marks:
            on_snapshot(done_episodes, agent, curve)
        callback_seconds += time.perf_counter() - t0

    if start_episode == 0:
        hooks(0)
    for episode in range(start_episode, total_episodes):
        epsilon = schedule.value(episode)
        env_seed = cfg.seeds.training_episode_seed(training_seed, episode)
        obs = env.reset(env_seed, scenario)
        x = agent.features(obs)
        action = agent.select_action(agent.q_values(x), epsilon)
        rewards: list[float] = []
        abs_td = 0.0
        max_td = 0.0
        done = False
        while not done:
            agent.record_visit(x)
            obs, reward, done, _ = env.step(action)
            rewards.append(reward)
            if done:
                td = abs(agent.update(x, action, reward, True))
                abs_td += td
                max_td = max(max_td, td)
                break
            x_next = agent.features(obs)
            next_action = agent.select_action(agent.q_values(x_next), epsilon)  # chosen once, before the update
            td = abs(agent.update(x, action, reward, False, x_next, next_action))
            abs_td += td
            max_td = max(max_td, td)
            x, action = x_next, next_action
        row = {
            "episode": episode,
            "scenario": scenario,
            "env_seed": env_seed,
            "epsilon": epsilon,
            "undiscounted_return": sum(rewards),
            "discounted_return_ref": sum(cfg.reference_gamma**t * r for t, r in enumerate(rewards)),
            "mean_abs_td_error": abs_td / len(rewards),
            "max_abs_td_error": max_td,
        }
        if episode % 100 == 99 or episode == total_episodes - 1:
            row["features_visited"] = int(np.count_nonzero(agent.feature_visits))
            row["max_abs_weight"] = float(np.abs(agent.w).max())
        curve.append(row)
        if not np.isfinite(row["mean_abs_td_error"]):
            raise FloatingPointError(f"non-finite TD error in episode {episode}")
        hooks(episode + 1)
    if not np.isfinite(agent.w).all():
        raise FloatingPointError("weights contain NaN or infinite values")
    metadata = {
        "experiment": "study3-extension-normal",
        "input_mode": "raw",
        "training_scenarios": [scenario],
        "training_seed": training_seed,
        "episodes": total_episodes,
        "epsilon_schedule": {"start": schedule.start, "end": schedule.end, "decay_episodes": schedule.decay_episodes,
                             "decay_fraction": schedule.decay_episodes / 32000, "fixed_horizon": True},
        "reference_gamma": cfg.reference_gamma,
        "config_label": cfg.raw.get("config_label"),
        "config_hash": config_hash(cfg),
        "config_source": cfg.source,
        "source_hash": source_hash(),
        "protocol_sha256": protocol_sha(),
        "git_commit": git_commit(),
        "runtime_seconds_this_session": round(time.perf_counter() - started - callback_seconds, 2),
        "callback_seconds_this_session": round(callback_seconds, 2),
    }
    return agent, curve, metadata


def checkpoint_metrics(cfg: Config, agent: TileSarsaAgent, name: str) -> dict[str, float]:
    """Greedy evaluation on the development seeds, all four scenarios (diagnostic; reads the weights only)."""
    from .study3 import DiagnosticSink

    seeds = mode_seeds(cfg, "development")
    out: dict[str, float] = {}
    pol = GreedyTilePolicy(cfg, agent, name)
    for sc in SCENARIOS:
        sink = DiagnosticSink()
        res = evaluate_policies(cfg, {name: pol}, sc, seeds, include_essential_only=False, trace_sink=sink)
        out[f"{sc}_greedy_discounted_return_ref"] = float(np.mean([s[PRIMARY] for s in res.summaries]))
        diag = list(sink.episode.values())
        out[f"{sc}_q_abs_max"] = max(d["tile_q_abs_max"] for d in diag)
        out[f"{sc}_share_decisions_any_feature_unseen"] = float(np.mean([d["tile_share_decisions_any_feature_unseen"]
                                                                        for d in diag]))
    out["max_abs_weight"] = float(np.abs(agent.w).max())
    out["features_visited"] = int(np.count_nonzero(agent.feature_visits))
    out["action_feature_pairs_updated"] = int(np.count_nonzero(agent.feature_action_visits))
    return out


def _write_gz_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def _read_curve(path: Path) -> list[dict[str, Any]]:
    ints = {"episode", "env_seed", "features_visited"}
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: (int(v) if k in ints else (v if k == "scenario" else float(v)))
                         for k, v in r.items() if v != ""})
    return rows


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Train (or resume) one run to 128k episodes, saving frozen snapshots and resume state at 32k/64k/128k."""
    cfg = load_config(CONFIG)
    s = settings(cfg)
    alpha, seed = float(spec["alpha"]), int(spec["seed"])
    check_training_seed(cfg, seed)
    if alpha not in s["alpha_effective"]:
        raise SystemExit(f"alpha {alpha} not in the frozen grid {s['alpha_effective']}")
    total, snaps = int(s["total_episodes"]), [int(x) for x in s["snapshots"]]
    eps = s["epsilon"]
    schedule = FixedHorizonEpsilon(eps["start"], eps["end"], int(eps["decay_episodes"]))
    name = run_name(alpha, seed)
    MODELS.mkdir(parents=True, exist_ok=True)
    RESUME.mkdir(parents=True, exist_ok=True)
    state_path = RESUME / f"{name}.json"
    ck_rows: list[dict[str, Any]] = []
    resume = None
    prior_runtime = 0.0
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        if st["episodes_completed"] >= total:
            return {"name": name, "status": "complete (skipped)"}
        agent, _ = load_tile_agent(MODELS / st["snapshot"], cfg)
        agent.w = agent.w.copy()  # load_tile_agent freezes arrays; training needs writable copies
        agent.feature_action_visits = agent.feature_action_visits.copy()
        agent.feature_visits = agent.feature_visits.copy()
        agent.rng.bit_generator.state = st["rng_state"]
        if agent.weights_hash() != st["model_hash"]:
            raise SystemExit(f"{name}: resume snapshot does not match its state file")
        resume = (agent, int(st["episodes_completed"]), _read_curve(RESUME / st["curve"]))
        ck_rows = json.loads((RESUME / st["checkpoints"]).read_text(encoding="utf-8"))
        prior_runtime = float(st["runtime_seconds_cumulative"])
    session_start = time.perf_counter()
    cb_time = {"s": 0.0}

    def on_checkpoint(k: int, agent: TileSarsaAgent, curve: list[dict[str, Any]]) -> None:
        t0 = time.perf_counter()
        last = curve[-1000:]
        ck_rows.append({"run": name, "episodes_completed": k, "epsilon_next": schedule.value(k),
                        "behaviour_return_last_1000": float(np.mean([r[PRIMARY] for r in last])) if last else None,
                        "mean_abs_td_last_1000": float(np.mean([r["mean_abs_td_error"] for r in last])) if last else None,
                        "max_abs_td_last_1000": float(max(r["max_abs_td_error"] for r in last)) if last else None,
                        **checkpoint_metrics(cfg, agent, name)})
        cb_time["s"] += time.perf_counter() - t0

    def on_snapshot(k: int, agent: TileSarsaAgent, curve: list[dict[str, Any]]) -> None:
        if k == 0:
            return
        snap = snapshot_name(alpha, k, seed)
        runtime = prior_runtime + (time.perf_counter() - session_start) - cb_time["s"]
        meta = {"name": snap, "study": "3-extension", "role": "screening_snapshot", "run": name,
                "training_seed": seed, "episodes": k, "total_planned_episodes": total,
                "training_scenarios": ["normal"], "input_mode": "raw",
                "epsilon_schedule": {"start": schedule.start, "end": schedule.end,
                                     "decay_episodes": schedule.decay_episodes, "fixed_horizon": True},
                "reference_gamma": cfg.reference_gamma, "config_label": cfg.raw.get("config_label"),
                "config_hash": config_hash(cfg), "config_source": cfg.source, "source_hash": source_hash(),
                "protocol_sha256": protocol_sha(), "git_commit": git_commit(),
                "runtime_seconds": round(runtime, 2),
                "max_abs_weight": float(np.abs(agent.w).max()),
                "mean_abs_td_last_1000": float(np.mean([r["mean_abs_td_error"] for r in curve[-1000:]]))}
        agent.save(MODELS / snap, meta)
        curve_file = f"{name}_curve_upto_{k}.csv.gz"
        _write_gz_csv(RESUME / curve_file, curve)
        ck_file = f"{name}_checkpoints_upto_{k}.json"
        (RESUME / ck_file).write_text(json.dumps(ck_rows, indent=1), encoding="utf-8")
        state_path.write_text(json.dumps({
            "run": name, "episodes_completed": k, "snapshot": snap, "model_hash": agent.weights_hash(),
            "rng_state": agent.rng.bit_generator.state, "updates": agent.updates, "curve": curve_file,
            "checkpoints": ck_file, "runtime_seconds_cumulative": round(runtime, 2)}, indent=1), encoding="utf-8")

    agent, curve, md = train_ext(cfg, seed, alpha, total, schedule, snapshots=snaps, on_snapshot=on_snapshot,
                                 checkpoint_every=int(s["checkpoint_every"]), on_checkpoint=on_checkpoint,
                                 resume=resume)
    final = snapshot_name(alpha, total, seed)
    return {"name": name, "status": "trained" if resume is None else f"resumed from {resume[1]}",
            "final_snapshot": final, "runtime_seconds_total": json.loads(state_path.read_text())["runtime_seconds_cumulative"],
            "max_abs_weight": float(np.abs(agent.w).max()),
            "mean_abs_td_last_1000": float(np.mean([r["mean_abs_td_error"] for r in curve[-1000:]])),
            "behaviour_return_last_1000": float(np.mean([r[PRIMARY] for r in curve[-1000:]]))}


def cmd_train(workers: int) -> None:
    if protocol_sha() is None:
        raise SystemExit("record the extension protocol first")
    verify_protocol()
    cfg = load_config(CONFIG)
    s = settings(cfg)
    jobs = [{"alpha": a, "seed": t} for a in s["alpha_effective"] for t in s["screening_training_seeds"]]
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(run_job, jobs):
            print(json.dumps(res), flush=True)
            results.append(res)
    log = OUT / "train_log.json"
    prev = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    log.write_text(json.dumps(prev + [{"workers": workers, "wall_seconds": round(time.perf_counter() - t0, 1),
                                       "results": results}], indent=1), encoding="utf-8")


def cmd_verify_control() -> dict[str, Any]:
    """Full-scale equivalence check: the original Study 3 trainer (32k episodes, seed 51, alpha 0.10, the original
    80 % schedule) must reproduce the extension's 32k snapshot bit for bit."""
    from .study3_train import train_tile_sarsa

    cfg = load_config(CONFIG)
    agent, _, md = train_tile_sarsa(cfg, 32000, 51, 0.10)
    snap, _ = load_tile_agent(MODELS / snapshot_name(0.10, 32000, 51), cfg)
    out = {"original_trainer_hash": agent.weights_hash(), "extension_snapshot_hash": snap.weights_hash(),
           "identical": agent.weights_hash() == snap.weights_hash(), "runtime_seconds": md["runtime_seconds"]}
    (OUT / "control_equivalence.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------- protocol record


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_protocol() -> dict[str, Any]:
    if PROTOCOL_RECORD.exists():
        raise SystemExit(f"{PROTOCOL_RECORD} exists; the extension protocol is recorded once")
    cfg = load_config(CONFIG)
    rec = {"protocol": PROTOCOL.as_posix(), "sha256": sha256(PROTOCOL), "config": CONFIG,
           "config_sha256": sha256(Path(CONFIG)), "config_hash": config_hash(cfg),
           "feature_schema_hash": TileCoder(cfg).schema_hash(), "source_hash": source_hash(),
           "git_commit": git_commit(), "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "gate_b_manifest_sha256": sha256(GATE_B_MANIFEST),
           "note": "recorded before any extension training or use of seeds 52000-52099 / 23000-23199"}
    OUT.mkdir(parents=True, exist_ok=True)
    PROTOCOL_RECORD.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def verify_protocol() -> dict[str, Any]:
    rec = json.loads(PROTOCOL_RECORD.read_text(encoding="utf-8"))
    if sha256(PROTOCOL) != rec["sha256"] or sha256(Path(CONFIG)) != rec["config_sha256"]:
        raise SystemExit("extension protocol or configuration changed after it was recorded")
    if TileCoder(load_config(CONFIG)).schema_hash() != rec["feature_schema_hash"]:
        raise SystemExit("feature schema changed")
    return rec


# --------------------------------------------------------------------------- evaluation


def verify_gate_b_files() -> list[dict[str, Any]]:
    """The historical Study 3 Gate B models must be byte-identical to their frozen manifest (read-only use)."""
    manifest = json.loads(GATE_B_MANIFEST.read_text(encoding="utf-8"))
    for m in manifest["models"]:
        if sha256(Path(m["npz"])) != m["npz_sha256"] or sha256(Path(m["json"])) != m["json_sha256"]:
            raise SystemExit(f"Study 3 Gate B model {m['name']} differs from its frozen manifest")
    return manifest["models"]


def eval_job(spec: dict[str, Any]) -> dict[str, Any]:
    from .study3 import DiagnosticSink, load_policy, model_state_hash

    cfg = load_config(CONFIG)
    seeds = guard_seeds(cfg, spec["seeds"], "validation")
    t0 = time.perf_counter()
    info: dict[str, Any] = {}
    if spec["model"] is None:
        policies, include_cf, agent = dict(make_baselines(cfg)), True, None
    else:
        pol, meta, agent = load_policy(cfg, Path(spec["model"]))
        policies, include_cf = {pol.name: pol}, False
        info = {"name": pol.name, "algorithm": meta.get("algorithm"), "group": spec["group"],
                "model_path": spec["model"], "hash_before": model_state_hash(agent)}
    sink = DiagnosticSink()
    summaries: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        summaries += evaluate_policies(cfg, policies, sc, seeds, include_essential_only=include_cf,
                                       trace_sink=sink).summaries
    if agent is not None:
        info["hash_after"] = model_state_hash(agent)
        if info["hash_after"] != info["hash_before"]:
            raise RuntimeError(f"evaluation changed {info['name']}")
    for row in summaries:
        row.update(sink.episode.get((row["policy"], row["scenario"], int(row["seed"])), {}))
    info["seconds"] = round(time.perf_counter() - t0, 1)
    actions = {f"{p}|{sc}": dict(sorted(c.items())) for (p, sc), c in sink.actions.items()}
    return {"summaries": summaries, "actions": actions, "info": info}


def cmd_evaluate(workers: int) -> None:
    from .study3 import machine_info, write_episodes

    verify_protocol()
    cfg = load_config(CONFIG)
    s = settings(cfg)
    seeds = mode_seeds(cfg, "validation")
    snaps = [MODELS / snapshot_name(a, k, t) for a in s["alpha_effective"] for k in s["snapshots"]
             for t in s["screening_training_seeds"]]
    missing = [p.name for p in snaps if not (p.parent / f"{p.name}.npz").exists()]
    if missing:
        raise SystemExit(f"missing snapshots: {missing}")
    gate_b = verify_gate_b_files()
    specs = [{"seeds": seeds, "model": None, "group": "baselines"}]
    specs += [{"seeds": seeds, "model": str(p), "group": "extension_snapshot"} for p in snaps]
    specs += [{"seeds": seeds, "model": m["npz"][:-4], "group": "study3_gate_b_reference"} for m in gate_b]
    t0 = time.perf_counter()
    summaries, actions, infos = [], {}, []
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(eval_job, specs):
            summaries += res["summaries"]
            actions.update(res["actions"])
            infos.append(res["info"])
            print(f"evaluated {res['info'].get('name', 'baselines')} in {res['info']['seconds']} s", flush=True)
    verify_gate_b_files()  # still byte-identical afterwards
    d = OUT / "validation"
    d.mkdir(parents=True, exist_ok=True)
    write_episodes(d / "episodes.csv.gz", summaries)
    (d / "action_counts.json").write_text(json.dumps(actions, indent=1), encoding="utf-8")
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "episode_seeds": [seeds[0], seeds[-1]],
            "n_seeds": len(seeds), "scenarios": list(SCENARIOS), "models": infos, "source_hash": source_hash(),
            "git_commit": git_commit(), "protocol_sha256": sha256(PROTOCOL), "config_sha256": sha256(Path(CONFIG)),
            "machine": machine_info(), "wall_seconds": round(time.perf_counter() - t0, 1), "workers": workers,
            "gate_b_models_verified_before_and_after": True,
            "all_models_unchanged_by_evaluation": all(i.get("hash_before") == i.get("hash_after")
                                                      for i in infos if "name" in i)}
    (d / "run_metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {d}/episodes.csv.gz ({len(summaries)} rows) in {meta['wall_seconds']} s")


# --------------------------------------------------------------------------- selection and tables


def config_id(alpha: float, episodes: int) -> str:
    return f"tile_sarsa_a{alpha:g}_g0.97_e{episodes}_fixeps_raw"


def _m(x: Sequence[float]) -> float:
    return float(sum(x) / len(x))


def select(rows: Sequence[dict[str, Any]], s: dict[str, Any]) -> dict[str, Any]:
    """The frozen screening rule (protocol §6)."""
    from .study3 import paired, per_episode, seed_means

    ret, sf = per_episode(rows, PRIMARY), per_episode(rows, SHORTFALL)
    qmax = per_episode(rows, "tile_q_abs_max")
    rule = s["selection"]
    ctrl = config_id(s["control"]["alpha_effective"], s["control"]["episodes"])
    dr, dsf = ret["drought"], sf["drought"]
    ctrl_mean = _m(list(seed_means(dr[ctrl]).values()))
    ctrl_sf = _m(list(seed_means(dsf[ctrl]).values()))
    ref_sf = _m(list(seed_means(dsf[REFERENCE_BASELINE]).values()))
    seeds = s["screening_training_seeds"]
    cands = []
    for a in s["alpha_effective"]:
        for k in s["snapshots"]:
            c = config_id(a, k)
            if c not in dr:
                raise ValueError(f"{c} missing from the evaluation")
            mine = seed_means(dr[c])
            p = paired(mine, seed_means(dr[ctrl]))
            per_run = {t: _m([dr[c][e][t] - dr[ctrl][e][t] for e in dr[c]]) for t in seeds}
            shortfall = _m(list(seed_means(dsf[c]).values()))
            q_abs = max(x for sc in SCENARIOS for v in qmax[sc][c].values() for x in v.values())
            finite = all(math.isfinite(x) for sc in SCENARIOS for v in ret[sc][c].values() for x in v.values())
            row = {"config": c, "alpha_effective": a, "episodes": k, "is_control": c == ctrl,
                   "mean_drought_return": _m(list(mine.values())), "D_vs_control": p["D"], "SE": p["SE"],
                   "ci95": [p["ci95_low"], p["ci95_high"]], "per_run_D_vs_control": per_run,
                   "n_runs_positive": sum(v > 0 for v in per_run.values()),
                   "avoidable_shortfall": shortfall, "control_avoidable_shortfall": ctrl_sf,
                   "heuristic_rule_avoidable_shortfall": ref_sf, "q_abs_max_validation": q_abs, "finite": finite}
            row["crit_gain"] = p["D"] >= rule["min_drought_gain_over_control"]
            row["crit_runs"] = row["n_runs_positive"] >= rule["min_positive_paired_runs"]
            row["crit_heuristic_screen"] = shortfall <= ref_sf + rule["heuristic_screen_tolerance"]
            row["crit_shortfall_vs_control"] = shortfall <= ctrl_sf + rule["max_shortfall_increase_over_control"]
            row["crit_stable"] = finite and q_abs <= rule["q_abs_instability_limit"]
            row["eligible"] = (not row["is_control"]) and all(row[x] for x in (
                "crit_gain", "crit_runs", "crit_heuristic_screen", "crit_shortfall_vs_control", "crit_stable"))
            for sc in SCENARIOS:
                if sc != "drought":
                    q = paired(seed_means(ret[sc][c]), seed_means(ret[sc][ctrl]))
                    row[f"{sc}_D_vs_control"], row[f"{sc}_SE"] = q["D"], q["SE"]
            cands.append(row)
    elig = [r for r in cands if r["eligible"]]
    chosen = None
    if elig:
        top = max(r["mean_drought_return"] for r in elig)
        tied = [r for r in elig if r["mean_drought_return"] == top]  # exact ties only (protocol)
        chosen = min(tied, key=lambda r: (r["episodes"], r["alpha_effective"]))
    return {"control": ctrl, "control_mean_drought_return": ctrl_mean, "control_avoidable_shortfall": ctrl_sf,
            "heuristic_rule_avoidable_shortfall": ref_sf, "candidates": cands,
            "eligible": [r["config"] for r in elig], "selected": None if chosen is None else chosen["config"],
            "recommendation": ("no configuration qualifies: keep the original Study 3 model (alpha_eff 0.10, 32k) "
                               "and stop" if chosen is None else
                               f"{chosen['config']} qualifies under the screening rule"),
            "note": "screening criteria, not confirmatory evidence; episode-level CIs are conditional on 3 runs"}


def cmd_select() -> None:
    from .study3 import comparison_tables, paired, per_episode, read_episodes, seed_means, write_rows

    cfg = load_config(CONFIG)
    s = settings(cfg)
    d = OUT / "validation"
    rows = read_episodes([d / "episodes.csv.gz"])
    guard_seeds(cfg, sorted({int(r["seed"]) for r in rows}), "validation")
    sel = select(rows, s)
    sel["protocol_sha256"] = sha256(PROTOCOL)
    sel["analysis_source_hash"] = source_hash()
    (d / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    write_rows(d / "hyperparameter_table.csv", [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                                                 for k, v in r.items()} for r in sel["candidates"]])
    summary, _, _ = comparison_tables(rows)
    write_rows(d / "policy_summary.csv", summary)
    # paired comparisons: every extension config and the Gate B reference vs the control, the Gate B reference and
    # each baseline, in every scenario (episode-level, conditional on the trained models)
    ret = per_episode(rows, PRIMARY)
    ctrl = sel["control"]
    gate_b = "tile_sarsa_a0.1_g0.97_e32000_eps0.5_raw"
    comps, runs = [], []
    for sc in SCENARIOS:
        learned = sorted(c for c in ret[sc] if c.startswith(("tile_sarsa_", "sarsa_", "qlearning_")))
        for c in learned:
            for b in [ctrl, gate_b, *BASELINE_NAMES]:
                if b == c or b not in ret[sc]:
                    continue
                comps.append({"scenario": sc, "config": c, "versus": b,
                              **paired(seed_means(ret[sc][c]), seed_means(ret[sc][b]))})
            rr: dict[int, list[float]] = {}
            for v in ret[sc][c].values():
                for t, x in v.items():
                    rr.setdefault(t, []).append(x)
            for t, xs in sorted(rr.items()):
                runs.append({"scenario": sc, "config": c, "training_seed": t, "mean_return": _m(xs)})
    write_rows(d / "paired_comparisons.csv", comps)
    write_rows(d / "per_run_results.csv", runs)
    print(f"control {ctrl}: drought {sel['control_mean_drought_return']:.3f}, shortfall "
          f"{sel['control_avoidable_shortfall']:.1f} (heuristic_rule {sel['heuristic_rule_avoidable_shortfall']:.1f})")
    for r in sel["candidates"]:
        crit = "".join("Y" if r[x] else "n" for x in ("crit_gain", "crit_runs", "crit_heuristic_screen",
                                                      "crit_shortfall_vs_control", "crit_stable"))
        print(f"  a={r['alpha_effective']:<4} e={r['episodes']:<6} drought {r['mean_drought_return']:.3f} "
              f"D={r['D_vs_control']:+.3f} (SE {r['SE']:.3f}) runs+ {r['n_runs_positive']}/3 "
              f"shortfall {r['avoidable_shortfall']:.1f} |Q|max {r['q_abs_max_validation']:.1f} criteria {crit}"
              f"{' CONTROL' if r['is_control'] else ''}{' ELIGIBLE' if r['eligible'] else ''}"
              f" | normal {r['normal_D_vs_control']:+.3f} heat {r['heatwave_D_vs_control']:+.3f} "
              f"spike {r['urban_demand_spike_D_vs_control']:+.3f}")
    print("selected:", sel["selected"])


# --------------------------------------------------------------------------- figures


def cmd_figures() -> None:
    from .study3_report import COARSE_COLOR, GRAY, TEXT2, _plt

    plt = _plt()
    cfg = load_config(CONFIG)
    s = settings(cfg)
    d = OUT / "validation"
    sel = json.loads((d / "selection.json").read_text(encoding="utf-8"))
    colors = {0.10: "#8fbcf0", 0.15: "#257de0", 0.20: "#16509a"}
    budgets = s["snapshots"]

    # 1. D vs control by budget, one line per alpha, four scenarios
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, sc in zip(axes, SCENARIOS):
        key = "D_vs_control" if sc == "drought" else f"{sc}_D_vs_control"
        sek = "SE" if sc == "drought" else f"{sc}_SE"
        for j, a in enumerate(s["alpha_effective"]):
            rs = [r for r in sel["candidates"] if r["alpha_effective"] == a]
            xs = [budgets.index(r["episodes"]) + (j - 1) * 0.08 for r in rs]
            ys = [r[key] for r in rs]
            ax.errorbar(xs, ys, yerr=[1.96 * r[sek] for r in rs], color=colors[a], marker="o", ms=6, lw=2,
                        capsize=0, label=f"α_eff = {a:g}")
            if sc == "drought":
                for x, r in zip(xs, rs):
                    for v in r["per_run_D_vs_control"].values():
                        ax.plot(x + 0.03, v, "_", color=colors[a], ms=7, mew=1.5)
        ax.axhline(0, color=TEXT2, lw=1)
        if sc == "drought":
            ax.axhline(s["selection"]["min_drought_gain_over_control"], color=TEXT2, lw=1, ls="--")
        ax.set_xticks(range(len(budgets)), [f"{b // 1000}k" for b in budgets])
        ax.set_xlabel("training episodes")
        ax.set_title(f"{sc}{' (selection; dashed = +0.10 threshold)' if sc == 'drought' else ''}\n"
                     "D vs control (α 0.10, 32k), 95% CI",
                     fontsize=10, loc="left")
    axes[0].set_ylabel("D (discounted return, γ_ref = 0.97)")
    axes[0].legend(fontsize=8)
    fig.text(0.01, 0.01, "validation seeds 23000-23199; 3 runs per point; episode-level CI conditional on the runs; "
             "drought dashes = single seed-paired runs", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(d / "fig_ext_grid.png", dpi=150)
    plt.close(fig)

    # 2. learning curves on development seeds + stability (weights, TD error)
    ck: dict[float, list[dict[str, Any]]] = {}
    for a in s["alpha_effective"]:
        for t in s["screening_training_seeds"]:
            st = json.loads((RESUME / f"{run_name(a, t)}.json").read_text(encoding="utf-8"))
            ck.setdefault(a, []).append(json.loads((RESUME / st["checkpoints"]).read_text(encoding="utf-8")))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    panels = (("drought_greedy_discounted_return_ref", "greedy return, drought"),
              ("normal_greedy_discounted_return_ref", "greedy return, normal"),
              ("max_abs_weight", "max |weight|"), ("mean_abs_td_last_1000", "mean |TD error|, last 1,000 episodes"))
    for ax, (key, title) in zip(axes, panels):
        for a, runs in ck.items():
            allx = None
            vals = []
            for r in runs:
                xs = [row["episodes_completed"] for row in r if row.get(key) is not None]
                ys = [row[key] for row in r if row.get(key) is not None]
                ax.plot(xs, ys, color=colors[a], lw=0.8, alpha=0.4)
                vals.append(ys)
                allx = xs
            ax.plot(allx, np.mean(np.array(vals), axis=0), color=colors[a], lw=2, marker="o", ms=3,
                    label=f"α_eff = {a:g}")
        for b in budgets:
            ax.axvline(b, color=GRAY, lw=0.8, ls=":")
        ax.axvline(25600, color=COARSE_COLOR, lw=0.8, ls="--")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks([0, 32000, 64000, 96000, 128000], ["0", "32k", "64k", "96k", "128k"])
        ax.set_xlabel("training episodes")
    axes[0].legend(fontsize=8)
    fig.text(0.01, 0.01, "greedy checkpoints every 8,000 episodes on development seeds 52000-52099 (diagnostic only); "
             "thin = single runs; dotted = snapshots; green dashed = ε reaches 0.05 (episode 25,600)",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(d / "fig_ext_learning_stability.png", dpi=150)
    plt.close(fig)
    print(f"wrote {d}/fig_ext_grid.png, fig_ext_learning_stability.png")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record-protocol")
    tr = sub.add_parser("train")
    tr.add_argument("--workers", type=int, default=5)
    sub.add_parser("verify-control")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--workers", type=int, default=4)
    sub.add_parser("select")
    sub.add_parser("figures")
    args = ap.parse_args(argv)
    if args.cmd == "record-protocol":
        rec = record_protocol()
        print(json.dumps({k: rec[k] for k in ("sha256", "config_sha256", "source_hash", "git_commit")}, indent=1))
    elif args.cmd == "train":
        if not 1 <= args.workers <= 9:
            raise SystemExit("1-9 workers")
        cmd_train(args.workers)
    elif args.cmd == "verify-control":
        cmd_verify_control()
    elif args.cmd == "evaluate":
        cmd_evaluate(args.workers)
    elif args.cmd == "select":
        cmd_select()
    else:
        cmd_figures()


if __name__ == "__main__":
    main()
