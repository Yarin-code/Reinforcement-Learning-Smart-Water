"""Study 4: corrected training for tile-coded SARSA, with one-change-at-a-time controls (docs/STUDY4_PROTOCOL.md).

Same simulator, reward, actions, observations, rules and one-step semi-gradient SARSA update as Study 3. Four things
change: one agent per scenario, a step size that decreases to 0, 256,000 training months, and tile groups that join soil
moisture with the day and with the towns' optional demand. Nothing in Studies 1-3 is modified; this module only *uses*
``TileCoder``, ``TileSarsaAgent``, ``WaterEnv`` and the rule baselines.

Commands (from ``3_code/``, in this order)::

    python -m smartwater.study4 record-protocol
    python -m smartwater.study4 verify-trainer
    python -m smartwater.study4 train --workers 8
    python -m smartwater.study4 freeze-models
    python -m smartwater.study4 evaluate --workers 8
    python -m smartwater.study4 analyze
    python -m smartwater.study4 figures
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .agents import EpsilonSchedule, model_files
from .baselines import BASELINE_NAMES, Policy, make_baselines
from .config import Config, load_config
from .environment import WaterEnv
from .evaluate import run_episode, source_hash
from .metrics import summarize_episode
from .tile_coding import INPUT_NAMES, N_TILINGS, ODD_OFFSETS, TileCoder, optional_pressure_max
from .tile_sarsa import GreedyTilePolicy, TileSarsaAgent
from .train import config_hash

CONFIG = "configs/study4.json"
PROTOCOL = Path("docs/STUDY4_PROTOCOL.md")
OUT = Path("outputs/study4")
PROTOCOL_RECORD = OUT / "protocol_record.json"
TRAINER_CHECK = OUT / "trainer_equivalence.json"
MODELS = OUT / "models"
FROZEN_MODELS = OUT / "frozen_models.json"
TEST_EXPOSURE = OUT / "test_exposure.json"
TEST_DIR = OUT / "test"
STUDY3_MODEL = Path("outputs/study3/models/final/tile_sarsa_a0.1_g0.97_e32000_eps0.5_raw_s41.json")

SCENARIOS = ("normal", "drought", "heatwave", "urban_demand_spike")
SCHEMA_VERSION = "study4-tiles-v1"
PRIMARY = "discounted_return_ref"
METRICS = (PRIMARY, "essential_shortfall_volume", "essential_shortfall_days", "final_mean_health", "mean_daily_stress",
           "optional_served_frac", "irrigation_total", "total_spill", "final_storage")
REFERENCE_BASELINE = "heuristic_rule"  # drought safety reference, as in Study 3
Z_95 = 1.96
Z_FAMILY_24 = 3.078  # Phi^-1(1 - 0.05 / (2 * 24)): four scenarios x six rules
Z_FAMILY_3 = 2.394  # Phi^-1(1 - 0.05 / (2 * 3)): the three cause tests
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261229


# --------------------------------------------------------------------------- tiles with configurable groups


class GroupedTileCoder(TileCoder):
    """``TileCoder`` with the tile groups taken from the configuration instead of the fixed Study 3 groups.

    The tile formula, offsets, normalisation, index layout and input checks are those of ``TileCoder``; with Study 3's
    groups it returns exactly the same 24 indices (tested).
    """

    def __init__(self, cfg: Config, groups: Sequence[dict[str, Any]]) -> None:
        self.cfg = cfg
        self.input_mode = "raw"
        self.groups = [{"name": str(g["name"]), "inputs": list(g["inputs"]), "bins": [int(b) for b in g["bins"]]}
                       for g in groups]
        self.capacity = float(cfg.capacity)
        self.last_day = cfg.episode_days - 1
        self.opt_max = optional_pressure_max(cfg)
        self.n_weather = len(cfg.transition)
        self.group_sizes: list[int] = []
        self.group_offsets: list[int] = []
        flat_input, flat_bins, flat_offset, flat_radix, seg_starts, base, wstride = [], [], [], [], [], [], []
        offset = k = 0
        for g in self.groups:
            if not g["inputs"] or len(g["inputs"]) != len(g["bins"]) or len(g["inputs"]) > len(ODD_OFFSETS):
                raise ValueError(f"bad tile group {g}")
            radices = [b + 1 for b in g["bins"]]  # coordinates 0..B inclusive (margin for the offsets)
            tiles = math.prod(radices)
            per_tiling = self.n_weather * tiles
            self.group_offsets.append(offset)
            self.group_sizes.append(per_tiling * N_TILINGS)
            weights = [math.prod(radices[j + 1:]) for j in range(len(radices))]
            for t in range(N_TILINGS):
                seg_starts.append(k)
                base.append(offset + t * per_tiling)
                wstride.append(tiles)
                for j, (name, b) in enumerate(zip(g["inputs"], g["bins"])):
                    flat_input.append(INPUT_NAMES.index(name))
                    flat_bins.append(float(b))
                    flat_offset.append(((t * ODD_OFFSETS[j]) % N_TILINGS) / N_TILINGS)
                    flat_radix.append(weights[j])
                    k += 1
            offset += per_tiling * N_TILINGS
        self.n_features = offset
        self.n_active = len(self.groups) * N_TILINGS
        self._input = np.array(flat_input, dtype=np.intp)
        self._bins = np.array(flat_bins, dtype=np.float64)
        self._offset = np.array(flat_offset, dtype=np.float64)
        self._radix = np.array(flat_radix, dtype=np.int64)
        self._seg = np.array(seg_starts, dtype=np.intp)
        self._base = np.array(base, dtype=np.int64)
        self._wstride = np.array(wstride, dtype=np.int64)
        self._max_coord = self._bins.astype(np.int64)

    def schema(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "n_tilings": N_TILINGS,
            "odd_offsets": list(ODD_OFFSETS),
            "offset_formula": "c_j = floor(round(B_j*u_j + ((t*odd_j) % 8)/8, 9)), coords 0..B_j",
            "groups": [{**g, "offset": o, "size": s} for g, o, s in zip(self.groups, self.group_offsets, self.group_sizes)],
            "n_features": self.n_features,
            "n_active": self.n_active,
            "normalisation": {"available": self.capacity, "day": self.last_day, "optional_pressure": self.opt_max},
        }


# --------------------------------------------------------------------------- step-size schedules


@dataclass(frozen=True)
class StepSchedule:
    """Constant, or constant for ``hold_fraction`` of the episodes and then linear down to 0 at the end of training."""

    alpha: float
    episodes: int
    decreasing: bool
    hold_fraction: float = 0.3

    def value(self, episode: int) -> float:
        if not self.decreasing:
            return self.alpha
        position = episode / self.episodes
        if position <= self.hold_fraction:
            return self.alpha
        return self.alpha * (1.0 - position) / (1.0 - self.hold_fraction)


# --------------------------------------------------------------------------- the configurations of the protocol


def settings(cfg: Config) -> dict[str, Any]:
    s = cfg.raw.get("study4")
    if not s:
        raise SystemExit("this is not the Study 4 configuration (configs/study4.json)")
    return s


@dataclass(frozen=True)
class Job:
    """One model of the protocol (docs/STUDY4_PROTOCOL.md, section 4)."""

    config: str
    scenario: str  # the training scenario
    seed: int
    tiles: str
    episodes: int
    decreasing: bool
    test_on: tuple[str, ...]

    @property
    def name(self) -> str:
        return f"{self.config}__{self.scenario}__s{self.seed}"


def all_jobs(cfg: Config) -> list[Job]:
    s = settings(cfg)
    jobs = []
    for name, c in s["configurations"].items():
        seeds = s["training_seeds"] if c["seeds"] == "all" else s["long_control_training_seeds"]
        episodes = s["episodes_long"] if c["episodes"] == "long" else s["episodes_short"]
        for scenario in c["train_on"]:
            test_on = SCENARIOS if c["test_on"] == "all" else (scenario,)
            jobs += [Job(name, scenario, int(t), c["tiles"], int(episodes), c["step"] == "decreasing", test_on)
                     for t in seeds]
    return jobs


def find_job(cfg: Config, name: str) -> Job:
    return next(j for j in all_jobs(cfg) if j.name == name)


# --------------------------------------------------------------------------- training


def train_study4(
    cfg: Config,
    scenario: str,
    training_seed: int,
    episodes: int,
    step: StepSchedule,
    groups: Sequence[dict[str, Any]],
    epsilon: dict[str, float],
    checkpoint_every: int | None = None,
    on_checkpoint: Callable[[int, TileSarsaAgent], None] | None = None,
) -> tuple[TileSarsaAgent, list[dict[str, Any]], float]:
    """The Study 3 SARSA loop (``study3_train.train_tile_sarsa``) with a training scenario and a step-size schedule.

    Returns (agent, summary of every 1,000 episodes, training seconds). Checkpoints only read the agent.
    """
    env = WaterEnv(cfg, check=False)  # the water-balance checks never change a result; evaluation runs with them on
    agent = TileSarsaAgent(GroupedTileCoder(cfg, groups), cfg.n_actions, step.alpha, cfg.gamma, training_seed)
    schedule = EpsilonSchedule(epsilon["start"], epsilon["end"], epsilon["decay_fraction"], episodes)
    discounts = [cfg.reference_gamma**t for t in range(cfg.episode_days)]
    curve: list[dict[str, Any]] = []
    block: list[tuple[float, float]] = []
    callback_seconds, started = 0.0, time.perf_counter()

    def checkpoint(done: int) -> None:
        nonlocal callback_seconds
        if on_checkpoint is not None and checkpoint_every and done % checkpoint_every == 0:
            t0 = time.perf_counter()
            on_checkpoint(done, agent)
            callback_seconds += time.perf_counter() - t0

    checkpoint(0)
    for episode in range(episodes):
        eps = schedule.value(episode)
        agent.alpha_per_feature = step.value(episode) / agent.n_active
        obs = env.reset(cfg.seeds.training_episode_seed(training_seed, episode), scenario)
        x = agent.features(obs)
        action = agent.select_action(agent.q_values(x), eps)
        total = abs_td = 0.0
        day = 0
        while True:
            agent.record_visit(x)
            obs, reward, done, _ = env.step(action)
            total += discounts[day] * reward
            day += 1
            if done:
                abs_td += abs(agent.update(x, action, reward, True))
                break
            x_next = agent.features(obs)
            next_action = agent.select_action(agent.q_values(x_next), eps)  # chosen once, before the update
            abs_td += abs(agent.update(x, action, reward, False, x_next, next_action))
            x, action = x_next, next_action
        block.append((total, abs_td / day))
        if len(block) == 1000 or episode == episodes - 1:
            curve.append({"episodes_completed": episode + 1, "epsilon": eps, "alpha_effective": step.value(episode),
                          "mean_training_return": float(np.mean([b[0] for b in block])),
                          "mean_abs_td_error": float(np.mean([b[1] for b in block]))})
            if not math.isfinite(curve[-1]["mean_abs_td_error"]):
                raise FloatingPointError(f"non-finite TD error before episode {episode}")
            block = []
        checkpoint(episode + 1)
    if not np.isfinite(agent.w).all():
        raise FloatingPointError("weights contain NaN or infinite values")
    return agent, curve, time.perf_counter() - started - callback_seconds


def mean_return(cfg: Config, env: WaterEnv, policy: Policy, scenario: str, seeds: Sequence[int]) -> float:
    g = cfg.reference_gamma
    return float(np.mean([sum(g ** r["day"] * r["reward"] for r in run_episode(env, policy, s, scenario)) for s in seeds]))


def development_seeds(cfg: Config) -> list[int]:
    lo, hi = settings(cfg)["development"]
    return list(range(lo, hi + 1))


def run_job(name: str) -> dict[str, Any]:
    """Train one model of the protocol and save it (weights, metadata, training curve, greedy checkpoints)."""
    cfg = load_config(CONFIG)
    s = settings(cfg)
    job = find_job(cfg, name)
    npz, meta_path = model_files(MODELS / name)
    if npz.exists() and meta_path.exists():
        return {"name": name, "status": "exists"}
    step = StepSchedule(float(s["alpha_effective"]), job.episodes, job.decreasing, float(s["alpha_hold_fraction"]))
    long_run = job.episodes == int(s["episodes_long"])
    checkpoints: list[dict[str, Any]] = []
    dev, env = development_seeds(cfg), WaterEnv(cfg)

    def on_checkpoint(done: int, agent: TileSarsaAgent) -> None:
        value = mean_return(cfg, env, GreedyTilePolicy(cfg, agent, name), job.scenario, dev)
        checkpoints.append({"episodes_completed": done, "scenario": job.scenario, "greedy_return": value})

    agent, curve, seconds = train_study4(cfg, job.scenario, job.seed, job.episodes, step, s["tile_groups"][job.tiles],
                                         s["epsilon"], s["checkpoint_every"] if long_run else None,
                                         on_checkpoint if long_run else None)
    metadata = {
        "name": name, "study": 4, "configuration": job.config, "tiles": job.tiles, "training_scenarios": [job.scenario],
        "training_seed": job.seed, "episodes": job.episodes,
        "training_env_seeds": [cfg.seeds.training_episode_seed(job.seed, 0),
                               cfg.seeds.training_episode_seed(job.seed, job.episodes - 1)],
        "step_schedule": {"alpha_effective": step.alpha, "decreasing": step.decreasing, "hold_fraction": step.hold_fraction,
                          "rule": "constant" if not step.decreasing else "constant, then linear to 0 at the end"},
        "epsilon_schedule": s["epsilon"], "reference_gamma": cfg.reference_gamma,
        "config_label": cfg.raw.get("config_label"), "config_hash": config_hash(cfg), "source_hash": source_hash(),
        "protocol_sha256": protocol_sha(), "runtime_seconds": round(seconds, 1),
        "alpha_per_feature": step.alpha / agent.n_active,  # at the start of training; see step_schedule
        "training_curve_per_1000_episodes": curve if long_run else curve[-1:], "greedy_checkpoints_development": checkpoints,
    }
    agent.save(MODELS / name, metadata)
    return {"name": name, "status": "trained", "seconds": round(seconds, 1), "model_hash": agent.weights_hash()}


def load_model(path: str | Path, cfg: Config) -> tuple[TileSarsaAgent, dict[str, Any]]:
    """Load a Study 4 model read-only; the stored features, sizes and weight hash must all match."""
    npz_path, meta_path = model_files(path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = meta.get("feature_schema") or {}
    if meta.get("study") != 4 or schema.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{meta_path} is not a Study 4 model")
    coder = GroupedTileCoder(cfg, schema["groups"])
    if coder.schema() != schema:
        raise ValueError("stored feature schema does not match the feature map built from this configuration")
    agent = TileSarsaAgent(coder, cfg.n_actions, meta["alpha_effective"], meta["gamma"], meta["agent_seed"])
    with np.load(npz_path, allow_pickle=False) as arrays:
        agent.w = arrays["weights"].copy()
        agent.feature_action_visits = arrays["feature_action_visits"].copy()
        agent.feature_visits = arrays["feature_visits"].copy()
    if agent.w.shape != (cfg.n_actions, coder.n_features) or agent.weights_hash() != meta["model_hash"]:
        raise ValueError(f"{npz_path}: weights were changed or corrupted")
    for a in (agent.w, agent.feature_action_visits, agent.feature_visits):
        a.setflags(write=False)
    return agent, meta


# --------------------------------------------------------------------------- protocol, freeze and verification


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def protocol_sha() -> str | None:
    return json.loads(PROTOCOL_RECORD.read_text(encoding="utf-8"))["protocol_sha256"] if PROTOCOL_RECORD.exists() else None


def record_protocol() -> dict[str, Any]:
    if PROTOCOL_RECORD.exists():
        raise SystemExit(f"{PROTOCOL_RECORD} exists: the protocol is recorded once")
    if any(MODELS.glob("*.npz")) if MODELS.exists() else False:
        raise SystemExit("models exist already: the protocol must be recorded before training")
    cfg = load_config(CONFIG)
    groups = settings(cfg)["tile_groups"]
    rec = {"recorded_utc": now(), "protocol": PROTOCOL.as_posix(), "protocol_sha256": sha256(PROTOCOL), "config": CONFIG,
           "config_sha256": sha256(Path(CONFIG)), "source_hash": source_hash(),
           "features": {k: {"n_features": c.n_features, "n_active": c.n_active, "schema_hash": c.schema_hash()}
                        for k, c in ((k, GroupedTileCoder(cfg, g)) for k, g in groups.items())},
           "n_models": len(all_jobs(cfg)), "note": "recorded before any Study 4 training and before any use of 63000-64999"}
    write_json(PROTOCOL_RECORD, rec)
    return rec


def verify_protocol() -> dict[str, Any]:
    if not PROTOCOL_RECORD.exists():
        raise SystemExit("record the protocol first (python -m smartwater.study4 record-protocol)")
    rec = json.loads(PROTOCOL_RECORD.read_text(encoding="utf-8"))
    if sha256(PROTOCOL) != rec["protocol_sha256"] or sha256(Path(CONFIG)) != rec["config_sha256"]:
        raise SystemExit("the Study 4 protocol or configuration changed after it was recorded")
    return rec


def verify_trainer() -> dict[str, Any]:
    """With Study 3's settings this module's loop must reproduce the frozen Study 3 model of seed 41 bit for bit."""
    from .tile_sarsa import array_hash

    cfg = load_config("configs/study3.json")
    s = settings(load_config(CONFIG))
    agent, _, seconds = train_study4(cfg, "normal", 41, 32000, StepSchedule(0.10, 32000, False),
                                     s["tile_groups"]["study3"], s["epsilon"])
    frozen = json.loads(STUDY3_MODEL.read_text(encoding="utf-8"))["model_hash"]
    mine = array_hash(agent.w, agent.feature_action_visits, agent.feature_visits)
    out = {"study3_model": STUDY3_MODEL.as_posix(), "frozen_model_hash": frozen, "study4_loop_hash": mine,
           "identical": mine == frozen, "seconds": round(seconds, 1), "checked_utc": now()}
    write_json(TRAINER_CHECK, out)
    if not out["identical"]:
        raise SystemExit("the Study 4 training loop does not reproduce the Study 3 model")
    return out


def cmd_train(workers: int) -> None:
    verify_protocol()
    if not (TRAINER_CHECK.exists() and json.loads(TRAINER_CHECK.read_text(encoding="utf-8"))["identical"]):
        raise SystemExit("run verify-trainer first")
    if FROZEN_MODELS.exists():
        raise SystemExit("the models are frozen: nothing may be trained any more")
    cfg = load_config(CONFIG)
    MODELS.mkdir(parents=True, exist_ok=True)
    jobs = sorted(all_jobs(cfg), key=lambda j: (-j.episodes, j.config != "study4", j.seed))  # long runs first
    t0, log = time.perf_counter(), []
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(run_job, j.name) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            log.append(f.result())
            print(f"[{i}/{len(jobs)}] {time.perf_counter() - t0:6.0f} s  {log[-1]}", flush=True)
    write_json(OUT / "train_log.json", {"workers": workers, "wall_seconds": round(time.perf_counter() - t0, 1),
                                        "results": sorted(log, key=lambda r: r["name"])})


def freeze_models() -> dict[str, Any]:
    rec = verify_protocol()
    if FROZEN_MODELS.exists():
        raise SystemExit(f"{FROZEN_MODELS} exists: models are frozen once")
    cfg = load_config(CONFIG)
    entries = []
    for job in all_jobs(cfg):
        npz, js = model_files(MODELS / job.name)
        if not npz.exists() or not js.exists():
            raise SystemExit(f"missing model {job.name}")
        _, meta = load_model(MODELS / job.name, cfg)
        expected = (job.config, [job.scenario], job.seed, job.episodes, job.decreasing, rec["protocol_sha256"])
        found = (meta["configuration"], meta["training_scenarios"], meta["training_seed"], meta["episodes"],
                 meta["step_schedule"]["decreasing"], meta["protocol_sha256"])
        if expected != found:
            raise SystemExit(f"{job.name}: settings {found} differ from the protocol {expected}")
        entries.append({"name": job.name, "npz_sha256": sha256(npz), "json_sha256": sha256(js), "model_hash": meta["model_hash"]})
    extra = {p.name[:-4] for p in MODELS.glob("*.npz")} - {e["name"] for e in entries}
    if extra:
        raise SystemExit(f"unexpected models: {sorted(extra)}")
    out = {"recorded_utc": now(), "protocol_sha256": rec["protocol_sha256"], "source_hash": source_hash(),
           "n_models": len(entries), "models": entries, "note": "frozen before any use of the test months 63000-64999"}
    write_json(FROZEN_MODELS, out)
    return out


def verify_for_test() -> dict[str, Any]:
    rec = verify_protocol()
    if not FROZEN_MODELS.exists():
        raise SystemExit("freeze the models first")
    frozen = json.loads(FROZEN_MODELS.read_text(encoding="utf-8"))
    if frozen["protocol_sha256"] != rec["protocol_sha256"] or frozen["source_hash"] != source_hash():
        raise SystemExit("the protocol or the source code changed after the models were frozen")
    for m in frozen["models"]:
        npz, js = model_files(MODELS / m["name"])
        if sha256(npz) != m["npz_sha256"] or sha256(js) != m["json_sha256"]:
            raise SystemExit(f"{m['name']} changed after it was frozen")
    return frozen


# --------------------------------------------------------------------------- the single test


def evaluate_job(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Greedy evaluation of one model (or of the six rules) on the given scenarios and months."""
    cfg = load_config(CONFIG)
    env = WaterEnv(cfg)  # with every water-balance check on
    if spec["model"] is None:
        policies = [(n, "", None, p) for n, p in make_baselines(cfg).items()]
    else:
        job = find_job(cfg, spec["model"])
        agent, _ = load_model(MODELS / job.name, cfg)
        policies = [(job.config, job.scenario, job.seed, GreedyTilePolicy(cfg, agent, job.name))]
    rows = []
    for name, trained_on, run, policy in policies:
        for scenario in spec["scenarios"]:
            for seed in spec["seeds"]:
                s = summarize_episode(run_episode(env, policy, seed, scenario), cfg)
                rows.append({"policy": name, "trained_on": trained_on, "run": "" if run is None else run,
                             "scenario": scenario, "seed": seed, **{m: s[m] for m in METRICS}})
    return rows


def write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as fh:  # type: ignore[operator]
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def cmd_evaluate(workers: int) -> None:
    frozen = verify_for_test()
    if TEST_EXPOSURE.exists():
        raise SystemExit(f"{TEST_EXPOSURE} exists: the test months were already used once")
    cfg = load_config(CONFIG)
    lo, hi = settings(cfg)["test_4_locked"]
    seeds = list(range(lo, hi + 1))
    exposure = {"status": "started", "started_utc": now(), "seeds": [lo, hi], "frozen_models_sha256": sha256(FROZEN_MODELS)}
    write_json(TEST_EXPOSURE, exposure)
    specs = [{"model": None, "scenarios": [sc], "seeds": seeds} for sc in SCENARIOS]
    specs += [{"model": j.name, "scenarios": list(j.test_on), "seeds": seeds} for j in all_jobs(cfg)]
    t0, rows = time.perf_counter(), []
    with ProcessPoolExecutor(workers) as pool:
        for i, part in enumerate(pool.map(evaluate_job, specs), 1):
            rows += part
            if i % 15 == 0 or i == len(specs):
                print(f"[{i}/{len(specs)}] {time.perf_counter() - t0:5.0f} s", flush=True)
    for r in rows:  # full precision for the primary metric, 6 decimals for the descriptive ones
        for m in METRICS:
            r[m] = repr(r[m]) if m == PRIMARY else round(float(r[m]), 6)
    write_rows(TEST_DIR / "episodes.csv.gz", rows)
    write_json(TEST_EXPOSURE, {**exposure, "status": "completed", "completed_utc": now(), "episode_rows": len(rows),
                               "episodes_sha256": sha256(TEST_DIR / "episodes.csv.gz"), "source_hash": frozen["source_hash"]})


# --------------------------------------------------------------------------- analysis


class Results:
    """Test results as arrays: rules are (months,), agents are (months, runs) in the order of their training seeds."""

    def __init__(self, path: Path) -> None:
        cells: dict[tuple[str, str, str], dict[tuple[int, str], list[float]]] = {}
        with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                cells.setdefault((r["policy"], r["trained_on"], r["scenario"]), {})[(int(r["seed"]), r["run"])] = [
                    float(r[m]) for m in METRICS]
        self.data: dict[tuple[str, str, str], np.ndarray] = {}
        self.runs: dict[tuple[str, str, str], list[int]] = {}
        self.months: list[int] = sorted({s for v in cells.values() for s, _ in v})
        for key, v in cells.items():
            runs = sorted({t for _, t in v}, key=lambda t: int(t or 0))
            block = np.array([[v[(s, t)] for t in runs] for s in self.months])  # (months, runs, metrics)
            self.runs[key] = [int(t) for t in runs if t]
            self.data[key] = block if runs != [""] else block[:, 0, :]

    def get(self, policy: str, trained_on: str, scenario: str, metric: str = PRIMARY, runs: int | None = None) -> np.ndarray:
        block = self.data[(policy, trained_on, scenario)][..., METRICS.index(metric)]
        return block if runs is None or block.ndim == 1 else block[:, :runs]


def over_runs(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=1) if a.ndim == 2 else a


class Bootstrap:
    """Crossed resampling of months and training seeds; the same draws are used for every policy."""

    def __init__(self, months: int, replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED) -> None:
        rng = np.random.default_rng(seed)
        self.months = rng.multinomial(months, np.full(months, 1.0 / months), size=replicates).astype(np.float64)
        self.runs = {k: rng.multinomial(k, np.full(k, 1.0 / k), size=replicates).astype(np.float64) for k in (10, 5)}

    def means(self, a: np.ndarray) -> np.ndarray:
        if a.ndim == 1:
            return self.months @ a / len(a)
        return np.einsum("rk,rk->r", self.months @ a, self.runs[a.shape[1]]) / a.size


def compare(a: np.ndarray, b: np.ndarray, boot: Bootstrap, z_adj: float | None = None, family: int = 1) -> dict[str, Any]:
    """Paired comparison a - b over the test months (episode level and crossed bootstrap)."""
    d = over_runs(a) - over_runs(b)
    mean, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    draws = boot.means(a) - boot.means(b)
    out: dict[str, Any] = {"D": mean, "SE": se, "ci95_low": mean - Z_95 * se, "ci95_high": mean + Z_95 * se,
                           "boot_ci95_low": float(np.quantile(draws, 0.025)), "boot_ci95_high": float(np.quantile(draws, 0.975))}
    if z_adj is not None:
        out.update({"adj_low": mean - z_adj * se, "adj_high": mean + z_adj * se,
                    "boot_adj_low": float(np.quantile(draws, 0.025 / family)),
                    "boot_adj_high": float(np.quantile(draws, 1 - 0.025 / family))})
        out["supported"] = out["adj_low"] > 0 and out["boot_adj_low"] > 0
    if a.ndim == 2:
        per_run = (a - (b if b.ndim == 2 and b.shape == a.shape else over_runs(b)[:, None])).mean(axis=0)
        out.update({"per_run_D": [float(x) for x in per_run], "runs_positive": int((per_run > 0).sum()), "runs": len(per_run)})
    return out


def analyze(res: Results) -> dict[str, Any]:
    boot = Bootstrap(len(res.months))
    rule = {sc: {b: res.get(b, "", sc) for b in BASELINE_NAMES} for sc in SCENARIOS}
    best = {sc: max(BASELINE_NAMES, key=lambda b: float(rule[sc][b].mean())) for sc in SCENARIOS}
    out: dict[str, Any] = {"n_months": len(res.months), "months": [res.months[0], res.months[-1]], "best_rule": best,
                           "z_family_24": Z_FAMILY_24, "z_family_3": Z_FAMILY_3, "primary": {}, "gain_over_best_rule": {}}
    for sc in SCENARIOS:
        a = res.get("study4", sc, sc)
        comps = {b: compare(a, rule[sc][b], boot, Z_FAMILY_24, 24) for b in BASELINE_NAMES}
        single = a - rule[sc][best[sc]][:, None]
        out["primary"][sc] = {"best_rule": best[sc], "rule_mean": float(rule[sc][best[sc]].mean()), "agent_mean": float(a.mean()),
                              "versus": comps, "beats_all_six": all(c["supported"] for c in comps.values()),
                              "share_of_single_months_above_best_rule": float((single > 1e-9).mean())}
    out["beats_every_rule_in_all_four_scenarios"] = all(v["beats_all_six"] for v in out["primary"].values())

    # gain over the best rule for every configuration in its own test scenarios
    for (policy, trained_on, sc) in sorted(res.data):
        if policy not in BASELINE_NAMES:
            out["gain_over_best_rule"][f"{policy}|trained on {trained_on}|tested in {sc}"] = compare(
                res.get(policy, trained_on, sc), rule[sc][best[sc]], boot)

    s3 = {sc: res.get("study3_settings", "normal", sc) for sc in SCENARIOS}
    longer, decreasing = (res.get(c, "normal", "normal") for c in ("longer", "longer_decreasing"))
    causes = {
        "C1_training_scenario_heatwave": (res.get("own_scenario", "heatwave", "heatwave"), s3["heatwave"]),
        "C2_training_scenario_spike": (res.get("own_scenario", "urban_demand_spike", "urban_demand_spike"), s3["urban_demand_spike"]),
        "C3_decreasing_step_normal": (decreasing, longer),
    }
    out["causes"] = {k: compare(a, b, boot, Z_FAMILY_3, 3) for k, (a, b) in causes.items()}
    out["descriptive"] = {
        "longer_training_alone_normal": compare(longer, s3["normal"][:, :5], boot),
        "own_scenario_alone_drought": compare(res.get("own_scenario", "drought", "drought"), s3["drought"], boot),
        **{f"finer_tiles_{sc}": compare(res.get("study4", sc, sc, runs=5), decreasing if sc == "normal"
                                        else res.get("all_but_tiles", sc, sc), boot) for sc in SCENARIOS},
    }
    out["physical"] = {sc: {p: {m: float(res.get(p, t, sc, m).mean()) for m in METRICS}
                            for p, t in [*((b, "") for b in BASELINE_NAMES), ("study3_settings", "normal"), ("study4", sc)]}
                       for sc in SCENARIOS}
    dr = out["physical"]["drought"]
    limit = dr[REFERENCE_BASELINE]["essential_shortfall_volume"]
    out["drought_screen"] = {
        "reference": REFERENCE_BASELINE, "limit": limit + settings(load_config(CONFIG))["shortfall_tolerance"],
        "study4": dr["study4"]["essential_shortfall_volume"],
        "study4_minus_balanced_conservative": compare(
            res.get("study4", "drought", "drought", "essential_shortfall_volume"),
            res.get("balanced_conservative", "", "drought", "essential_shortfall_volume"), boot),
    }
    out["drought_screen"]["pass"] = out["drought_screen"]["study4"] <= out["drought_screen"]["limit"]
    return out


def cmd_analyze() -> dict[str, Any]:
    out = analyze(Results(TEST_DIR / "episodes.csv.gz"))
    frozen = json.loads(FROZEN_MODELS.read_text(encoding="utf-8"))["source_hash"]
    out["analysis_code_changed_since_freeze"] = source_hash() != frozen
    write_json(OUT / "result.json", out)
    write_rows(OUT / "gain_over_best_rule.csv", [
        {"configuration": c, "trained_on": t[11:], "tested_in": s[10:], "best_rule": out["best_rule"][s[10:]],
         **{k: v[k] for k in ("D", "SE", "ci95_low", "ci95_high", "boot_ci95_low", "boot_ci95_high", "runs_positive", "runs")}}
        for (c, t, s), v in ((k.split("|"), v) for k, v in out["gain_over_best_rule"].items())])
    write_rows(OUT / "primary_comparisons.csv", [
        {"scenario": sc, "versus": b, **{k: x for k, x in c.items() if k != "per_run_D"}}
        for sc, v in out["primary"].items() for b, c in v["versus"].items()])
    write_rows(OUT / "physical_metrics.csv", [{"scenario": sc, "policy": p, **m}
                                              for sc, v in out["physical"].items() for p, m in v.items()])
    for sc, v in out["primary"].items():
        c = v["versus"][v["best_rule"]]
        print(f"{sc:19s} vs {v['best_rule']:15s} D={c['D']:+.3f} 95% [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}] adjusted "
              f"[{c['adj_low']:+.3f}, {c['adj_high']:+.3f}] boot adj [{c['boot_adj_low']:+.3f}, {c['boot_adj_high']:+.3f}] "
              f"runs {c['runs_positive']}/{c['runs']} all six: {v['beats_all_six']}")
    for k, c in {**out["causes"], **out["descriptive"]}.items():
        print(f"{k:34s} D={c['D']:+.3f} 95% [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}] boot [{c['boot_ci95_low']:+.3f}, {c['boot_ci95_high']:+.3f}] {c.get('supported', '')}")
    print("beats every rule in all four scenarios:", out["beats_every_rule_in_all_four_scenarios"])
    return out


# --------------------------------------------------------------------------- figures

BLUE, GRAY, ORANGE, TEXT, TEXT2 = "#2563a8", "#8a8a8a", "#c8651b", "#222222", "#555555"
LABEL = {"normal": "Normal", "drought": "Drought", "heatwave": "Heatwave", "urban_demand_spike": "Urban demand spike"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
    return plt


def figure_scenarios(out: dict[str, Any], path: Path) -> None:
    """Gain over the best rule in each scenario: Study 3 settings against the Study 4 agent."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    gains = out["gain_over_best_rule"]
    for i, sc in enumerate(SCENARIOS):
        for dx, key, color in ((-0.19, f"study3_settings|trained on normal|tested in {sc}", GRAY),
                               (0.19, f"study4|trained on {sc}|tested in {sc}", BLUE)):
            c = gains[key]
            ax.bar(i + dx, c["D"], 0.34, color=color, zorder=2)
            ax.plot([i + dx] * 2, [c["boot_ci95_low"], c["boot_ci95_high"]], color=TEXT, lw=1.4, zorder=3)
            end = max(c["D"], c["boot_ci95_high"]) if c["D"] > 0 else min(c["D"], c["boot_ci95_low"])
            ax.annotate(f"{c['D']:+.2f}".replace("-", "\u2212"), (i + dx, end), xytext=(0, 4 if c["D"] > 0 else -4),
                        textcoords="offset points", ha="center", va="bottom" if c["D"] > 0 else "top", color=TEXT, fontsize=10.5)
    ax.axhline(0, color=TEXT, lw=1.2, zorder=4)
    ax.set_xticks(range(4), [LABEL[s] for s in SCENARIOS])
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylabel("Return minus the best rule's return")
    ax.grid(axis="y", color="#ececec")
    ax.margins(y=0.16)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["Study 3 agent", "Study 4 agent (corrected training)"], frameon=False, loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_step_size(path: Path) -> None:
    """Greedy return in normal months during training: constant against decreasing step size (development months)."""
    cfg, plt = load_config(CONFIG), _plt()
    env, dev, rules = WaterEnv(cfg), development_seeds(cfg), make_baselines(cfg)
    ref = mean_return(cfg, env, rules["urban_full"], "normal", dev)
    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    for config, color, label in (("longer", GRAY, "constant step size"), ("longer_decreasing", BLUE, "decreasing step size")):
        runs = [json.loads(model_files(MODELS / j.name)[1].read_text(encoding="utf-8"))["greedy_checkpoints_development"]
                for j in all_jobs(cfg) if j.config == config]
        x = np.array([c["episodes_completed"] for c in runs[0]]) / 1000
        y = np.array([[c["greedy_return"] for c in r] for r in runs]) - ref
        for row in y:
            ax.plot(x[1:], row[1:], color=color, lw=0.8, alpha=0.35)
        ax.plot(x[1:], y.mean(0)[1:], color=color, lw=2.4, label=f"{label} (mean of {len(y)} runs)")
    ax.axhline(0, color=TEXT, lw=1.2)
    ax.annotate("best rule", (x[1], 0), xytext=(0, 4), textcoords="offset points", color=TEXT, fontsize=10)
    ax.set_xlabel("Training months (thousands)")
    ax.set_ylabel("Return minus the best rule's")
    ax.grid(color="#ececec")
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cmd_figures() -> None:
    out = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    figure_scenarios(out, OUT / "fig_study4_scenarios.png")
    figure_step_size(OUT / "fig_study4_step_size.png")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("record-protocol", "verify-trainer", "train", "freeze-models", "evaluate", "analyze", "figures"))
    ap.add_argument("--workers", type=int, default=4, help="parallel local processes for train and evaluate")
    args = ap.parse_args(argv)
    if args.command == "record-protocol":
        print(json.dumps(record_protocol(), indent=1))
    elif args.command == "verify-trainer":
        print(json.dumps(verify_trainer(), indent=1))
    elif args.command == "train":
        cmd_train(args.workers)
    elif args.command == "freeze-models":
        print(f"froze {freeze_models()['n_models']} models")
    elif args.command == "evaluate":
        cmd_evaluate(args.workers)
    elif args.command == "analyze":
        cmd_analyze()
    else:
        cmd_figures()


if __name__ == "__main__":
    main()
