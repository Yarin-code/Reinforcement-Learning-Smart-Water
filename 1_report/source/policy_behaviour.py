"""How the final agent behaves: replays frozen models on the 200 development months 53000-53199 (never test months).

    python policy_behaviour.py            (about 10 seconds; writes data/behaviour.json)

Descriptive only. Nothing here was used to choose a method or a setting, and no test month is touched. The morning of
day 23 is the example of the talk: drought month 61317, reached with the frozen tabular SARSA model of seed 42.
"""
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paths import HERE, code_dir

CODE = code_dir()
sys.path.insert(0, str(CODE))
os.chdir(CODE)

from smartwater import study4 as s4  # noqa: E402
from smartwater.agents import GreedyAgentPolicy, load_agent  # noqa: E402
from smartwater.baselines import BASELINE_NAMES, make_baselines  # noqa: E402
from smartwater.config import load_config  # noqa: E402
from smartwater.environment import WaterEnv  # noqa: E402
from smartwater.evaluate import run_episode  # noqa: E402
from smartwater.state_encoding import encode_state  # noqa: E402
from smartwater.tile_sarsa import GreedyTilePolicy, load_tile_agent  # noqa: E402

MONTHS = list(range(53000, 53200))
FINAL_RUNS, STUDY3_RUNS = range(71, 81), range(41, 51)
STUDY3 = "outputs/study3/models/final/tile_sarsa_a0.1_g0.97_e32000_eps0.5_raw_s{}"
TABLE = "outputs/study3/models/final/sarsa_a0.01_g0.97_e32000_eps0.5_normal_s{}"
PARTS = ("r_essential", "r_urban", "r_stress", "r_release", "r_spill", "r_terminal")
COLS = ("release_fraction", "action_id", "available", "storage_after", "essential_unmet", "stress_A", "stress_B",
        "irrigation_A", "irrigation_B", "health_after_A", "health_after_B", *PARTS)
WEATHER = ("cool", "normal", "hot")
TALK_MONTH, TALK_DAY = 61317, 23


def policy(kind, name, cfg):
    if kind == "rule":
        return make_baselines(cfg)[name]
    if kind == "final":
        return GreedyTilePolicy(cfg, s4.load_model(s4.MODELS / name, cfg)[0], name)
    return GreedyTilePolicy(cfg, load_tile_agent(name, load_config("configs/study3.json"))[0], name)


def replay(job):
    kind, name, scenario, months = job
    cfg = load_config(s4.CONFIG)
    env, p = WaterEnv(cfg), policy(kind, name, cfg)
    out = np.empty((len(months), cfg.episode_days, len(COLS) + 1))
    for i, m in enumerate(months):
        for t, r in enumerate(run_episode(env, p, m, scenario)):
            out[i, t] = [r[c] for c in COLS] + [WEATHER.index(r["weather"])]
    return kind, name, scenario, out


def day23(cfg):
    """Greedy release of all frozen models on one drought morning when only the amount of water changes."""
    cfg3 = load_config("configs/study3.json")
    table = [load_agent(TABLE.format(t), cfg3)[0] for t in STUDY3_RUNS]
    tiles = [load_tile_agent(STUDY3.format(t), cfg3)[0] for t in STUDY3_RUNS]
    final = [s4.load_model(s4.MODELS / f"study4__drought__s{t}", cfg)[0] for t in FINAL_RUNS]
    by_table = lambda a: (lambda o: int(np.argmax(a.q[encode_state(cfg3, o)])))  # noqa: E731
    by_tiles = lambda a: (lambda o: int(np.argmax(a.q_values(a.features(o)))))  # noqa: E731
    acts = {"table": [by_table(a) for a in table], "study3": [by_tiles(a) for a in tiles], "final": [by_tiles(a) for a in final]}
    env = WaterEnv(cfg)
    obs = env.reset(TALK_MONTH, "drought")
    for _ in range(TALK_DAY - 1):
        obs = env.step(acts["table"][1](obs))[0]
    water = list(range(225, 1201, 25))
    share = lambda o, f: [cfg.release_fractions[a(o) // len(cfg.profiles)] for a in f]  # noqa: E731
    sweep = {k: [float(np.mean(share(dataclasses.replace(obs, available=float(w)), f))) for w in water] for k, f in acts.items()}
    g = cfg.reference_gamma

    def that_month(p):
        rows = run_episode(env, p, TALK_MONTH, "drought")
        return [float(sum(r["essential_unmet"] for r in rows)), float(sum(g ** r["day"] * r["reward"] for r in rows)),
                float((rows[-1]["health_after_A"] + rows[-1]["health_after_B"]) / 2)]

    month = {k: [that_month(policy(kind, name.format(t), cfg)) for t in runs]
             for k, runs, kind, name in (("study3", STUDY3_RUNS, "study3", STUDY3), ("final", FINAL_RUNS, "final", "study4__drought__s{}"))}
    month["table"] = [that_month(GreedyAgentPolicy(cfg, a, "table")) for a in table]
    month.update({b: [that_month(p)] for b, p in make_baselines(cfg).items()})
    return {"observation": {k: v for k, v in dataclasses.asdict(obs).items()}, "water": water, "mean_release": sweep,
            "release_at_468": {k: share(obs, f) for k, f in acts.items()},
            "that_month": {"columns": ["household shortfall", "discounted return", "final crop health"], **month}}


def main():
    started = time.time()
    cfg = load_config(s4.CONFIG)
    best = json.loads((s4.OUT / "result.json").read_text(encoding="utf-8"))["best_rule"]
    jobs = []
    for sc in s4.SCENARIOS:
        jobs += [("rule", b, sc, MONTHS) for b in BASELINE_NAMES]
        jobs += [("final", f"study4__{sc}__s{t}", sc, MONTHS) for t in FINAL_RUNS]
        jobs += [("study3", STUDY3.format(t), sc, MONTHS) for t in STUDY3_RUNS]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
        results = list(pool.map(replay, jobs))
    data = {}
    for kind, name, sc, a in results:
        data.setdefault((name if kind == "rule" else kind, sc), []).append(a)
    data = {k: np.stack(v) for k, v in data.items()}                     # (runs, months, days, columns)
    col = lambda a, c: a[..., COLS.index(c)]  # noqa: E731
    disc = cfg.reference_gamma ** np.arange(cfg.episode_days)
    out = {"months": [MONTHS[0], MONTHS[-1]], "best_rule": best, "scenarios": {}}
    for sc in s4.SCENARIOS:
        rows = {}
        for key in (best[sc], "study3", "final"):
            a = data[(key, sc)]
            w = a[..., -1]
            rows["rule" if key == best[sc] else key] = {
                "return_parts": {p: float((col(a, p) * disc).sum(-1).mean()) for p in PARTS},
                "return": float(sum((col(a, p) * disc).sum(-1).mean() for p in PARTS)),
                "release_by_weather": [float(col(a, "release_fraction")[w == i].mean()) if (w == i).any() else None for i in range(3)],
                "release_on_hot_days_per_run": [float(x[..., 0][x[..., -1] == 2].mean()) for x in a],
                "household_shortfall_by_day": col(a, "essential_unmet").mean((0, 1)).tolist(),
                "stress_A_by_day": col(a, "stress_A").mean((0, 1)).tolist(),
                "stress_B_by_day": col(a, "stress_B").mean((0, 1)).tolist(),
                "irrigation_A_per_run": col(a, "irrigation_A").sum(-1).mean(1).tolist(),
                "irrigation_B_per_run": col(a, "irrigation_B").sum(-1).mean(1).tolist(),
                "priority_one_farm_days_3_to_8_per_run": (col(a, "action_id")[:, :, 2:8] % 5 >= 3).mean((1, 2)).tolist(),
                "priority_towns_days_15_to_30_per_run": (col(a, "action_id")[:, :, 14:] % 5 == 1).mean((1, 2)).tolist(),
                "priority_farm_B_share_by_day": (col(a, "action_id") % 5 == 4).mean((0, 1)).tolist(),
                "priority_towns_share_by_day": (col(a, "action_id") % 5 == 1).mean((0, 1)).tolist()}
        out["scenarios"][sc] = {**rows, "rule_returns": {b: float((sum(col(data[(b, sc)], p) for p in PARTS) * disc).sum(-1).mean())
                                                         for b in BASELINE_NAMES}}
    out["day23"] = day23(cfg)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "behaviour.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote data/behaviour.json in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
