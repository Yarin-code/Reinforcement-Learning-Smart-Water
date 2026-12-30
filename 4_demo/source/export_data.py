"""Export everything the simulator needs from the frozen models (run from anywhere; needs the project's 3_code folder).

    python export_data.py <path to 3_code> <output folder>

agents.json   greedy policies as float32 weights: the table and the Study 3 tile agent of the talk (seed 42) and the four
              final agents of Study 4 (seed 71, one per scenario)
months.json   recorded months with every policy, to check engine.js: 12 development months per scenario (53000-53011, the
              first twelve, not chosen by result) and the drought month of the talk (61317)
results.json  the published results of the four studies
No test month of Study 4 (63000-64999) is used.
"""
import base64
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CODE, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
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

TABLE = "outputs/study3/models/final/sarsa_a0.01_g0.97_e32000_eps0.5_normal_s42"
TILES = "outputs/study3/models/final/tile_sarsa_a0.1_g0.97_e32000_eps0.5_raw_s42"
MONTHS = [(sc, m) for sc in s4.SCENARIOS for m in range(53000, 53012)] + [("drought", 61317)]
DAILY = ("action_id", "available", "storage_after", "essential_unmet", "optional_alloc_A", "optional_alloc_B", "irrigation_A", "irrigation_B",
         "soil_after_A", "soil_after_B", "health_after_A", "health_after_B", "stress_A", "stress_B", "reward")


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def tile_agent(agent, groups):
    used = np.flatnonzero((agent.w != 0).any(axis=0))
    return {"kind": "tiles", "groups": groups, "n_features": int(agent.n_features), "features": b64(used.astype("<u4")),
            "weights": b64(agent.w[:, used].astype("<f4")), "layout": "weights[action * n_used + k] belongs to feature features[k]; every other weight is 0"}


def record(job):
    scenario, month = job
    cfg, cfg3 = load_config(s4.CONFIG), load_config("configs/study3.json")
    env = WaterEnv(cfg)
    policies = dict(make_baselines(cfg))
    table = load_agent(TABLE, cfg3)[0]
    study3 = load_tile_agent(TILES, cfg3)[0]
    final = s4.load_model(s4.MODELS / f"study4__{scenario}__s71", cfg)[0]
    policies["table"] = GreedyAgentPolicy(cfg, table, "table")
    policies["study3"] = GreedyTilePolicy(cfg, study3, "study3")
    policies["final"] = GreedyTilePolicy(cfg, final, "final")
    q = {"table": lambda o: table.q[encode_state(cfg3, o)], "study3": lambda o: study3.q_values(study3.features(o)),
         "final": lambda o: final.q_values(final.features(o))}
    env.reset(month, scenario)
    x = env.exogenous
    out = {"scenario": scenario, "month": month, "weather": list(x.weather), "inflow": list(x.inflow), "noise": [list(n) for n in x.town_noise], "runs": {}}
    for name, p in policies.items():
        values = []
        rows = run_episode(env, p, month, scenario, on_day=(lambda o, i: values.append([round(float(v), 6) for v in q[name](o)])) if name in q else None)
        run = {k: [round(float(r[k]), 9) if k != "action_id" else int(r[k]) for r in rows] for k in DAILY}
        run["return"] = float(sum(cfg.reference_gamma ** r["day"] * r["reward"] for r in rows))
        if values:
            run["q"] = values
        out["runs"][name] = run
    return out


def results():
    o = CODE / "outputs"
    r4 = json.loads((o / "study4/result.json").read_text(encoding="utf-8"))
    r3 = json.loads((o / "study3/gate_b/confirmatory_result.json").read_text(encoding="utf-8"))["scenarios"]
    r2 = json.loads((o / "study2/test/confirmatory_result.json").read_text(encoding="utf-8"))["scenarios"]
    keep = lambda c: {k: round(c[k], 4) for k in ("D", "ci95_low", "ci95_high")}  # noqa: E731
    best1 = {r["scenario"]: r["policy"] for r in csv.DictReader(open(o / "phase5/baselines_summary.csv", encoding="utf-8")) if r["kind"] == "baseline" and r["rank_by_mean_discounted_return"] == "1"}
    s1 = {}
    for r in csv.DictReader(open(o / "phase5/paired_comparisons.csv", encoding="utf-8")):
        if r["comparison"] == "algorithm_vs_baseline" and r["metric"] == "discounted_return_ref" and best1[r["scenario"]] == r["right"]:
            s1.setdefault(r["scenario"], {"best_rule": r["right"]})[r["left"]] = keep({k: float(r[k]) for k in ("D", "ci95_low", "ci95_high")})
    s2 = {sc: {"best_rule": v["best_baseline"], **{a: keep(next(c for c in v["comparisons"] if c["config"].startswith(a) and c["baseline"] == v["best_baseline"])) for a in ("qlearning", "sarsa")}} for sc, v in r2.items()}
    s3 = {sc: {"best_rule": v["best_baseline_on_test"], "study3": keep(next(c for c in v["comparisons"] if c["versus"] == v["best_baseline_on_test"]))} for sc, v in r3.items()}
    g = r4["gain_over_best_rule"]
    s4_ = {sc: {"best_rule": v["best_rule"], "final": keep(v["versus"][v["best_rule"]]), "study3_settings": keep(g[f"study3_settings|trained on normal|tested in {sc}"]),
                "share_of_single_months_above_best_rule": round(v["share_of_single_months_above_best_rule"], 4), "gain_over_each_rule": {b: round(c["D"], 4) for b, c in v["versus"].items()},
                "physical": {p: {k: round(m[k], 4) for k in ("essential_shortfall_volume", "final_mean_health", "mean_daily_stress", "optional_served_frac")} for p, m in r4["physical"][sc].items()}}
           for sc, v in r4["primary"].items()}
    return {"note": "D: mean difference in the discounted return of a month to the best rule of the scenario, on the test months of each study",
            "test_months_per_scenario": {"study1": 200, "study2": 200, "study3": 1000, "study4": 2000}, "study1": s1, "study2": s2, "study3": s3, "study4": s4_,
            "final_agent_outside_its_scenario": {k.split("|")[1][11:] + " -> " + k.split("|")[2][10:]: round(c["D"], 2) for k, c in g.items() if k.startswith("study4|")}}


def main():
    cfg, cfg3 = load_config(s4.CONFIG), load_config("configs/study3.json")
    groups = s4.settings(cfg)["tile_groups"]
    table = load_agent(TABLE, cfg3)[0]
    agents = {"table": {"kind": "table", "label": "SARSA with a table (Study 3 control, seed 42)", "q": b64(table.q.astype("<f4")), "layout": "q[state * 15 + action], 2592 states"},
              "study3": {"label": "SARSA with tile coding, Study 3 (seed 42)", **tile_agent(load_tile_agent(TILES, cfg3)[0], groups["study3"])},
              "final": {sc: {"label": f"final agent for {sc} (Study 4, seed 71)", **tile_agent(s4.load_model(s4.MODELS / f"study4__{sc}__s71", cfg)[0], groups["study4"])} for sc in s4.SCENARIOS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "agents.json").write_text(json.dumps(agents), encoding="utf-8")
    with ProcessPoolExecutor(6) as pool:
        months = list(pool.map(record, MONTHS))
    (OUT / "months.json").write_text(json.dumps({"daily_fields": DAILY, "months": months}, separators=(",", ":")), encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(results(), indent=1), encoding="utf-8")
    print("exported", len(months), "months")


if __name__ == "__main__":
    main()
