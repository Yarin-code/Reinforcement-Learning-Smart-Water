"""Study 3 Extension (docs/STUDY3_EXTENSION_PROTOCOL.md): schedule and trainer equivalence with Study 3, snapshot and
resume exactness, read-only checkpoints, seed guards, configuration, and the frozen screening rule."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from smartwater import study3_ext as ext
from smartwater.agents import EpsilonSchedule
from smartwater.baselines import BASELINE_NAMES
from smartwater.config import build_config, load_config
from smartwater.evaluate import evaluate_policies
from smartwater.study3_train import train_tile_sarsa
from smartwater.tile_sarsa import GreedyTilePolicy, load_tile_agent

from .conftest import ROOT

T = 99  # test-only training seed (environment seeds 99,000,000+), never used by any study


@pytest.fixture(scope="module")
def tcfg(cfg):
    raw = copy.deepcopy(cfg.raw)
    raw["seeds"]["training"] = [T]
    scen = {n: {"description": s.description, "inflow_offset": s.inflow_offset,
                "force_weather": None if s.force_weather is None else ("cool", "normal", "hot")[s.force_weather],
                "town_demand_offset": s.town_demand_offset} for n, s in cfg.scenarios.items()}
    return build_config(raw, scen, source="<test>")


@pytest.fixture(scope="module")
def ecfg():
    return load_config(ROOT / "configs" / "study3_extension.json")


# --------------------------------------------------------------------------- schedule and trainer equivalence


def test_fixed_horizon_schedule_equals_the_original_32k_schedule_exactly():
    original = EpsilonSchedule(0.5, 0.05, 0.8, 32000)
    fixed = ext.FixedHorizonEpsilon(0.5, 0.05, 25600)
    assert original.decay_episodes == 25600
    assert all(fixed.value(e) == original.value(e) for e in range(32000))  # bitwise equal floats
    assert all(fixed.value(e) == 0.05 for e in range(25600, 128000, 997))
    assert fixed.value(0) == 0.5 and fixed.value(25599) > 0.05


def _hash_and_returns(agent, curve):
    return agent.weights_hash(), [r["discounted_return_ref"] for r in curve]


def test_extension_trainer_reproduces_the_study3_trainer(tcfg):
    n = 15  # original schedule decays over round(0.8 * 15) = 12 episodes
    a0, c0, _ = train_tile_sarsa(tcfg, n, T, 0.15)
    a1, c1, _ = ext.train_ext(tcfg, T, 0.15, n, ext.FixedHorizonEpsilon(0.5, 0.05, 12))
    assert _hash_and_returns(a0, c0) == _hash_and_returns(a1, c1)
    assert [r["epsilon"] for r in c0] == [r["epsilon"] for r in c1]


def test_snapshot_of_a_longer_run_equals_a_short_original_run(tcfg):
    snaps = {}
    ext.train_ext(tcfg, T, 0.10, 25, ext.FixedHorizonEpsilon(0.5, 0.05, 12), snapshots=[15, 25],
                  on_snapshot=lambda k, ag, cv: snaps.__setitem__(k, ag.weights_hash()))
    short, _, _ = train_tile_sarsa(tcfg, 15, T, 0.10)
    assert snaps[15] == short.weights_hash() and snaps[25] != snaps[15]


def test_checkpoints_do_not_change_training(tcfg):
    seen = []

    def greedy_eval(k, agent, curve):
        pol = GreedyTilePolicy(tcfg, agent, "ck")
        res = evaluate_policies(tcfg, {"ck": pol}, "drought", [90040, 90041], include_essential_only=False)
        seen.append((k, len(curve), np.mean([s["discounted_return_ref"] for s in res.summaries])))

    sch = ext.FixedHorizonEpsilon(0.5, 0.05, 12)
    a, c, _ = ext.train_ext(tcfg, T, 0.20, 20, sch)
    b, d, _ = ext.train_ext(tcfg, T, 0.20, 20, sch, checkpoint_every=5, on_checkpoint=greedy_eval)
    assert _hash_and_returns(a, c) == _hash_and_returns(b, d)
    assert [k for k, _, _ in seen] == [0, 5, 10, 15, 20] and [n for _, n, _ in seen] == [0, 5, 10, 15, 20]


def test_resume_from_a_saved_snapshot_is_bit_identical(tcfg, tmp_path):
    sch = ext.FixedHorizonEpsilon(0.5, 0.05, 12)
    full, full_curve, _ = ext.train_ext(tcfg, T, 0.15, 24, sch)
    state = {}

    def save(k, agent, curve):
        agent.save(tmp_path / "snap", {"name": "snap", "episodes": k})
        ext._write_gz_csv(tmp_path / "curve.csv.gz", curve)
        state.update(rng=json.loads(json.dumps(agent.rng.bit_generator.state)), k=k)

    ext.train_ext(tcfg, T, 0.15, 10, sch, snapshots=[10], on_snapshot=save)
    agent, _ = load_tile_agent(tmp_path / "snap", tcfg)
    agent.w, agent.feature_action_visits, agent.feature_visits = (agent.w.copy(), agent.feature_action_visits.copy(),
                                                                  agent.feature_visits.copy())
    agent.rng.bit_generator.state = state["rng"]
    curve = ext._read_curve(tmp_path / "curve.csv.gz")
    resumed, resumed_curve, _ = ext.train_ext(tcfg, T, 0.15, 24, sch, resume=(agent, state["k"], curve))
    assert resumed.weights_hash() == full.weights_hash()
    assert [r["discounted_return_ref"] for r in resumed_curve] == [r["discounted_return_ref"] for r in full_curve]
    assert resumed.updates == full.updates


# --------------------------------------------------------------------------- configuration and seeds


def test_config_differs_from_default_only_in_seeds_and_extension_block():
    d = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    e = json.loads((ROOT / "configs" / "study3_extension.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in d.items() if k != "seeds"} == \
        {k: v for k, v in e.items() if k not in ("seeds", "study3_extension", "study")}
    assert {k: v for k, v in d["seeds"].items() if k != "training"} == \
        {k: v for k, v in e["seeds"].items() if k != "training"}
    assert e["study3_extension"]["epsilon"]["decay_episodes"] == 25600


def test_new_ranges_are_fresh_and_disjoint(ecfg):
    s = ext.settings(ecfg)
    new = [tuple(s[k]) for k in ("development", "validation", "test_reserved_locked")]
    old = []
    for name in ("default", "study2", "study3"):
        c = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
        old += [tuple(v) for k, v in c["seeds"].items() if isinstance(v, list) and len(v) == 2 and k != "training"]
        old += [tuple(v) for v in (c.get("study3") or {}).values() if isinstance(v, list) and len(v) == 2 and v[0] > 1000]
        old_train = set(c["seeds"]["training"])
        assert not old_train & set(s["screening_training_seeds"] + s["confirmatory_training_seeds_reserved"])
    for lo, hi in new:
        assert all(hi < a or b < lo for a, b in old)
    assert all(new[i][1] < new[j][0] or new[j][1] < new[i][0] for i in range(3) for j in range(i + 1, 3))


@pytest.mark.parametrize("mode,seeds", [
    ("validation", [62000]), ("validation", [62999]), ("development", [61000]), ("validation", [60000]),
    ("validation", [30000]), ("validation", [22000]), ("development", [51000]), ("validation", [23199, 23200]),
    ("development", [52099, 52100]), ("confirm", [62000]), ("validation", []), ("validation", [23000, 23000]),
])
def test_guard_refuses(ecfg, mode, seeds):
    with pytest.raises(SystemExit):
        ext.guard_seeds(ecfg, seeds, mode)


def test_guard_allows_dev_and_validation(ecfg):
    assert ext.mode_seeds(ecfg, "validation") == list(range(23000, 23200))
    assert ext.mode_seeds(ecfg, "development") == list(range(52000, 52100))


def test_training_seed_allow_list(ecfg):
    for t in (51, 52, 53):
        ext.check_training_seed(ecfg, t)
    for t in (61, 70, 41, 31, 11, 54):
        with pytest.raises(SystemExit):
            ext.check_training_seed(ecfg, t)


def test_curve_round_trip_is_exact(tmp_path):
    rows = [{"episode": 0, "scenario": "normal", "env_seed": 99000000, "epsilon": 0.5,
             "discounted_return_ref": -6.123456789012345, "mean_abs_td_error": 0.1 + 0.2},
            {"episode": 1, "scenario": "normal", "env_seed": 99000001, "epsilon": 0.48,
             "discounted_return_ref": -5.0, "mean_abs_td_error": 1e-17, "features_visited": 7, "max_abs_weight": 2.5}]
    ext._write_gz_csv(tmp_path / "c.csv.gz", rows)
    assert ext._read_curve(tmp_path / "c.csv.gz") == rows


def test_gate_b_models_are_unchanged():
    if not all(__import__("pathlib").Path(m["npz"]).exists()
               for m in json.loads(ext.GATE_B_MANIFEST.read_text(encoding="utf-8"))["models"]):
        pytest.skip("Study 3 Gate B weights are kept locally and not shipped")
    assert len(ext.verify_gate_b_files()) == 30


# --------------------------------------------------------------------------- screening rule


def _rows(effects: dict, shortfalls: dict, per_run_sign: dict | None = None) -> list[dict]:
    rows = []
    seeds = range(23000, 23020)
    for sc in ext.SCENARIOS:
        for b in BASELINE_NAMES:
            for e in seeds:
                rows.append({"policy": b, "scenario": sc, "seed": e, "discounted_return_ref": -21.0 + 0.01 * (e % 3),
                             "avoidable_essential_shortfall_volume": 120.0 if b == "heuristic_rule" else 150.0})
        for (a, k), eff in effects.items():
            for t in (51, 52, 53):
                sign = (per_run_sign or {}).get((a, k, t), 1.0)
                for e in seeds:
                    v = -20.0 + (eff * sign if sc == "drought" else 0.0) + 0.01 * (e % 5)
                    rows.append({"policy": ext.snapshot_name(a, k, t), "scenario": sc, "seed": e,
                                 "discounted_return_ref": v, "avoidable_essential_shortfall_volume": shortfalls[(a, k)],
                                 "tile_q_abs_max": 20.0})
    return rows


SETTINGS = {"alpha_effective": [0.10, 0.15, 0.20], "snapshots": [32000, 64000, 128000],
            "screening_training_seeds": [51, 52, 53], "control": {"alpha_effective": 0.10, "episodes": 32000},
            "selection": {"min_drought_gain_over_control": 0.10, "min_positive_paired_runs": 2,
                          "heuristic_screen_tolerance": 10.0, "max_shortfall_increase_over_control": 10.0,
                          "q_abs_instability_limit": 500.0}}


def _grid(default=0.0):
    return {(a, k): default for a in SETTINGS["alpha_effective"] for k in SETTINGS["snapshots"]}


def test_selection_rule_criteria_and_tie_breaks():
    eff, sf = _grid(), _grid(100.0)
    eff[(0.15, 64000)] = 0.30   # best, but shortfall 125 > heuristic 120 + 10? no: 125 <= 130 and <= control+10? no
    sf[(0.15, 64000)] = 125.0   # exceeds control (100) + 10 -> ineligible
    eff[(0.20, 128000)] = 0.20  # eligible
    eff[(0.10, 128000)] = 0.20  # exact tie with (0.20, 128k): same budget -> lower alpha wins
    eff[(0.15, 32000)] = 0.05   # below the +0.10 gain threshold
    sel = ext.select(_rows(eff, sf), SETTINGS)
    by = {(r["alpha_effective"], r["episodes"]): r for r in sel["candidates"]}
    assert not by[(0.15, 64000)]["eligible"] and not by[(0.15, 64000)]["crit_shortfall_vs_control"]
    assert not by[(0.15, 32000)]["eligible"] and not by[(0.10, 32000)]["eligible"]  # the control itself
    assert sel["selected"] == ext.config_id(0.10, 128000)
    eff[(0.10, 64000)] = 0.20  # exact tie with a shorter budget wins first
    assert ext.select(_rows(eff, sf), SETTINGS)["selected"] == ext.config_id(0.10, 64000)


def test_selection_needs_two_positive_runs_and_returns_none_otherwise():
    eff, sf = _grid(), _grid(100.0)
    eff[(0.20, 64000)] = 0.90
    signs = {(0.20, 64000, 52): -0.1, (0.20, 64000, 53): -0.2}  # one positive run; mean (0.9-0.09-0.18)/3 = 0.21
    sel = ext.select(_rows(eff, sf, signs), SETTINGS)
    r = next(x for x in sel["candidates"] if x["alpha_effective"] == 0.20 and x["episodes"] == 64000)
    assert r["D_vs_control"] > 0.10 and r["n_runs_positive"] == 1 and not r["eligible"]
    assert sel["selected"] is None and "stop" in sel["recommendation"]


def test_heuristic_screen_is_applied():
    eff, sf = _grid(), _grid(125.0)  # control 125; heuristic_rule 120 -> limit 130
    eff[(0.15, 128000)] = 0.5
    sf[(0.15, 128000)] = 131.0  # within control + 10 but above heuristic + 10
    sel = ext.select(_rows(eff, sf), SETTINGS)
    r = next(x for x in sel["candidates"] if x["alpha_effective"] == 0.15 and x["episodes"] == 128000)
    assert r["crit_shortfall_vs_control"] and not r["crit_heuristic_screen"] and not r["eligible"]
