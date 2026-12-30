"""Study 3 set-up (docs/STUDY3_PROTOCOL.md): configuration, seed guards, paired conditions, selection rule."""

from __future__ import annotations

import json

import pytest

from smartwater import study3 as s3
from smartwater.baselines import BASELINE_NAMES, make_baselines
from smartwater.cli import guard_seeds
from smartwater.config import load_config
from smartwater.evaluate import evaluate_policies
from smartwater.study3_train import check_training_seed
from smartwater.tile_coding import TileCoder
from smartwater.tile_sarsa import GreedyTilePolicy, TileSarsaAgent

from .conftest import ROOT

STUDY3 = ROOT / "configs" / "study3.json"


@pytest.fixture(scope="module")
def cfg3():
    return load_config(STUDY3)


def test_study3_config_differs_from_default_only_in_seeds_and_study3(cfg3):
    d = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    s = json.loads(STUDY3.read_text(encoding="utf-8"))
    assert {k: v for k, v in d.items() if k != "seeds"} == {k: v for k, v in s.items() if k not in ("seeds", "study3", "study")}
    assert {k: v for k, v in d["seeds"].items() if k != "training"} == {k: v for k, v in s["seeds"].items() if k != "training"}
    assert s["seeds"]["training"] == [31, 32, 33] + list(range(41, 51))


def test_reserved_ranges_are_disjoint_from_every_earlier_range(cfg, cfg3):
    cfg2 = load_config(ROOT / "configs" / "study2.json")
    earlier = list(cfg2.seeds.ranges().values())
    new = [tuple(cfg3.raw["study3"][k]) for k in ("development_smoke", "validation_3", "test_3_locked")]
    for lo, hi in new:
        for lo2, hi2 in earlier:
            assert hi < lo2 or hi2 < lo
    for a in range(len(new)):
        for b in range(a + 1, len(new)):
            assert new[a][1] < new[b][0] or new[b][1] < new[a][0]
    assert not set(cfg3.raw["study3"]["screening_training_seeds"]) & set(cfg2.seeds.training)
    assert not set(cfg3.raw["study3"]["confirmatory_training_seeds"]) & set(cfg2.seeds.training)


def test_mode_allow_lists(cfg3):
    assert s3.mode_seeds(cfg3, "smoke") == list(range(51000, 51100))
    assert s3.mode_seeds(cfg3, "validation") == list(range(22000, 22200))
    assert s3.mode_seeds(cfg3, "validation", 5) == [22000, 22001, 22002, 22003, 22004]


@pytest.mark.parametrize("mode,seeds", [
    ("validation", [61000]), ("validation", [61999]), ("smoke", [61500]),  # locked Study 3 test
    ("validation", [30000]), ("validation", [60199]),  # Study 1 / Study 2 test
    ("validation", [22199, 22200]), ("smoke", [51099, 51100]), ("validation", [21999, 22000]),  # crossing a boundary
    ("smoke", [22000]), ("validation", [51000]),  # wrong mode
    ("validation", [90000]), ("validation", [50000]),  # unit-test / old development seeds
    ("confirm", [61000]), ("bogus", [22000]), ("validation", [22000, 22000]), ("validation", []),
])
def test_guard_refuses(cfg3, mode, seeds):
    with pytest.raises(SystemExit):
        s3.guard_study3_seeds(cfg3, seeds, mode)


def test_old_evaluator_guard_refuses_the_locked_study3_range(cfg, cfg3):
    for c in (cfg, cfg3, load_config(ROOT / "configs" / "study2.json")):
        with pytest.raises(SystemExit):
            guard_seeds(c, [61000], allow_test=True, allow_study2_test=True)
        with pytest.raises(SystemExit):
            guard_seeds(c, list(range(60990, 61010)), allow_test=True, allow_study2_test=True)
    guard_seeds(cfg3, [22000, 51000], allow_test=False)  # Study 3 validation/development stay usable


def test_gate_a_training_seeds(cfg3):
    for t in (31, 32, 33):
        check_training_seed(cfg3, t)
    for t in (41, 50, 11, 30, 34):
        with pytest.raises(SystemExit):
            check_training_seed(cfg3, t)


def test_all_policies_face_identical_exogenous_conditions(cfg):
    agent = TileSarsaAgent(TileCoder(cfg), cfg.n_actions, 0.05, 0.97, 1)
    policies = {"tile": GreedyTilePolicy(cfg, agent, "tile"), **make_baselines(cfg)}
    res = evaluate_policies(cfg, policies, "drought", [90030, 90031])
    by = {}
    for r in res.traces:
        by.setdefault((r["seed"], r["day"]), set()).add((r["inflow"], r["weather"], r["town_demand_A"], r["town_demand_B"]))
    assert all(len(v) == 1 for v in by.values())
    for r in res.traces:  # essential-first rule: essential shortfall only when water was physically short
        if r["available"] >= r["essential_demand_A"] + r["essential_demand_B"]:
            assert r["essential_unmet"] <= 1e-6


def _rows(values: dict[str, dict[int, float]], shortfall: dict[str, float]) -> list[dict]:
    rows = []
    for policy, per_seed in values.items():
        for seed, v in per_seed.items():
            rows.append({"policy": policy, "scenario": "drought", "seed": seed, "discounted_return_ref": v,
                         "avoidable_essential_shortfall_volume": shortfall[policy]})
    return rows


def test_selection_rule_on_synthetic_data():
    seeds = range(22000, 22010)
    vals, sf = {}, {}
    for b in BASELINE_NAMES:
        vals[b] = {s: -30.0 for s in seeds}
        sf[b] = 100.0
    vals["myopic_greedy"] = {s: -20.0 + (s % 2) for s in seeds}  # the reference baseline (mean -19.5)
    for t in (31, 32, 33):
        for a, base, short in ((0.01, -19.0, 105.0), (0.05, -18.9, 105.0), (0.1, -15.0, 150.0)):
            vals[f"tile_sarsa_a{a:g}_g0.97_e32000_eps0.5_raw_s{t}"] = {s: base + (s % 2) + 0.01 * (s % 3) for s in seeds}
            sf[f"tile_sarsa_a{a:g}_g0.97_e32000_eps0.5_raw_s{t}"] = short
        vals[f"sarsa_a0.01_g0.97_e32000_eps0.5_normal_s{t}"] = {s: -19.6 + (s % 2) for s in seeds}
        sf[f"sarsa_a0.01_g0.97_e32000_eps0.5_normal_s{t}"] = 100.0
    sel = s3.selection(_rows(vals, sf), {"shortfall_tolerance": 10.0, "q_abs_instability_limit": 500.0})
    assert sel["reference_baseline"] == "myopic_greedy"
    by = {c["alpha_effective"]: c for c in sel["candidates"]}
    assert not by[0.1]["eligible"]  # best score but fails the shortfall gate
    assert by[0.05]["score_D_vs_reference"] > by[0.01]["score_D_vs_reference"]
    # 0.01 is within one SE of 0.05 -> the smaller alpha is chosen
    within = by[0.05]["score_D_vs_reference"] - by[0.01]["score_D_vs_reference"] <= by[0.05]["SE"]
    assert sel["selected_alpha_effective"] == (0.01 if within else 0.05)
    assert sel["beats_matched_tabular_on_mean"] is True


def test_best_baseline_ties_break_by_name():
    table = {b: {1: {None: -1.0}} for b in BASELINE_NAMES}
    assert s3.best_baseline(table) == sorted(BASELINE_NAMES)[0]
