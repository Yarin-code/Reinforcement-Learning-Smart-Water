"""Study 4 (docs/STUDY4_PROTOCOL.md): configuration, tiles, step-size schedule, training loop, single-use test and
statistics. Synthetic data, unit-test seeds and very short runs only: no test month (63000-64999) is evaluated here."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from smartwater import study4 as s4
from smartwater.baselines import BASELINE_NAMES
from smartwater.config import load_config
from smartwater.environment import WaterEnv
from smartwater.study3_train import train_tile_sarsa
from smartwater.tile_coding import TileCoder

from .conftest import ROOT, make_obs


@pytest.fixture(scope="module")
def cfg4():
    return load_config(ROOT / "configs" / "study4.json")


@pytest.fixture(scope="module")
def study4(cfg4):
    return cfg4.raw["study4"]


# --------------------------------------------------------------------------- configuration and protocol


def test_config_differs_from_default_only_in_the_documented_places():
    a = json.loads((ROOT / "configs" / "study4.json").read_text(encoding="utf-8"))
    b = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    a.pop("study4"), a.pop("study"), b.pop("study", None)
    assert a["seeds"].pop("training") == list(range(71, 81))
    b["seeds"].pop("training")
    assert a == b


def test_the_protocol_lists_105_models_with_unique_names(cfg4):
    jobs = s4.all_jobs(cfg4)
    assert len(jobs) == 105 and len({j.name for j in jobs}) == 105
    main = [j for j in jobs if j.config == "study4"]
    assert len(main) == 40 and all(j.episodes == 256_000 and j.decreasing and j.tiles == "study4" for j in main)
    assert {j.scenario for j in main} == set(s4.SCENARIOS)
    control = [j for j in jobs if j.config == "study3_settings"]
    assert all(j.episodes == 32_000 and not j.decreasing and j.tiles == "study3" and j.scenario == "normal" for j in control)


def test_seed_ranges_are_new_and_disjoint(cfg4, study4):
    used = [(20000, 24000), (30000, 30199), (40000, 40999), (50000, 52999), (60000, 62999), (90000, 90999)]
    for lo, hi in (study4["test_4_locked"], study4["development"]):
        assert all(hi < a or lo > b for a, b in used)
    for seed in study4["training_seeds"]:
        assert cfg4.seeds.training_episode_seed(seed, 0) > 1_000_000


# --------------------------------------------------------------------------- tiles


def observations(cfg, n_episodes=6):
    env, rng = WaterEnv(cfg), np.random.default_rng(4)
    for k in range(n_episodes):
        obs, done = env.reset(90000 + k, s4.SCENARIOS[k % 4]), False
        while not done:
            yield obs
            obs, _, done, _ = env.step(int(rng.integers(cfg.n_actions)))


def test_study3_groups_give_exactly_the_study3_features(cfg4, study4):
    mine, original = s4.GroupedTileCoder(cfg4, study4["tile_groups"]["study3"]), TileCoder(cfg4)
    assert (mine.n_features, mine.n_active) == (original.n_features, original.n_active) == (35_112, 24)
    for obs in observations(cfg4):
        assert np.array_equal(mine.active(obs), original.active(obs))


def test_study4_tiles_are_distinct_and_see_the_new_interactions(cfg4, study4):
    coder = s4.GroupedTileCoder(cfg4, study4["tile_groups"]["study4"])
    assert (coder.n_features, coder.n_active) == (95_040, 32)
    for obs in observations(cfg4):
        x = coder.active(obs)
        assert len(set(x.tolist())) == 32 and 0 <= x.min() and x.max() < coder.n_features
    early, late = coder.active(make_obs(day=2)), coder.active(make_obs(day=27))
    first_group = slice(0, 8)  # water, both soils and (new) the day
    assert not set(early[first_group]) & set(late[first_group])


def test_bad_tile_groups_are_rejected(cfg4):
    for group in ({"name": "G", "inputs": [], "bins": []}, {"name": "G", "inputs": ["day"], "bins": [4, 4]}):
        with pytest.raises(ValueError):
            s4.GroupedTileCoder(cfg4, [group])


# --------------------------------------------------------------------------- step size


def test_step_schedule_holds_then_decreases_to_zero():
    s = s4.StepSchedule(0.1, 1000, True, 0.3)
    values = [s.value(e) for e in range(1000)]
    assert values[:301] == [0.1] * 301
    assert all(b < a for a, b in zip(values[300:], values[301:]))
    assert s.value(650) == pytest.approx(0.05) and 0 < values[-1] < 2e-4
    assert {s4.StepSchedule(0.1, 1000, False).value(e) for e in range(1000)} == {0.1}


# --------------------------------------------------------------------------- training loop


def test_study3_settings_reproduce_the_study3_trainer_bit_for_bit(study4):
    cfg3 = load_config(ROOT / "configs" / "study3.json")
    original, _, _ = train_tile_sarsa(cfg3, 40, 41, 0.10)
    mine, _, _ = s4.train_study4(cfg3, "normal", 41, 40, s4.StepSchedule(0.10, 40, False), study4["tile_groups"]["study3"],
                                 study4["epsilon"])
    assert mine.weights_hash() == original.weights_hash()


def test_one_update_moves_the_value_by_the_scheduled_step(cfg4, study4):
    coder = s4.GroupedTileCoder(cfg4, study4["tile_groups"]["study4"])
    agent = s4.TileSarsaAgent(coder, cfg4.n_actions, 0.1, 0.97, 1)
    agent.alpha_per_feature = 0.04 / agent.n_active  # what the training loop does once per episode
    x = coder.active(make_obs())
    delta = agent.update(x, 3, -2.0, True)
    assert delta == -2.0
    assert agent.q_values(x)[3] == pytest.approx(0.04 * -2.0)
    assert np.count_nonzero(agent.w) == 32


def test_training_is_deterministic_and_checkpoints_do_not_change_it(cfg4, study4):
    args = (cfg4, "heatwave", 71, 30, s4.StepSchedule(0.1, 30, True), study4["tile_groups"]["study4"], study4["epsilon"])
    seen = []
    a, curve, _ = s4.train_study4(*args)
    b, _, _ = s4.train_study4(*args, checkpoint_every=10, on_checkpoint=lambda k, agent: seen.append(k))
    assert a.weights_hash() == b.weights_hash()
    assert seen == [0, 10, 20, 30] and curve[-1]["episodes_completed"] == 30


def test_saved_models_load_exactly_and_tampering_is_detected(cfg4, study4, tmp_path):
    agent, _, _ = s4.train_study4(cfg4, "drought", 72, 5, s4.StepSchedule(0.1, 5, True), study4["tile_groups"]["study4"],
                                  study4["epsilon"])
    agent.save(tmp_path / "m", {"study": 4})
    loaded, _ = s4.load_model(tmp_path / "m", cfg4)
    assert np.array_equal(loaded.w, agent.w) and not loaded.w.flags.writeable
    meta = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    (tmp_path / "m.json").write_text(json.dumps({**meta, "model_hash": "0" * 24}), encoding="utf-8")
    with pytest.raises(ValueError):
        s4.load_model(tmp_path / "m", cfg4)


# --------------------------------------------------------------------------- freeze and single use


def test_training_and_test_refuse_a_changed_protocol(tmp_path, monkeypatch):
    protocol = tmp_path / "protocol.md"
    protocol.write_text("fixed", encoding="utf-8")
    monkeypatch.setattr(s4, "PROTOCOL", protocol)
    monkeypatch.setattr(s4, "CONFIG", str(ROOT / "configs" / "study4.json"))
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"protocol_sha256": s4.sha256(protocol),
                                  "config_sha256": s4.sha256(ROOT / "configs" / "study4.json")}), encoding="utf-8")
    monkeypatch.setattr(s4, "PROTOCOL_RECORD", record)
    s4.verify_protocol()
    protocol.write_text("edited later", encoding="utf-8")
    with pytest.raises(SystemExit):
        s4.verify_protocol()


def test_the_test_months_are_used_once(tmp_path, monkeypatch):
    exposure = tmp_path / "test_exposure.json"
    exposure.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(s4, "TEST_EXPOSURE", exposure)
    monkeypatch.setattr(s4, "verify_for_test", lambda: {"source_hash": ""})
    with pytest.raises(SystemExit):
        s4.cmd_evaluate(1)


def test_the_test_needs_frozen_models(tmp_path, monkeypatch):
    monkeypatch.setattr(s4, "verify_protocol", lambda: {"protocol_sha256": "x"})
    monkeypatch.setattr(s4, "FROZEN_MODELS", tmp_path / "missing.json")
    with pytest.raises(SystemExit):
        s4.verify_for_test()


# --------------------------------------------------------------------------- statistics


def test_compare_matches_a_hand_calculation():
    a = np.array([[1.0, 3.0], [2.0, 2.0], [4.0, 6.0], [0.0, 2.0]])
    b = np.array([1.0, 1.0, 3.0, 2.0])
    boot = s4.Bootstrap(4, replicates=200)
    boot.runs[2] = np.ones((200, 2))
    c = s4.compare(a, b, boot, 2.0, 1)
    d = np.array([1.0, 1.0, 2.0, -1.0])
    se = d.std(ddof=1) / 2
    assert c["D"] == pytest.approx(0.75) and c["SE"] == pytest.approx(se)
    assert c["adj_low"] == pytest.approx(0.75 - 2 * se) and c["ci95_high"] == pytest.approx(0.75 + 1.96 * se)
    assert c["per_run_D"] == pytest.approx([0.0, 1.5]) and c["runs_positive"] == 1


def test_family_quantiles():
    from statistics import NormalDist

    assert s4.Z_FAMILY_24 == pytest.approx(NormalDist().inv_cdf(1 - 0.05 / 48), abs=5e-4)
    assert s4.Z_FAMILY_3 == pytest.approx(NormalDist().inv_cdf(1 - 0.05 / 6), abs=5e-4)


def test_analysis_on_synthetic_results(tmp_path, cfg4):
    """An agent that is 1 point above every rule everywhere must be reported as such, scenario by scenario."""
    rng, rows, months = np.random.default_rng(0), [], range(63000, 63040)
    level = {**{b: -float(i + 5) for i, b in enumerate(BASELINE_NAMES)}, "study3_settings": -5.5, "own_scenario": -5.2,
             "longer": -5.5, "longer_decreasing": -5.0, "all_but_tiles": -4.9, "study4": -4.0}
    policies = [(b, "", None, s4.SCENARIOS) for b in BASELINE_NAMES] + [(j.config, j.scenario, j.seed, j.test_on)
                                                                      for j in s4.all_jobs(cfg4)]
    noise = {(sc, m): rng.normal(0, 1) for sc in s4.SCENARIOS for m in months}
    for name, trained_on, run, scenarios in policies:
        for sc in scenarios:
            for m in months:
                value = level[name] + noise[(sc, m)] + rng.normal(0, 0.01)
                rows.append({"policy": name, "trained_on": trained_on, "run": "" if run is None else run, "scenario": sc,
                             "seed": m, **{k: value if k == s4.PRIMARY else 1.0 for k in s4.METRICS}})
    s4.write_rows(tmp_path / "episodes.csv.gz", rows)
    out = s4.analyze(s4.Results(tmp_path / "episodes.csv.gz"))
    assert out["beats_every_rule_in_all_four_scenarios"]
    for sc in s4.SCENARIOS:
        v = out["primary"][sc]
        assert v["best_rule"] == BASELINE_NAMES[0] and v["share_of_single_months_above_best_rule"] == 1.0
        assert v["versus"][BASELINE_NAMES[0]]["D"] == pytest.approx(1.0, abs=0.01)
        assert v["versus"][BASELINE_NAMES[0]]["runs_positive"] == 10
    assert out["causes"]["C3_decreasing_step_normal"]["D"] == pytest.approx(0.5, abs=0.02)
    assert out["causes"]["C1_training_scenario_heatwave"]["supported"]
    assert out["descriptive"]["finer_tiles_normal"]["D"] == pytest.approx(1.0, abs=0.02)
    assert not math.isnan(out["drought_screen"]["limit"])
