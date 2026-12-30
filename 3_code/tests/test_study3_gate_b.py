"""Study 3 Gate B: locked-range access path, freeze verification, single use, and the pre-registered statistics
(synthetic data only; no test seed is evaluated here)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from smartwater import study3 as s3
from smartwater import study3_gate_b as gb
from smartwater.baselines import BASELINE_NAMES
from smartwater.cli import guard_seeds
from smartwater.config import load_config
from smartwater.study3_train import check_training_seed

from .conftest import ROOT

LOCKED = list(range(61000, 62000))


@pytest.fixture(scope="module")
def cfg3():
    return load_config(ROOT / "configs" / "study3.json")


# --------------------------------------------------------------------------- seed access


def test_confirm_mode_needs_verification_and_the_full_range(cfg3):
    with pytest.raises(SystemExit):
        s3.guard_study3_seeds(cfg3, LOCKED, "confirm")  # not verified
    assert s3.guard_study3_seeds(cfg3, LOCKED, "confirm", confirm_verified=True) == LOCKED
    for bad in (LOCKED[:500], LOCKED[::-1], LOCKED + [62000], [60000] + LOCKED[1:], list(range(22000, 23000))):
        with pytest.raises(SystemExit):
            s3.guard_study3_seeds(cfg3, bad, "confirm", confirm_verified=True)
    with pytest.raises(SystemExit):
        s3.mode_seeds(cfg3, "confirm")
    with pytest.raises(SystemExit):  # other modes stay closed even when a flag is passed
        s3.guard_study3_seeds(cfg3, [61000], "validation", confirm_verified=True)


def test_old_evaluator_still_refuses_the_locked_range(cfg3):
    with pytest.raises(SystemExit):
        guard_seeds(cfg3, [61000], allow_test=True, allow_study2_test=True)


def test_final_training_needs_the_freeze_and_the_confirmatory_seeds(cfg3, tmp_path, monkeypatch):
    monkeypatch.setattr(gb, "FREEZE_RECORD", tmp_path / "missing.json")
    with pytest.raises(SystemExit):
        check_training_seed(cfg3, 41, "final")  # no freeze record
    for t in (31, 11, 51):
        with pytest.raises(SystemExit):
            check_training_seed(cfg3, t, "final")
    with pytest.raises(SystemExit):
        check_training_seed(cfg3, 41, "screen")  # Gate A stages never use 41-50


# --------------------------------------------------------------------------- freeze verification and single use


def _fake_freeze(tmp_path, monkeypatch):
    files = {}
    for attr in ("PREREG", "PROTOCOL", "SELECTION"):
        f = tmp_path / f"{attr}.txt"
        f.write_text(attr, encoding="utf-8")
        monkeypatch.setattr(gb, attr, f)
        files[attr] = f
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(gb, "CONFIG", str(ROOT / "configs" / "study3.json"))
    rec = {"preregistration_sha256": gb.sha256(files["PREREG"]), "protocol_sha256": gb.sha256(files["PROTOCOL"]),
           "validation_selection_sha256": gb.sha256(files["SELECTION"]),
           "config_sha256": gb.sha256(ROOT / "configs" / "study3.json"),
           "feature_schema_hash": gb.TileCoder(load_config(ROOT / "configs" / "study3.json")).schema_hash()}
    record = tmp_path / "freeze_record.json"
    record.write_text(json.dumps(rec), encoding="utf-8")
    monkeypatch.setattr(gb, "FREEZE_RECORD", record)
    return files


def test_freeze_record_detects_any_change(tmp_path, monkeypatch):
    files = _fake_freeze(tmp_path, monkeypatch)
    gb.verify_freeze_record()
    files["PREREG"].write_text("edited after the freeze", encoding="utf-8")
    with pytest.raises(SystemExit):
        gb.verify_freeze_record()


def test_frozen_model_files_cannot_change(tmp_path, monkeypatch):
    npz, js = tmp_path / "m_s41.npz", tmp_path / "m_s41.json"
    npz.write_bytes(b"weights")
    js.write_text("{}", encoding="utf-8")
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps({"models": [{"name": "m_s41", "npz": npz.as_posix(), "json": js.as_posix(),
                                                "npz_sha256": gb.sha256(npz), "json_sha256": gb.sha256(js)}]}))
    monkeypatch.setattr(gb, "FROZEN_MODELS", manifest)
    gb.verify_model_file(tmp_path / "m_s41")
    with pytest.raises(SystemExit):
        gb.verify_model_file(tmp_path / "other_s41")  # not frozen
    npz.write_bytes(b"weights, retrained")
    with pytest.raises(SystemExit):
        gb.verify_model_file(tmp_path / "m_s41")


def test_confirmatory_evaluation_runs_once(tmp_path, monkeypatch):
    exposure = tmp_path / "test_exposure.json"
    exposure.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(gb, "TEST_EXPOSURE", exposure)
    monkeypatch.setattr(gb, "verify_for_confirmation", lambda: ({}, {}))
    with pytest.raises(SystemExit):
        gb.confirm_evaluate(2)


def test_confirmatory_evaluation_refuses_without_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(gb, "FREEZE_RECORD", tmp_path / "missing.json")
    with pytest.raises(SystemExit):
        gb.confirm_evaluate(2)


# --------------------------------------------------------------------------- statistics


def test_bootstrap_weights_and_means():
    we, wk = gb.bootstrap_weights(50, 10, replicates=200, seed=1)
    assert we.shape == (200, 50) and wk.shape == (200, 10)
    assert (we.sum(1) == 50).all() and (wk.sum(1) == 10).all()
    we2, wk2 = gb.bootstrap_weights(50, 10, replicates=200, seed=1)
    assert np.array_equal(we, we2) and np.array_equal(wk, wk2)  # deterministic
    x = np.random.default_rng(0).normal(size=(50, 10))
    ones_e, ones_k = np.ones((1, 50)), np.ones((1, 10))
    assert gb.bootstrap_means(x, ones_e, ones_k)[0] == pytest.approx(x.mean())
    assert gb.bootstrap_means(x[:, 0], ones_e, ones_k)[0] == pytest.approx(x[:, 0].mean())


def test_crossed_bootstrap_is_wider_when_training_runs_disagree():
    rng = np.random.default_rng(2)
    run_effect = rng.normal(0, 1.0, size=10)  # large training-seed variation
    a = 0.3 + rng.normal(0, 0.2, size=(400, 1)) + run_effect[None, :]
    b = np.zeros((400, 10))
    we, wk = gb.bootstrap_weights(400, 10, replicates=2000, seed=3)
    diff = gb.bootstrap_means(a, we, wk) - gb.bootstrap_means(b, we, wk)
    lo, hi = gb.bootstrap_ci(diff, 0.05)
    st = gb.paired_stats(a, b)
    assert (hi - lo) > 3 * (st["ci95_high"] - st["ci95_low"])  # episode-only CI ignores run uncertainty


def _synthetic_rows(effect_tab: float, effect_base: float, seed: int = 5) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for sc in gb.SCENARIOS:
        ep = rng.normal(-20, 2, size=1000)  # shared exogenous difficulty per episode
        def add(policy, vals, short):
            for s, v, sh in zip(range(61000, 62000), vals, short):
                rows.append({"policy": policy, "scenario": sc, "seed": s, "discounted_return_ref": float(v),
                             "avoidable_essential_shortfall_volume": float(sh), "essential_shortfall_volume": float(sh),
                             "essential_shortfall_days": 1.0})
        for b in BASELINE_NAMES:
            add(b, ep + rng.normal(0, 0.5, 1000), np.full(1000, 140.0))
        add(gb.ESSENTIAL_ONLY, ep - 40, np.zeros(1000))
        for t in range(41, 51):
            add(f"sarsa_a0.01_g0.97_e32000_eps0.5_normal_s{t}", ep + effect_base - effect_tab + rng.normal(0, 0.5, 1000),
                np.full(1000, 135.0))
            add(f"qlearning_a0.005_g0.97_e32000_eps0.5_normal_s{t}", ep + rng.normal(0, 0.5, 1000), np.full(1000, 135.0))
            add(f"tile_sarsa_a0.1_g0.97_e32000_eps0.5_raw_s{t}", ep + effect_base + rng.normal(0, 0.5, 1000),
                np.full(1000, 110.0))
    return rows


REC = {"frozen_settings": {"tile_config": "tile_sarsa_a0.1_g0.97_e32000_eps0.5_raw", "tabular_sarsa_alpha": 0.01,
                           "tabular_qlearning_alpha": 0.005, "episodes": 32000}}


def test_analysis_recovers_a_known_effect_and_is_deterministic():
    rows = _synthetic_rows(effect_tab=0.5, effect_base=1.0)
    res = gb.analyze(rows, REC)
    p = res["primary"]
    assert p["D"] == pytest.approx(0.5, abs=0.06) and p["supported_episode_level"] and p["supported_crossed_bootstrap"]
    assert p["boot_ci95_low"] < p["D"] < p["boot_ci95_high"] and p["seed_level"]["n_positive"] == 10
    s = res["secondary"]
    assert len(s["comparisons"]) == 6 and s["supported_all_six_episode_level"]
    c = s["comparisons"][0]
    assert c["adj_high"] - c["adj_low"] == pytest.approx(2 * 2.638 * c["SE"])
    assert res["safety"]["screen_pass"] and res["safety"]["avoidable_mean"]["heuristic_rule"] == 140.0
    assert res["reference_baseline"]["models_beating_it"] == 10
    again = gb.analyze(rows, REC)
    assert again["primary"]["boot_ci95_low"] == p["boot_ci95_low"]


def test_analysis_does_not_support_a_null_effect():
    res = gb.analyze(_synthetic_rows(effect_tab=0.0, effect_base=0.0, seed=7), REC)
    assert abs(res["primary"]["D"]) < 0.1
    assert not (res["primary"]["supported_episode_level"] and res["secondary"]["supported_all_six_episode_level"])


def test_analysis_refuses_incomplete_data():
    rows = [r for r in _synthetic_rows(0.5, 1.0) if not (r["policy"].endswith("_s50") and r["scenario"] == "drought")]
    with pytest.raises(ValueError):
        gb.analyze(rows, REC)


def test_gate_b_figures_render_from_a_synthetic_result(tmp_path):
    from smartwater.study3_report import gate_b

    res = gb.analyze(_synthetic_rows(effect_tab=0.5, effect_base=1.0), REC)
    res.update({"tile": REC["frozen_settings"]["tile_config"]})
    (tmp_path / "confirmatory_result.json").write_text(json.dumps(res), encoding="utf-8")
    gate_b(tmp_path)
    for f in ("fig_gate_b_drought.png", "fig_gate_b_all_scenarios.png", "fig_gate_b_drought_safety.png"):
        assert (tmp_path / f).stat().st_size > 10_000
