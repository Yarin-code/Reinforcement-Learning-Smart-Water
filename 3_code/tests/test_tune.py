"""Phase 4B tuning: grid, seed policy, safety gate, selection, evaluation integrity, recomputation (SPEC §12.1)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from smartwater.evaluate import read_trace_csv
from smartwater.tune import (
    ALPHAS,
    GAMMAS,
    TRAINING_SEEDS,
    RunSpec,
    SeedPolicyError,
    array_sha256,
    check_tuning_seeds,
    config_statistics,
    configurations,
    describe,
    evaluate_stage,
    evaluate_trained,
    gate_rejects,
    load_trained,
    make_grid,
    select,
    summarize_stage,
    train_run,
    train_stage,
)

QUIET = lambda _: None  # noqa: E731


# --------------------------------------------------------------------------- grid and seeds


def test_grid_is_the_approved_54_runs(cfg):
    grid = make_grid()
    assert len(grid) == 54 and len({s.run_id for s in grid}) == 54
    configs = configurations(grid)
    assert len(configs) == 18
    assert all([s.training_seed for s in runs] == [11, 12, 13] for runs in configs.values())
    assert {s.alpha for s in grid} == set(ALPHAS) == {0.05, 0.10, 0.20}
    assert {s.gamma for s in grid} == set(GAMMAS) == {0.90, 0.97, 0.99}
    assert {s.algorithm for s in grid} == {"qlearning", "sarsa"} and {s.episodes for s in grid} == {8000}
    assert grid[0].run_id == "qlearning_a0.05_g0.9_s11_e8000_normal" and grid[0].config_id == "qlearning_a0.05_g0.9"
    for t in TRAINING_SEEDS:  # training-episode environment seeds stay outside every evaluation range
        assert t in cfg.seeds.training
        assert cfg.seeds.classify(cfg.seeds.training_episode_seed(t, 0)) is None
        assert cfg.seeds.classify(cfg.seeds.training_episode_seed(t, 7999)) is None


def test_seed_policy_enforced_without_running_episodes(cfg):
    validation = cfg.seeds.episode_seeds("validation")
    assert check_tuning_seeds(cfg, validation) == list(range(20000, 20100))
    forbidden = [
        [30000],                      # test
        list(range(30000, 30100)),    # test, full block
        validation[:99],              # not the exact list
        validation[::-1],             # wrong order
        validation + [validation[0]],  # duplicate
        [40000], [50100], [50000],    # calibration, development
        [90000],                      # unit tests are not validation
        [11_000_000],                 # training-episode seed
    ]
    for seeds in forbidden:
        with pytest.raises(SeedPolicyError):
            check_tuning_seeds(cfg, seeds)
    assert check_tuning_seeds(cfg, [90001, 90002], "unit_tests") == [90001, 90002]
    for seeds in ([20000], [30005], [50000]):
        with pytest.raises(SeedPolicyError):
            check_tuning_seeds(cfg, seeds, "unit_tests")
    with pytest.raises(SeedPolicyError):
        evaluate_stage(cfg, [30000, 30001], out=None, seed_mode="unit_tests")  # refused before anything is read


# --------------------------------------------------------------------------- gate and statistics


def test_safety_gate_rule():
    assert not gate_rejects(0.2, 0.1)          # D == 2*SE exactly: not rejected (strict inequality)
    assert gate_rejects(0.2000001, 0.1)
    assert not gate_rejects(0.15, 0.1)         # D > 0 but within 2 SE
    assert not gate_rejects(-3.0, 0.1)
    assert not gate_rejects(0.0, 0.0)
    assert gate_rejects(0.1, 0.0)


def test_describe_uses_sample_std():
    d = describe([1.0, 2.0, 3.0, 4.0])
    assert d["mean"] == 2.5 and d["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert d["se"] == pytest.approx(d["std"] / 2)


def _summary(scenario, policy, seed, **metrics):
    base = {"discounted_return_ref": 0.0, "undiscounted_return": 0.0, "final_mean_health": 0.0,
            "untried_action_rate": 0.0, "unseen_state_rate": 0.0, "avoidable_essential_shortfall_volume": 0.0}
    return {"scenario": scenario, "policy": policy, "seed": seed, **base, **metrics}


def _synthetic(normal_runs, drought_runs, bf_normal, bf_drought, bc_drought, seeds):
    grid = [RunSpec("sarsa", 0.1, 0.97, t, 5) for t in (11, 12, 13)]
    rows = []
    for spec, nvals, dvals in zip(grid, normal_runs, drought_runs):
        for seed, nv, dv in zip(seeds, nvals, dvals):
            rows.append(_summary("normal", spec.run_id, seed, discounted_return_ref=nv))
            rows.append(_summary("drought", spec.run_id, seed, avoidable_essential_shortfall_volume=dv))
    for seed, n, d, c in zip(seeds, bf_normal, bf_drought, bc_drought):
        rows.append(_summary("normal", "balanced_full", seed, discounted_return_ref=n))
        rows.append(_summary("drought", "balanced_full", seed, avoidable_essential_shortfall_volume=d))
        rows.append(_summary("drought", "balanced_conservative", seed, avoidable_essential_shortfall_volume=c))
    manifest = [{"run_id": s.run_id, "status": "ok"} for s in grid]
    return grid, rows, manifest


def test_configuration_statistics_by_hand():
    seeds = [1, 2, 3]
    grid, rows, manifest = _synthetic(
        normal_runs=[[1, 2, 3], [2, 3, 4], [3, 4, 5]], drought_runs=[[10] * 3, [12] * 3, [14] * 3],
        bf_normal=[0, 0, 0], bf_drought=[10, 11, 12], bc_drought=[5, 5, 5], seeds=seeds)
    (row,) = config_statistics(rows, manifest, grid, seeds)
    assert row["score"] == pytest.approx(3.0)                       # mean of per-seed run means [2, 3, 4]
    assert row["score_se"] == pytest.approx(1 / math.sqrt(3))      # sd([2,3,4]) / sqrt(3 seeds)
    assert [row[f"run_mean_seed{t}"] for t in (11, 12, 13)] == pytest.approx([2, 3, 4])
    assert row["sd_between_run_means"] == pytest.approx(1.0)
    assert row["gate_D"] == pytest.approx(1.0)                      # d = 12 - [10, 11, 12] = [2, 1, 0]
    assert row["gate_SE"] == pytest.approx(1 / math.sqrt(3))
    assert row["gate_rejected"] is False and row["eligible"] is True
    assert row["context_D_vs_balanced_conservative"] == pytest.approx(7.0)
    # Clearly more avoidable shortfall than balanced_full -> rejected.
    grid, rows, manifest = _synthetic([[1] * 3] * 3, [[12] * 3] * 3, [0] * 3, [0] * 3, [0] * 3, seeds)
    (row,) = config_statistics(rows, manifest, grid, seeds)
    assert row["gate_rejected"] is True and row["eligible"] is False and "safety gate" in row["reason"]


def test_failed_run_makes_configuration_ineligible(cfg, tmp_path):
    failed = train_run(cfg, RunSpec("sarsa", 0.1, 0.97, 99, 3), tmp_path)  # 99 is not a training seed
    assert failed["status"] == "failed" and "training seed" in failed["error"]
    seeds = [1, 2, 3]
    grid, rows, manifest = _synthetic([[1] * 3] * 3, [[0] * 3] * 3, [0] * 3, [0] * 3, [0] * 3, seeds)
    manifest[1]["status"] = "failed"
    rows = [r for r in rows if r["policy"] != grid[1].run_id]
    (row,) = config_statistics(rows, manifest, grid, seeds)
    assert row["eligible"] is False and "failed run" in row["reason"] and row["runs_ok"] == 2
    assert "score" not in row  # no partial average


# --------------------------------------------------------------------------- selection


def _row(algorithm, alpha, gamma, score, eligible=True):
    return {"config_id": f"{algorithm}_a{alpha:g}_g{gamma:g}", "algorithm": algorithm, "alpha": alpha, "gamma": gamma,
            "score": score, "score_se": 0.1, "eligible": eligible, "reason": "" if eligible else "rejected"}


def test_selection_tie_breaker():
    sel = select([_row("qlearning", 0.2, 0.97, 1.0), _row("qlearning", 0.05, 0.99, 1.0), _row("qlearning", 0.05, 0.9, 1.0)])
    assert sel["qlearning"]["selected"]["config_id"] == "qlearning_a0.05_g0.99"  # smaller alpha, then gamma closer to 0.97
    assert sel["qlearning"]["tie_break_applied"] is True
    sel = select([_row("sarsa", 0.1, 0.99, 2.0), _row("sarsa", 0.1, 0.95, 2.0)])  # equidistant from 0.97
    assert sel["sarsa"]["selected"]["config_id"] == "sarsa_a0.1_g0.95"           # -> smaller gamma
    sel = select([_row("sarsa", 0.05, 0.97, 1.0), _row("sarsa", 0.2, 0.97, 1.0 + 1e-12)])
    assert sel["sarsa"]["selected"]["config_id"] == "sarsa_a0.2_g0.97"           # only exact ties are broken
    assert sel["sarsa"]["tie_break_applied"] is False


def test_selection_is_per_algorithm_and_skips_ineligible():
    sel = select([_row("qlearning", 0.05, 0.97, 9.0, eligible=False), _row("qlearning", 0.1, 0.97, 1.0),
                  _row("sarsa", 0.2, 0.9, 5.0), _row("sarsa", 0.1, 0.9, 2.0), _row("sarsa", 0.05, 0.9, 7.0, eligible=False)])
    assert sel["qlearning"]["selected"]["config_id"] == "qlearning_a0.1_g0.97"
    assert sel["sarsa"]["selected"]["config_id"] == "sarsa_a0.2_g0.9"
    assert sel["sarsa"]["runner_up"]["margin"] == pytest.approx(3.0)
    none = select([_row("qlearning", 0.1, 0.97, 1.0, eligible=False)])
    assert none["qlearning"]["selected"] is None and "nothing selected" in none["qlearning"]["note"]


# --------------------------------------------------------------------------- training, loading, evaluation


def test_fresh_agent_per_run_and_metadata_checks(cfg, tmp_path):
    a, b = RunSpec("qlearning", 0.05, 0.9, 11, 4), RunSpec("sarsa", 0.2, 0.99, 12, 4)
    rows = train_stage(cfg, [a, b], tmp_path / "grid", log=QUIET)
    alone = train_run(cfg, b, tmp_path / "alone")  # same run without a preceding run: identical result
    assert rows[1]["q_sha256"] == alone["q_sha256"] and rows[1]["counts_sha256"] == alone["counts_sha256"]
    with pytest.raises(SystemExit):
        train_stage(cfg, [a], tmp_path / "grid", log=QUIET)  # a second training pass is refused
    manifest = read_trace_csv(tmp_path / "grid" / "manifest.csv")
    trained = load_trained(cfg, tmp_path / "grid", manifest)
    spec, agent = trained[b.run_id]
    assert (agent.alpha, agent.gamma, spec.training_seed) == (0.2, 0.99, 12)
    meta_path = tmp_path / "grid" / manifest[1]["model_json"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["gamma"] = 0.97
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="gamma"):
        load_trained(cfg, tmp_path / "grid", manifest)
    manifest[1]["status"] = "failed"  # the tampered model is skipped, the other one must still match its hash
    manifest[0]["q_sha256"] = "0" * 16
    with pytest.raises(ValueError, match="q_sha256"):
        load_trained(cfg, tmp_path / "grid", manifest)


def test_evaluation_never_changes_q(cfg, tmp_path):
    spec = RunSpec("sarsa", 0.1, 0.9, 13, 5)
    train_stage(cfg, [spec], tmp_path, log=QUIET)
    trained = load_trained(cfg, tmp_path, read_trace_csv(tmp_path / "manifest.csv"))
    _, agent = trained[spec.run_id]
    before = array_sha256(agent.q, agent.state_visits, agent.sa_visits)
    summaries = evaluate_trained(cfg, trained, [90810, 90811], out=None)
    assert array_sha256(agent.q, agent.state_visits, agent.sa_visits) == before
    assert {s["policy_kind"] for s in summaries} == {"rl", "baseline", "counterfactual"}


def test_small_grid_end_to_end_recomputes_from_raw_traces(cfg, tmp_path):
    grid = make_grid(episodes=4, alphas=(0.1,), gammas=(0.9, 0.97))  # 12 runs, 4 configurations
    seeds = [90820, 90821, 90822]
    manifest = train_stage(cfg, grid, tmp_path, log=QUIET)
    assert [r["status"] for r in manifest] == ["ok"] * 12
    evaluate_stage(cfg, seeds, tmp_path, log=QUIET, seed_mode="unit_tests")
    res = summarize_stage(cfg, grid, seeds, tmp_path, log=QUIET, seed_mode="unit_tests")
    assert res["check"]["mismatches"] == 0 and res["check"]["values_compared"] > 1000
    for name in ("tuning_summary.csv", "per_run_summary.csv", "paired_comparisons.csv", "baselines_validation.csv",
                 "selection.json", "run_metadata.json", "eval/episodes.csv", "eval/daily_normal.csv.gz",
                 "eval/daily_drought.csv.gz", "figures/grid_alpha_gamma.png", "figures/results_by_training_seed.png",
                 "figures/safety_gate.png"):
        assert (tmp_path / name).exists(), name
    summary = read_trace_csv(tmp_path / "tuning_summary.csv")
    assert len(summary) == 4 and {r["algorithm"] for r in summary} == {"qlearning", "sarsa"}
    selection = json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))
    assert set(selection["algorithms"]) == {"qlearning", "sarsa"}
    paired = read_trace_csv(tmp_path / "paired_comparisons.csv")
    assert {r["baseline"] for r in paired} == {"balanced_full", "balanced_conservative", "urban_full", "random_policy",
                                               "heuristic_rule", "myopic_greedy"}
    # gamma_ref = 0.97 whatever the training gamma: recompute one gamma=0.9 agent's return from its daily rewards.
    episodes = read_trace_csv(tmp_path / "eval" / "episodes.csv")
    ep = next(e for e in episodes if e["gamma"] == "0.9" and e["scenario"] == "normal")
    import csv
    import gzip

    with gzip.open(tmp_path / "eval" / "daily_normal.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        rewards = [float(r["reward"]) for r in csv.DictReader(fh) if r["policy"] == ep["policy"] and r["seed"] == ep["seed"]]
    assert float(ep["discounted_return_ref"]) == pytest.approx(sum(0.97**t * r for t, r in enumerate(rewards)))
    assert float(ep["discounted_return_ref"]) != pytest.approx(sum(0.9**t * r for t, r in enumerate(rewards)))
    # Summaries are a deterministic function of the raw files.
    first = (tmp_path / "tuning_summary.csv").read_bytes()
    summarize_stage(cfg, grid, seeds, tmp_path, log=QUIET, seed_mode="unit_tests", figures=False)
    assert (tmp_path / "tuning_summary.csv").read_bytes() == first
