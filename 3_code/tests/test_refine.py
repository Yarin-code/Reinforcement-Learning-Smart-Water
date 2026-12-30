"""Phase 4C refinement: grid, guards, 4B reference integrity, combination, gate and selection (SPEC §12.1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from smartwater import refine, tune
from smartwater.evaluate import read_trace_csv
from smartwater.refine import (
    FIXED_GAMMA,
    NEW_ALPHAS,
    analyse,
    check_output_dir,
    combine,
    evaluate_stage,
    hash_tree,
    make_refine_grid,
    summarize_stage,
    train_stage,
    verify_models,
)
from smartwater.tune import RunSpec, SeedPolicyError, array_sha256, train_run

QUIET = lambda _: None  # noqa: E731
SEEDS = [90900, 90901]


# --------------------------------------------------------------------------- grid and guards


def test_grid_is_the_approved_12_runs():
    grid = make_refine_grid()
    assert len(grid) == 12 and len({s.run_id for s in grid}) == 12
    assert len(tune.configurations(grid)) == 4
    assert {s.alpha for s in grid} == set(NEW_ALPHAS) == {0.01, 0.025}
    assert 0.05 not in {s.alpha for s in grid}  # the 4B reference configurations are not retrained
    for s in grid:
        assert s.gamma == FIXED_GAMMA[s.algorithm] and s.episodes == 8000 and s.training_seed in (11, 12, 13)
    assert FIXED_GAMMA == {"qlearning": 0.90, "sarsa": 0.97}
    assert not {s.run_id for s in grid} & {s.run_id for s in tune.make_grid()}  # no collision with Phase 4B runs
    assert grid[0].run_id == "qlearning_a0.01_g0.9_s11_e8000_normal"


def test_output_directory_guard(tmp_path):
    a, b = tmp_path / "phase4a", tmp_path / "phase4b"
    for bad in (a, b, b / "sub", tmp_path, tmp_path / "phase4c" / ".." / "phase4b"):
        with pytest.raises(SystemExit):
            check_output_dir(bad, protected=(a, b))
    assert check_output_dir(tmp_path / "phase4c", protected=(a, b)) == (tmp_path / "phase4c").resolve()
    for bad in (Path("outputs/phase4b"), Path("outputs/phase4a"), Path("outputs/phase4c/../phase4b/x"), Path("outputs")):
        with pytest.raises(SystemExit):
            check_output_dir(bad)  # the real protected directories
    check_output_dir(Path("outputs/phase4c"))


def test_test_seeds_refused_before_anything_is_read(cfg, tmp_path):
    with pytest.raises(SeedPolicyError):
        evaluate_stage(cfg, [30000, 30001], tmp_path, seed_mode="unit_tests")
    with pytest.raises(SeedPolicyError):
        summarize_stage(cfg, make_refine_grid(), [30000], tmp_path, phase4b_dir=tmp_path, seed_mode="unit_tests")


def test_fresh_agent_and_phase_metadata(cfg, tmp_path):
    spec = RunSpec("sarsa", 0.025, 0.97, 12, 4)
    one = train_run(cfg, spec, tmp_path / "one", phase="4C")
    train_run(cfg, RunSpec("qlearning", 0.01, 0.9, 11, 4), tmp_path / "two", phase="4C")
    two = train_run(cfg, spec, tmp_path / "two", phase="4C")  # trained after another run
    assert one["status"] == two["status"] == "ok" and one["q_sha256"] == two["q_sha256"]
    meta = json.loads((tmp_path / "one" / one["model_json"]).read_text(encoding="utf-8"))
    assert meta["phase"] == "4C" and meta["experiment"] == "primary-normal" and meta["alpha"] == 0.025
    assert tune.train_run.__defaults__ == ("4B",)  # Phase 4B behaviour unchanged by the new parameter


# --------------------------------------------------------------------------- small end-to-end on a miniature 4B


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    from smartwater.config import load_config

    from .conftest import CONFIG_PATH

    cfg = load_config(CONFIG_PATH)
    root = tmp_path_factory.mktemp("refine")
    p4b, p4c = root / "phase4b", root / "phase4c"
    grid_4b = tune.make_grid(episodes=3, alphas=(0.05,), gammas=(0.9, 0.97))  # contains both reference configurations
    tune.train_stage(cfg, grid_4b, p4b, log=QUIET)
    tune.evaluate_stage(cfg, SEEDS, p4b, log=QUIET, seed_mode="unit_tests")
    tune.summarize_stage(cfg, grid_4b, SEEDS, p4b, log=QUIET, seed_mode="unit_tests", figures=False)
    before = hash_tree(p4b)
    grid_4c = make_refine_grid(episodes=3)
    train_stage(cfg, grid_4c, p4c, phase4b_dir=p4b, log=QUIET)
    evaluate_stage(cfg, SEEDS, p4c, log=QUIET, seed_mode="unit_tests")
    res = summarize_stage(cfg, grid_4c, SEEDS, p4c, phase4b_dir=p4b, log=QUIET, seed_mode="unit_tests")
    return {"cfg": cfg, "p4b": p4b, "p4c": p4c, "grid_4c": grid_4c, "res": res, "before": before}


def test_end_to_end_outputs_and_integrity(mini):
    p4c, res = mini["p4c"], mini["res"]
    for name in ("manifest.csv", "eval/episodes.csv", "eval/daily_normal.csv.gz", "eval/daily_drought.csv.gz",
                 "refinement_summary.csv", "ranking_all_configurations.csv", "per_run_summary.csv",
                 "paired_comparisons.csv", "selection.json", "run_metadata.json", "phase4b_reference.json",
                 "counterfactual_check.json", "phase4b_hashes_before.json", "figures/return_vs_alpha.png",
                 "figures/training_curves_by_alpha.png", "figures/safety_gate.png"):
        assert (p4c / name).exists(), name
    assert res["integrity"]["identical"] is True and hash_tree(mini["p4b"]) == mini["before"]  # 4B read only
    assert res["check_4c"]["mismatches"] == 0 and res["check_4c"]["values_compared"] > 0
    assert res["cf_check"]["mismatches"] == 0 and res["cf_check"]["counterfactual_episodes_4c"] == 2 * len(SEEDS)
    episodes = read_trace_csv(p4c / "eval" / "episodes.csv")
    assert {e["policy_kind"] for e in episodes} == {"rl", "counterfactual"}  # baselines are not re-run
    assert {e["source_phase"] for e in episodes} == {"4C"}
    ranking = read_trace_csv(p4c / "ranking_all_configurations.csv")
    assert len(ranking) == 8 and {r["source_phase"] for r in ranking} == {"4B", "4C"}
    selection = json.loads((p4c / "selection.json").read_text(encoding="utf-8"))
    for algo in ("qlearning", "sarsa"):
        entry = selection["algorithms"][algo]
        assert entry["reference_4B_config"] == refine.REFERENCE_CONFIGS[algo]
        assert entry["selected"]["source_phase"] in ("4B", "4C") and len(entry["models"]) == 3
    paired = read_trace_csv(p4c / "paired_comparisons.csv")
    assert {"4B reference configuration", "baseline"} == {r["comparator_kind"] for r in paired}


def test_models_verified_and_unchanged_by_evaluation(mini):
    p4c, cfg = mini["p4c"], mini["cfg"]
    manifest = read_trace_csv(p4c / "manifest.csv")
    assert len(manifest) == 12 and all(r["status"] == "ok" for r in manifest)
    trained = verify_models(cfg, p4c, manifest)  # hashes recorded at training still match after evaluation
    assert all(array_sha256(a.q) == next(r["q_sha256"] for r in manifest if r["run_id"] == rid)
               for rid, (_, a) in trained.items())


def test_outputs_are_not_overwritten(mini):
    with pytest.raises(SystemExit):
        train_stage(mini["cfg"], mini["grid_4c"], mini["p4c"], phase4b_dir=mini["p4b"], log=QUIET)
    with pytest.raises(SystemExit):
        evaluate_stage(mini["cfg"], SEEDS, mini["p4c"], log=QUIET, seed_mode="unit_tests")


def test_summaries_recompute_identically(mini):
    p4c = mini["p4c"]
    files = ("refinement_summary.csv", "ranking_all_configurations.csv", "per_run_summary.csv", "paired_comparisons.csv",
             "selection.json")
    first = {f: (p4c / f).read_bytes() for f in files}
    summarize_stage(mini["cfg"], mini["grid_4c"], SEEDS, p4c, phase4b_dir=mini["p4b"], log=QUIET,
                    seed_mode="unit_tests", figures=False)
    assert {f: (p4c / f).read_bytes() for f in files} == first


# --------------------------------------------------------------------------- combination


def _ep(scenario, policy, seed, kind="rl", **metrics):
    base = {"discounted_return_ref": 0.0, "undiscounted_return": 0.0, "final_mean_health": 0.0,
            "untried_action_rate": 0.0, "unseen_state_rate": 0.0, "avoidable_essential_shortfall_volume": 0.0}
    return {"scenario": scenario, "policy": policy, "seed": seed, "policy_kind": kind, **base, **metrics}


def test_combine_rejects_duplicates_baselines_and_counterfactual_mismatch():
    b = [_ep("normal", "x_run", 1), _ep("normal", ESS, 1, "counterfactual", total_spill=5.0)]
    ok, check = combine(b, [_ep("normal", "y_run", 1), _ep("normal", ESS, 1, "counterfactual", total_spill=5.0)])
    assert len(ok) == 3 and check["mismatches"] == 0 and {r["source_phase"] for r in ok} == {"4B", "4C"}
    with pytest.raises(ValueError, match="duplicate"):
        combine(b, [_ep("normal", "x_run", 1)])
    with pytest.raises(ValueError, match="baseline"):
        combine(b, [_ep("normal", "balanced_full", 1, "baseline")])
    with pytest.raises(ValueError, match="counterfactual"):
        combine(b, [_ep("normal", ESS, 1, "counterfactual", total_spill=6.0)])


ESS = "essential_only_counterfactual"


# --------------------------------------------------------------------------- gate and selection with 4B + 4C


def _synthetic(scores: dict[float, list[float]], avoid: dict[float, list[float]], failed: tuple[str, ...] = (),
               seeds=(1, 2)):
    """SARSA configurations at γ 0.97: α -> per-run normal scores (3 runs, same on every seed) and drought avoidable."""
    grid, summaries, manifest = [], [], []
    for alpha in scores:
        for t, (score, av) in enumerate(zip(scores[alpha], avoid[alpha]), 11):
            spec = RunSpec("sarsa", alpha, 0.97, t, 5)
            grid.append(spec)
            manifest.append({"run_id": spec.run_id, "config_id": spec.config_id,
                             "status": "failed" if spec.run_id in failed else "ok"})
            if spec.run_id in failed:
                continue
            for i, seed in enumerate(seeds):
                summaries.append(_ep("normal", spec.run_id, seed, discounted_return_ref=score))
                summaries.append(_ep("drought", spec.run_id, seed, avoidable_essential_shortfall_volume=av[i]))
    for seed in seeds:
        summaries.append(_ep("normal", "balanced_full", seed, "baseline"))
        summaries.append(_ep("drought", "balanced_full", seed, "baseline"))
        summaries.append(_ep("drought", "balanced_conservative", seed, "baseline"))
    phase_of = {s.config_id: ("4B" if s.alpha == 0.05 else "4C") for s in grid}
    return analyse(summaries, manifest, grid, phase_of, list(seeds), {"sarsa": "sarsa_a0.05_g0.97"})


SAFE = [[0.0, 0.0]] * 3  # avoidable shortfall equal to balanced_full's (D = 0)


def test_new_configuration_wins():
    res = _synthetic({0.05: [-5.0] * 3, 0.025: [-4.0] * 3, 0.01: [-4.5] * 3}, {0.05: SAFE, 0.025: SAFE, 0.01: SAFE})
    entry = res["selection"]["sarsa"]
    assert entry["selected"]["config_id"] == "sarsa_a0.025_g0.97" and entry["selected"]["source_phase"] == "4C"
    assert entry["changed_from_4B"] is True and entry["diff_vs_4B_reference"]["mean_diff"] == pytest.approx(1.0)


def test_new_configurations_inferior_or_failed_keep_4b():
    res = _synthetic({0.05: [-5.0] * 3, 0.025: [-6.0] * 3, 0.01: [-4.0] * 3}, {0.05: SAFE, 0.025: SAFE, 0.01: SAFE},
                     failed=("sarsa_a0.01_g0.97_s12_e5_normal",))
    entry = res["selection"]["sarsa"]
    assert entry["selected"]["config_id"] == "sarsa_a0.05_g0.97" and entry["changed_from_4B"] is False
    bad = {r["config_id"]: r["reason"] for r in entry["not_eligible"]}
    assert "failed run" in bad["sarsa_a0.01_g0.97"]  # the better-scoring but incomplete configuration is ineligible
    assert next(c for c in res["configs"] if c["config_id"] == "sarsa_a0.01_g0.97").get("score") is None


def test_exact_tie_prefers_smaller_alpha():
    res = _synthetic({0.05: [-5.0] * 3, 0.025: [-5.0] * 3}, {0.05: SAFE, 0.025: SAFE})
    entry = res["selection"]["sarsa"]
    assert entry["selected"]["config_id"] == "sarsa_a0.025_g0.97" and entry["tie_break_applied"] is True


def test_gate_boundary_and_rejection_with_new_configurations():
    # d_s = [3, 1] (same on all runs): D = 2, SE = 1 -> D == 2*SE exactly: NOT rejected.
    boundary = [[3.0, 1.0]] * 3
    res = _synthetic({0.05: [-5.0] * 3, 0.025: [-4.0] * 3}, {0.05: SAFE, 0.025: boundary})
    c = next(c for c in res["configs"] if c["config_id"] == "sarsa_a0.025_g0.97")
    assert c["gate_D"] == 2.0 and c["gate_2SE"] == 2.0 and c["gate_rejected"] is False
    assert res["selection"]["sarsa"]["selected"]["config_id"] == "sarsa_a0.025_g0.97"
    # Clearly more avoidable shortfall: rejected, so the 4B configuration stays selected.
    res = _synthetic({0.05: [-5.0] * 3, 0.025: [-4.0] * 3}, {0.05: SAFE, 0.025: [[3.0, 3.0]] * 3})
    assert res["selection"]["sarsa"]["selected"]["config_id"] == "sarsa_a0.05_g0.97"
    assert "safety gate" in {r["config_id"]: r["reason"] for r in res["selection"]["sarsa"]["not_eligible"]}["sarsa_a0.025_g0.97"]
