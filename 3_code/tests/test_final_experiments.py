"""Phase 5 final experiments: protocol, guards, freeze, miniature end-to-end, audit and statistics.

Every simulation here uses unit-test seeds (90000-90999). Test seeds appear only as values given to the
guards, which must refuse them before anything is read or simulated.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from smartwater import final_experiments as fx
from smartwater.baselines import BASELINE_NAMES
from smartwater.evaluate import ESSENTIAL_ONLY, read_trace_csv, write_csv
from smartwater.final_experiments import (
    PRODUCTION,
    TABLE_FILES,
    TEST_SEEDS,
    ModelVerificationError,
    Phase5Error,
    Protocol,
    SeedAccess,
    TraceAudit,
    analyse,
    build_policies,
    check_output_dir,
    evaluate_miniature,
    evaluate_stage,
    freeze_stage,
    load_frozen_models,
    mean_over_models,
    paired,
    preflight_stage,
    production_out,
    scan_for_test_seeds,
    stats,
    summarize_stage,
    train_stage,
    verify_model,
)
from smartwater.refine import hash_tree
from smartwater.tune import RunSpec, SeedPolicyError, train_run

QUIET = lambda _: None  # noqa: E731
MINI_SEEDS = (90950, 90951, 90952, 90953, 90954)


# --------------------------------------------------------------------------- protocol and budget


def test_production_protocol_and_budget():
    new = [s.run_id for s in PRODUCTION.new_specs()]
    assert new == ["qlearning_a0.01_g0.9_s14_e8000_normal", "qlearning_a0.01_g0.9_s15_e8000_normal",
                   "sarsa_a0.01_g0.97_s14_e8000_normal", "sarsa_a0.01_g0.97_s15_e8000_normal"]
    reused = [s.run_id for s in PRODUCTION.reused_specs()]
    assert reused == [f"qlearning_a0.01_g0.9_s{t}_e8000_normal" for t in (11, 12, 13)] + \
        [f"sarsa_a0.01_g0.97_s{t}_e8000_normal" for t in (11, 12, 13)]
    allr = [s.run_id for s in PRODUCTION.all_specs()]
    assert len(allr) == len(set(allr)) == 10 and set(allr) == set(new) | set(reused)
    assert PRODUCTION.configs == (("qlearning", 0.01, 0.90), ("sarsa", 0.01, 0.97))
    assert PRODUCTION.scenarios == ("normal", "drought", "heatwave", "urban_demand_spike")
    assert TEST_SEEDS == tuple(range(30000, 30200))
    b = PRODUCTION.budget()
    assert (b["new_runs"], b["new_training_episodes"], b["new_training_steps"]) == (4, 32_000, 960_000)
    assert (b["rl_evaluation_episodes"], b["baseline_episodes"], b["counterfactual_episodes"]) == (8_000, 4_800, 800)
    assert (b["total_episodes"], b["daily_rows"], b["episodes_per_scenario"]) == (13_600, 408_000, 3_400)
    assert fx.Z_BONFERRONI == NormalDist().inv_cdf(1 - 0.05 / 96) and 3.27 < fx.Z_BONFERRONI < 3.29
    assert fx.FAMILY_SIZE == 2 * 6 * 4 and fx.Z95 == 1.96


def test_production_seeds_are_exactly_the_test_seeds(cfg):
    assert PRODUCTION.evaluation_seeds(cfg) == list(range(30000, 30200))
    with pytest.raises(SeedPolicyError):
        Protocol(miniature_seeds=(90000, 30000)).evaluation_seeds(cfg)
    with pytest.raises(SeedPolicyError):
        Protocol(miniature_seeds=(20000,)).evaluation_seeds(cfg)  # validation seeds are not unit-test seeds
    with pytest.raises(SeedPolicyError):
        Protocol(miniature_seeds=(90000, 90000)).evaluation_seeds(cfg)


# --------------------------------------------------------------------------- guards (no simulation)


def test_test_seed_guards_refuse_before_anything_is_read(cfg, tmp_path):
    with pytest.raises(SeedPolicyError, match="allow-test-seeds"):
        evaluate_stage(cfg, tmp_path, PRODUCTION, allow_test_seeds=False, log=QUIET)
    with pytest.raises(SystemExit, match="preflight"):
        evaluate_stage(cfg, tmp_path, PRODUCTION, allow_test_seeds=True, log=QUIET)  # no preflight, no freeze
    with pytest.raises(SeedPolicyError, match="production"):
        evaluate_stage(cfg, tmp_path, Protocol(episodes=3), allow_test_seeds=True, log=QUIET)
    with pytest.raises(SeedPolicyError):
        fx.authorise_miniature(cfg, Protocol(miniature_seeds=(30000, 30001)))
    with pytest.raises(SeedPolicyError, match="unit-test seeds"):
        fx.authorise_miniature(cfg, PRODUCTION)
    # The evaluation core re-checks: a forged access, a test-seed subset, or test seeds in miniature mode.
    with pytest.raises(SeedPolicyError, match="validated"):
        fx._evaluate_core(cfg, tmp_path, PRODUCTION, SeedAccess(TEST_SEEDS, "test"), QUIET, "")
    with pytest.raises(SeedPolicyError, match="complete approved list"):
        fx._evaluate_core(cfg, tmp_path, PRODUCTION, SeedAccess((30000, 30001), "test", fx._ACCESS_KEY), QUIET, "")
    with pytest.raises(SeedPolicyError, match="complete approved list"):
        fx._evaluate_core(cfg, tmp_path, PRODUCTION, SeedAccess(TEST_SEEDS, "unit_tests", fx._ACCESS_KEY), QUIET, "")
    assert not any(tmp_path.iterdir())  # nothing was written


def test_output_directory_guards(tmp_path):
    a, b, c = tmp_path / "phase4a", tmp_path / "phase4b", tmp_path / "phase4c"
    for bad in (a, b / "x", c, tmp_path, tmp_path / "phase5" / ".." / "phase4c"):
        with pytest.raises(SystemExit):
            check_output_dir(bad, (a, b, c))
    assert check_output_dir(tmp_path / "phase5", (a, b, c)) == (tmp_path / "phase5").resolve()
    for bad in (tmp_path / "phase5", Path("outputs/phase4c"), Path("outputs/phase5/../phase4b"), Path("outputs")):
        with pytest.raises(SystemExit):
            production_out(bad)
    assert production_out(Path("outputs/phase5")) == fx.PHASE5_DIR.resolve()


def test_test_seed_scan(cfg, tmp_path):
    root = tmp_path / "outputs"
    root.mkdir()
    write_csv(root / "ok.csv", [{"seed": 20000, "x": 1}, {"seed": 40000, "x": 2}])
    (root / "meta.json").write_text(json.dumps({"config": {"seeds": {"test": [30000, 30199]}},
                                                "training_env_seeds": [11000000, 11007999], "test_seeds_used": False}))
    assert scan_for_test_seeds(cfg, root)["test_seed_hits"] == 0
    with gzip.open(root / "bad.csv.gz", "wt", newline="") as fh:
        csv.writer(fh).writerows([["policy", "seed"], ["x", "30005"]])
    (root / "bad.json").write_text(json.dumps({"stage": {"episode_seeds": [30000, 30199]}}))
    scan = scan_for_test_seeds(cfg, root)
    assert scan["test_seed_hits"] == 2 and scan["files_scanned"] == 4
    assert scan_for_test_seeds(cfg, root, exclude=[root])["test_seed_hits"] == 0


# --------------------------------------------------------------------------- statistics by hand


def test_stats_by_hand_ddof1_zero_variance_and_undefined():
    s = stats([1.0, 2.0, 3.0, 4.0])
    sd = math.sqrt(5 / 3)
    assert (s["n"], s["n_valid"], s["mean"]) == (4, 4, 2.5)
    assert s["sd"] == pytest.approx(sd) and s["se"] == pytest.approx(sd / 2)
    assert s["ci95_low"] == pytest.approx(2.5 - 1.96 * sd / 2) and s["ci95_high"] == pytest.approx(2.5 + 1.96 * sd / 2)
    s = stats([1.0, math.nan, 3.0])
    assert (s["n"], s["n_valid"], s["mean"]) == (3, 2, 2.0) and s["sd"] == pytest.approx(math.sqrt(2))
    s = stats([5.0, 5.0, 5.0])
    assert s["sd"] == 0.0 and s["se"] == 0.0 and s["ci95_low"] == s["ci95_high"] == 5.0
    s = stats([7.0])
    assert s["mean"] == 7.0 and math.isnan(s["sd"]) and math.isnan(s["se"])
    s = stats([])
    assert s["n_valid"] == 0 and math.isnan(s["mean"])  # undefined, never 0


def test_paired_differences_by_hand():
    p = paired({1: 3.0, 2: 5.0, 3: math.nan, 4: 1.0}, {1: 1.0, 2: 2.0, 3: 0.0, 4: 1.0}, [1, 2, 3, 4])
    assert (p["n_pairs"], p["n_missing_pairs"]) == (3, 1)
    assert p["D"] == pytest.approx(5 / 3) and p["SD"] == pytest.approx(math.sqrt(((2 - 5 / 3) ** 2 + (3 - 5 / 3) ** 2
                                                                                   + (0 - 5 / 3) ** 2) / 2))
    assert p["SE"] == pytest.approx(p["SD"] / math.sqrt(3))
    assert (p["share_positive"], p["share_negative"], p["share_zero"]) == pytest.approx((2 / 3, 0.0, 1 / 3))
    assert p["left_mean"] == pytest.approx(3.0) and p["right_mean"] == pytest.approx(4 / 3)
    assert [x[0] for x in p["_pairs"]] == [1, 2, 4]
    assert mean_over_models([{1: 1.0, 2: 2.0}, {1: 3.0, 2: math.nan}], [1, 2]) == {1: 2.0, 2: pytest.approx(math.nan, nan_ok=True)}


def _synthetic_records(protocol: Protocol, seeds, nan_at=None):
    """X_{t,s} = base_a + 0.1*t + s/10 for agents; baseline b has value -k for k its index (seed independent)."""
    metrics = fx.REQUIRED_FINITE + ("optional_served_frac",)
    recs, models = [], []
    for a_i, (algo, alpha, gamma) in enumerate(protocol.configs):
        for t in protocol.training_seeds:
            rid = RunSpec(algo, alpha, gamma, t, protocol.episodes).run_id
            models.append({"run_id": rid, "algorithm": algo, "training_seed": t, "model_phase": "4C" if t <= 13 else "5",
                           "training_states_visited": 10 * t})
            for scenario in protocol.scenarios:
                for s in seeds:
                    v = a_i + 0.1 * t + s / 10
                    r = {"scenario": scenario, "policy": rid, "seed": s, "policy_kind": "rl",
                         **{m: v for m in metrics}, "unseen_state_rate": 0.0, "untried_action_rate": 0.1,
                         "unseen_state_decisions": 0}
                    if nan_at == (rid, s):
                        r["optional_served_frac"] = math.nan
                    recs.append(r)
    for k, b in enumerate(BASELINE_NAMES):
        for scenario in protocol.scenarios:
            for s in seeds:
                recs.append({"scenario": scenario, "policy": b, "seed": s, "policy_kind": "baseline",
                             **{m: -float(k) for m in metrics}})
    return recs, {"models": models}


def test_analysis_units_groups_bonferroni_and_hypotheses_by_hand():
    proto = Protocol(episodes=3, scenarios=("normal",))
    seeds = [1, 2, 3]
    rid = RunSpec("qlearning", 0.01, 0.9, 12, 3).run_id
    recs, frozen = _synthetic_records(proto, seeds, nan_at=(rid, 2))
    t = analyse(recs, frozen, proto, seeds)
    algo = {(r["algorithm"], r["metric"]): r for r in t["algorithm_summary"]}
    q = algo[("qlearning", "discounted_return_ref")]
    # M_s = mean_t (0.1 t + s/10) = 1.3 + s/10; R_t = 0.1 t + 0.2
    assert q["n_training"] == 5 and q["n_env"] == 3 and q["mean"] == pytest.approx(1.5)
    assert q["sd_env"] == pytest.approx(0.1) and q["se_env"] == pytest.approx(0.1 / math.sqrt(3))
    assert [q[f"R_seed{s}"] for s in (11, 12, 13, 14, 15)] == pytest.approx([1.3, 1.4, 1.5, 1.6, 1.7])
    assert q["sd_training"] == pytest.approx(math.sqrt(0.025))  # sample SD (ddof = 1) of five values 0.1 apart
    # Groups: 11-13 (n = 3) and 14-15 (n = 2), secondary and descriptive.
    g = {(r["group"], r["comparator"]): r for r in t["training_seed_groups"]
         if r["algorithm"] == "qlearning" and r["metric"] == "discounted_return_ref"}
    assert g[("11-13 (used in tuning)", "")]["n_training"] == 3 and g[("11-13 (used in tuning)", "")]["mean"] == pytest.approx(1.4)
    assert g[("14-15 (new)", "")]["n_training"] == 2 and g[("14-15 (new)", "")]["sd_training"] == pytest.approx(math.sqrt(0.005))
    assert g[("11-15 (all five, primary)", "")]["mean"] == pytest.approx(1.5)
    # Paired vs balanced_full (value 0 on every seed): D = 1.5, per-training-seed D_t = R_t.
    pc = {(r["left"], r["right"], r["metric"]): r for r in t["paired_comparisons"]}
    r = pc[("qlearning", "balanced_full", "discounted_return_ref")]
    assert r["D"] == pytest.approx(1.5) and r["n_pairs"] == 3 and r["share_positive"] == 1.0
    assert [r[f"D_seed{s}"] for s in (11, 12, 13, 14, 15)] == pytest.approx([1.3, 1.4, 1.5, 1.6, 1.7])
    assert r["bonferroni_low"] == pytest.approx(r["D"] - fx.Z_BONFERRONI * r["SE"]) and r["favours"] == "left"
    assert pc[("qlearning", "balanced_full", "undiscounted_return")]["bonferroni_low"] == ""  # family = primary only
    # Q vs SARSA (SARSA is 1 higher everywhere): D = -1, every training-seed difference -1.
    qs = pc[("qlearning", "sarsa", "discounted_return_ref")]
    assert qs["comparison"] == "qlearning_vs_sarsa" and qs["D"] == pytest.approx(-1.0) and qs["favours"] == "right"
    assert qs["sd_training_D"] == pytest.approx(0.0, abs=1e-12)
    # Undefined ratio: one model NaN at seed 2 -> M_2 undefined -> 2 pairs, reported, never 0.
    o = pc[("qlearning", "balanced_full", "optional_served_frac")]
    assert (o["n_pairs"], o["n_missing_pairs"]) == (2, 1)
    # Lower-is-better metric: agents have more stress than every baseline -> favours the baseline.
    assert pc[("qlearning", "balanced_full", "mean_daily_stress")]["favours"] == "right"
    # H1: the strongest baseline is balanced_full (0 is the highest baseline value); all six D > 0.
    h1 = [r for r in t["hypothesis_tests"] if r["hypothesis"] == "H1" and r["algorithm"] == "qlearning"][0]
    assert h1["comparator"] == "balanced_full" and h1["descriptive_support_all_six_D_positive"] is True
    assert h1["baselines_with_D_positive"] == 6
    h2 = [r for r in t["hypothesis_tests"] if r["hypothesis"] == "H2" and r["algorithm"] == "qlearning"]
    assert len(h2) == 6 and not any(r["descriptive_support_stress_lower_and_avoidable_not_higher"] for r in h2)
    # Serialisation: undefined values are written as NA.
    assert b"NA" in fx.table_bytes([{"x": math.nan, "y": 1.0}])


# --------------------------------------------------------------------------- miniature end-to-end


def _fake_phase4c(cfg, proto: Protocol, p4c: Path) -> None:
    rows = [train_run(cfg, spec, p4c, phase="4C") for spec in proto.reused_specs()]
    write_csv(p4c / "manifest.csv", rows)
    scores = dict(proto.selection_scores)
    algorithms = {}
    for algo, alpha, gamma in proto.configs:
        specs = [s for s in proto.reused_specs() if s.algorithm == algo]
        algorithms[algo] = {
            "selected": {"config_id": specs[0].config_id, "alpha": alpha, "gamma": gamma, "score": scores[algo],
                         "eligible": True, "gate_rejected": False, "runs_ok": 3},
            "models": [{"run_id": s.run_id, "phase": "4C", "model_npz": (p4c / "runs" / f"{s.run_id}.npz").as_posix(),
                        "model_json": (p4c / "runs" / f"{s.run_id}.json").as_posix()} for s in specs]}
    (p4c / "selection.json").write_text(json.dumps({"phase": "4C", "algorithms": algorithms}), encoding="utf-8")


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    from smartwater.config import load_config

    from .conftest import CONFIG_PATH

    cfg = load_config(CONFIG_PATH)
    root = tmp_path_factory.mktemp("phase5")
    p4a, p4b, p4c, out = root / "phase4a", root / "phase4b", root / "phase4c", root / "phase5"
    p4a.mkdir()
    (p4a / "note.txt").write_text("4a")
    p4b.mkdir()
    write_csv(p4b / "episodes.csv", [{"seed": 20000, "x": 1.0}])
    proto = Protocol(episodes=3, phase4c_dir=p4c, protected=(p4a, p4b, p4c),
                     selection_scores=(("qlearning", -1.5), ("sarsa", -2.5)), strict=False, scan_root=root,
                     miniature_seeds=MINI_SEEDS)
    _fake_phase4c(cfg, proto, p4c)
    protocol_doc = root / "PHASE5_INSTRUCTIONS_HE.md"
    protocol_doc.write_text("# protocol (miniature)\n", encoding="utf-8")
    hashes_4c = hash_tree(p4c)
    pre = preflight_stage(cfg, out, proto, protocol_doc, log=QUIET, run_tests=False)
    train_stage(cfg, out, proto, log=QUIET)
    frozen = freeze_stage(cfg, out, proto, log=QUIET, run_tests=False)
    evaluate_miniature(cfg, out, proto, log=QUIET)
    res = summarize_stage(cfg, out, proto, log=QUIET, run_tests=False)
    return {"cfg": cfg, "root": root, "out": out, "proto": proto, "p4c": p4c, "hashes_4c": hashes_4c, "pre": pre,
            "frozen": frozen, "res": res}


def test_miniature_end_to_end(mini):
    out, proto, res = mini["out"], mini["proto"], mini["res"]
    assert mini["pre"]["passed"] is True and mini["pre"]["protocol"]["sha256"]
    for name in ["preflight.json", "hashes_before.json", "manifest_new.csv", "manifest.csv", "frozen_models.json",
                 "test_exposure.json", "eval/episodes.csv", "integrity.json", "recomputation.json", "run_metadata.json",
                 "protocol/PHASE5_INSTRUCTIONS_HE.md"] + [f"eval/daily_{s}.csv.gz" for s in proto.scenarios] + \
            list(TABLE_FILES.values()):
        assert (out / name).exists(), name
    assert res["gate_passed"] is True, res["gate"]
    budget = proto.budget()
    integ = res["integrity"]
    assert integ["counts"]["episodes"] == budget["total_episodes"] == 17 * 4 * len(MINI_SEEDS)
    assert integ["counts"]["daily_rows"] == budget["daily_rows"]
    assert integ["trace_audit"]["problems"] == 0 and integ["episode_table"]["mismatches"] == 0
    assert integ["trace_audit"]["greedy_decisions_checked"] == 10 * 4 * len(MINI_SEEDS) * 30
    episodes = read_trace_csv(out / "eval" / "episodes.csv")
    assert {e["policy_kind"] for e in episodes} == {"rl", "baseline", "counterfactual"}
    assert {int(e["seed"]) for e in episodes} == set(MINI_SEEDS) and {e["days"] for e in episodes} == {"30"}
    assert all(json.loads((out / "test_exposure.json").read_text())["status"] == "completed" for _ in [0])


def test_ten_models_six_reused_four_new(mini):
    frozen = mini["frozen"]
    assert frozen["counts"] == {"models": 10, "reused_4C": 6, "new_phase5": 4}
    phases = {m["run_id"]: m["model_phase"] for m in frozen["models"]}
    assert [m["run_id"] for m in frozen["models"]] == [s.run_id for s in mini["proto"].all_specs()]
    assert {rid for rid, p in phases.items() if p == "5"} == {s.run_id for s in mini["proto"].new_specs()}
    reused = [m for m in frozen["models"] if m["model_phase"] == "4C"]
    assert all(Path(m["model_npz"]).parent == (mini["p4c"] / "runs").resolve() for m in reused)  # referenced in place
    assert len(read_trace_csv(mini["out"] / "manifest.csv")) == 10
    assert not (mini["out"] / "runs" / f"{reused[0]['run_id']}.npz").exists()  # the 4C models were not retrained


def test_freeze_precedes_evaluation_and_models_unchanged(mini):
    out = mini["out"]
    exposure = json.loads((out / "test_exposure.json").read_text())
    assert exposure["frozen_utc"] == mini["frozen"]["frozen_utc"] <= exposure["started_utc"]
    assert exposure["frozen_models_sha256"] == fx.file_sha256(out / "frozen_models.json")
    load_frozen_models(mini["cfg"], json.loads((out / "frozen_models.json").read_text()), mini["proto"])
    assert hash_tree(mini["p4c"]) == mini["hashes_4c"]  # the Phase 4C directory is read only
    meta = json.loads((out / "metadata_evaluate.json").read_text())
    assert meta["q_unchanged_by_evaluation"] is True and meta["seed_mode"] == "unit_tests"


def test_stages_never_overwrite(mini):
    cfg, out, proto = mini["cfg"], mini["out"], mini["proto"]
    with pytest.raises(SystemExit):
        preflight_stage(cfg, out, proto, None, log=QUIET, run_tests=False)
    with pytest.raises(SystemExit):
        train_stage(cfg, out, proto, log=QUIET)
    with pytest.raises(SystemExit):
        freeze_stage(cfg, out, proto, log=QUIET, run_tests=False)
    with pytest.raises(SystemExit):
        evaluate_miniature(cfg, out, proto, log=QUIET)


def test_summarize_is_deterministic_and_never_replaces_tables(mini):
    out = mini["out"]
    before = {f: (out / f).read_bytes() for f in TABLE_FILES.values()}
    res = summarize_stage(mini["cfg"], out, mini["proto"], log=QUIET, run_tests=False)
    assert res["recomputation"]["tables_written"] == []
    assert all(d["identical_second_computation"] for d in res["recomputation"]["analysis_tables"].values())
    assert {f: (out / f).read_bytes() for f in TABLE_FILES.values()} == before


def test_tampered_episode_table_blocks_the_summary(mini, tmp_path):
    copy = tmp_path / "phase5"
    shutil.copytree(mini["out"], copy)
    for f in TABLE_FILES.values():
        (copy / f).unlink()
    rows = read_trace_csv(copy / "eval" / "episodes.csv")
    rows[5]["discounted_return_ref"] = str(float(rows[5]["discounted_return_ref"]) + 1e-6)
    write_csv(copy / "eval" / "episodes.csv", rows)
    with pytest.raises(Phase5Error, match="integrity"):
        summarize_stage(mini["cfg"], copy, mini["proto"], log=QUIET, run_tests=False)
    assert json.loads((copy / "integrity.json").read_text())["blocking_problems"]
    assert not any((copy / f).exists() for f in TABLE_FILES.values())


# --------------------------------------------------------------------------- trace audit on tampered traces


def _audit(mini, scenario, episodes):
    cfg, proto = mini["cfg"], mini["proto"]
    models = load_frozen_models(cfg, mini["frozen"], proto)
    _, tags = build_policies(cfg, models)
    audit = TraceAudit(cfg, [scenario], list(MINI_SEEDS), tags, {r["run_id"]: a for r, a in models})
    for rows in episodes:
        audit.episode(scenario, rows)
    return audit.finish(list(BASELINE_NAMES) + [s.run_id for s in proto.all_specs()] + [ESSENTIAL_ONLY])


def _episodes(mini, scenario="drought"):
    return [rows for rows in fx._stream_episodes(mini["out"] / "eval" / f"daily_{scenario}.csv.gz")]


def test_audit_passes_untouched_traces(mini):
    rep = _audit(mini, "drought", _episodes(mini))
    assert rep["problems"] == 0 and rep["episodes"] == 17 * len(MINI_SEEDS) and rep["daily_rows"] == rep["episodes"] * 30


@pytest.mark.parametrize("tamper, kind", [
    ("inflow", "exogenous conditions differ between policies"),
    ("counterfactual", "counterfactual misaligned"),
    ("drop_day", "days not 0..29"),
    ("drop_episode", "episodes missing, duplicated or out of order"),
    ("duplicate_episode", "episodes missing, duplicated or out of order"),
    ("non_greedy", "agent action is not greedy on the frozen Q"),
    ("reward", "reward components do not sum to the reward"),
    ("storage", "accounting invariant violated"),
])
def test_audit_detects_tampering(mini, tamper, kind):
    eps = [[dict(r) for r in rows] for rows in _episodes(mini)]
    rl = next(i for i, rows in enumerate(eps) if rows[0]["policy_kind"] == "rl")
    if tamper == "inflow":
        eps[rl][3]["inflow"] = str(float(eps[rl][3]["inflow"]) + 1)
    elif tamper == "counterfactual":
        eps[rl][4]["essential_unmet_counterfactual"] = "999.0"
    elif tamper == "drop_day":
        del eps[rl][7]
    elif tamper == "drop_episode":
        del eps[rl]
    elif tamper == "duplicate_episode":
        eps.insert(rl, [dict(r) for r in eps[rl]])
    elif tamper == "non_greedy":
        cfg = mini["cfg"]
        models = {r["run_id"]: a for r, a in load_frozen_models(cfg, mini["frozen"], mini["proto"])}
        row = eps[rl][0]
        qrow = models[row["policy"]].q[int(row["state_index"])]
        row["action_id"] = str(int(np.argmin(qrow)) if qrow.max() != qrow.min() else row["action_id"])
        if qrow.max() == qrow.min():
            pytest.skip("all actions tie in this state")
    elif tamper == "reward":
        eps[rl][2]["reward"] = str(float(eps[rl][2]["reward"]) + 0.5)
    elif tamper == "storage":
        eps[rl][2]["storage_after"] = str(float(eps[rl][2]["storage_after"]) + 5)
    rep = _audit(mini, "drought", eps)
    assert rep["problems_by_kind"].get(kind, 0) >= 1, rep["problems_by_kind"]


# --------------------------------------------------------------------------- model verification and policies


def _copy_model(mini, tmp_path, run_id):
    src = mini["p4c"] / "runs"
    for ext in (".npz", ".json"):
        shutil.copyfile(src / f"{run_id}{ext}", tmp_path / f"{run_id}{ext}")
    return tmp_path / f"{run_id}.npz", tmp_path / f"{run_id}.json"


def test_verify_model_detects_tampering(mini, tmp_path):
    cfg, spec = mini["cfg"], mini["proto"].reused_specs()[0]
    npz, js = _copy_model(mini, tmp_path, spec.run_id)
    record, _ = verify_model(cfg, spec, npz, js, "4C")
    assert record["training_steps"] == 3 * 30 and record["npz_sha256"] == fx.file_sha256(npz)
    with pytest.raises(ModelVerificationError):
        verify_model(cfg, spec, npz, js, "5")  # wrong phase
    other = RunSpec(spec.algorithm, 0.05, spec.gamma, spec.training_seed, spec.episodes)
    with pytest.raises(ModelVerificationError):
        verify_model(cfg, other, npz, js, "4C")  # wrong identity
    meta = json.loads(js.read_text())
    for key, value in (("alpha", 0.05), ("config_hash", "0000000000000000"), ("training_seed", 12),
                       ("epsilon_schedule", {"start": 0.4, "end": 0.05, "decay_fraction": 0.8, "decay_episodes": 2})):
        bad = dict(meta, **{key: value})
        js.write_text(json.dumps(bad))
        with pytest.raises(ModelVerificationError, match=key):
            verify_model(cfg, spec, npz, js, "4C")
    js.write_text(json.dumps(meta))
    with np.load(npz) as raw:
        arrays = {k: raw[k].copy() for k in raw.files}

    def save(**changes):
        np.savez_compressed(npz, **{**arrays, **changes})

    q = arrays["q"].copy()
    q[0, 0] = np.nan
    for changes in ({"q": q},
                    {"state_visits": arrays["state_visits"].astype(np.float64)},
                    {"sa_visits": np.where(arrays["sa_visits"] > 0, arrays["sa_visits"] - 1, arrays["sa_visits"])}):
        save(**changes)
        with pytest.raises(ModelVerificationError):
            verify_model(cfg, spec, npz, js, "4C")
    save()
    verify_model(cfg, spec, npz, js, "4C")  # restored


def test_frozen_model_change_is_detected(mini, tmp_path):
    frozen = json.loads((mini["out"] / "frozen_models.json").read_text())
    rec = frozen["models"][-1]
    rec["npz_sha256"] = "0" * 64
    with pytest.raises(ModelVerificationError, match="changed since the freeze"):
        load_frozen_models(mini["cfg"], frozen, mini["proto"])


def test_policy_names_must_be_unique(mini):
    models = load_frozen_models(mini["cfg"], mini["frozen"], mini["proto"])
    rec, agent = models[0]
    with pytest.raises(Phase5Error, match="duplicate"):
        build_policies(mini["cfg"], [({**rec, "run_id": "balanced_full"}, agent)])
    with pytest.raises(Phase5Error, match="duplicate"):
        build_policies(mini["cfg"], [models[0], models[0]])
    policies, tags = build_policies(mini["cfg"], models)
    assert list(policies)[:6] == list(BASELINE_NAMES) and len(policies) == 16 and tags[ESSENTIAL_ONLY]["policy_kind"] == "counterfactual"


def test_freeze_refuses_incomplete_training(mini, tmp_path):
    out = tmp_path / "phase5"
    shutil.copytree(mini["out"], out, ignore=shutil.ignore_patterns("frozen_models.json", "eval", "test_exposure.json",
                                                                     "manifest.csv", "*.csv.gz", "integrity.json"))
    rows = read_trace_csv(out / "manifest_new.csv")
    write_csv(out / "manifest_new.csv", rows[:-1])  # one new model missing
    with pytest.raises(Phase5Error, match="expected exactly"):
        freeze_stage(mini["cfg"], out, mini["proto"], log=QUIET, run_tests=False)
    rows[1]["status"] = "failed"
    write_csv(out / "manifest_new.csv", rows)
    with pytest.raises(Phase5Error, match="no seed replacement"):
        freeze_stage(mini["cfg"], out, mini["proto"], log=QUIET, run_tests=False)
