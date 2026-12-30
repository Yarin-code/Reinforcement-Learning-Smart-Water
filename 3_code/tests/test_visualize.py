"""Phase 6A: tests of the figure generator (smartwater.visualize).

These tests read small fixtures or the results already saved by Phases 4B, 4C and 5. They never run the
environment, train an agent or generate an episode. Tests that need the saved results are skipped when
they are absent (e.g. in a fresh clone without outputs/).
"""

from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from smartwater import visualize as vz

ROOT = Path(__file__).resolve().parents[1]
HAVE_RESULTS = (ROOT / vz.FROZEN).is_file() and (ROOT / vz.P4B_TUNING).is_file() and (ROOT / vz.P4C_REFINEMENT).is_file()
needs_results = pytest.mark.skipif(not HAVE_RESULTS, reason="saved Phase 4B/4C/5 results not present")


@pytest.fixture(scope="module")
def res() -> vz.Results:
    vz._style()
    return vz.Results(ROOT)


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """One small real generation (F01, F03a, F04) into a temporary directory."""
    if not HAVE_RESULTS:
        pytest.skip("saved results not present")
    out = tmp_path_factory.mktemp("phase6") / "out"
    manifest = vz.generate(out, ROOT, only=["F01", "F03a", "F04"])
    return out, manifest


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------------- input loading and validation


def test_table_requires_columns_and_rows(tmp_path: Path) -> None:
    _write(tmp_path / "a.csv", "x,y\n1,2\n")
    r = vz.Results(tmp_path)
    assert r.table("a.csv", ("x", "y"))[0] == {"x": "1", "y": "2"}
    with pytest.raises(vz.InputError, match="missing columns"):
        r.table("a.csv", ("x", "z"))
    _write(tmp_path / "empty.csv", "x,y\n")
    with pytest.raises(vz.InputError, match="no rows"):
        vz.Results(tmp_path).table("empty.csv")
    with pytest.raises(vz.InputError, match="missing input file"):
        vz.Results(tmp_path).table("absent.csv")


@pytest.mark.parametrize("value", ["", "NA", "nan", "inf", "-inf", "abc", None])
def test_num_rejects_missing_and_invalid_values(value: str | None) -> None:
    with pytest.raises(vz.InputError):
        vz.num({"k": value} if value is not None else {}, "k", "fixture")
    assert vz.num({"k": "-1.25"}, "k") == -1.25


def _summary_fixture(root: Path, mean: str = "-5.0", n_env: str = "200", lo: str = "-6.0", hi: str = "-4.0") -> None:
    header = ",".join(vz.SUMMARY_COLUMNS)
    values = {"algorithm": "qlearning", "scenario": "normal", "metric": vz.PRIMARY, "n_training": "5", "n_env": n_env,
              "mean": mean, "se_env": "0.5", "ci95_low_env": lo, "ci95_high_env": hi, "sd_training": "0.1",
              **{f"R_seed{t}": "-5.0" for t in vz.TRAINING_SEEDS}}
    _write(root / vz.ALG_SUM, header + "\n" + ",".join(values[c] for c in vz.SUMMARY_COLUMNS) + "\n")


def test_summary_reads_stored_values_and_checks_them(tmp_path: Path) -> None:
    _summary_fixture(tmp_path)
    s = vz.summary(vz.Results(tmp_path), "qlearning", "normal", vz.PRIMARY)
    assert (s["mean"], s["se"], s["ci95_low"], s["ci95_high"], s["n"]) == (-5.0, 0.5, -6.0, -4.0, 200)
    _summary_fixture(tmp_path / "b", n_env="199")
    with pytest.raises(vz.InputError, match="5 models"):
        vz.summary(vz.Results(tmp_path / "b"), "qlearning", "normal", vz.PRIMARY)
    _summary_fixture(tmp_path / "c", mean="-3.0")
    with pytest.raises(vz.InputError, match="outside its CI"):
        vz.summary(vz.Results(tmp_path / "c"), "qlearning", "normal", vz.PRIMARY)
    _summary_fixture(tmp_path / "d", mean="NA")
    with pytest.raises(vz.InputError):
        vz.summary(vz.Results(tmp_path / "d"), "qlearning", "normal", vz.PRIMARY)


def test_write_csv_keeps_full_precision_and_marks_missing(tmp_path: Path) -> None:
    vz.write_csv(tmp_path / "t.csv", ["a", "b", "c"], [[0.1 + 0.2, float("nan"), None], [np.float64(1 / 3), True, 7]])
    lines = (tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()
    assert lines[1] == f"{0.1 + 0.2!r},NA,NA"
    assert float(lines[2].split(",")[0]) == 1 / 3 and lines[2].endswith(",True,7")
    with pytest.raises(ValueError):
        vz.write_csv(tmp_path / "u.csv", ["a"], [[1, 2]])


@needs_results
def test_inputs_complete_final_configurations_and_gamma_ref(res: vz.Results) -> None:
    info = vz.validate_inputs(res)
    assert info["final_configurations"] == {"qlearning": {"alpha": 0.01, "gamma": 0.90},
                                            "sarsa": {"alpha": 0.01, "gamma": 0.97}}
    assert info["reference_gamma"] == 0.97 and info["primary_metric"] == "discounted_return_ref"
    assert info["scenarios"] == ["normal", "drought", "heatwave", "urban_demand_spike"]
    assert len(info["policies"]) == 8 and info["primary_comparisons"] == 48
    assert len(info["models"]) == 10 and info["test_seeds"] == [30000, 30199]


@needs_results
@pytest.mark.parametrize("change", ["alpha", "gamma_ref", "seeds", "model_phase", "missing_model"])
def test_validation_stops_on_a_wrong_assignment(change: str) -> None:
    r = vz.Results(ROOT)
    frozen = copy.deepcopy(r.json(vz.FROZEN))
    if change == "alpha":
        frozen["configurations"]["sarsa"]["alpha"] = 0.05
    elif change == "gamma_ref":
        frozen["evaluation"]["reference_gamma"] = 0.99
    elif change == "seeds":
        frozen["evaluation"]["seeds"] = [20000, 20099]
    elif change == "model_phase":
        frozen["models"][0]["model_phase"] = "5"
    else:
        frozen["models"] = frozen["models"][1:]
    r._json[vz.FROZEN] = frozen
    with pytest.raises(vz.InputError):
        vz.validate_inputs(r)


# ----------------------------------------------------------------------------- figure data equal the sources


@needs_results
def test_f01_values_and_intervals_are_the_stored_ones(res: vz.Results) -> None:
    fr = vz.fig_f01(res)
    plt.close(fr.fig)
    header, rows = fr.tables["F01_final_performance.csv"]
    assert len(rows) == 32 and {r[0] for r in rows} == set(vz.SCENARIOS) and {r[1] for r in rows} == set(vz.POLICIES)
    alg = {(r["algorithm"], r["scenario"]): r for r in res.table(vz.ALG_SUM) if r["metric"] == vz.PRIMARY}
    bas = {(r["policy"], r["scenario"]): r for r in res.table(vz.BAS_SUM) if r["metric"] == vz.PRIMARY}
    for sc, p, kind, mean, se, lo, hi, n, sd in rows:
        if kind == "rl":
            src = alg[(p, sc)]
            assert (mean, se, lo, hi) == tuple(float(src[k]) for k in ("mean", "se_env", "ci95_low_env", "ci95_high_env"))
            assert sd == float(src["sd_training"])
        else:
            src = bas[(p, sc)]
            assert (mean, se, lo, hi) == tuple(float(src[k]) for k in ("mean", "se", "ci95_low", "ci95_high"))
        assert n == 200
    assert fr.metrics == ["discounted_return_ref"] and fr.data_split == "test (Phase 5)"


@needs_results
def test_f04_shows_the_48_stored_intervals(res: vz.Results) -> None:
    fr = vz.fig_f04(res)
    plt.close(fr.fig)
    _, rows = fr.tables["F04_paired_forest.csv"]
    assert len(rows) == 48
    for sc, a, b, d, se, lo, hi, blo, bhi, ci0, b0, share, sdt in rows:
        src = vz.paired(res, a, b, sc)
        assert (d, se, lo, hi, blo, bhi) == tuple(float(src[k]) for k in
                                                  ("D", "SE", "ci95_low", "ci95_high", "bonferroni_low", "bonferroni_high"))
        assert ci0 == (lo <= 0 <= hi) and b0 == (blo <= 0 <= bhi)
        assert math.isclose(hi - d, 1.96 * se, rel_tol=1e-9)  # stored 95 % CI is D ± 1.96 SE
    from statistics import NormalDist
    z = NormalDist().inv_cdf(1 - 0.05 / (2 * 48))
    assert all(math.isclose(r[8] - r[3], z * r[4], rel_tol=1e-9) for r in rows)  # Bonferroni = D ± z SE


@needs_results
def test_validation_and_test_results_are_kept_apart(res: vz.Results) -> None:
    for build in (vz.fig_f03a, vz.fig_f03b):
        fr = build(res)
        plt.close(fr.fig)
        assert fr.data_split.startswith("validation")
        assert all(s.startswith(("outputs/phase4b/", "outputs/phase4c/")) for s in fr.sources)
    for build in (vz.fig_f01, vz.fig_f04, vz.fig_f05, vz.fig_f06a, vz.fig_f07b):
        fr = build(res)
        plt.close(fr.fig)
        assert fr.data_split == "test (Phase 5)"
        assert all(s.startswith("outputs/phase5/") for s in fr.sources)


@needs_results
def test_f03_marks_the_recorded_selections(res: vz.Results) -> None:
    fr = vz.fig_f03a(res)
    plt.close(fr.fig)
    selected = {(r[0], r[1], r[2]) for r in fr.tables["F03a_tuning_phase4b.csv"][1] if r[-1]}
    assert selected == {("qlearning", 0.05, 0.9), ("sarsa", 0.05, 0.97)}
    fr = vz.fig_f03b(res)
    plt.close(fr.fig)
    final = {(r[0], r[1], r[2]) for r in fr.tables["F03b_tuning_phase4c.csv"][1] if r[-1]}
    assert final == {("qlearning", 0.01, 0.9), ("sarsa", 0.01, 0.97)}


@needs_results
def test_learning_curves_window_epsilon_and_moving_average(res: vz.Results) -> None:
    from smartwater.train import moving_average  # the existing helper (a pure function; nothing is trained)

    rng = np.random.default_rng(90001)
    values = list(rng.normal(size=1000))
    ours = vz.trailing_mean(values, 200)
    theirs = moving_average(values, 200)[199:]
    assert len(ours) == 801 and np.allclose(ours, theirs, rtol=0, atol=1e-12)
    runs = vz.training_curves(res)
    assert len(runs) == 10 and all(r["epsilon_end_index"] == vz.EPSILON_DECAY_EPISODES for r in runs)
    assert all(len(r["rows"]) == vz.TRAINING_EPISODES for r in runs)


@needs_results
def test_coverage_comes_from_visit_counts(res: vz.Results) -> None:
    fr = vz.fig_f08a(res)
    plt.close(fr.fig)
    assert all(v["npz_matches_coverage_csv_and_freeze"] for v in fr.checks["npz_counts"].values())
    _, rows = fr.tables["F08a_training_coverage.csv"]
    assert all(r[7] == 240000 for r in rows)  # 8,000 episodes x 30 decisions of state visits
    assert all(r[4] == r[3] / 2592 and r[6] == r[5] / 38880 for r in rows)


@needs_results
@pytest.mark.skipif(not (ROOT / vz.DAILY.format("normal")).is_file(), reason="daily traces not present")
def test_example_episode_follows_the_fixed_rule(res: vz.Results) -> None:
    traces = vz.daily_traces(res, "normal")
    assert traces["counts"]["qlearning"] == 1000 and traces["counts"]["balanced_full"] == 200
    fr = vz.fig_f09_example(res, "normal", traces)
    plt.close(fr.fig)
    assert fr.checks["seed"] == 30000
    assert fr.checks["example_policies"] == ["qlearning_a0.01_g0.9_s11_e8000_normal",
                                             "sarsa_a0.01_g0.97_s11_e8000_normal", "balanced_full"]
    _, rows = next(iter(fr.tables.values()))
    assert {r[0] for r in rows} == {"normal"} and {r[2] for r in rows} == {30000}
    assert len(rows) == 17 * 30  # every policy of that seed, 30 days each
    rl = [r for r in rows if r[3] == "rl"]
    assert {r[4] for r in rl} == {str(t) for t in vz.TRAINING_SEEDS}


def test_diagram_numbers_are_checked_against_the_configuration(tmp_path: Path) -> None:
    for rel in (vz.DEFAULT_CONFIG, vz.SCENARIO_CONFIG):
        _write(tmp_path / rel, (ROOT / rel).read_text(encoding="utf-8"))
    assert vz.check_diagram_facts(vz.Results(tmp_path))["all_match_configuration"]
    cfg = json.loads((ROOT / vz.DEFAULT_CONFIG).read_text(encoding="utf-8"))
    cfg["reward"]["w_stress"] = 2.5
    _write(tmp_path / "b" / vz.DEFAULT_CONFIG, json.dumps(cfg))
    _write(tmp_path / "b" / vz.SCENARIO_CONFIG, (ROOT / vz.SCENARIO_CONFIG).read_text(encoding="utf-8"))
    with pytest.raises(vz.InputError, match="w_stress"):
        vz.check_diagram_facts(vz.Results(tmp_path / "b"))


# ----------------------------------------------------------------------------- outputs, protection, independence


@needs_results
def test_generation_writes_png_svg_csv_and_manifest(generated: tuple[Path, dict]) -> None:
    out, manifest = generated
    assert [f["id"] for f in manifest["figures"]] == ["F01_final_performance", "F03a_tuning_phase4b_heatmaps",
                                                      "F04_paired_forest"]
    for f in manifest["figures"]:
        png, svg = out / f["png"], out / f["svg"]
        data = png.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        i = data.index(b"pHYs")  # 300 DPI = 11,811 pixels per metre
        assert int.from_bytes(data[i + 4:i + 8], "big") == 11811
        assert svg.read_text(encoding="utf-8").lstrip().startswith("<?xml")
        assert all((out / c["path"]).is_file() for c in f["figure_data"])
        assert all(len(s["sha256"]) == 64 for s in f["sources"])
        for key in ("title", "description", "metrics", "scenarios", "policies", "filters", "aggregation", "interval",
                    "reproduce", "versions"):
            assert key in f
    assert manifest["earlier_outputs"]["unchanged_during_run"] is True
    # Study 2 added options to agents/cli/config/evaluate/visualize after Phase 5 (their defaults reproduce Study 1;
    # outputs/verification/phase5_recompute_check.json). The simulation core that produced the numbers is unchanged.
    changed = manifest["original_sources"]["changed_or_missing"]
    core = {f"smartwater/{m}.py" for m in ("environment", "actions", "rewards", "state_encoding", "water_balance",
                                          "baselines", "metrics")}
    assert not core & set(changed), changed
    assert json.loads((out / "visualisation_manifest.json").read_text(encoding="utf-8"))["figures"]


@needs_results
def test_generation_refuses_to_overwrite(generated: tuple[Path, dict]) -> None:
    out, _ = generated
    with pytest.raises(FileExistsError):
        vz.generate(out, ROOT, only=["F01"])


def test_refuses_the_outputs_of_earlier_phases(tmp_path: Path) -> None:
    for bad in ("outputs/phase5", "outputs/phase5/figures", "outputs/phase4b/x", "outputs/phase4a", "outputs", "."):
        with pytest.raises(ValueError, match="earlier phase"):
            vz.check_output_dir(ROOT / bad, ROOT)
    assert vz.check_output_dir(tmp_path / "new", ROOT) == (tmp_path / "new").resolve()


def test_module_imports_no_training_or_simulation_code() -> None:
    tree = ast.parse((ROOT / "smartwater" / "visualize.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(("." * node.level) + (node.module or ""))
    assert not any(m.startswith((".", "smartwater")) for m in imported), imported
    code = "import sys, smartwater.visualize; print(sorted(m for m in sys.modules if m.startswith('smartwater')))"
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "['smartwater', 'smartwater.visualize']"


def test_source_hash_is_computed_like_the_evaluation_code() -> None:
    from smartwater.evaluate import source_hash  # imported only to compare the two hash functions

    assert vz.source_hash(ROOT) == source_hash()


@needs_results
def test_a01_builds_without_the_unshipped_design_specification(tmp_path: Path) -> None:
    """Figure 1 (A01) builds from the shipped files; docs/SPEC.md is internal and cited only when present."""
    manifest = vz.generate(tmp_path / "out", ROOT, only=["A01"])
    (figure,) = manifest["figures"]
    assert figure["id"] == "A01_mdp_architecture"
    cited = {s["path"] for s in figure["sources"]}
    assert {vz.MDP, vz.DEFAULT_CONFIG, vz.SCENARIO_CONFIG} <= cited
    assert (vz.SPEC in cited) == (ROOT / vz.SPEC).is_file()
