"""Phase 6B tests: replay export, verification and standalone HTML (protocol §18.1).

They read the saved Phase 5 outputs and small fixtures only. Nothing here runs the environment, a policy, training or
evaluation; the module under test imports only the Python standard library.
"""
from __future__ import annotations

import ast
import copy
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from smartwater import replay_export as rx

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "outputs" / "phase5"
needs_data = pytest.mark.skipif(
    not all((ROOT / rel).is_file() for rel in (rx.EPISODES, rx.MANIFEST_6A, *rx.DAILY.values())),
    reason="Phase 5 daily traces or the Phase 6A manifest not present (not shipped with the submission)")


@pytest.fixture(scope="module")
def dataset():
    return json.loads(rx.dataset_json(rx.build_dataset(ROOT)))


@pytest.fixture(scope="module")
def verification(dataset):
    return rx.verify_dataset(dataset, ROOT)


def daily(ep, data, field):
    return ep["daily"][data["daily_fields"].index(field)]


# ----------------------------------------------------------------------------- sources and fields


@needs_data
def test_source_files_exist():
    for rel in [*rx.DAILY.values(), rx.EPISODES, *rx.SUMMARY_FILES.values(), rx.FROZEN, rx.CONFIG, rx.SCENARIO_CONFIG,
                rx.MANIFEST_6A]:
        assert (ROOT / rel).is_file(), rel


@needs_data
def test_required_fields_exist_in_every_daily_trace():
    needed = set(rx.SOURCE_OF.values())
    for rel in rx.DAILY.values():
        with gzip.open(ROOT / rel, "rt", encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        assert needed <= set(header), sorted(needed - set(header))


def test_missing_required_column_is_refused(tmp_path):
    (tmp_path / "outputs" / "phase5" / "eval").mkdir(parents=True)
    header = [c for c in rx.SOURCE_OF.values() if c != "reward"]
    with gzip.open(tmp_path / rx.DAILY["normal"], "wt", encoding="utf-8") as fh:
        fh.write(",".join(header) + "\n")
    with pytest.raises(rx.InputError, match="lacks required columns"):
        rx.read_selected_rows(tmp_path)


def test_missing_source_file_is_refused(tmp_path):
    with pytest.raises(rx.InputError, match="missing source file"):
        rx.read_selected_rows(tmp_path)


def test_field_mapping_matches_the_preflight_plan():
    plan = ROOT / "outputs" / "phase6b" / "preflight" / "field_mapping.json"
    if not plan.is_file():
        pytest.skip("preflight mapping not present")
    planned = json.loads(plan.read_text(encoding="utf-8"))
    mine = [{"field": f, "group": g, "kind": k, "applies_to": a, "timepoint": t, "source": s if k == "source" else None}
            for f, g, k, s, a, t in rx.FIELD_MAPPING]
    theirs = [{"field": m["field"], "group": m["group"], "kind": m["kind"], "applies_to": m["applies_to"],
               "timepoint": m["timepoint"], "source": m["source_or_formula"] if m["kind"] == "source" else None}
              for m in planned]
    assert mine == theirs  # derived-formula wording may be refined; fields, kinds and source columns may not


# ----------------------------------------------------------------------------- selection


@needs_data
def test_exactly_640_episodes_and_19200_records(dataset):
    assert len(dataset["episodes"]) == 640
    assert sum(len(daily(e, dataset, "day")) for e in dataset["episodes"]) == 19200
    assert dataset["counts"] == {"episodes": 640, "daily_records": 19200}


@needs_data
def test_exactly_30_days_per_episode_and_no_duplicates(dataset):
    assert all(daily(e, dataset, "day") == list(range(30)) for e in dataset["episodes"])
    assert all(len(col) == 30 for e in dataset["episodes"] for col in e["daily"])
    keys = [(e["scenario"], e["policy_name"], e["evaluation_seed"]) for e in dataset["episodes"]]
    assert len(set(keys)) == 640 and len({e["key"] for e in dataset["episodes"]}) == 640


@needs_data
def test_selection_seeds_scenarios_policies(dataset):
    eps = dataset["episodes"]
    assert {e["evaluation_seed"] for e in eps} == set(range(30000, 30200, 20)) == set(rx.EVAL_SEEDS)
    assert [e["scenario"] for e in eps[::160]] == list(rx.SCENARIOS)
    names = {e["policy_name"] for e in eps}
    assert len(names) == 16 and set(rx.BASELINES) <= names
    assert "essential_only_counterfactual" not in names
    assert sum(e["policy_kind"] == "rl" for e in eps) == 400 and sum(e["policy_kind"] == "baseline" for e in eps) == 240


@needs_data
def test_model_identity_matches_frozen_models(dataset):
    frozen = {m["run_id"]: m for m in json.loads((P5 / "frozen_models.json").read_text(encoding="utf-8"))["models"]}
    rl = [e for e in dataset["episodes"] if e["policy_kind"] == "rl"]
    assert {e["model_id"] for e in rl} == set(frozen)
    for e in rl:
        m = frozen[e["model_id"]]
        assert (e["algorithm"], e["training_seed"], e["alpha"], e["training_gamma"]) == \
            (m["algorithm"], m["training_seed"], m["alpha"], m["gamma"])
        assert (e["alpha"], e["training_gamma"]) == ((0.01, 0.9) if e["algorithm"] == "qlearning" else (0.01, 0.97))


@needs_data
def test_baseline_fields_are_null_not_invented(dataset):
    for e in dataset["episodes"]:
        if e["policy_kind"] == "baseline":
            assert e["training_seed"] is None and e["model_id"] is None and e["algorithm"] is None
            for f in ("state_index", "state_bins", "state_seen_in_training", "action_tried_in_training"):
                assert daily(e, dataset, f) == [None] * 30
            assert e["summary"]["unseen_state_rate"] is None
        else:
            assert None not in daily(e, dataset, "state_index")


# ----------------------------------------------------------------------------- values


def test_action_decoding_for_all_15_actions():
    cfg = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    fr, prof = cfg["actions"]["release_fractions"], cfg["actions"]["profiles"]
    assert len(fr) * len(prof) == 15
    for a in range(15):
        assert (a // 5, a % 5) == divmod(a, 5)
        assert 5 * (a // 5) + a % 5 == a
    assert (fr[10 // 5], prof[10 % 5]["name"]) == (1.0, "balanced")  # balanced_full = action 10
    assert (fr[11 // 5], prof[11 % 5]["name"]) == (1.0, "urban_priority")  # urban_full = action 11
    assert (fr[5 // 5], prof[5 % 5]["name"]) == (0.65, "balanced")  # balanced_conservative = action 5


@needs_data
def test_action_decoding_in_the_dataset(dataset):
    prof = dataset["constants"]["profiles"]
    for e in dataset["episodes"][::37]:
        for t, a in enumerate(daily(e, dataset, "action_id")):
            assert daily(e, dataset, "release_index")[t] == a // 5
            assert daily(e, dataset, "profile")[t] == prof[a % 5]["name"]
            assert daily(e, dataset, "weights")[t] == prof[a % 5]["weights"]
    fixed = {"balanced_full": 10, "balanced_conservative": 5, "urban_full": 11}
    for e in dataset["episodes"]:
        if e["policy_name"] in fixed:
            assert set(daily(e, dataset, "action_id")) == {fixed[e["policy_name"]]}


def test_missing_and_invalid_values_are_refused_or_marked():
    assert rx.parse_cell("state_index", "", rl=False) is None
    assert rx.parse_cell("training_seed", "", rl=False) is None
    with pytest.raises(rx.InputError):
        rx.parse_cell("reward", "", rl=True)
    with pytest.raises(rx.InputError):
        rx.parse_cell("state_index", "", rl=True)
    with pytest.raises(rx.InputError):
        rx.parse_cell("state_index", "12", rl=False)  # a baseline must not carry RL-only values
    for bad in ("nan", "inf", "-inf", "x"):
        with pytest.raises(rx.InputError):
            rx.parse_cell("storage_after", bad, rl=True)
    assert rx.parse_cell("storage_after", "0.0", rl=True) == 0.0
    assert rx.parse_summary("unseen_state_rate", "", rl=False) is None
    with pytest.raises(rx.InputError):
        rx.parse_summary("undiscounted_return", "", rl=False)


@needs_data
def test_source_to_export_numeric_equality(verification):
    assert verification["source_equality"]["mismatches"] == 0
    assert verification["source_equality"]["values_compared"] > 1_000_000


@needs_data
def test_tampered_value_is_detected(dataset):
    bad = copy.deepcopy(dataset)
    col = bad["daily_fields"].index("storage_after")
    bad["episodes"][123]["daily"][col][7] += 1e-9
    with pytest.raises(rx.InputError, match="storage_after"):
        rx.verify_dataset(bad, ROOT)


@needs_data
def test_reward_components_and_cumulative_returns(dataset, verification):
    assert verification["derived_fields"]["reward_component_sum_max_abs_diff"] <= 1e-9
    e = dataset["episodes"][0]
    r = daily(e, dataset, "reward")
    assert daily(e, dataset, "cumulative_undiscounted")[-1] == sum(r)
    assert daily(e, dataset, "cumulative_discounted")[-1] == sum(0.97 ** i * x for i, x in enumerate(r))
    assert daily(e, dataset, "cumulative_undiscounted")[0] == r[0]
    assert all(x == 0.0 for x in daily(e, dataset, "r_terminal")[:-1]) and daily(e, dataset, "r_terminal")[-1] > 0
    bad = copy.deepcopy(dataset)
    bad["episodes"][5]["daily"][bad["daily_fields"].index("cumulative_discounted")][29] += 1e-12
    with pytest.raises(rx.InputError, match="cumulative"):
        rx.verify_dataset(bad, ROOT)


@needs_data
def test_episode_summary_reconciliation(dataset, verification):
    s = verification["episode_summaries"]
    assert s["max_abs_diff"] == 0.0 and s["not_bitwise_identical"] == 0 and s["values_reconciled"] >= 640 * 13
    for e in dataset["episodes"][::53]:
        assert daily(e, dataset, "mean_health_after")[-1] == e["summary"]["final_mean_health"]
        assert daily(e, dataset, "storage_after")[-1] == e["summary"]["final_storage"]


@needs_data
def test_state_decode_matches_recorded_observation(verification):
    assert verification["derived_fields"]["state_decodes_checked_against_recorded_observation"] == 400 * 30


@needs_data
def test_exogenous_conditions_identical_for_all_policies_on_a_seed(verification):
    assert verification["exogenous_identity"] == {"groups": 40, "fields": verification["exogenous_identity"]["fields"],
                                                  "identical_across_16_policies": True}


# ----------------------------------------------------------------------------- determinism and JSON


@needs_data
def test_deterministic_export(dataset):
    text = rx.dataset_json(dataset)
    final = ROOT / "outputs" / "phase6b" / "replay_data.json"
    other = final.read_text(encoding="utf-8") if final.is_file() else rx.dataset_json(rx.build_dataset(ROOT))
    assert hashlib.sha256(text.encode()).hexdigest() == hashlib.sha256(other.encode()).hexdigest()


@needs_data
def test_valid_json_without_nan_or_infinity(dataset):
    text = rx.dataset_json(dataset)
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == dataset
    with pytest.raises(ValueError):
        rx.dataset_json({"x": float("nan")})


# ----------------------------------------------------------------------------- research results and figures


@needs_data
def test_research_results(dataset):
    r = dataset["research"]
    assert r["n_test_seeds"] == 200 and len(r["paired_primary"]) == 48 and len(r["coverage"]) == 10
    prim = {b["scenario"]: b for b in r["summary"] if b["metric"] == "discounted_return_ref"}
    top = {sc: min(b["rows"], key=lambda x: x["rank"])["policy_id"] for sc, b in prim.items()}
    assert top == {"normal": "urban_full", "drought": "sarsa", "heatwave": "urban_full",
                   "urban_demand_spike": "heuristic_rule"}  # as in the Phase 5 report
    assert any("H1 is not supported" in c for c in r["conclusions"])
    assert any("heatwave" in c and "close to zero" in c for c in r["conclusions"])


@needs_data
def test_figures_are_the_approved_phase6a_files():
    figs = rx.figure_assets(ROOT)
    manifest = json.loads((ROOT / rx.MANIFEST_6A).read_text(encoding="utf-8"))
    svg = {f["id"]: f["svg_sha256"] for f in manifest["figures"]}
    assert [f["id"] for f in figs] == [f for f, _ in rx.FIGURES]
    for f in figs:
        import base64
        raw = base64.b64decode(f["src"].split(",", 1)[1])
        assert hashlib.sha256(raw).hexdigest() == f["sha256"] == svg[f["id"]]


# ----------------------------------------------------------------------------- standalone HTML


@needs_data
def test_standalone_html_generation_and_no_external_resources(dataset):
    html = rx.build_html(ROOT / "visualisation", rx.dataset_json(dataset), rx.figure_assets(ROOT))
    assert rx.external_references(html) == []
    assert '<link rel="stylesheet"' not in html and '<script src=' not in html
    start = html.index('<script id="replay-data" type="application/json">') + len('<script id="replay-data" type="application/json">')
    embedded = html[start:html.index("</script>", start)]
    assert json.loads(embedded) == dataset
    assert "Content-Security-Policy" in html and "default-src 'none'" in html and "connect-src 'none'" in html
    assert "Recorded simulation replay — no live training or evaluation." in html


def test_external_reference_detection():
    assert rx.external_references('<img src="https://example.org/x.png">') == ["https://"]
    assert rx.external_references("<svg xmlns='http://www.w3.org/2000/svg'></svg>") == []
    assert "fetch(" in rx.external_references("fetch('data.json')")


def test_script_safe_json():
    text = json.dumps({"s": "</script><b>&"})
    safe = rx.script_safe(text)
    assert "<" not in safe and ">" not in safe and "&" not in safe and json.loads(safe) == json.loads(text)


def test_template_must_contain_each_slot_once(tmp_path):
    for name in ("index.html", "styles.css", "app.js"):
        (tmp_path / name).write_text((ROOT / "visualisation" / name).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "app.js").write_text("var x = '</script>';", encoding="utf-8")
    with pytest.raises(rx.InputError, match="closing"):
        rx.build_html(tmp_path, "{}", [])


# ----------------------------------------------------------------------------- protection and isolation


@pytest.mark.parametrize("phase", ["phase4a", "phase4b", "phase4c", "phase5", "phase6", "phase6b"])  # 6b: Revision 1 (V1)
def test_earlier_outputs_are_protected(phase):
    with pytest.raises(ValueError, match="earlier phase"):
        rx.check_output_dir(ROOT / "outputs" / phase / "x", ROOT)
    with pytest.raises(ValueError):
        rx.check_output_dir(ROOT / "outputs", ROOT)
    with pytest.raises(ValueError, match="repository root"):
        rx.check_output_dir(ROOT, ROOT)


def test_existing_export_is_not_overwritten(tmp_path):
    (tmp_path / "replay_data.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        rx.check_output_dir(tmp_path, ROOT)


def test_scientific_module_isolation():
    tree = ast.parse((ROOT / "smartwater" / "replay_export.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert "smartwater" not in imported and "numpy" not in imported and "matplotlib" not in imported
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}
    code = ("import sys, smartwater.replay_export; "
            "print(sorted(m for m in sys.modules if m.startswith('smartwater')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "['smartwater', 'smartwater.replay_export']"


def test_source_hash_matches_the_project_definition():
    from smartwater import visualize  # Phase 6A module: reads files only

    assert rx.source_hash(ROOT) == visualize.source_hash(ROOT)
    raw = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    assert rx.config_hash(raw) == "b5d69a7a56654f39"
