"""Phase 6B Revision 1 regression tests (PHASE6B_REVISION1_INSTRUCTIONS_HE.md v1.0, §5-6, §9).

They read the saved Phase 5 outputs, in-memory copies of the replay dataset and temporary fixtures only. Nothing here
runs the environment, a policy, training or evaluation, and no source file is written, not even temporarily: every
corrupted value lives in an in-memory copy or in a copy under pytest's tmp_path. Each mutation test first shows that
the unmodified input passes the same check, then that one changed field fails it with a message naming the episode or
row and the field.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import os
import re
import struct
import zlib
from pathlib import Path

import pytest

from smartwater import replay_export as rx

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "outputs" / "phase5"
R1 = ROOT / "outputs" / "phase6b_revision1"
ORIGINAL_JSON_SHA256 = "368621329632ee2cded23e9ec4a115c3a495a173edc3edfd9a554cf4d48785dd"
needs_data = pytest.mark.skipif(
    not all((ROOT / rel).is_file() for rel in (rx.EPISODES, rx.MANIFEST_6A, *rx.DAILY.values())),
    reason="Phase 5 daily traces or the Phase 6A manifest not present (not shipped with the submission)")


@pytest.fixture(scope="module")
def dataset():
    return json.loads(rx.dataset_json(rx.build_dataset(ROOT)))


@pytest.fixture(scope="module")
def cfg():
    return json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))


def with_episode(data, i, **changes):
    """A shallow copy of the dataset in which episode i is a deep copy with the given summary or key changes."""
    bad = dict(data)
    bad["episodes"] = list(data["episodes"])
    ep = copy.deepcopy(data["episodes"][i])
    for k, v in changes.items():
        if k == "key":
            ep["key"] = v
        else:
            ep["summary"][k] = v
    bad["episodes"][i] = ep
    return bad


def with_research(data):
    bad = dict(data)
    bad["research"] = copy.deepcopy(data["research"])
    return bad


def first(data, kind):
    return next(i for i, e in enumerate(data["episodes"]) if e["policy_kind"] == kind)


def copy_episodes_csv(tmp_path, edit=None, duplicate=None, drop=None):
    """A copy of episodes.csv under tmp_path/outputs/phase5/eval, optionally with one cell edited, one row duplicated or
    one row dropped (rows identified by (scenario, policy, seed))."""
    dst = tmp_path / rx.EPISODES
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(ROOT / rx.EPISODES, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    pos = {c: i for i, c in enumerate(header)}
    ident = lambda r: (r[pos["scenario"]], r[pos["policy"]], int(r[pos["seed"]]))  # noqa: E731
    out = []
    for r in body:
        if drop is not None and ident(r) == drop:
            continue
        if edit is not None and ident(r) == edit[0]:
            r = list(r)
            r[pos[edit[1]]] = edit[2]
        out.append(r)
        if duplicate is not None and ident(r) == duplicate:
            out.append(r)
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, lineterminator="\n").writerows([header, *out])
    return tmp_path


def src_key(e):
    return (e["scenario"], e["policy_name"], e["evaluation_seed"])


# ----------------------------------------------------------------------------- data identity (Gate R1.1)


@needs_data
def test_in_memory_build_is_byte_identical_to_the_original_replay_json(dataset):
    text = rx.dataset_json(dataset).encode("utf-8")
    assert len(text) == 12_845_243 and hashlib.sha256(text).hexdigest() == ORIGINAL_JSON_SHA256
    assert text == (ROOT / "outputs" / "phase6b" / "replay_data.json").read_bytes()


def test_shortfall_day_threshold_is_the_metrics_definition():
    src = (ROOT / "smartwater" / "metrics.py").read_text(encoding="utf-8")
    assert re.search(r"^_EPS = 1e-6$", src, re.M) and 'count(lambda r: float(r["essential_unmet"]) > _EPS)' in src
    assert rx.SHORTFALL_DAY_THRESHOLD == 1e-6


# ----------------------------------------------------------------------------- M3: episode summaries


@needs_data
def test_m3_every_summary_cell_is_compared_with_episodes_csv(dataset, cfg):
    d = rx.compare_summaries_to_source(dataset, ROOT)
    assert (d["applicable_values_compared"], d["null_na_values"], d["cells"]) == (10_160, 720, 10_880)
    assert d["applicable_values_compared"] == 14 * 640 + 3 * 400 and d["mismatches"] == 0
    r = rx.reconcile_summaries(dataset, cfg)
    assert r["values_reconciled"] == 10_160 and r["max_abs_diff"] == 0.0 and r["not_bitwise_identical"] == 0
    assert "essential_shortfall_days" in r["metrics"] and "unseen_state_decisions" in r["metrics"]


@needs_data
@pytest.mark.parametrize("kind, field, change", [
    ("rl", "essential_shortfall_days", lambda x: x + 1),
    ("rl", "unseen_state_decisions", lambda x: x + 1),
    ("baseline", "final_storage", lambda x: x + 1e-9),
    ("rl", "final_health_A", lambda x: float(x)),        # unchanged value: must still pass (control)
    ("baseline", "unseen_state_rate", lambda x: 0.0),    # a baseline null replaced by 0
    ("baseline", "emergency_days", lambda x: float(x)),  # int replaced by an equal float: the type differs
])
def test_m3_summary_mutation_is_rejected_by_the_direct_comparison(dataset, kind, field, change):
    i = first(dataset, kind)
    e = dataset["episodes"][i]
    bad = with_episode(dataset, i, **{field: change(e["summary"][field])})
    if field == "final_health_A":
        rx.compare_summaries_to_source(bad, ROOT)
        return
    with pytest.raises(rx.InputError, match=re.escape(f"{e['key']}: summary field {field}")):
        rx.compare_summaries_to_source(bad, ROOT)


@needs_data
@pytest.mark.parametrize("field", ["essential_shortfall_days", "unseen_state_decisions"])
def test_m3_recomputation_catches_a_summary_consistent_with_a_corrupted_csv(dataset, cfg, tmp_path, field):
    i = first(dataset, "rl")
    e = dataset["episodes"][i]
    new = e["summary"][field] + 2
    root = copy_episodes_csv(tmp_path, edit=(src_key(e), field, str(new)))
    bad = with_episode(dataset, i, **{field: new})
    assert rx.compare_summaries_to_source(bad, root)["mismatches"] == 0  # the direct comparison is satisfied ...
    rx.reconcile_summaries(dataset, cfg)  # ... the untouched dataset reconciles ...
    with pytest.raises(rx.InputError, match=re.escape(f"{e['key']}: summary field {field} recomputed")):
        rx.reconcile_summaries(bad, cfg)  # ... and the recomputation from the daily records rejects the change


@needs_data
def test_m3_direct_comparison_detects_a_csv_difference_with_consistent_daily_data(dataset, cfg, tmp_path):
    e = dataset["episodes"][first(dataset, "baseline")]
    good_root = copy_episodes_csv(tmp_path / "good")
    assert rx.compare_summaries_to_source(dataset, good_root)["mismatches"] == 0
    bad_root = copy_episodes_csv(tmp_path / "bad", edit=(src_key(e), "total_spill", "1234.5"))
    rx.reconcile_summaries(dataset, cfg)  # the export itself is internally consistent
    with pytest.raises(rx.InputError, match=re.escape(f"{e['key']}: summary field total_spill")):
        rx.compare_summaries_to_source(dataset, bad_root)


@needs_data
def test_m3_missing_or_duplicate_source_rows_are_refused(dataset, tmp_path):
    e = dataset["episodes"][7]
    with pytest.raises(rx.InputError, match="duplicate episode"):
        rx.compare_summaries_to_source(dataset, copy_episodes_csv(tmp_path / "dup", duplicate=src_key(e)))
    with pytest.raises(rx.InputError, match="selection differs"):
        rx.compare_summaries_to_source(dataset, copy_episodes_csv(tmp_path / "drop", drop=src_key(e)))


# ----------------------------------------------------------------------------- M4: research results


@needs_data
def test_m4_research_counts(dataset):
    r = rx.verify_research(dataset, ROOT)
    assert r["source_rows_total"] == 316 and r["ranks_recomputed"] == 256 and r["mismatches"] == 0
    assert r["source_rows"] == {"rl_summaries": 64, "baseline_summaries": 192, "paired_primary": 48,
                                "coverage_models": 10, "coverage_algorithm_means": 2}
    assert r["copied_values_compared_total"] == 512 + 1152 + 480 + 150 + 20


def _block(res, sc="drought", metric="discounted_return_ref"):
    return next(b for b in res["summary"] if b["scenario"] == sc and b["metric"] == metric)


def _row(block, pid):
    return next(r for r in block["rows"] if r["policy_id"] == pid)


M4_CASES = {
    "rl mean": (lambda r: _row(_block(r), "sarsa").__setitem__("mean", _row(_block(r), "sarsa")["mean"] + 1e-12),
                "sarsa: mean"),
    "baseline mean": (lambda r: _row(_block(r), "urban_full").__setitem__("mean", 0.0), "urban_full: mean"),
    "baseline CI": (lambda r: _row(_block(r), "heuristic_rule").__setitem__("ci95_low", -1.0), "heuristic_rule: ci95_low"),
    "baseline null": (lambda r: _row(_block(r), "balanced_full").__setitem__("sd_training", 0.0), "sd_training must be null"),
    "bonferroni bound": (lambda r: r["paired_primary"][5].__setitem__("bonferroni_low", 0.0), "bonferroni_low"),
    "paired D": (lambda r: r["paired_primary"][11].__setitem__("D", -r["paired_primary"][11]["D"]), ": D ="),
    "coverage model": (lambda r: r["coverage"][3].__setitem__("states_visited", r["coverage"][3]["states_visited"] + 1),
                       "states_visited"),
    "coverage mean": (lambda r: r["coverage_mean"][1].__setitem__("drought_untried_action_rate", 0.5),
                      ": drought_untried_action_rate ="),
    "rank": (lambda r: _row(_block(r), "sarsa").__setitem__("rank", 2), "rank 2 differs"),
    "missing paired row": (lambda r: r["paired_primary"].pop(), "paired_primary: missing"),
    "duplicate paired row": (lambda r: r["paired_primary"].append(copy.deepcopy(r["paired_primary"][0])),
                             "paired_primary: duplicate"),
    "missing policy row": (lambda r: _block(r)["rows"].pop(), "differ from the 8 approved policies"),
    "duplicate policy row": (lambda r: _block(r)["rows"].append(copy.deepcopy(_block(r)["rows"][0])), "duplicate"),
    "missing field": (lambda r: _row(_block(r), "qlearning").pop("se"), "field se missing"),
    "missing block": (lambda r: r["summary"].pop(), "missing or extra"),
    "conclusion wording": (lambda r: r["conclusions"].__setitem__(0, "H1 is supported."), "conclusions or disclaimer"),
}


@needs_data
@pytest.mark.parametrize("case", sorted(M4_CASES))
def test_m4_research_mutation_is_rejected(dataset, case):
    rx.verify_research(dataset, ROOT)  # control: the unmodified research data pass
    mutate, message = M4_CASES[case]
    bad = with_research(dataset)
    mutate(bad["research"])
    with pytest.raises(rx.InputError, match=re.escape(message)):
        rx.verify_research(bad, ROOT)


# ----------------------------------------------------------------------------- M5: episode keys


@needs_data
@pytest.mark.parametrize("kind, make", [
    ("rl", lambda k: k.rsplit("|", 1)[0] + "|30001"),          # wrong but unique (evaluation seed)
    ("baseline", lambda k: k.replace("|-|", "|11|")),          # baseline key with a training seed
    ("rl", lambda k: k.replace("|11|", "|19|")),               # RL key with a wrong training seed
])
def test_m5_wrong_episode_key_is_rejected(dataset, kind, make):
    i = first(dataset, kind)
    good = dataset["episodes"][i]["key"]
    bad = with_episode(dataset, i, key=make(good))
    assert len({e["key"] for e in bad["episodes"]}) == 640  # still unique
    with pytest.raises(rx.InputError, match=re.escape(f"episode key {make(good)!r} does not match its identity")):
        rx.verify_dataset(bad, ROOT)


@needs_data
def test_m5_all_640_original_keys_follow_the_interface_format(dataset):
    for e in dataset["episodes"]:
        ts = e["training_seed"] if e["policy_kind"] == "rl" else "-"
        assert e["key"] == f"{e['scenario']}|{e['policy_id']}|{ts}|{e['evaluation_seed']}"
    js = (ROOT / "visualisation" / "app.js").read_text(encoding="utf-8")
    assert "function epKey(sc, pid, ts, seed) { return sc + '|' + pid + '|' + (isRL(pid) ? ts : '-') + '|' + seed; }" in js


# ----------------------------------------------------------------------------- V1: no overwriting (exporter)


def test_v1_original_phase6b_export_is_protected():
    for target in (ROOT / "outputs" / "phase6b", ROOT / "outputs" / "phase6b" / "x"):
        with pytest.raises(ValueError, match="earlier phase"):
            rx.check_output_dir(target, ROOT)


def test_v1_exclusive_write_never_overwrites(tmp_path):
    p = tmp_path / "verification.json"
    p.write_text("original", encoding="utf-8")
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        rx.write_new(p, "new")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before
    with pytest.raises(FileExistsError):
        rx.check_output_dir(tmp_path, ROOT)


def make_link(target: Path, link: Path) -> str:
    """A symbolic link if permitted, otherwise a Windows directory junction (no privilege needed); else skip."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        pass
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return "junction"
    except (ImportError, OSError, AttributeError):
        pytest.skip("neither symbolic links nor junctions can be created here")


def test_v1_symbolic_link_or_junction_output_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    make_link(real, tmp_path / "link")
    with pytest.raises(ValueError, match="symbolic link or junction"):
        rx.check_output_dir(tmp_path / "link", ROOT)


# ----------------------------------------------------------------------------- m10 and V1: the new scripts (fixtures only)


def _load(name: str):
    path = R1 / "verification" / f"{name}.py"
    if not path.is_file():
        pytest.skip(f"{path.name} not present")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # module level defines functions only; nothing runs on import
    return mod


def _png(path: Path, w: int, h: int) -> None:
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _browser_fixture(tmp_path, n_browsers=2, selftest_ok=True, shots="ok"):
    bt = _load("phase6b_r1_browser_tests")
    shot_dir = tmp_path / "shots"
    shot_dir.mkdir()
    expected = []
    for name, size in (("01_a_1920", (1920, 1080)), ("02_b_1366", (1366, 768))):
        p = shot_dir / f"{name}.png"
        expected.append({"name": name, "path": p, "size": size})
        if shots == "missing" and name.startswith("02"):
            continue
        if shots == "corrupt" and name.startswith("02"):
            p.write_bytes(b"not a png")
            continue
        _png(p, *(size if not (shots == "wrong_size" and name.startswith("02")) else (800, 600)))
    results = [{"test": f"t{i}", "passed": True} for i in range(60)]
    if not selftest_ok:
        results[7]["passed"] = False
    report = {"passed": selftest_ok, "tests": 60, "failed": 0 if selftest_ok else 1, "errors": [], "results": results}
    browsers = {b: {"available": True, "selftest": report} for b in ("chrome", "edge")[:n_browsers]}
    return bt, browsers, expected


@pytest.mark.parametrize("n_browsers, selftest_ok, shots, expected", [
    (2, True, "ok", True), (1, True, "ok", False), (0, True, "ok", False), (2, False, "ok", False),
    (2, True, "missing", False), (2, True, "corrupt", False), (2, True, "wrong_size", False)])
def test_m10_browser_gate(tmp_path, n_browsers, selftest_ok, shots, expected):
    bt, browsers, shots_expected = _browser_fixture(tmp_path, n_browsers, selftest_ok, shots)
    gate = bt.evaluate_gate(browsers, shots_expected, required=("chrome", "edge"), min_tests=43)
    assert gate["passed"] is expected
    if not expected:
        assert gate["reasons"]


def test_m10_gate_never_passes_on_empty_evidence():
    bt = _load("phase6b_r1_browser_tests")
    assert bt.evaluate_gate({}, [], required=("chrome", "edge"), min_tests=43)["passed"] is False
    assert bt.evaluate_gate({}, [], required=(), min_tests=43)["passed"] is False


def _hash_fixture(tmp_path):
    hv = _load("phase6b_r1_hash_verification")
    root = tmp_path / "repo"
    (root / "outputs" / "phase6b" / "verification").mkdir(parents=True)
    (root / "outputs" / "phase6b" / "verification" / "hash_verification.json").write_text("{}", encoding="utf-8")
    return hv, root


@pytest.mark.parametrize("existing", ["none", "hash_verification.json", "hashes_after.json", "both"])
def test_v1_hash_records_are_never_overwritten(tmp_path, existing):
    hv, root = _hash_fixture(tmp_path)
    out = root / "outputs" / "phase6b_revision1" / "verification" / "integrity_final"
    out.mkdir(parents=True)
    names = {"none": [], "both": ["hash_verification.json", "hashes_after.json"]}.get(existing, [existing])
    for n in names:
        (out / n).write_text("previous", encoding="utf-8")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    if existing == "none":
        hv.check_destination(out, root)
        return
    with pytest.raises(FileExistsError):
        hv.check_destination(out, root)
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()} == before


@pytest.mark.parametrize("rel", ["outputs/phase6b/verification", "outputs/phase6b", "outputs", ".", "outputs/phase5/x"])
def test_v1_hash_records_refuse_protected_destinations(tmp_path, rel):
    hv, root = _hash_fixture(tmp_path)
    target = root / rel
    target.mkdir(parents=True, exist_ok=True)
    original = (root / "outputs" / "phase6b" / "verification" / "hash_verification.json").read_bytes()
    with pytest.raises(ValueError):
        hv.check_destination(target, root)
    assert (root / "outputs" / "phase6b" / "verification" / "hash_verification.json").read_bytes() == original


def test_v1_hash_records_refuse_a_symbolic_link(tmp_path):
    hv, root = _hash_fixture(tmp_path)
    real = root / "outputs" / "phase6b_revision1" / "real"
    real.mkdir(parents=True)
    link = root / "outputs" / "phase6b_revision1" / "link"
    make_link(real, link)
    with pytest.raises(ValueError, match="symbolic link or junction"):
        hv.check_destination(link, root)
