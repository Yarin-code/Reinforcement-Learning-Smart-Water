"""Phase 6B Revision 1.1 regression tests: the strict browser-evidence gate (completion of m10).

They read the saved Revision 1 browser evidence and work on copies of it under pytest's tmp_path. No browser, no
environment, no policy, training or evaluation runs, and no saved evidence is changed.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "outputs" / "phase6b_revision1" / "browser_run2"
SCRIPT = ROOT / "outputs" / "phase6b_revision1_1" / "verification" / "phase6b_r1_1_browser_tests.py"
needs_evidence = pytest.mark.skipif(not (EVIDENCE / "browser_tests" / "browser_tests.json").is_file() or not SCRIPT.is_file(),
                                    reason="Revision 1 evidence or the Revision 1.1 script not present")


@pytest.fixture(scope="module")
def gate():
    spec = importlib.util.spec_from_file_location("phase6b_r1_1_browser_tests", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # defines functions only; nothing runs on import
    return mod


@pytest.fixture()
def evidence(tmp_path):
    """A fresh copy of the complete, valid Revision 1 evidence (browser_tests/ and screenshots/)."""
    dst = tmp_path / "evidence"
    shutil.copytree(EVIDENCE / "browser_tests", dst / "browser_tests")
    shutil.copytree(EVIDENCE / "screenshots", dst / "screenshots")
    return dst


def edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def fails(gate, root, *fragments):
    res = gate.evaluate_evidence(root)
    assert res["passed"] is False
    text = " | ".join(res["reasons"])
    for f in fragments:
        assert f in text, (f, res["reasons"][:6])
    return res


# ----------------------------------------------------------------------------- the valid evidence is accepted


@needs_evidence
def test_original_revision1_evidence_passes(gate):
    res = gate.evaluate_evidence(EVIDENCE)
    assert res["passed"] is True and res["reasons"] == []
    assert res["counts"] == {"selftest_runs": 4, "selftest_checks_passed": 212, "interaction_checks_passed": 22,
                             "url_checks_passed": 18, "screenshots_valid": 23} == res["expected_counts"]


@needs_evidence
def test_copied_evidence_passes_before_any_mutation(gate, evidence):
    assert gate.evaluate_evidence(evidence)["passed"] is True


@needs_evidence
def test_expected_evidence_is_fixed_by_identity(gate):
    assert len(gate.EXPECTED_SELFTEST) == 53 == len(set(gate.EXPECTED_SELFTEST))
    assert len(gate.EXPECTED_INTERACTION) == 11 and len(gate.EXPECTED_URL_VALUES) == 9
    assert len(gate.EXPECTED_SCREENS) == 23 and set(gate.EXPECTED_SIZES.values()) == {"1920,1080", "1366,768"}
    assert gate.EXPECTED_BROWSERS == ("chrome", "edge")


# ----------------------------------------------------------------------------- the four cases found by the review


@needs_evidence
@pytest.mark.parametrize("browsers", [("chrome", "edge"), ("edge",)])
def test_case1_removed_1366_results_fail(gate, evidence, browsers):
    for b in browsers:
        (evidence / "browser_tests" / f"selftest_{b}_1366.json").unlink()
    fails(gate, evidence, f"{browsers[0]} self-test 1366x768: missing")


@needs_evidence
def test_case2_removed_interaction_and_url_checks_fail(gate, evidence):
    for b in ("chrome", "edge"):
        (evidence / "browser_tests" / f"interaction_{b}.json").unlink()
    edit_json(evidence / "browser_tests" / "browser_tests.json",
              lambda d: [e.pop("url_day_checks", None) for e in d["browsers"].values()])
    fails(gate, evidence, "chrome: interaction results missing", "edge: URL day checks missing")


@needs_evidence
def test_case3_truncated_png_with_header_and_size_only_fails(gate, evidence):
    shot = evidence / "screenshots" / "03_overview_heatwave_1920.png"
    ihdr = struct.pack(">IIBBBBB", 1920, 1080, 8, 6, 0, 0, 0)
    shot.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr
                     + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF))
    fails(gate, evidence, "screenshot 03_overview_heatwave_1920: IEND missing")


@needs_evidence
def test_case4_one_screenshot_instead_of_23_fails(gate, evidence):
    for p in sorted((evidence / "screenshots").glob("*.png"))[1:]:
        p.unlink()
    res = fails(gate, evidence, "screenshots: missing 22")
    assert res["counts"]["screenshots_valid"] == 1


# ----------------------------------------------------------------------------- further missing, duplicate or corrupt evidence


@needs_evidence
def test_duplicate_selftest_check_fails(gate, evidence):
    def dup(d):
        d["results"][5]["test"] = d["results"][4]["test"]
    edit_json(evidence / "browser_tests" / "selftest_chrome_1920.json", dup)
    fails(gate, evidence, "chrome self-test 1920x1080: duplicate")


@needs_evidence
def test_selftest_with_a_missing_check_fails(gate, evidence):
    def drop(d):
        d["results"].pop(20)
        d["tests"] = 52
    edit_json(evidence / "browser_tests" / "selftest_edge_1366.json", drop)
    fails(gate, evidence, "edge self-test 1366x768: missing 1")


@needs_evidence
def test_selftest_with_a_failed_check_fails(gate, evidence):
    edit_json(evidence / "browser_tests" / "selftest_chrome_1366.json", lambda d: d["results"][10].__setitem__("passed", False))
    fails(gate, evidence, "chrome self-test 1366x768: failed checks")


@needs_evidence
def test_selftest_from_the_wrong_window_fails(gate, evidence):
    edit_json(evidence / "browser_tests" / "selftest_edge_1920.json", lambda d: d.__setitem__("window", "1366,768"))
    fails(gate, evidence, "edge self-test 1920x1080: window")


@needs_evidence
def test_unexpected_extra_selftest_file_fails(gate, evidence):
    shutil.copy(evidence / "browser_tests" / "selftest_chrome_1920.json", evidence / "browser_tests" / "selftest_chrome_800.json")
    fails(gate, evidence, "chrome: self-test result files")


@needs_evidence
def test_browser_not_available_fails(gate, evidence):
    edit_json(evidence / "browser_tests" / "browser_tests.json", lambda d: d["browsers"]["edge"].__setitem__("available", False))
    fails(gate, evidence, "edge: browser not available")


@needs_evidence
def test_duplicate_or_failed_interaction_check_fails(gate, evidence):
    def dup(d):
        d["checks"].append(dict(d["checks"][0]))
    edit_json(evidence / "browser_tests" / "interaction_edge.json", dup)
    edit_json(evidence / "browser_tests" / "interaction_chrome.json", lambda d: d["checks"][3].__setitem__("passed", False))
    fails(gate, evidence, "edge interaction: duplicate", "chrome interaction: failed")


@needs_evidence
def test_external_request_recorded_fails(gate, evidence):
    edit_json(evidence / "browser_tests" / "interaction_chrome.json",
              lambda d: d.__setitem__("external_requests", ["https://example.org/"]))
    fails(gate, evidence, "chrome interaction: external requests")


@needs_evidence
def test_missing_url_value_fails(gate, evidence):
    edit_json(evidence / "browser_tests" / "browser_tests.json", lambda d: d["browsers"]["chrome"]["url_day_checks"].pop(4))
    fails(gate, evidence, "chrome URL day checks: missing 1")


@needs_evidence
def test_png_with_a_crc_error_fails(gate, evidence):
    shot = evidence / "screenshots" / "14_compare_1366.png"
    raw = bytearray(shot.read_bytes())
    raw[len(raw) // 2] ^= 0xFF  # one flipped byte inside the image data
    shot.write_bytes(bytes(raw))
    fails(gate, evidence, "screenshot 14_compare_1366: CRC error")


@needs_evidence
def test_valid_png_of_the_wrong_size_fails(gate, evidence):
    w, h = 800, 600
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    (evidence / "screenshots" / "13_overview_1366.png").write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    fails(gate, evidence, "screenshot 13_overview_1366: 800x600, expected 1366x768")


@needs_evidence
def test_unexpected_extra_screenshot_fails(gate, evidence):
    shutil.copy(evidence / "screenshots" / "01_overview_default_1920.png", evidence / "screenshots" / "99_extra_1920.png")
    fails(gate, evidence, "screenshots: unexpected")


@needs_evidence
def test_empty_evidence_never_passes(gate, tmp_path):
    (tmp_path / "browser_tests").mkdir()
    (tmp_path / "screenshots").mkdir()
    res = fails(gate, tmp_path, "browser_tests.json missing")
    assert all(v == 0 for v in res["counts"].values())


@needs_evidence
def test_old_in_memory_gate_is_withdrawn(gate):
    with pytest.raises(NotImplementedError):
        gate.evaluate_gate({}, [])


@needs_evidence
def test_png_check_accepts_every_real_screenshot(gate):
    for name, size in gate.EXPECTED_SCREENS.items():
        assert gate.png_check(EVIDENCE / "screenshots" / f"{name}.png", size) is None
