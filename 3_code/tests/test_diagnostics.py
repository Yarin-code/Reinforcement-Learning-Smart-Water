"""Smoke test of the Phase 1.5 diagnostics pipeline (small, unit-test seeds)."""

from __future__ import annotations

from smartwater.diagnostics import CRITERIA, run_diagnostics, write_outputs
from smartwater.evaluate import ESSENTIAL_ONLY

from .conftest import SEED


def test_run_diagnostics_smoke(cfg, tmp_path):
    seeds = [SEED, SEED + 1, SEED + 2]
    result = run_diagnostics(cfg, seeds, include_constants=True, coverage_seeds=seeds[:2], trace_dir=tmp_path)
    assert set(CRITERIA) <= set(result["criteria"])
    assert isinstance(result["criteria"]["all_pass"], bool)
    policies = {s["policy"] for s in result["summaries"]}
    assert ESSENTIAL_ONLY in policies and len(policies) == 1 + 6 + 15
    assert len(result["summaries"]) == 4 * 3 * 22
    for scenario, probe in result["action_diversity"].items():
        assert probe["days"] == 3 * 30
        assert 1 <= probe["mean_distinct_outcomes"] <= 15
    assert result["coverage"]["nominal_states"] == 2592
    write_outputs(result, cfg, seeds, tmp_path)
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("# Phase 1.5 diagnostics")
    assert (tmp_path / "daily_normal.csv.gz").exists()
