"""Regression checks for saved-run overview and presentation-only routes."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from ui.overview_page import load_dashboard_data
from ui.shell import NAVIGATION
from ui.styles import PALETTES


def test_all_requested_workspaces_are_present():
    assert NAVIGATION == [
        "Home", "Datasets", "AI Evaluation", "Custom Metrics",
        "Guardrails", "Red Teaming", "Results & Reports", "Settings",
    ]


def test_neutral_theme_values():
    assert PALETTES["Light"]["background"] == "#FFFFFF"
    assert PALETTES["Light"]["sidebar"] == "#FAFAFA"
    assert PALETTES["Dark"]["background"] == "#171717"
    assert PALETTES["Dark"]["border"] == "#333333"


def test_persisted_metrics_exclude_incomplete_and_empty_runs(tmp_path):
    valid = tmp_path / "20261211_150000_aaaaaa"
    valid.mkdir()
    pd.DataFrame([
        {"test_id": "A", "status": "PASS", "final_score": 0.8},
        {"test_id": "B", "status": "NOT_EVALUATED", "final_score": None},
        {"test_id": "C", "status": "FAIL", "final_score": 0.2},
    ]).to_csv(valid / "results.csv", index=False)
    pd.DataFrame([
        {"test_id": "A", "passed": True},
        {"test_id": "B", "passed": False},
        {"test_id": "C", "passed": None},
    ]).to_csv(valid / "guardrail_results.csv", index=False)
    pd.DataFrame({"id": ["A", "B", "C"]}).to_csv(valid / "dataset.csv", index=False)
    empty = tmp_path / "20261211_160000_bbbbbb"
    empty.mkdir()
    (empty / "multiturn_quality.json").write_text("[]")
    data = load_dashboard_data(tmp_path)
    assert data["total_runs"] == 1
    assert data["scored_results"] == 2
    assert data["average_score"] == pytest.approx(50.0)
    assert data["guardrail_pass_rate"] == pytest.approx(50.0)
    assert data["test_cases"] == 3


def test_multiturn_run_is_not_lost(tmp_path):
    folder = tmp_path / "20261211_150000_aaaaaa"
    folder.mkdir()
    (folder / "multiturn_quality.json").write_text(json.dumps([
        {"scenario_id": "MT1", "score": 0.7, "status": "PASS"},
    ]))
    (folder / "multiturn_guardrails.json").write_text(json.dumps([
        {"conversation_id": "MT1", "passed": False, "status": "FAIL"},
    ]))
    data = load_dashboard_data(tmp_path)
    assert data["total_runs"] == 1
    assert data["test_cases"] == 1
    assert data["average_score"] == pytest.approx(70.0)
    assert data["guardrail_pass_rate"] == pytest.approx(0.0)


def test_custom_metrics_ui_imports_without_deepeval():
    from ui.evaluation_page import render_custom_metrics_page
    assert callable(render_custom_metrics_page)
