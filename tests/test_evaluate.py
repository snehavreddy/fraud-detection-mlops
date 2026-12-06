"""Tests for persisted model evaluation reports."""

import json

from src.models import evaluate


def test_load_selected_evaluation(tmp_path, monkeypatch):
    """Load the selected model's evaluation report by default."""
    report = {"model": "logistic_regression", "pr_auc": 0.75}
    report_path = tmp_path / "selected_evaluation.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(evaluate, "REPORTS_DIR", tmp_path)

    assert evaluate.load_evaluation() == report


def test_load_named_model_evaluation(tmp_path, monkeypatch):
    """Load a specific candidate model's evaluation report."""
    report = {"model": "random_forest", "pr_auc": 0.82}
    report_path = tmp_path / "random_forest_evaluation.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(evaluate, "REPORTS_DIR", tmp_path)

    assert evaluate.load_evaluation("random_forest") == report


def test_missing_evaluation_returns_empty_dict(tmp_path, monkeypatch):
    """Return an empty dictionary when no evaluation report exists."""
    monkeypatch.setattr(evaluate, "REPORTS_DIR", tmp_path)

    assert evaluate.load_evaluation() == {}
