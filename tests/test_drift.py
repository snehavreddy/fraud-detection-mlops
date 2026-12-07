"""Unit tests for Evidently-based dataset drift monitoring."""

import json

import pandas as pd

from src.monitoring.drift import run_drift


class FakeReport:
    """Provide a deterministic Evidently report for unit tests."""

    def __init__(self, metrics):
        """Initialize the fake report with the requested metrics."""
        self.metrics = metrics
        self.reference = None
        self.current = None

    def run(self, reference_data, current_data):
        """Capture the reference and current datasets."""
        self.reference = reference_data.copy()
        self.current = current_data.copy()

    def as_dict(self):
        """Return a representative Evidently report structure."""
        return {
            "metrics": [
                {
                    "metric": "DatasetDriftMetric",
                    "result": {
                        "dataset_drift": False,
                        "number_of_columns": len(self.reference.columns),
                        "number_of_drifted_columns": 0,
                        "share_of_drifted_columns": 0.0,
                    },
                }
            ]
        }


def test_missing_dataset_returns_not_run(tmp_path):
    """Return not_run when either input dataset does not exist."""
    missing_file = tmp_path / "missing.csv"

    result = run_drift(
        reference_path=str(missing_file),
        current_path=str(missing_file),
    )

    assert result["status"] == "not_run"


def test_identical_files_return_not_run(tmp_path):
    """Skip comparison when reference and current paths are identical."""
    dataset = tmp_path / "transactions.csv"
    pd.DataFrame({"amount": [10, 20, 30]}).to_csv(dataset, index=False)

    result = run_drift(
        reference_path=str(dataset),
        current_path=str(dataset),
    )

    assert result["status"] == "not_run"
    assert "identical" in result["reason"].lower()


def test_mismatched_columns_return_error(tmp_path):
    """Reject datasets whose columns do not match."""
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.csv"

    pd.DataFrame({"amount": [10, 20]}).to_csv(reference, index=False)
    pd.DataFrame({"value": [10, 20]}).to_csv(current, index=False)

    result = run_drift(
        reference_path=str(reference),
        current_path=str(current),
    )

    assert result["status"] == "error"
    assert "columns" in result["reason"].lower()


def test_successful_drift_report_preserves_missingness(tmp_path, monkeypatch):
    """Generate a report while preserving empty-column missingness."""
    import evidently.metric_preset
    import evidently.report

    monkeypatch.setattr(
        evidently.metric_preset,
        "DataDriftPreset",
        lambda: "fake-drift-preset",
    )
    monkeypatch.setattr(
        evidently.report,
        "Report",
        FakeReport,
    )

    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.csv"

    pd.DataFrame(
        {
            "amount": [10, 20, 30, 40],
            "D12": [None, None, None, None],
        }
    ).to_csv(reference, index=False)

    pd.DataFrame(
        {
            "amount": [15, 25, 35, 45],
            "D12": [None, 10, None, 20],
        }
    ).to_csv(current, index=False)

    monkeypatch.chdir(tmp_path)

    result = run_drift(
        reference_path=str(reference),
        current_path=str(current),
    )

    assert result["status"] == "completed"
    assert result["excluded_empty_columns"] == ["D12"]
    assert "D12" in result["missingness_changes"]

    d12_change = result["missingness_changes"]["D12"]

    assert d12_change["reference_missing_rate"] == 1.0
    assert d12_change["current_missing_rate"] == 0.5

    report_path = tmp_path / "reports" / "drift_report.json"
    assert report_path.exists()

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert "missingness_changes" in saved_report
    assert "excluded_empty_columns" in saved_report


def test_all_empty_columns_return_error(tmp_path):
    """Return an error when no comparable columns remain."""
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.csv"

    pd.DataFrame({"A": [None, None]}).to_csv(reference, index=False)
    pd.DataFrame({"A": [None, None]}).to_csv(current, index=False)

    result = run_drift(
        reference_path=str(reference),
        current_path=str(current),
    )

    assert result["status"] == "error"
    assert "no comparable columns" in result["reason"].lower()
