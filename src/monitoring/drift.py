"""Reference/current dataset drift checks using Evidently."""

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def run_drift(
    reference_path: str = "data/synthetic/synthetic_transaction.csv",
    current_path: str = "data/synthetic/synthetic_transaction.csv",
) -> dict:
    """Compare datasets and report distribution and missingness changes."""
    reference_file = Path(reference_path)
    current_file = Path(current_path)

    if not reference_file.exists() or not current_file.exists():
        return {
            "status": "not_run",
            "reason": "Both reference and current datasets are required.",
        }

    if reference_file.resolve() == current_file.resolve():
        return {
            "status": "not_run",
            "reason": (
                "Reference and current files are identical; " "comparison was not performed."
            ),
        }

    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        reference = pd.read_csv(reference_file)
        current = pd.read_csv(current_file)

        if list(reference.columns) != list(current.columns):
            return {
                "status": "error",
                "reason": (
                    "Reference and current datasets must have identical "
                    "columns in the same order."
                ),
            }

        # Record missingness changes before excluding unsupported columns.
        missingness_changes = {}

        for column in reference.columns:
            reference_missing = float(reference[column].isna().mean())
            current_missing = float(current[column].isna().mean())

            if reference_missing != current_missing:
                missingness_changes[column] = {
                    "reference_missing_rate": reference_missing,
                    "current_missing_rate": current_missing,
                    "missing_rate_change": current_missing - reference_missing,
                }

        # Evidently cannot calculate drift for entirely empty columns.
        empty_reference_columns = reference.columns[reference.isna().all()].tolist()
        empty_current_columns = current.columns[current.isna().all()].tolist()

        excluded_columns = sorted(set(empty_reference_columns + empty_current_columns))

        comparable_columns = [
            column for column in reference.columns if column not in excluded_columns
        ]

        if not comparable_columns:
            return {
                "status": "error",
                "reason": "No comparable columns remain for drift detection.",
            }

        reference_comparable = reference[comparable_columns]
        current_comparable = current[comparable_columns]

        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference_comparable,
            current_data=current_comparable,
        )

        report_data = report.as_dict()

        report_data["missingness_changes"] = missingness_changes
        report_data["excluded_empty_columns"] = excluded_columns

        report_dir = Path("reports")
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / "drift_report.json"
        report_path.write_text(
            json.dumps(report_data, indent=2, default=str),
            encoding="utf-8",
        )

        logger.info("Evidently drift report saved to %s", report_path)

        return {
            "status": "completed",
            "report": report_data,
            "report_path": str(report_path),
            "excluded_empty_columns": excluded_columns,
            "missingness_changes": missingness_changes,
        }

    except Exception:
        logger.exception("Evidently drift comparison failed.")
        return {
            "status": "error",
            "reason": ("Evidently comparison failed. " "Check application logs for details."),
        }
