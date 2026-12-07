"""Reference/current dataset drift checks using Evidently when installed."""

import json
from pathlib import Path

import pandas as pd


def run_drift(
    reference_path: str = "data/synthetic/synthetic_transaction.csv",
    current_path: str = "data/synthetic/synthetic_transaction.csv",
) -> dict:
    """Compare two explicitly supplied datasets; never claim drift without both inputs."""
    ref, cur = Path(reference_path), Path(current_path)
    if not ref.exists() or not cur.exists():
        return {"status": "not_run", "reason": "Both reference and current datasets are required."}
    reference, current = pd.read_csv(ref), pd.read_csv(cur)
    if ref.resolve() == cur.resolve():
        return {
            "status": "not_run",
            "reason": "Reference and current files are identical; comparison was not performed.",
        }
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report([DataDriftPreset()])
        result = report.run(reference_data=reference, current_data=current)
        output = result.dict()
        Path("reports").mkdir(exist_ok=True)
        Path("reports/drift_report.json").write_text(
            json.dumps(output, default=str, indent=2), encoding="utf-8"
        )
        return {"status": "completed", "report": output}
    except Exception as exc:
        return {"status": "error", "reason": f"Evidently comparison failed: {exc}"}
