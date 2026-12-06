"""Access persisted model evaluation reports."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")


def load_evaluation(model: str | None = None) -> dict:
    """Load the selected model report or a named candidate report."""
    if model is None:
        report_path = REPORTS_DIR / "selected_evaluation.json"
    else:
        report_path = REPORTS_DIR / f"{model}_evaluation.json"

    if not report_path.exists():
        logger.warning("Evaluation report not found: %s", report_path)
        return {}

    with report_path.open("r", encoding="utf-8") as report_file:
        report = json.load(report_file)

    logger.info("Loaded evaluation report: %s", report_path)
    return report
