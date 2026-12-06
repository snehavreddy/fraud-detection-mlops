
"""Validate generated synthetic transaction and identity datasets."""

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.data.validation import (
    validate_dataset_relationship,
    validate_identity,
    validate_transactions,
)
from src.utils.config import load_config
from src.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)



def generate_validation_report(
    transactions: pd.DataFrame,
    identity: pd.DataFrame,
    config: dict,
) -> dict:
    """Build a structured report containing dataset quality metrics."""

    target = config["project"]["target"]
    fraud_counts = transactions[target].value_counts()

    fraud_count = int(fraud_counts.get(1, 0))
    legitimate_count = int(fraud_counts.get(0, 0))
    total_count = len(transactions)

    transaction_missing = {
        column: int(count)
        for column, count in transactions.isna().sum().items()
    }

    identity_missing = {
        column: int(count)
        for column, count in identity.isna().sum().items()
    }

    matching_ids = len(
        set(transactions["TransactionID"])
        & set(identity["TransactionID"])
    )

    return {
        "report_generated_at": datetime.now(UTC).isoformat(),
        "data_source": config["project"]["data_source"],
        "random_seed": config["project"]["random_seed"],
        "datasets": {
            "transactions": {
                "rows": total_count,
                "expected_rows": int(config["project"]["sample_rows"]),
                "row_count_matches_config": (
                    total_count == int(config["project"]["sample_rows"])
                ),
                "columns": len(transactions.columns),
                "missing_values_total": int(transactions.isna().sum().sum()),
                "missing_values_by_column": transaction_missing,
                "duplicate_transaction_ids": int(
                    transactions["TransactionID"].duplicated().sum()
                ),
            },
            "identity": {
                "rows": len(identity),
                "columns": len(identity.columns),
                "missing_values_total": int(identity.isna().sum().sum()),
                "missing_values_by_column": identity_missing,
                "duplicate_transaction_ids": int(
                    identity["TransactionID"].duplicated().sum()
                ),
            },
        },
        "fraud_distribution": {
            "legitimate": legitimate_count,
            "legitimate_percentage": round(
                legitimate_count / total_count * 100, 2
            ) if total_count else 0,
            "fraud": fraud_count,
            "fraud_percentage": round(
                fraud_count / total_count * 100, 2
            ) if total_count else 0,
        },
        "dataset_relationship": {
            "matching_transaction_ids": matching_ids,
            "transaction_identity_ids_match": (
                matching_ids == len(transactions) == len(identity)
            ),
        },
        "validation_checks": {
            "transaction_validation": "PASSED",
            "identity_validation": "PASSED",
            "dataset_relationship": "PASSED",
        },
    }


def main() -> int:
    """Load, validate, and report synthetic dataset quality."""

    configure_logging()

    try:
        config = load_config()
        synthetic_path = Path(config["paths"]["synthetic"])

        transaction_path = synthetic_path / "synthetic_transaction.csv"
        identity_path = synthetic_path / "synthetic_identity.csv"

        logger.info("Starting synthetic dataset validation.")

        if not transaction_path.exists():
            raise FileNotFoundError(f"Missing dataset: {transaction_path}")

        if not identity_path.exists():
            raise FileNotFoundError(f"Missing dataset: {identity_path}")

        transactions = pd.read_csv(transaction_path)
        identity = pd.read_csv(identity_path)

        logger.info(
            "Loaded transaction dataset: %d rows, %d columns.",
            *transactions.shape,
        )
        logger.info(
            "Loaded identity dataset: %d rows, %d columns.",
            *identity.shape,
        )

        validate_transactions(
            transactions,
            target=config["project"]["target"],
        )
        logger.info("Transaction validation passed.")

        validate_identity(identity)
        logger.info("Identity validation passed.")

        validate_dataset_relationship(transactions, identity)
        logger.info("Dataset relationship validation passed.")

        report = generate_validation_report(
            transactions,
            identity,
            config,
        )

        report_dir = Path(config["paths"]["reports"]) / "data_validation"
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / "synthetic_validation_report.json"

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        logger.info("Validation report saved to %s.", report_path)
        logger.info("Synthetic dataset validation completed successfully.")

        return 0

    except Exception:
        logger.exception("Synthetic dataset validation failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
