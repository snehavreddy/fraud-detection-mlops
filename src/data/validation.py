
"""Data validation utilities for transaction and identity datasets."""

import pandas as pd
import pandera as pa


def validate_transactions(
    frame: pd.DataFrame,
    target: str = "isFraud",
) -> None:
    """Validate transaction data structure, values, and uniqueness."""

    if frame.empty:
        raise ValueError("Transaction dataset is empty.")

    required_columns = {"TransactionID", "TransactionAmt", target}
    missing_columns = required_columns - set(frame.columns)

    if missing_columns:
        raise ValueError(f"Missing transaction columns: {sorted(missing_columns)}")

    if frame["TransactionID"].isna().any():
        raise ValueError("TransactionID contains missing values.")

    if frame["TransactionID"].duplicated().any():
        raise ValueError("TransactionID must be unique.")

    if frame[target].isna().any():
        raise ValueError("Fraud target contains missing values.")

    if not set(frame[target].unique()).issubset({0, 1}):
        raise ValueError("Fraud target must contain only binary values 0 and 1.")

    schema = pa.DataFrameSchema(
        {
            "TransactionAmt": pa.Column(
                float,
                checks=pa.Check.greater_than(0),
                nullable=False,
                coerce=True,
            ),
            target: pa.Column(
                int,
                checks=pa.Check.isin([0, 1]),
                nullable=False,
                coerce=True,
            ),
        },
        strict=False,
        coerce=True,
    )

    schema.validate(frame, lazy=True)


def validate_identity(frame: pd.DataFrame) -> None:
    """Validate identity data structure and transaction identifiers."""

    if frame.empty:
        raise ValueError("Identity dataset is empty.")

    if "TransactionID" not in frame.columns:
        raise ValueError("Identity dataset is missing TransactionID.")

    if frame["TransactionID"].isna().any():
        raise ValueError("Identity TransactionID contains missing values.")

    if frame["TransactionID"].duplicated().any():
        raise ValueError("Identity TransactionID must be unique.")


def validate_dataset_relationship(
    transactions: pd.DataFrame,
    identity: pd.DataFrame,
) -> None:
    """Ensure transaction and identity datasets have matching transaction IDs."""

    transaction_ids = set(transactions["TransactionID"])
    identity_ids = set(identity["TransactionID"])

    missing_identity = transaction_ids - identity_ids
    missing_transactions = identity_ids - transaction_ids

    if missing_identity:
        raise ValueError(
            f"{len(missing_identity)} transactions have no identity record."
        )

    if missing_transactions:
        raise ValueError(
            f"{len(missing_transactions)} identity records have no transaction."
        )
