"""Dataset discovery, loading, and identity-data integration."""

import logging
from pathlib import Path

import pandas as pd

from src.data.validation import (
    validate_dataset_relationship,
    validate_identity,
)
from src.synthetic.generate_data import generate_synthetic_data
from src.utils.config import load_config

logger = logging.getLogger(__name__)


def _normalize_identity_columns(identity: pd.DataFrame) -> pd.DataFrame:
    """Normalize IEEE-CIS identity column names across train and test data."""

    identity = identity.copy()

    rename_map = {
        column: column.replace("-", "_") for column in identity.columns if column.startswith("id-")
    }

    identity = identity.rename(columns=rename_map)

    if identity.columns.duplicated().any():
        raise ValueError("Identity column normalization created duplicate column names.")

    return identity


def _merge_identity(
    transactions: pd.DataFrame,
    identity_path: Path,
    require_complete_match: bool = False,
) -> pd.DataFrame:
    """Validate and merge identity records without dropping transactions."""

    if not identity_path.exists():
        raise FileNotFoundError(f"Identity dataset not found: {identity_path}")

    identity = pd.read_csv(identity_path)
    identity = _normalize_identity_columns(identity)

    validate_identity(identity)

    transaction_ids = set(transactions["TransactionID"])
    identity_ids = set(identity["TransactionID"])

    orphan_identity_ids = identity_ids - transaction_ids

    if orphan_identity_ids:
        raise ValueError(
            f"{len(orphan_identity_ids)} identity records have no " "matching transaction."
        )

    if require_complete_match:
        validate_dataset_relationship(transactions, identity)

    merged = transactions.merge(
        identity,
        on="TransactionID",
        how="left",
        validate="one_to_one",
    )

    logger.info(
        "Merged identity data: %d transactions, %d identity records, "
        "%d transactions without identity.",
        len(transactions),
        len(identity),
        len(transactions) - len(identity),
    )

    return merged


def load_transactions(source: str = "synthetic") -> pd.DataFrame:
    """Load transaction data and integrate identity records when available."""

    config = load_config()
    raw_dir = Path(config["paths"]["raw"])
    synthetic_dir = Path(config["paths"]["synthetic"])

    if source == "synthetic":
        transaction_path = synthetic_dir / "synthetic_transaction.csv"
        identity_path = synthetic_dir / "synthetic_identity.csv"

        if not transaction_path.exists():
            logger.info("Synthetic transaction data not found. Generating it.")

            generate_synthetic_data(
                rows=int(config["project"]["sample_rows"]),
                seed=int(config["project"]["random_seed"]),
                output=str(synthetic_dir),
            )

        transactions = pd.read_csv(transaction_path)

        data = _merge_identity(
            transactions,
            identity_path,
            require_complete_match=True,
        )

    elif source in {"real", "ieee-cis"}:
        transaction_path = raw_dir / "train_transaction.csv"
        identity_path = raw_dir / "train_identity.csv"

        if not transaction_path.exists():
            raise FileNotFoundError(
                "Place train_transaction.csv in data/raw before real-data training."
            )

        transactions = pd.read_csv(transaction_path)

        if identity_path.exists():
            data = _merge_identity(transactions, identity_path)
        else:
            logger.warning(
                "Real identity dataset not found. " "Continuing without identity features."
            )
            data = transactions

    else:
        raise ValueError(
            f"Unsupported data source: {source!r}. " "Choose 'synthetic', 'real', or 'ieee-cis'."
        )

    logger.info(
        "Loaded %d transactions with %d columns from source=%s.",
        *data.shape,
        source,
    )

    return data


def load_test_transactions() -> pd.DataFrame:
    """Load competition test transactions and optional identity data."""

    config = load_config()
    raw_dir = Path(config["paths"]["raw"])

    transaction_path = raw_dir / "test_transaction.csv"
    identity_path = raw_dir / "test_identity.csv"

    if not transaction_path.exists():
        raise FileNotFoundError(f"Optional competition test dataset not found: {transaction_path}")

    transactions = pd.read_csv(transaction_path)

    if identity_path.exists():
        transactions = _merge_identity(transactions, identity_path)
    else:
        logger.warning("Test identity dataset not found. " "Continuing without identity features.")

    logger.info(
        "Loaded %d competition test transactions.",
        len(transactions),
    )

    return transactions
