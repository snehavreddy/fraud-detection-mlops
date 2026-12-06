
"""Tests for transaction ingestion and identity-data integration."""

import pandas as pd
import pytest

from src.data.ingestion import _merge_identity


def test_synthetic_identity_merge_requires_complete_match(tmp_path):
    """Synthetic transactions must have matching identity records."""

    transactions = pd.DataFrame({
        "TransactionID": [1, 2],
        "TransactionAmt": [100.0, 200.0],
    })

    identity = pd.DataFrame({
        "TransactionID": [1, 2],
        "DeviceType": ["desktop", "mobile"],
    })

    identity_path = tmp_path / "identity.csv"
    identity.to_csv(identity_path, index=False)

    result = _merge_identity(
        transactions,
        identity_path,
        require_complete_match=True,
    )

    assert len(result) == 2
    assert result["DeviceType"].notna().all()


def test_real_identity_merge_preserves_unmatched_transactions(tmp_path):
    """Real transactions without identity matches must remain in the dataset."""

    transactions = pd.DataFrame({
        "TransactionID": [1, 2, 3],
        "TransactionAmt": [100.0, 200.0, 300.0],
    })

    identity = pd.DataFrame({
        "TransactionID": [1, 3],
        "DeviceType": ["desktop", "mobile"],
    })

    identity_path = tmp_path / "identity.csv"
    identity.to_csv(identity_path, index=False)

    result = _merge_identity(transactions, identity_path)

    assert len(result) == 3
    assert result["DeviceType"].notna().sum() == 2
    assert pd.isna(result.loc[result["TransactionID"] == 2, "DeviceType"].iloc[0])


def test_duplicate_identity_ids_are_rejected(tmp_path):
    """Duplicate identity identifiers must fail validation."""

    transactions = pd.DataFrame({
        "TransactionID": [1, 2],
        "TransactionAmt": [100.0, 200.0],
    })

    identity = pd.DataFrame({
        "TransactionID": [1, 1],
        "DeviceType": ["desktop", "mobile"],
    })

    identity_path = tmp_path / "identity.csv"
    identity.to_csv(identity_path, index=False)

    with pytest.raises(ValueError):
        _merge_identity(transactions, identity_path)