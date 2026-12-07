"""Tests for transaction ingestion and identity-data integration."""

import pandas as pd
import pytest

from src.data.ingestion import (
    _merge_identity,
    _normalize_identity_columns,
)


def test_identity_merge_can_require_complete_match(tmp_path):
    """Transactions must have matching identity records when complete matching is required."""

    transactions = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [100.0, 200.0],
        }
    )

    identity = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "DeviceType": ["desktop", "mobile"],
        }
    )

    identity_path = tmp_path / "identity.csv"
    identity.to_csv(identity_path, index=False)

    result = _merge_identity(
        transactions,
        identity_path,
        require_complete_match=True,
    )

    assert len(result) == 2
    assert result["DeviceType"].notna().all()


def test_identity_merge_preserves_unmatched_transactions(tmp_path):
    """Real transactions without identity matches must remain in the dataset."""

    transactions = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionAmt": [100.0, 200.0, 300.0],
        }
    )

    identity = pd.DataFrame(
        {
            "TransactionID": [1, 3],
            "DeviceType": ["desktop", "mobile"],
        }
    )

    identity_path = tmp_path / "identity.csv"
    identity.to_csv(identity_path, index=False)

    result = _merge_identity(transactions, identity_path)

    assert len(result) == 3
    assert result["DeviceType"].notna().sum() == 2
    assert pd.isna(result.loc[result["TransactionID"] == 2, "DeviceType"].iloc[0])


def test_duplicate_identity_ids_are_rejected(tmp_path):
    """Duplicate identity identifiers must fail validation."""

    transactions = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [100.0, 200.0],
        }
    )

    identity = pd.DataFrame(
        {
            "TransactionID": [1, 1],
            "DeviceType": ["desktop", "mobile"],
        }
    )

    identity_path = tmp_path / "identity.csv"
    identity.to_csv(identity_path, index=False)

    with pytest.raises(ValueError):
        _merge_identity(transactions, identity_path)


def test_identity_columns_are_normalized():
    """Hyphenated IEEE-CIS test identity columns must use underscores."""

    identity = pd.DataFrame(
        {
            "TransactionID": [1],
            "id-01": [-5.0],
            "id-02": [100.0],
            "DeviceType": ["desktop"],
        }
    )

    result = _normalize_identity_columns(identity)

    assert "id_01" in result.columns
    assert "id_02" in result.columns
    assert "id-01" not in result.columns
    assert "id-02" not in result.columns


def test_orphan_identity_records_are_rejected(tmp_path):
    """Identity records without corresponding transactions must fail."""

    transactions = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [100.0, 200.0],
        }
    )

    identity = pd.DataFrame(
        {
            "TransactionID": [1, 99],
            "DeviceType": ["desktop", "mobile"],
        }
    )

    identity_path = tmp_path / "identity.csv"
    identity.to_csv(identity_path, index=False)

    with pytest.raises(ValueError, match="no matching transaction"):
        _merge_identity(transactions, identity_path)
