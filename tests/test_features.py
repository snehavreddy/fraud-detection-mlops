"""Tests for deterministic, leakage-safe feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_features


def test_build_features_creates_log_amount_and_missing_indicators():
    """Engineered features contain expected values for amount and missing fields."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [10.0, 100.0],
            "card4": ["visa", None],
            "card6": ["credit", None],
            "isFraud": [0, 1],
        }
    )

    result = build_features(frame)

    assert np.allclose(
        result["TransactionAmt_log1p"],
        np.log1p([10.0, 100.0]),
    )
    assert result["card4_missing"].tolist() == [0, 1]
    assert result["card6_missing"].tolist() == [0, 1]


def test_build_features_excludes_target_and_identifier():
    """Target labels and transaction identifiers never enter model features."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [10.0, 20.0],
            "isFraud": [0, 1],
        }
    )

    result = build_features(frame)

    assert "TransactionID" not in result.columns
    assert "isFraud" not in result.columns


def test_build_features_preserves_original_columns():
    """Feature engineering retains original usable model input columns."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [10.0, 20.0],
            "ProductCD": ["W", "C"],
            "isFraud": [0, 1],
        }
    )

    result = build_features(frame)

    assert result["TransactionAmt"].tolist() == [10.0, 20.0]
    assert result["ProductCD"].tolist() == ["W", "C"]


def test_build_features_does_not_modify_input():
    """Feature engineering leaves the caller's original DataFrame unchanged."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [10.0, 20.0],
            "card4": ["visa", None],
            "isFraud": [0, 1],
        }
    )
    original = frame.copy(deep=True)

    build_features(frame)

    pd.testing.assert_frame_equal(frame, original)


def test_build_features_handles_absent_optional_columns():
    """Feature engineering works when optional source columns are unavailable."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [10.0, 20.0],
            "isFraud": [0, 1],
        }
    )

    result = build_features(frame)

    assert "TransactionAmt_log1p" in result.columns
    assert "card4_missing" not in result.columns


def test_build_features_rejects_negative_transaction_amount():
    """Log transformation rejects negative transaction amounts."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1],
            "TransactionAmt": [-10.0],
            "isFraud": [0],
        }
    )

    with pytest.raises(ValueError, match="cannot contain negative"):
        build_features(frame)
