"""Tests for leakage-safe feature preparation and preprocessing."""

import pandas as pd
import pytest
from scipy import sparse

from src.data.preprocessing import build_preprocessor, feature_frame


def test_feature_frame_excludes_target_and_identifier():
    """Target and transaction identifiers must not enter model features."""

    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [100.0, 200.0],
            "DeviceType": ["desktop", "mobile"],
            "isFraud": [0, 1],
        }
    )

    result = feature_frame(frame)

    assert list(result.columns) == ["TransactionAmt", "DeviceType"]


def test_preprocessor_handles_missing_values():
    """Numeric and categorical missing values must be imputed."""

    frame = pd.DataFrame(
        {
            "TransactionAmt": [100.0, None, 300.0],
            "DeviceType": ["desktop", None, "mobile"],
            "isFraud": [0, 1, 0],
        }
    )

    preprocessor = build_preprocessor(frame)
    result = preprocessor.fit_transform(feature_frame(frame))

    assert result.shape[0] == 3

    if sparse.issparse(result):
        assert not pd.isna(result.data).any()
    else:
        assert not pd.isna(result).any()


def test_preprocessor_handles_unseen_categories():
    """Unknown categorical values must not break inference."""

    train = pd.DataFrame(
        {
            "DeviceType": ["desktop", "mobile", "desktop"],
        }
    )

    inference = pd.DataFrame(
        {
            "DeviceType": ["tablet"],
        }
    )

    preprocessor = build_preprocessor(train)
    preprocessor.fit(train)

    result = preprocessor.transform(inference)

    assert result.shape[0] == 1


def test_numeric_only_preprocessing():
    """Numeric-only datasets must be supported."""

    frame = pd.DataFrame(
        {
            "TransactionAmt": [100.0, 200.0, 300.0],
        }
    )

    preprocessor = build_preprocessor(frame)
    result = preprocessor.fit_transform(frame)

    assert result.shape == (3, 1)


def test_categorical_only_preprocessing():
    """Categorical-only datasets must be supported."""

    frame = pd.DataFrame(
        {
            "DeviceType": ["desktop", "mobile", "desktop"],
        }
    )

    preprocessor = build_preprocessor(frame)
    result = preprocessor.fit_transform(frame)

    assert result.shape[0] == 3
    assert result.shape[1] >= 1


def test_empty_feature_frame_is_rejected():
    """Datasets containing only target and identifier must be rejected."""

    frame = pd.DataFrame(
        {
            "TransactionID": [1],
            "isFraud": [0],
        }
    )

    with pytest.raises(ValueError, match="No usable feature columns"):
        feature_frame(frame)
