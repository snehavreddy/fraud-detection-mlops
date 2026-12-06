"""Tests for chronological dataset splitting."""

import pandas as pd
import pytest

from src.data.splitting import chronological_split


def test_chronological_split_preserves_time_order():
    """All partitions must follow chronological order."""

    frame = pd.DataFrame(
        {
            "TransactionDT": range(100),
            "TransactionAmt": range(100),
            "isFraud": [0, 1] * 50,
        }
    )

    train, validation, test = chronological_split(frame)

    assert train["TransactionDT"].max() < validation["TransactionDT"].min()
    assert validation["TransactionDT"].max() < test["TransactionDT"].min()


def test_chronological_split_preserves_all_rows():
    """Splitting must not lose or duplicate transactions."""

    frame = pd.DataFrame(
        {
            "TransactionDT": range(100),
            "isFraud": [0, 1] * 50,
        }
    )

    train, validation, test = chronological_split(frame)

    assert len(train) + len(validation) + len(test) == len(frame)


def test_equal_timestamps_are_not_separated():
    """Transactions sharing a timestamp must remain in the same partition."""

    frame = pd.DataFrame(
        {
            "TransactionDT": [1] * 30 + [2] * 30 + [3] * 40,
            "isFraud": [0, 1] * 50,
        }
    )

    train, validation, test = chronological_split(frame)

    assert train["TransactionDT"].max() < validation["TransactionDT"].min()
    assert validation["TransactionDT"].max() < test["TransactionDT"].min()


def test_split_sorts_unsorted_input():
    """Unsorted input must still produce chronological partitions."""

    frame = pd.DataFrame(
        {
            "TransactionDT": [5, 1, 4, 2, 3] * 20,
            "isFraud": [0, 1] * 50,
        }
    )

    train, validation, test = chronological_split(frame)

    assert train["TransactionDT"].is_monotonic_increasing
    assert validation["TransactionDT"].is_monotonic_increasing
    assert test["TransactionDT"].is_monotonic_increasing


def test_missing_timestamp_is_rejected():
    """Missing timestamps must fail rather than produce unreliable splits."""

    frame = pd.DataFrame(
        {
            "TransactionDT": [1, 2, None, 4],
            "isFraud": [0, 1, 0, 1],
        }
    )

    with pytest.raises(ValueError, match="cannot contain missing"):
        chronological_split(frame)


def test_invalid_split_sizes_are_rejected():
    """Invalid partition proportions must raise a clear error."""

    frame = pd.DataFrame(
        {
            "TransactionDT": range(10),
            "isFraud": [0, 1] * 5,
        }
    )

    with pytest.raises(ValueError, match="sum to less than 1"):
        chronological_split(
            frame,
            validation_size=0.6,
            test_size=0.4,
        )
