"""Pandera-backed transaction validation tests."""

import pandas as pd
import pytest

from src.data.validation import validate_transactions


def test_valid_transaction_frame_passes_schema():
    """Valid numeric amounts and binary target labels pass validation."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionAmt": [10.0, 20.0],
            "isFraud": [0, 1],
        }
    )

    validate_transactions(frame)


def test_invalid_target_is_rejected():
    """Non-binary target values are rejected by transaction validation."""
    frame = pd.DataFrame(
        {
            "TransactionID": [1],
            "TransactionAmt": [10.0],
            "isFraud": [2],
        }
    )

    with pytest.raises(ValueError, match="binary values"):
        validate_transactions(frame)
