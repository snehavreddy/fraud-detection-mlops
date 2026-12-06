"""Pandera-backed transaction validation tests."""
import pandas as pd
import pytest
from src.data.validation import validate_transactions


def test_valid_transaction_frame_passes_schema():
    """Valid numeric amounts and binary target labels pass validation."""
    validate_transactions(pd.DataFrame({"TransactionID": [1, 2],
        "TransactionAmt": [10.0, 20.0], "isFraud": [0, 1]}))


def test_invalid_target_is_rejected():
    """Non-binary target values are rejected by the validation schema."""
    with pytest.raises(Exception):
        validate_transactions(pd.DataFrame({"TransactionAmt": [10.0], "isFraud": [2]}))
