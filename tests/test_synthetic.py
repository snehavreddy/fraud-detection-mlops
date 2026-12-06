"""Tests for synthetic data and leakage-safe features."""
from src.synthetic.generate_data import generate_synthetic_data
from src.data.validation import validate_transactions
from src.data.preprocessing import feature_frame
import pandas as pd

def test_generator_and_validation(tmp_path):
    """Generated rows contain binary targets and pass schema validation."""
    path = generate_synthetic_data(500, 7, str(tmp_path))
    frame = pd.read_csv(path)
    validate_transactions(frame)
    assert len(frame) == 500

def test_identifier_and_target_are_excluded():
    """Model feature frame never includes target or transaction identifier."""
    frame = pd.DataFrame({"TransactionID":[1], "TransactionAmt":[5.0], "isFraud":[0]})
    assert list(feature_frame(frame).columns) == ["TransactionAmt"]
