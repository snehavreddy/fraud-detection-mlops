"""Tests for source-aware training splits and model selection."""

import pandas as pd
import pytest

from src.models.train import _select_best_model, _split_data


@pytest.fixture
def split_config():
    """Provide the project's configured 60/20/20 split proportions."""
    return {
        "project": {"random_seed": 42},
        "training": {
            "validation_size": 0.20,
            "test_size": 0.20,
        },
    }


@pytest.fixture
def sample_transactions():
    """Create a small labelled dataset with chronological timestamps."""
    return pd.DataFrame(
        {
            "TransactionID": range(1000, 1100),
            "TransactionAmt": [100.0 + index for index in range(100)],
            "TransactionDT": range(100, 200),
            "isFraud": [index % 2 for index in range(100)],
        }
    )


def test_synthetic_source_uses_stratified_random_split(
    sample_transactions,
    split_config,
):
    """Synthetic data should be split randomly with stratified labels."""
    train, validation, test = _split_data(
        sample_transactions,
        "synthetic",
        split_config,
    )

    assert len(train) == 60
    assert len(validation) == 20
    assert len(test) == 20

    assert train["isFraud"].nunique() == 2
    assert validation["isFraud"].nunique() == 2
    assert test["isFraud"].nunique() == 2

    assert train["TransactionID"].is_unique
    assert validation["TransactionID"].is_unique
    assert test["TransactionID"].is_unique

    all_ids = (
        set(train["TransactionID"]) | set(validation["TransactionID"]) | set(test["TransactionID"])
    )

    assert all_ids == set(sample_transactions["TransactionID"])


@pytest.mark.parametrize("source", ["real", "ieee-cis"])
def test_real_source_uses_chronological_split(
    sample_transactions,
    split_config,
    source,
):
    """Real IEEE-CIS data must preserve chronological partition order."""
    train, validation, test = _split_data(
        sample_transactions,
        source,
        split_config,
    )

    assert len(train) == 60
    assert len(validation) == 20
    assert len(test) == 20

    assert train["TransactionDT"].max() < validation["TransactionDT"].min()
    assert validation["TransactionDT"].max() < test["TransactionDT"].min()

    assert train["isFraud"].nunique() == 2
    assert validation["isFraud"].nunique() == 2
    assert test["isFraud"].nunique() == 2


def test_split_rejects_unsupported_source(
    sample_transactions,
    split_config,
):
    """Unknown data sources should fail instead of silently splitting."""
    with pytest.raises(ValueError, match="Unsupported training source"):
        _split_data(
            sample_transactions,
            "unknown",
            split_config,
        )


def test_split_rejects_invalid_partition_sizes(
    sample_transactions,
):
    """Validation and test sizes must leave rows for training."""
    config = {
        "project": {"random_seed": 42},
        "training": {
            "validation_size": 0.60,
            "test_size": 0.40,
        },
    }

    with pytest.raises(ValueError, match="sum to less than 1"):
        _split_data(
            sample_transactions,
            "synthetic",
            config,
        )


def test_model_selection_uses_highest_validation_pr_auc():
    """The model with the highest validation PR-AUC should be selected."""
    results = {
        "logistic_regression": {
            "validation": {"pr_auc": 0.71},
        },
        "random_forest": {
            "validation": {"pr_auc": 0.82},
        },
        "xgboost": {
            "validation": {"pr_auc": 0.88},
        },
    }

    assert _select_best_model(results) == "xgboost"


def test_model_selection_does_not_use_test_metrics():
    """Changing test metrics must not change the selected candidate."""
    results = {
        "random_forest": {
            "validation": {"pr_auc": 0.85},
            "test": {"pr_auc": 0.99},
        },
        "xgboost": {
            "validation": {"pr_auc": 0.90},
            "test": {"pr_auc": 0.50},
        },
    }

    assert _select_best_model(results) == "xgboost"


def test_model_selection_rejects_empty_results():
    """An empty candidate collection cannot produce a winner."""
    with pytest.raises(ValueError, match="no candidate results"):
        _select_best_model({})
