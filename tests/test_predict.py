"""Prediction schema and feature-pipeline integration tests."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.preprocessing import build_preprocessor
from src.features.build_features import build_features
from src.models.predict import required_features, score


def _fitted_model():
    """Build a small fitted pipeline matching the production preprocessing shape."""
    frame = pd.DataFrame(
        {
            "TransactionAmt": [1.0, 2.0, 3.0, 4.0],
            "card1": [1, 2, 3, 4],
        }
    )
    prep = build_preprocessor(frame)
    model = Pipeline(
        [
            ("preprocessor", prep),
            ("model", LogisticRegression()),
        ]
    )
    model.fit(frame, [0, 0, 1, 1])
    return model


def _fitted_feature_model():
    """Build a fitted pipeline using the project's real feature engineering."""
    frame = pd.DataFrame(
        {
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            "card1": [1, 2, 3, 4, 5, 6, 7, 8],
            "card4": [
                "visa",
                "visa",
                "mastercard",
                "visa",
                "mastercard",
                None,
                "visa",
                "mastercard",
            ],
        }
    )
    target = [0, 0, 0, 0, 1, 1, 1, 1]

    engineered_frame = build_features(frame)

    model = Pipeline(
        [
            ("features", FunctionTransformer(build_features, validate=False)),
            ("preprocessor", build_preprocessor(engineered_frame)),
            ("model", LogisticRegression(max_iter=200)),
        ]
    )
    model.fit(frame, target)
    return model


def test_required_features_are_from_fitted_pipeline():
    """Feature schema is read from the actual fitted pipeline."""
    assert required_features(_fitted_model()) == ["TransactionAmt", "card1"]


def test_score_rejects_missing_training_feature():
    """Inference fails with a useful error instead of a cryptic sklearn exception."""
    with pytest.raises(ValueError, match="card1"):
        score(_fitted_model(), {"TransactionAmt": 12.0})


def test_score_accepts_complete_feature_payload():
    """Complete input is scored and returns a bounded fraud probability."""
    result = score(_fitted_model(), {"TransactionAmt": 12.0, "card1": 2})
    assert 0 <= result["fraud_probability"] <= 1
    assert result["predicted_class"] in (0, 1)


def test_feature_pipeline_preserves_raw_input_schema():
    """Required features remain the original raw columns after feature engineering."""
    model = _fitted_feature_model()

    assert required_features(model) == ["TransactionAmt", "card1", "card4"]


def test_feature_pipeline_scores_raw_transaction():
    """Prediction service accepts raw input and executes feature engineering internally."""
    model = _fitted_feature_model()

    result = score(
        model,
        {
            "TransactionAmt": 25.0,
            "card1": 3,
            "card4": "visa",
        },
    )

    assert 0 <= result["fraud_probability"] <= 1
    assert result["predicted_class"] in (0, 1)
    assert result["threshold"] == 0.5
