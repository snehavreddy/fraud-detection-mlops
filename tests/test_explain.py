"""Tests for model explainability and global feature importance."""

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.preprocessing import build_preprocessor
from src.features.build_features import build_features
from src.xai.explain import explain, global_importance


@pytest.fixture
def sample_transactions():
    """Create a small labelled transaction dataset for model tests."""
    return pd.DataFrame(
        {
            "TransactionID": range(1, 21),
            "TransactionAmt": [
                10,
                15,
                20,
                25,
                30,
                35,
                40,
                45,
                50,
                55,
                60,
                65,
                70,
                75,
                80,
                85,
                90,
                95,
                100,
                105,
            ],
            "ProductCD": ["W", "H", "C", "R"] * 5,
            "isFraud": [0, 1] * 10,
        }
    )


@pytest.fixture
def fitted_model(sample_transactions, request):
    """Fit a small preprocessing and classification pipeline."""
    estimator = request.param

    engineered = build_features(sample_transactions)
    preprocessor = build_preprocessor(engineered)

    model = Pipeline(
        [
            (
                "features",
                FunctionTransformer(build_features, validate=False),
            ),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )

    X = sample_transactions.drop(columns=["isFraud"])
    y = sample_transactions["isFraud"]

    model.fit(X, y)

    return model


@pytest.mark.parametrize(
    "fitted_model",
    [
        LogisticRegression(max_iter=200),
        RandomForestClassifier(n_estimators=10, random_state=42),
    ],
    indirect=True,
)
def test_global_importance_creates_chart(
    fitted_model,
    tmp_path,
):
    """Create a global importance chart for supported estimators."""
    output_path = tmp_path / "importance.png"

    result = global_importance(fitted_model, str(output_path))

    assert result == str(output_path)
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_explain_returns_unavailable_for_linear_model(
    sample_transactions,
):
    """Return a clear message when TreeExplainer is unsupported."""
    engineered = build_features(sample_transactions)
    preprocessor = build_preprocessor(engineered)

    model = Pipeline(
        [
            (
                "features",
                FunctionTransformer(build_features, validate=False),
            ),
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=200)),
        ]
    )

    X = sample_transactions.drop(columns=["isFraud"])
    y = sample_transactions["isFraud"]
    model.fit(X, y)

    payload = X.iloc[0].to_dict()
    result = explain(model, payload)

    assert result["available"] is False
    assert "tree models only" in result["reason"]
