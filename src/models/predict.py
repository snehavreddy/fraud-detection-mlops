"""Reusable prediction service."""

import logging
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger(__name__)


def load_model(path: str = "artifacts/model_bundle.joblib") -> dict:
    """Load the serialized model bundle or raise a readiness error."""
    model_path = Path(path)

    if not model_path.exists():
        raise FileNotFoundError("No trained model. Run `uv run python -m src.models.train` first.")

    bundle = joblib.load(model_path)

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("Invalid model bundle: expected a dictionary with a 'model' key.")

    logger.info("Loaded model bundle from %s.", model_path)
    return bundle


def required_features(model) -> list[str]:
    """Return the raw feature columns captured by the fitted training pipeline."""
    pipeline = model["model"] if isinstance(model, dict) else model

    features = getattr(pipeline, "feature_names_in_", None)

    if features is None:
        raise ValueError("The fitted model does not contain raw feature names.")

    return list(features)


def score(model, payload: dict, threshold: float = 0.5) -> dict:
    """Score one transaction after checking it contains the fitted feature schema."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    pipeline = model["model"] if isinstance(model, dict) else model
    expected = required_features(model)

    missing = [name for name in expected if name not in payload]

    if missing:
        raise ValueError(f"Missing required model features: {', '.join(missing)}")

    frame = pd.DataFrame([{name: payload[name] for name in expected}])
    probability = float(pipeline.predict_proba(frame)[0, 1])

    return {
        "fraud_probability": probability,
        "predicted_class": int(probability >= threshold),
        "threshold": threshold,
    }
