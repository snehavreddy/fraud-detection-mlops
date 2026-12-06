"""Reusable prediction service."""

from pathlib import Path

import joblib
import pandas as pd


def load_model(path: str = "artifacts/model_bundle.joblib"):
    """Load the serialized model bundle or return a clear readiness error."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError("No trained model. Run `uv run python -m src.models.train` first.")
    return joblib.load(model_path)


def required_features(model) -> list[str]:
    """Return the raw feature columns captured by the fitted training pipeline."""
    return list(getattr(model, "feature_names_in_", []))


def score(model, payload: dict, threshold: float = 0.5) -> dict:
    """Score one transaction after checking it contains the fitted feature schema."""
    expected = required_features(model)
    missing = [name for name in expected if name not in payload]
    if missing:
        raise ValueError(f"Missing required model features: {', '.join(missing)}")
    frame = pd.DataFrame([{name: payload[name] for name in expected}])
    probability = float(model.predict_proba(frame)[0, 1])
    return {
        "fraud_probability": probability,
        "predicted_class": int(probability >= threshold),
        "threshold": threshold,
    }
