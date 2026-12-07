"""Model explainability and global feature importance."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


def _transformed_features(model, payload: dict):
    """Apply the fitted feature engineering and preprocessing steps."""
    raw_frame = pd.DataFrame([payload])
    features = model.named_steps["features"].transform(raw_frame)
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(features)
    names = preprocessor.get_feature_names_out()

    return transformed, names


def explain(model, payload: dict) -> dict:
    """Generate SHAP explanations when the fitted estimator supports tree SHAP."""
    estimator = model.named_steps["model"]

    if not hasattr(estimator, "feature_importances_"):
        return {
            "available": False,
            "reason": "SHAP TreeExplainer is currently supported for tree models only.",
        }

    transformed, names = _transformed_features(model, payload)

    try:
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(transformed)

        class_values = values[1] if isinstance(values, list) else values
        class_array = np.asarray(class_values)

        if class_array.ndim == 3 and class_array.shape[-1] == 2:
            class_array = class_array[:, :, 1]

        row_values = class_array.reshape(-1, transformed.shape[1])[0]

        ranking = sorted(
            zip(names.tolist(), row_values.tolist(), strict=True),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:12]

    except Exception:
        logger.exception("SHAP explanation failed for estimator %s.", type(estimator).__name__)
        return {
            "available": False,
            "reason": "The selected model could not produce a SHAP explanation.",
        }

    logger.info("Generated SHAP explanation for one transaction.")

    return {
        "available": True,
        "method": f"TreeExplainer on {type(estimator).__name__}",
        "top_features": [{"feature": name, "shap_value": float(value)} for name, value in ranking],
    }


def global_importance(model, output: str = "reports/shap_global.png") -> str | None:
    """Save a global feature-importance chart when supported by the estimator."""
    estimator = model.named_steps["model"]
    preprocessor = model.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
        method = "tree feature importance"
    elif hasattr(estimator, "coef_"):
        importance = np.abs(np.asarray(estimator.coef_)).mean(axis=0)
        method = "absolute model coefficients"
    else:
        logger.warning(
            "Global feature importance is unavailable for %s.",
            type(estimator).__name__,
        )
        return None

    if len(names) != len(importance):
        raise ValueError("Feature names and importance values have different lengths.")

    order = np.argsort(importance)[-20:]

    plt.figure(figsize=(9, 6))
    plt.barh(names[order], importance[order])
    plt.xlabel(method.title())
    plt.tight_layout()

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=140)
    plt.close()

    logger.info("Saved global feature importance chart: %s", output_path)
    return str(output_path)
