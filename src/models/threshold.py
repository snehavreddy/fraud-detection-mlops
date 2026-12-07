"""Select a fraud classification threshold using validation data."""

import gc
import json
import logging

import mlflow
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.data.ingestion import load_transactions
from src.data.preprocessing import build_preprocessor, feature_frame
from src.data.validation import validate_transactions
from src.features.build_features import build_features
from src.models.train import CPU_WORKERS, _split_data
from src.utils.config import ROOT, load_config
from src.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)

BEST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 9,
    "learning_rate": 0.08960785365368121,
    "subsample": 0.8795975452591109,
    "colsample_bytree": 0.7468055921327309,
    "min_child_weight": 1.4321698289111515,
    "gamma": 0.2904180608409973,
    "reg_lambda": 5.3994844097874335,
    "reg_alpha": 0.02537815508265665,
}


def optimize_threshold(source: str = "ieee-cis") -> dict:
    """Find the threshold that maximizes validation F1 for tuned XGBoost."""
    configure_logging()
    cfg = load_config()

    logger.info("Starting threshold optimization with source=%s.", source)

    data = load_transactions(source)
    validate_transactions(data)

    train_data, validation_data, test_data = _split_data(data, source, cfg)

    # The test partition is deliberately excluded from this workflow.
    del data, test_data
    gc.collect()

    y_train = train_data["isFraud"].astype("int8")
    y_validation = validation_data["isFraud"].astype("int8")

    if y_train.nunique() < 2 or y_validation.nunique() < 2:
        raise ValueError("Training and validation partitions must contain both classes.")

    x_train = feature_frame(train_data)
    x_validation = feature_frame(validation_data)

    if source == "synthetic":
        x_train = x_train.drop(columns=["TransactionDT"], errors="ignore")
        x_validation = x_validation.drop(columns=["TransactionDT"], errors="ignore")

    del train_data, validation_data
    gc.collect()

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("Training data must contain fraud transactions.")

    scale_pos_weight = negative_count / positive_count

    logger.info(
        "Training labels: %d legitimate, %d fraud.",
        negative_count,
        positive_count,
    )

    # Fit feature engineering and preprocessing on training data only.
    feature_transformer = FunctionTransformer(
        build_features,
        validate=False,
    )
    feature_transformer.fit(x_train)

    x_train_features = feature_transformer.transform(x_train)
    x_validation_features = feature_transformer.transform(x_validation)

    del x_train, x_validation
    gc.collect()

    preprocessor = build_preprocessor(x_train_features)
    x_train_matrix = preprocessor.fit_transform(x_train_features)
    x_validation_matrix = preprocessor.transform(x_validation_features)

    del x_train_features, x_validation_features
    gc.collect()

    logger.info(
        "Prepared matrices: train=%s, validation=%s.",
        x_train_matrix.shape,
        x_validation_matrix.shape,
    )

    model = XGBClassifier(
        **BEST_PARAMS,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        max_bin=256,
        n_jobs=CPU_WORKERS,
        random_state=cfg["project"]["random_seed"],
    )

    logger.info("Fitting tuned XGBoost model on training data.")
    model.fit(x_train_matrix, y_train)

    logger.info("Generating validation fraud probabilities.")
    probabilities = model.predict_proba(x_validation_matrix)[:, 1]

    precision_values, recall_values, thresholds = precision_recall_curve(
        y_validation,
        probabilities,
    )

    # The final precision/recall values have no corresponding threshold.
    f1_values = (
        2
        * precision_values[:-1]
        * recall_values[:-1]
        / (precision_values[:-1] + recall_values[:-1] + 1e-12)
    )

    best_f1 = float(np.max(f1_values))
    best_indices = np.flatnonzero(np.isclose(f1_values, best_f1))

    # If multiple thresholds tie, prefer the higher threshold.
    best_index = int(best_indices[-1])
    best_threshold = float(thresholds[best_index])

    predictions = (probabilities >= best_threshold).astype("int8")

    result = {
        "model": "tuned_xgboost",
        "source": source,
        "selection_method": "maximum_validation_f1",
        "threshold": best_threshold,
        "validation": {
            "precision": float(precision_score(y_validation, predictions)),
            "recall": float(recall_score(y_validation, predictions)),
            "f1": float(f1_score(y_validation, predictions)),
            "pr_auc": float(average_precision_score(y_validation, probabilities)),
            "fraud_transactions": int(y_validation.sum()),
            "predicted_fraud_transactions": int(predictions.sum()),
        },
        "confusion_matrix": confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1],
        ).tolist(),
        "best_parameters": BEST_PARAMS,
    }

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "threshold_optimization.json"
    report_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("fraud-detection-mlops")

    with mlflow.start_run(run_name=f"{source}-threshold-optimization"):
        mlflow.log_params(BEST_PARAMS)
        mlflow.log_param("selection_method", "maximum_validation_f1")
        mlflow.log_param("source", source)
        mlflow.log_metric("selected_threshold", best_threshold)

        for metric_name, metric_value in result["validation"].items():
            if isinstance(metric_value, int | float):
                mlflow.log_metric(f"validation_{metric_name}", metric_value)

        mlflow.log_artifact(str(report_path))

    logger.info(
        "Selected threshold=%.6f, validation precision=%.4f, " "recall=%.4f, F1=%.4f.",
        best_threshold,
        result["validation"]["precision"],
        result["validation"]["recall"],
        result["validation"]["f1"],
    )
    logger.info("Threshold report saved to %s.", report_path)

    return result
