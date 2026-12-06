"""Training, tracking, evaluation and artifact creation."""

import gc
import json
import logging

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.data.ingestion import load_transactions
from src.data.preprocessing import build_preprocessor, feature_frame
from src.data.splitting import chronological_split
from src.data.validation import validate_transactions
from src.features.build_features import build_features
from src.utils.config import ROOT, load_config
from src.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)

CPU_WORKERS = 4


def _split_data(data, source: str, cfg: dict):
    """Create source-appropriate train, validation and test partitions."""
    validation_size = cfg["training"]["validation_size"]
    test_size = cfg["training"]["test_size"]
    random_seed = cfg["project"]["random_seed"]

    if validation_size <= 0 or test_size <= 0:
        raise ValueError("Validation and test sizes must both be greater than zero.")

    if validation_size + test_size >= 1:
        raise ValueError("Validation and test sizes must sum to less than 1.")

    if source in {"real", "ieee-cis"}:
        train, validation, test = chronological_split(
            data,
            validation_size=validation_size,
            test_size=test_size,
            time_column="TransactionDT",
        )

        logger.info(
            "Created chronological splits for source=%s: train=%d, validation=%d, test=%d.",
            source,
            len(train),
            len(validation),
            len(test),
        )
        return train, validation, test

    if source != "synthetic":
        raise ValueError("Unsupported training source. Use 'synthetic', 'real' or 'ieee-cis'.")

    holdout_size = validation_size + test_size

    train, holdout = train_test_split(
        data,
        test_size=holdout_size,
        stratify=data["isFraud"],
        random_state=random_seed,
    )

    relative_test_size = test_size / holdout_size

    validation, test = train_test_split(
        holdout,
        test_size=relative_test_size,
        stratify=holdout["isFraud"],
        random_state=random_seed,
    )

    logger.info(
        "Created stratified random splits for synthetic data: train=%d, validation=%d, test=%d.",
        len(train),
        len(validation),
        len(test),
    )
    return train, validation, test


def _classification_metrics(labels, probabilities, threshold: float) -> dict:
    """Calculate threshold-based and ranking metrics for one data partition."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
    }


def _build_candidates(cfg: dict, scale_pos_weight: float) -> dict:
    """Create the configured CPU-friendly candidate classifiers."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=cfg["project"]["random_seed"],
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=cfg["training"]["n_estimators"],
            max_depth=cfg["training"]["max_depth"],
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=CPU_WORKERS,
            random_state=cfg["project"]["random_seed"],
        ),
        "xgboost": XGBClassifier(
            n_estimators=cfg["training"]["xgb_n_estimators"],
            max_depth=cfg["training"]["xgb_max_depth"],
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            max_bin=256,
            n_jobs=CPU_WORKERS,
            random_state=cfg["project"]["random_seed"],
        ),
    }


def _select_best_model(results: dict) -> str:
    """Select the candidate with the highest validation PR-AUC."""
    if not results:
        raise ValueError("Cannot select a model because no candidate results exist.")

    return max(
        results,
        key=lambda model_name: results[model_name]["validation"]["pr_auc"],
    )


def train(source: str = "synthetic") -> dict:
    """Train candidates, select by validation PR-AUC and test only the winner."""
    configure_logging()
    cfg = load_config()
    threshold = cfg["project"]["threshold"]

    logger.info("Starting fraud model training with source=%s.", source)

    data = load_transactions(source)
    validate_transactions(data)

    train_data, validation_data, test_data = _split_data(data, source, cfg)
    del data
    gc.collect()

    # Separate labels before feature engineering.
    y_train = train_data["isFraud"].astype("int8")
    y_validation = validation_data["isFraud"].astype("int8")
    y_test = test_data["isFraud"].astype("int8")

    x_train = feature_frame(train_data)
    x_validation = feature_frame(validation_data)
    x_test = feature_frame(test_data)

    # TransactionDT is useful temporal information in IEEE-CIS.
    # It is excluded only from the synthetic demonstration dataset.
    if source == "synthetic":
        x_train = x_train.drop(columns=["TransactionDT"], errors="ignore")
        x_validation = x_validation.drop(columns=["TransactionDT"], errors="ignore")
        x_test = x_test.drop(columns=["TransactionDT"], errors="ignore")

    del train_data, validation_data, test_data
    gc.collect()

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("Training data must contain at least one fraud transaction.")

    if y_validation.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Validation and test partitions must each contain both target classes.")

    scale_pos_weight = negative_count / positive_count

    logger.info(
        "Training labels: %d legitimate, %d fraud. XGBoost scale_pos_weight=%.2f.",
        negative_count,
        positive_count,
        scale_pos_weight,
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

    logger.info(
        "Preprocessed matrices: train=%s, validation=%s, sparse=%s.",
        x_train_matrix.shape,
        x_validation_matrix.shape,
        hasattr(x_train_matrix, "tocsr"),
    )

    # Release intermediate feature frames before fitting candidate models.
    del x_train_features, x_validation_features
    gc.collect()

    candidates = _build_candidates(cfg, scale_pos_weight)
    results = {}
    run_ids = {}

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("fraud-detection-mlops")

    artifact_dir = ROOT / "artifacts"
    reports_dir = ROOT / "reports"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Fit each candidate against the same training-only transformed data.
    # Remove each estimator from the dictionary after saving its artifacts.
    for name in list(candidates):
        estimator = candidates.pop(name)

        logger.info("Training candidate model: %s.", name)

        with mlflow.start_run(run_name=f"{source}-{name}") as run:
            estimator.fit(x_train_matrix, y_train)

            validation_probabilities = estimator.predict_proba(x_validation_matrix)[:, 1]

            validation_metrics = _classification_metrics(
                y_validation,
                validation_probabilities,
                threshold,
            )

            mlflow.log_params(
                {
                    "model": name,
                    "source": source,
                    "threshold": threshold,
                    "split_strategy": (
                        "chronological" if source in {"real", "ieee-cis"} else "stratified_random"
                    ),
                    "cpu_workers": CPU_WORKERS,
                }
            )

            if name == "xgboost":
                mlflow.log_param("scale_pos_weight", scale_pos_weight)

            mlflow.log_metrics(
                {f"validation_{metric}": value for metric, value in validation_metrics.items()}
            )

            # Assemble the fitted steps without fitting preprocessing again.
            pipeline = Pipeline(
                [
                    ("features", feature_transformer),
                    ("preprocessor", preprocessor),
                    ("model", estimator),
                ]
            )

            model_path = artifact_dir / f"{name}.joblib"
            joblib.dump(pipeline, model_path)
            mlflow.sklearn.log_model(pipeline, "model")

            report = {
                "model": name,
                "source": source,
                "synthetic": source == "synthetic",
                "threshold": threshold,
                "split_strategy": (
                    "chronological" if source in {"real", "ieee-cis"} else "stratified_random"
                ),
                "validation": validation_metrics,
                "selected": False,
                "run_id": run.info.run_id,
            }

            report_path = reports_dir / f"{name}_evaluation.json"
            report_path.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(report_path))

            results[name] = report
            run_ids[name] = run.info.run_id

            logger.info(
                "Candidate %s validation PR-AUC: %.6f.",
                name,
                validation_metrics["pr_auc"],
            )

        # The saved artifact retains the fitted model.
        # Release in-memory references before training the next candidate.
        del estimator, pipeline
        del validation_probabilities, validation_metrics
        gc.collect()

    # Select the winner using validation PR-AUC only.
    selected_name = _select_best_model(results)
    selected_report = results[selected_name]

    logger.info(
        "Selected %s using validation PR-AUC=%.6f.",
        selected_name,
        selected_report["validation"]["pr_auc"],
    )

    # Only now transform and evaluate the held-out test partition.
    x_test_features = feature_transformer.transform(x_test)
    x_test_matrix = preprocessor.transform(x_test_features)

    del x_test, x_test_features
    del x_train_matrix, x_validation_matrix
    gc.collect()

    selected_pipeline = joblib.load(artifact_dir / f"{selected_name}.joblib")
    selected_estimator = selected_pipeline.named_steps["model"]

    test_probabilities = selected_estimator.predict_proba(x_test_matrix)[:, 1]
    test_metrics = _classification_metrics(
        y_test,
        test_probabilities,
        threshold,
    )
    test_predictions = (test_probabilities >= threshold).astype(int)

    selected_report["test"] = test_metrics
    selected_report["confusion_matrix"] = confusion_matrix(
        y_test,
        test_predictions,
    ).tolist()
    selected_report["classification_report"] = classification_report(
        y_test,
        test_predictions,
        output_dict=True,
        zero_division=0,
    )
    selected_report["selected"] = True

    results[selected_name] = selected_report

    selected_report_path = reports_dir / f"{selected_name}_evaluation.json"
    selected_report_path.write_text(
        json.dumps(selected_report, indent=2),
        encoding="utf-8",
    )

    final_report_path = reports_dir / "selected_evaluation.json"
    final_report_path.write_text(
        json.dumps(selected_report, indent=2),
        encoding="utf-8",
    )

    # Attach final test metrics and report to the selected MLflow run.
    with mlflow.start_run(run_id=run_ids[selected_name]):
        mlflow.set_tag("selected_model", "true")
        mlflow.log_metrics({f"test_{metric}": value for metric, value in test_metrics.items()})
        mlflow.log_artifact(str(final_report_path))

    # Preserve the bundle structure expected by the prediction API.
    joblib.dump(
        {
            "model": selected_pipeline,
            "metadata": selected_report,
        },
        artifact_dir / "model_bundle.joblib",
    )

    logger.info(
        "Training completed. Selected model=%s, validation PR-AUC=%.6f, test PR-AUC=%.6f.",
        selected_name,
        selected_report["validation"]["pr_auc"],
        selected_report["test"]["pr_auc"],
    )

    return results


if __name__ == "__main__":
    train()
