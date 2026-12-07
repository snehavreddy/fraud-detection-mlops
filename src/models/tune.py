"""Optuna hyperparameter tuning for the fraud detection XGBoost model."""

import gc
import logging
from functools import partial

import mlflow
import optuna
from sklearn.metrics import average_precision_score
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


def _objective(
    trial: optuna.Trial,
    train_matrix,
    validation_matrix,
    y_train,
    y_validation,
    scale_pos_weight: float,
    random_seed: int,
    source: str,
) -> float:
    """Train one XGBoost configuration and return validation PR-AUC."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
        "subsample": trial.suggest_float("subsample", 0.70, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.70, 1.0),
        "min_child_weight": trial.suggest_float(
            "min_child_weight",
            1.0,
            10.0,
            log=True,
        ),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0001, 1.0, log=True),
    }

    model = XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        max_bin=256,
        n_jobs=CPU_WORKERS,
        random_state=random_seed,
    )

    with mlflow.start_run(
        run_name=f"xgboost-trial-{trial.number}",
        nested=True,
    ):
        mlflow.log_params(
            {
                **params,
                "source": source,
                "trial_number": trial.number,
                "scale_pos_weight": scale_pos_weight,
                "random_seed": random_seed,
                "cpu_workers": CPU_WORKERS,
            }
        )

        model.fit(train_matrix, y_train)

        probabilities = model.predict_proba(validation_matrix)[:, 1]
        validation_pr_auc = float(average_precision_score(y_validation, probabilities))

        mlflow.log_metric("validation_pr_auc", validation_pr_auc)
        trial.set_user_attr("validation_pr_auc", validation_pr_auc)

        logger.info(
            "Optuna trial %d: validation PR-AUC=%.6f.",
            trial.number,
            validation_pr_auc,
        )

    del model, probabilities
    gc.collect()

    return validation_pr_auc


def tune(source: str = "ieee-cis", trials: int | None = None) -> dict:
    """Tune XGBoost using the existing training and validation partitions."""
    configure_logging()
    cfg = load_config()

    trial_count = int(cfg["training"]["tune_trials"]) if trials is None else trials
    random_seed = int(cfg["project"]["random_seed"])

    if trial_count < 1:
        raise ValueError("The number of Optuna trials must be at least one.")

    logger.info(
        "Starting XGBoost tuning: source=%s, trials=%d.",
        source,
        trial_count,
    )

    data = load_transactions(source)
    validate_transactions(data)

    # Reuse the exact split logic from the baseline training pipeline.
    train_data, validation_data, test_data = _split_data(data, source, cfg)

    # Never inspect or use the test partition during tuning.
    del data, test_data
    gc.collect()

    y_train = train_data["isFraud"].astype("int8")
    y_validation = validation_data["isFraud"].astype("int8")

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
        raise ValueError("Training data must contain at least one fraud transaction.")

    if y_validation.nunique() < 2:
        raise ValueError("Validation data must contain both target classes.")

    scale_pos_weight = negative_count / positive_count

    logger.info(
        "Tuning data: train=%d, validation=%d, legitimate=%d, fraud=%d.",
        len(y_train),
        len(y_validation),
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

    logger.info(
        "Prepared tuning matrices: train=%s, validation=%s.",
        x_train_matrix.shape,
        x_validation_matrix.shape,
    )

    del x_train_features, x_validation_features
    gc.collect()

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("fraud-detection-mlops")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_seed),
        study_name=f"xgboost-{source}-tuning",
    )

    objective = partial(
        _objective,
        train_matrix=x_train_matrix,
        validation_matrix=x_validation_matrix,
        y_train=y_train,
        y_validation=y_validation,
        scale_pos_weight=scale_pos_weight,
        random_seed=random_seed,
        source=source,
    )

    with mlflow.start_run(run_name=f"xgboost-{source}-optuna-tuning"):
        mlflow.log_params(
            {
                "model": "xgboost",
                "source": source,
                "trials": trial_count,
                "random_seed": random_seed,
                "split_strategy": (
                    "chronological" if source in {"real", "ieee-cis"} else "stratified_random"
                ),
                "optimization_metric": "validation_pr_auc",
                "scale_pos_weight": scale_pos_weight,
            }
        )

        study.optimize(
            objective,
            n_trials=trial_count,
            gc_after_trial=True,
        )

        best_result = {
            "model": "xgboost",
            "source": source,
            "trials": trial_count,
            "best_trial": study.best_trial.number,
            "best_params": study.best_params,
            "best_validation_pr_auc": float(study.best_value),
            "optimization_metric": "validation_pr_auc",
        }

        mlflow.log_metric(
            "best_validation_pr_auc",
            float(study.best_value),
        )
        mlflow.log_params({f"best_{name}": value for name, value in study.best_params.items()})
        mlflow.log_dict(best_result, "optuna_best_result.json")

    logger.info(
        "Tuning completed. Best trial=%d, validation PR-AUC=%.6f.",
        study.best_trial.number,
        study.best_value,
    )

    del x_train_matrix, x_validation_matrix
    gc.collect()

    return best_result


if __name__ == "__main__":
    tune()
