"""FastAPI application for transaction scoring and platform observability."""

import logging
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.database.prediction_store import PredictionStore
from src.models.evaluate import load_evaluation
from src.models.predict import load_model, required_features, score
from src.monitoring.drift import run_drift
from src.monitoring.metrics import (
    ERRORS,
    LATENCY,
    PREDICTIONS,
    REQUESTS,
    metrics_response,
)
from src.utils.config import load_config
from src.utils.logging_config import configure_logging
from src.xai.explain import explain

configure_logging()

logger = logging.getLogger(__name__)
cfg = load_config()

app = FastAPI(
    title="Fraud Detection MLOps API",
    version="1.0.0",
    description="Local CPU-first fraud scoring and monitoring.",
)

store = PredictionStore(cfg["paths"]["database"])


class Transaction(BaseModel):
    """Validated flexible IEEE-CIS-like transaction feature payload."""

    model_config = ConfigDict(extra="allow")

    TransactionAmt: float = Field(gt=0, le=1_000_000)
    ProductCD: str | None = None


def get_model():
    """Load the model lazily and surface readiness state."""
    return load_model()


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Record request count, latency and server errors."""
    start = time.perf_counter()
    status = "500"

    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    except Exception:
        ERRORS.inc()
        logger.exception("Unhandled API exception")
        raise
    finally:
        elapsed = time.perf_counter() - start
        LATENCY.observe(elapsed)
        REQUESTS.labels(request.method, request.url.path, status).inc()


@app.get("/health")
def health():
    """Report process and model readiness."""
    ready = Path("artifacts/model_bundle.joblib").exists()

    return {
        "status": "ok" if ready else "not_ready",
        "model_ready": ready,
    }


@app.get("/api/schema")
def model_schema():
    """Expose the exact raw feature names required by the active model."""
    try:
        bundle = get_model()
        return {
            "required_features": required_features(bundle["model"]),
        }
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/model")
def model_info():
    """Return persisted model metadata without loading training data."""
    try:
        bundle = get_model()
        metadata = bundle.get("metadata", {})

        return {
            "model": metadata.get("model"),
            "source": metadata.get("source"),
            "synthetic": metadata.get("synthetic"),
            "threshold": metadata.get("threshold"),
            "run_id": metadata.get("run_id"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/predict")
def predict(transaction: Transaction):
    """Validate, score and persist a single transaction."""
    try:
        bundle = get_model()
        payload = transaction.model_dump()

        start = time.perf_counter()
        result = score(
            bundle["model"],
            payload,
            bundle.get("metadata", {}).get("threshold", 0.5),
        )
        latency = (time.perf_counter() - start) * 1000

        store.add(result, payload, latency)

        classification = "fraud" if result["predicted_class"] else "legitimate"
        PREDICTIONS.labels(classification).inc()

        return {
            **result,
            "latency_ms": latency,
        }

    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        ERRORS.inc()
        logger.exception("Prediction failed")
        raise HTTPException(422, f"Prediction failed: {exc}") from exc


@app.post("/api/explain")
def explain_transaction(transaction: Transaction):
    """Return local SHAP feature contributions for a transaction."""
    try:
        bundle = get_model()
        model = bundle["model"]
        payload = transaction.model_dump(exclude_none=True)

        missing = [name for name in required_features(model) if name not in payload]

        if missing:
            raise HTTPException(
                422,
                f"Missing required model features: {', '.join(missing)}",
            )

        return explain(model, payload)

    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/model/importance")
def model_importance():
    """Return the top global feature importance values for the active model."""
    try:
        bundle = get_model()
        model = bundle["model"]
        estimator = model.named_steps["model"]
        names = model.named_steps["preprocessor"].get_feature_names_out()

        if hasattr(estimator, "feature_importances_"):
            importance = estimator.feature_importances_
            method = "tree_feature_importance"

        elif hasattr(estimator, "coef_"):
            importance = np.abs(np.asarray(estimator.coef_)).mean(axis=0)
            method = "absolute_coefficients"

        else:
            return {
                "available": False,
                "reason": "Feature importance is unsupported for this model.",
                "items": [],
            }

        if len(names) != len(importance):
            raise ValueError("Feature names and importance values have different lengths.")

        ranking = sorted(
            zip(names.tolist(), importance.tolist(), strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:20]

        return {
            "available": True,
            "method": method,
            "items": [
                {
                    "feature": name,
                    "importance": float(value),
                }
                for name, value in ranking
            ],
        }

    except FileNotFoundError:
        return {
            "available": False,
            "items": [],
        }


@app.get("/api/summary")
def summary():
    """Return live summary metrics derived from SQLite prediction history."""
    return store.summary()


@app.get("/api/predictions")
def predictions(limit: int = 50):
    """Return recent stored predictions."""
    return {
        "items": store.recent(limit),
    }


@app.get("/api/monitoring/drift")
def drift(
    reference_path: str | None = None,
    current_path: str | None = None,
):
    """Compare explicitly supplied reference/current files when both are provided."""
    if not reference_path or not current_path:
        return {
            "status": "not_run",
            "reason": ("Provide reference_path and current_path query parameters."),
        }

    return run_drift(reference_path, current_path)


@app.get("/api/performance")
def performance():
    """Expose the selected model's final evaluation metrics."""
    return load_evaluation()


@app.get("/metrics")
def prometheus_metrics():
    """Expose Prometheus-compatible metrics."""
    body, content_type = metrics_response()

    return Response(
        content=body,
        media_type=content_type,
    )


app.mount(
    "/ui",
    StaticFiles(directory="ui", html=True),
    name="ui",
)
