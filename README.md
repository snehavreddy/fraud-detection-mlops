# Fraud Detection MLOps Platform

A CPU-first, end-to-end MLOps platform for IEEE-CIS transaction fraud classification. It demonstrates data ingestion, leakage-aware preprocessing, chronological validation, model training, MLflow tracking, Optuna tuning, threshold experiments, SHAP explanations, FastAPI inference, SQLite prediction history, Evidently drift monitoring, Prometheus/Grafana observability, DVC.

> **Data integrity:** This project uses the IEEE-CIS dataset. The dataset is not included or redistributed. Download it from Kaggle and place the required CSV files in `data/raw/`.

## Business problem

Fraud detection is an imbalanced classification problem. The platform provides a reproducible training workflow and an API for scoring individual transactions.

## Architecture

```mermaid
flowchart TD
    A[IEEE-CIS CSV files] --> B[Ingestion and validation]
    B --> C[Chronological data splitting]
    C --> D[Train-fitted preprocessing]
    D --> E[Logistic Regression / Random Forest / XGBoost]
    E --> F[MLflow tracking and evaluation]
    F --> G[Model bundle]
    G --> H[FastAPI prediction service]
    H --> I[SQLite prediction history]
    H --> J[SHAP explanations]
    H --> K[Prometheus metrics]
    L[Reference and current data] --> M[Evidently drift monitoring]
    N[DVC] --> E
```

## Requirements

- Python 3.11 or 3.12
- `uv`
- Git
- IEEE-CIS dataset from Kaggle

## Setup

```powershell
uv sync
```

Place the following files in `data/raw/`:

- `train_transaction.csv`
- `train_identity.csv` (optional)

The identity file is optional. When present, it is merged with transaction data.

## Training

```powershell
uv run python -m src.models.train
```

The training workflow uses chronological train, validation and test partitions. Preprocessing is fitted on training data only.

Model artifacts are written under `artifacts/`, and evaluation reports are written under `reports/`.

## Model tuning and threshold experiments

Optuna tuning:

```powershell
uv run python -m src.models.tune
```

Validation-only threshold optimization:

```powershell
uv run python -m src.models.threshold
```

These are separate experiments. The threshold optimization report does not automatically replace the production model threshold.

## API

```powershell
uv run uvicorn src.api.main:app --reload
```

- Dashboard: http://127.0.0.1:8000/ui/
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Prometheus metrics: http://127.0.0.1:8000/metrics

## Drift monitoring

The drift endpoint requires explicit reference and current CSV paths:

`POST /api/monitoring/drift`

The underlying function is `run_drift(reference_path, current_path)` in `src.monitoring.drift`.

The report is written to `reports/drift_report.json`. Drift results describe statistical distribution changes; they do not independently establish model-performance degradation.

## DVC

DVC tracks the reproducible training stage and its declared dependencies.

```powershell
dvc stage list
```

To execute the pipeline after verifying the stage configuration and dependencies:

```powershell
dvc repro
```

DVC manages pipeline reproducibility and cache. It does not replace workflow scheduling.

## Tests and code quality

```powershell
uv run ruff check .
uv run pytest -v
```

## Project structure

- `src/data`: ingestion, validation and splitting
- `src/features`: feature engineering
- `src/models`: training, evaluation, prediction and tuning
- `src/api`: FastAPI service and dashboard
- `src/database`: SQLite prediction history
- `src/monitoring`: Evidently drift and Prometheus metrics
- `src/xai`: SHAP explanations
- `configs`: application and model settings
- `tests`: automated tests
- `reports`: evaluation and monitoring reports
- `artifacts`: trained model artifacts

## Known limitations

This is a portfolio reference implementation, not a regulated production decision system. Fraud detection performance depends on the dataset, validation strategy and operating threshold. Optuna tuning and threshold optimization are separate validation-only experiments. Statistical drift does not guarantee performance degradation. Authentication, production deployment infrastructure and live streaming are outside the current baseline scope.
