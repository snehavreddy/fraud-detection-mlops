"""Leakage-safe preprocessing and feature selection."""

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

DROP_COLUMNS = {"isFraud", "TransactionID"}


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove target labels and transaction identifiers before model input."""

    features = frame.drop(
        columns=[column for column in DROP_COLUMNS if column in frame],
        errors="ignore",
    )

    if features.empty or features.shape[1] == 0:
        raise ValueError("No usable feature columns remain after excluding identifiers and target.")

    logger.debug(
        "Prepared feature frame with %d rows and %d columns.",
        *features.shape,
    )

    return features.replace({None: np.nan})


def _convert_to_float32(values: np.ndarray) -> np.ndarray:
    """Convert numeric feature arrays to float32 to reduce memory usage."""

    return values.astype(np.float32, copy=False)


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Build numeric and categorical transformations for model training."""

    features = feature_frame(frame)

    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = features.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            [
                (
                    "float32",
                    FunctionTransformer(
                        _convert_to_float32,
                        feature_names_out="one-to-one",
                    ),
                ),
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )

        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(
                        strategy="most_frequent",
                        missing_values=np.nan,
                    ),
                ),
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=20,
                        max_categories=100,
                        sparse_output=True,
                        dtype=np.float32,
                    ),
                ),
            ]
        )

        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    if not transformers:
        raise ValueError("No numeric or categorical features available for preprocessing.")

    logger.info(
        "Created preprocessor with %d numeric and %d categorical features.",
        len(numeric_columns),
        len(categorical_columns),
    )

    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )
