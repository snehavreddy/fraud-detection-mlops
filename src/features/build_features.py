"""Deterministic, leakage-safe feature engineering."""

import logging

import numpy as np
import pandas as pd

from src.data.preprocessing import feature_frame

logger = logging.getLogger(__name__)

MISSING_INDICATOR_COLUMNS = [
    "card4",
    "card6",
    "addr1",
    "P_emaildomain",
    "DeviceType",
    "id_01",
    "id_02",
]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic model features without modifying the input data."""

    features = feature_frame(frame).copy()

    if "TransactionAmt" in features.columns:
        amount = pd.to_numeric(features["TransactionAmt"], errors="coerce")

        if (amount.dropna() < 0).any():
            raise ValueError("TransactionAmt cannot contain negative values.")

        features["TransactionAmt_log1p"] = np.log1p(amount)

    for column in MISSING_INDICATOR_COLUMNS:
        if column in features.columns:
            features[f"{column}_missing"] = features[column].isna().astype("int8")

    logger.debug(
        "Engineered features for %d rows: %d input columns, %d output columns.",
        len(features),
        frame.shape[1],
        features.shape[1],
    )

    return features
