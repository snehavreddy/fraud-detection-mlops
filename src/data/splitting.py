"""Chronological dataset splitting for time-dependent model evaluation."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def chronological_split(
    frame: pd.DataFrame,
    validation_size: float = 0.20,
    test_size: float = 0.20,
    time_column: str = "TransactionDT",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataset chronologically without separating equal timestamps."""
    if frame.empty:
        raise ValueError("Cannot split an empty dataset.")

    if time_column not in frame.columns:
        raise ValueError(f"Missing required time column: {time_column}")

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if validation_size + test_size >= 1:
        raise ValueError("validation_size and test_size must sum to less than 1.")

    if frame[time_column].isna().any():
        raise ValueError(f"{time_column} cannot contain missing values.")

    ordered = frame.sort_values(time_column, kind="mergesort")

    group_sizes = ordered.groupby(time_column, sort=True).size().to_numpy()
    cumulative_rows = np.cumsum(group_sizes)
    candidates = cumulative_rows[:-1]

    if len(candidates) < 2:
        raise ValueError("At least three distinct timestamps are required for three partitions.")

    total_rows = len(ordered)
    train_fraction = 1 - validation_size - test_size

    target_train = total_rows * train_fraction
    target_validation = total_rows * (1 - test_size)

    # Find the best feasible pair of boundaries without splitting equal timestamps.
    first_candidates = candidates[:-1]
    first_indices = np.arange(len(first_candidates))

    minimum_second_indices = first_indices + 1
    target_index = np.searchsorted(
        candidates,
        target_validation,
        side="left",
    )
    target_index = min(target_index, len(candidates) - 1)

    next_indices = np.maximum(minimum_second_indices, target_index)
    previous_indices = next_indices - 1

    next_distances = np.abs(candidates[next_indices] - target_validation)
    previous_distances = np.abs(candidates[previous_indices] - target_validation)

    previous_is_valid = previous_indices >= minimum_second_indices
    choose_previous = previous_is_valid & (previous_distances < next_distances)

    second_indices = np.where(
        choose_previous,
        previous_indices,
        next_indices,
    )

    second_candidates = candidates[second_indices]

    total_distances = np.abs(first_candidates - target_train) + np.abs(
        second_candidates - target_validation
    )

    best_index = int(np.argmin(total_distances))

    train_boundary = int(first_candidates[best_index])
    validation_boundary = int(second_candidates[best_index])

    train = ordered.iloc[:train_boundary].copy()
    validation = ordered.iloc[train_boundary:validation_boundary].copy()
    test = ordered.iloc[validation_boundary:].copy()

    logger.info(
        "Chronological split completed: train=%s, validation=%s, test=%s.",
        len(train),
        len(validation),
        len(test),
    )
    logger.info(
        "Time boundaries: train_end=%s, validation_end=%s.",
        train[time_column].max(),
        validation[time_column].max(),
    )

    return train, validation, test
