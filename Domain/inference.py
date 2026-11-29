"""Testable batch scoring logic, independent of Prefect and MLflow."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from domain.data_validation import validate_labeled_data
from domain.drift import emulate_feature_drift, emulate_target_drift
from domain.models import OBJETIVO, VARIABLES


def make_labeled_holdout(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> pd.DataFrame:
    validate_labeled_data(data)
    _, holdout = train_test_split(
        data, test_size=test_size, random_state=random_state, stratify=data[OBJETIVO]
    )
    return holdout.reset_index(drop=True)


def score_batch(model, labeled_batch: pd.DataFrame, drift_level: float, random_state: int = 42) -> pd.DataFrame:
    validate_labeled_data(labeled_batch)
    features = emulate_feature_drift(labeled_batch[VARIABLES], drift_level, random_state)
    labels = emulate_target_drift(labeled_batch[OBJETIVO], drift_level, random_state)
    predictions = model.predict(features[VARIABLES])
    result = features.copy()
    result[OBJETIVO] = labels.to_numpy()
    result["prediccion"] = predictions
    result["drift_level"] = float(drift_level)
    return result
