"""API prediction logic separated from model loading and FastAPI."""
from __future__ import annotations

import pandas as pd

from domain.Models import NUMERICAS
from domain.data_validation import validate_features


def predict_one(model, features: dict) -> int:
    frame = pd.DataFrame([features])
    validate_features(frame)
    prediction = model.predict(frame[NUMERICAS])
    return int(prediction[0])
