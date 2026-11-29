"""API prediction logic independent of model loading and FastAPI."""
from __future__ import annotations

import pandas as pd
from domain.data_validation import validate_features
from domain.models import VARIABLES


def predict_one(model, features: dict) -> int:
    frame = pd.DataFrame([features])
    validate_features(frame)
    prediction = model.predict(frame[VARIABLES])
    return int(prediction[0])
