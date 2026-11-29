import pandas as pd
import pytest

from domain.Models import NUMERICAS, OBJETIVO
from domain.data_validation import validate_features, validate_labeled_data


def sample_frame(rows=12):
    data = {name: [10.0] * rows for name in NUMERICAS}
    for name in ("blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"):
        data[name] = [0] * rows
    data["battery_power"] = [1000] * rows
    data["ram"] = [2000] * rows
    data[OBJETIVO] = [i % 4 for i in range(rows)]
    return pd.DataFrame(data)


def test_valid_labeled_schema_and_ranges():
    frame = sample_frame()
    validate_labeled_data(frame)


def test_missing_input_column_rejected():
    frame = sample_frame().drop(columns=["ram"])
    with pytest.raises(ValueError, match="Faltan columnas"):
        validate_features(frame)


def test_null_rejected():
    frame = sample_frame()
    frame.loc[0, "ram"] = None
    with pytest.raises(ValueError, match="nulos"):
        validate_features(frame)


def test_out_of_range_binary_rejected():
    frame = sample_frame()
    frame.loc[0, "wifi"] = 2
    with pytest.raises(ValueError, match="binarias"):
        validate_features(frame)


def test_missing_target_rejected_for_target_monitoring():
    with pytest.raises(ValueError, match="price_range"):
        validate_labeled_data(sample_frame().drop(columns=[OBJETIVO]))
