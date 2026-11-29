"""Additional focused cases for schema, drift, and model promotion boundaries."""
import numpy as np
import pandas as pd
import pytest

from domain.Models import NUMERICAS, OBJETIVO
from domain.data_validation import validate_features
from domain.drift import (
    DRIFT_FEATURES,
    emulate_feature_drift,
    emulate_target_drift,
    target_drift_summary,
)
from domain.model_registry import should_promote_champion


def valid_frame(rows=80):
    frame = pd.DataFrame({column: np.arange(rows, dtype=float) + 10 for column in NUMERICAS})
    for column in ("blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"):
        frame[column] = np.arange(rows) % 2
    frame["battery_power"] = np.arange(rows) + 500
    frame["ram"] = np.arange(rows) + 1000
    frame[OBJETIVO] = np.arange(rows) % 4
    return frame


@pytest.mark.parametrize("column", NUMERICAS)
def test_each_required_feature_column_is_checked(column):
    frame = valid_frame().drop(columns=[column])
    with pytest.raises(ValueError, match="Faltan columnas"):
        validate_features(frame)


@pytest.mark.parametrize("column", ("blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"))
def test_each_binary_feature_rejects_values_outside_zero_one(column):
    frame = valid_frame()
    frame.loc[0, column] = 3
    with pytest.raises(ValueError, match="binarias"):
        validate_features(frame)


@pytest.mark.parametrize("level", (-100.0, -1.0, -0.01, 1.01, 2.0, 100.0))
def test_feature_drift_rejects_each_out_of_range_level(level):
    with pytest.raises(ValueError, match="entre 0.0 y 1.0"):
        emulate_feature_drift(valid_frame()[NUMERICAS], level)


@pytest.mark.parametrize("column", ("clock_speed", "dual_sim", "four_g", "pc", "three_g"))
def test_emulation_leaves_nonselected_features_unchanged_at_low_level(column):
    frame = valid_frame()[NUMERICAS]
    changed = emulate_feature_drift(frame, 0.3)
    pd.testing.assert_series_equal(frame[column], changed[column])


@pytest.mark.parametrize("level", (0.0, 0.3, 0.6))
def test_target_drift_summary_returns_valid_distance_for_configured_levels(level):
    reference = valid_frame()
    current = reference.iloc[:40].copy()
    current[OBJETIVO] = emulate_target_drift(current[OBJETIVO], level, seed=17)
    summary = target_drift_summary(reference, current)
    assert 0.0 <= summary["total_variation"] <= 1.0
    assert set(summary["class_rates"]) == {"0", "1", "2", "3"}


@pytest.mark.parametrize("level,expected_feature_count", ((0.125, 1), (0.25, 2), (0.375, 3), (0.5, 4), (0.625, 5), (0.75, 6), (0.875, 7), (1.0, 8)))
def test_drift_intensity_selects_expected_number_of_numeric_features(level, expected_feature_count):
    frame = valid_frame()[NUMERICAS]
    changed = emulate_feature_drift(frame, level)
    changed_columns = [column for column in DRIFT_FEATURES if not frame[column].equals(changed[column])]
    assert len(changed_columns) == expected_feature_count


@pytest.mark.parametrize("candidate,champion,minimum,expected", ((0.8, 0.79, 0.8, True), (0.7999, 0.7, 0.8, False), (0.9, 0.9, 0.8, False)))
def test_champion_promotion_boundary_values(candidate, champion, minimum, expected):
    assert should_promote_champion(candidate, champion, minimum) is expected
