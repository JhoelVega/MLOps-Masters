import pandas as pd
import pytest

from domain.Models import NUMERICAS, OBJETIVO
from domain.drift import (
    DRIFT_FEATURES,
    emulate_feature_drift,
    emulate_target_drift,
    feature_drift_summary,
    target_drift_summary,
)


def sample_frame(rows=500):
    data = {name: [float(i + 10) for i in range(rows)] for name in NUMERICAS}
    for name in ("blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"):
        data[name] = [i % 2 for i in range(rows)]
    data[OBJETIVO] = [i % 4 for i in range(rows)]
    return pd.DataFrame(data)


def test_emulator_is_deterministic_and_level_zero_is_identity():
    base = sample_frame()
    assert emulate_feature_drift(base, 0.0).equals(base)
    pd.testing.assert_frame_equal(emulate_feature_drift(base, 0.6), emulate_feature_drift(base, 0.6))


def test_feature_drift_reports_differ_and_high_level_exceeds_alert_threshold():
    reference = sample_frame()
    low = emulate_feature_drift(reference[NUMERICAS], 0.0)
    high = emulate_feature_drift(reference[NUMERICAS], 0.6)
    low_report = feature_drift_summary(reference, low, psi_threshold=0.2)
    high_report = feature_drift_summary(reference, high, psi_threshold=0.2)
    assert low_report["drifted_fraction"] <= 0.25
    assert high_report["drifted_fraction"] > 0.25
    assert low_report["feature_scores"] != high_report["feature_scores"]
    assert len(DRIFT_FEATURES) == 8


def test_target_drift_summary_detects_changed_class_distribution():
    reference = sample_frame()
    batch = reference.iloc[:200].copy()
    batch[OBJETIVO] = emulate_target_drift(batch[OBJETIVO], 0.6)
    summary = target_drift_summary(reference, batch)
    assert summary["total_variation"] > 0
    assert summary["class_rates"]["3"]["current"] > summary["class_rates"]["3"]["reference"]


def test_invalid_drift_level_rejected():
    with pytest.raises(ValueError, match="entre 0.0 y 1.0"):
        emulate_feature_drift(sample_frame()[NUMERICAS], 1.2)
