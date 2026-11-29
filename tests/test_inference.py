import pandas as pd
import pytest

from domain.Models import NUMERICAS, OBJETIVO
from domain.inference import make_labeled_holdout, score_batch


class FakeModel:
    def predict(self, frame):
        return (frame["ram"].to_numpy() > frame["ram"].median()).astype(int)


def labeled_data(rows=100):
    data = {name: [float(i + 10) for i in range(rows)] for name in NUMERICAS}
    for name in ("blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"):
        data[name] = [i % 2 for i in range(rows)]
    data[OBJETIVO] = [i % 4 for i in range(rows)]
    return pd.DataFrame(data)


def test_holdout_is_reproducible_and_keeps_labels():
    data = labeled_data()
    first = make_labeled_holdout(data, random_state=7)
    second = make_labeled_holdout(data, random_state=7)
    pd.testing.assert_frame_equal(first, second)
    assert OBJETIVO in first


def test_score_batch_preserves_real_labels_and_outputs_predictions():
    batch = make_labeled_holdout(labeled_data(), test_size=0.2)
    scored = score_batch(FakeModel(), batch, 0.3)
    assert len(scored) == len(batch)
    assert "prediccion" in scored and "price_range" in scored
    assert set(scored["prediccion"]).issubset({0, 1})
    assert (scored["drift_level"] == 0.3).all()
