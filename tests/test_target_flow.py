import pandas as pd
import pytest

from Infrastructure.flow.drift_target import compare_target_batch


def test_target_detector_rejects_batch_without_real_labels(tmp_path):
    batch_path = tmp_path / "unlabeled.csv"
    pd.DataFrame({"battery_power": [1000]}).to_csv(batch_path, index=False)
    with pytest.raises(ValueError, match="no contiene etiquetas reales 'price_range'"):
        compare_target_batch.fn(str(batch_path))
