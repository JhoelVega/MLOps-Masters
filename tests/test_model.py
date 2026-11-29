import numpy as np

from domain.models import VARIABLES, calcular_metricas, construir_modelo, resolver_features


def test_feature_selection_all_and_custom():
    assert resolver_features("ALL") == VARIABLES
    assert set(resolver_features(["ram", "battery_power"])) == {"ram", "battery_power"}


def test_random_forest_pipeline_fits_and_predicts():
    features = ["ram", "battery_power"]
    model = construir_modelo("random_forest", {"n_estimators": 8, "random_state": 4}, features)
    x = __import__("pandas").DataFrame({"ram": [100, 200, 300, 400] * 3, "battery_power": [1, 2, 3, 4] * 3})
    y = np.array([0, 1, 2, 3] * 3)
    model.fit(x, y)
    x = x[features]
    assert len(model.predict(x)) == len(x)
    assert model.predict_proba(x).shape == (len(x), 4)


def test_multiclass_metrics_are_finite():
    metrics = calcular_metricas([0, 1, 2, 3], [0, 1, 2, 3], np.eye(4))
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["auc"] == 1.0
