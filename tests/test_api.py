from fastapi.testclient import TestClient

from Infrastructure.API.main import create_app


class FakeModel:
    def predict(self, frame):
        return [2]


def valid_payload():
    return {
        "battery_power": 1000, "blue": 1, "clock_speed": 1.5,
        "dual_sim": 1, "fc": 2, "four_g": 1, "int_memory": 32,
        "m_dep": 0.5, "mobile_wt": 120, "n_cores": 4, "pc": 8,
        "px_height": 800, "px_width": 1200, "ram": 2000,
        "sc_h": 12, "sc_w": 7, "talk_time": 10, "three_g": 1,
        "touch_screen": 1, "wifi": 1,
    }


def test_api_health_and_prediction_with_fake_model():
    client = TestClient(create_app(FakeModel()))
    assert client.get("/").status_code == 200
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    assert response.json() == {"price_range": 2}


def test_api_rejects_invalid_feature_range():
    client = TestClient(create_app(FakeModel()))
    payload = valid_payload()
    payload["wifi"] = 5
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
