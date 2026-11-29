"""Mobile-price API with lazy MLflow loading for offline unit tests."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from domain.api_logic import predict_one


class MobileFeatures(BaseModel):
    battery_power: int
    blue: int
    clock_speed: float
    dual_sim: int
    fc: int
    four_g: int
    int_memory: int
    m_dep: float
    mobile_wt: int
    n_cores: int
    pc: int
    px_height: int
    px_width: int
    ram: int
    sc_h: int
    sc_w: int
    talk_time: int
    three_g: int
    touch_screen: int
    wifi: int


def create_app(model=None) -> FastAPI:
    app = FastAPI(title="Mobile Price Prediction API")
    app.state.model = model

    def get_model():
        if app.state.model is None:
            import mlflow
            app.state.model = mlflow.pyfunc.load_model("models:/mobile_price_classifier@champion")
        return app.state.model

    @app.get("/")
    def home():
        return {"message": "Mobile Price Prediction API"}

    @app.post("/predict")
    def predict(data: MobileFeatures):
        try:
            prediction = predict_one(get_model(), data.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"price_range": prediction}

    return app


app = create_app()
