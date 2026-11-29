"""Lógica de negocio pura del clasificador de rango de precios de móviles."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

NUMERICAS = [
    "battery_power", "clock_speed", "fc", "int_memory", "m_dep", "mobile_wt",
    "n_cores", "pc", "px_height", "px_width", "ram", "sc_h", "sc_w", "talk_time",
]
BINARIAS = ["blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"]
CATEGORICAS: list[str] = []
VARIABLES = NUMERICAS + BINARIAS + CATEGORICAS
# Compatibility names for older tests and notebooks.
NUMERICAS_ENTRADA = NUMERICAS
NUMERICAS = VARIABLES
OBJETIVO = "price_range"
CLASES = [0, 1, 2, 3]


def columnas_desde_config(features_cfg: dict) -> str | list[str]:
    seleccion = str(features_cfg.get("seleccion", "ALL")).upper()
    if seleccion == "ALL":
        return "ALL"
    if seleccion == "CUSTOM":
        return list(features_cfg.get("custom") or [])
    raise ValueError(f"seleccion debe ser ALL o CUSTOM, no '{seleccion}'")


def resolver_features(columnas) -> list[str]:
    if columnas == "ALL":
        elegidas = list(VARIABLES)
    else:
        desconocidas = [variable for variable in columnas if variable not in VARIABLES]
        if desconocidas:
            raise ValueError(f"Variables desconocidas: {desconocidas}")
        elegidas = [variable for variable in VARIABLES if variable in columnas]
    if not elegidas:
        raise ValueError("La selección de variables quedó vacía")
    return elegidas


def separar_datos(df: pd.DataFrame, test_size: float, random_state: int):
    train, test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[OBJETIVO]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def construir_modelo(tipo: str, parametros: dict, features: list[str]) -> Pipeline:
    if tipo == "random_forest":
        estimator = RandomForestClassifier(**parametros)
    elif tipo == "xgboost":
        estimator = XGBClassifier(
            **parametros, eval_metric="mlogloss", objective="multi:softprob"
        )
    else:
        raise ValueError(f"Modelo '{tipo}' no soportado")
    preprocessor = ColumnTransformer(
        [("features", "passthrough", features)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocesado", preprocessor), ("modelo", estimator)])


def calcular_metricas(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="weighted")),
        "auc": float(roc_auc_score(y_true, y_prob, multi_class="ovr")),
    }


def entrenar_y_evaluar(train: pd.DataFrame, test: pd.DataFrame, tipo: str, parametros: dict, features: list[str]):
    model = construir_modelo(tipo, parametros, features)
    model.fit(train[features], train[OBJETIVO])
    predictions = model.predict(test[features])
    probabilities = model.predict_proba(test[features])
    return model, calcular_metricas(test[OBJETIVO], predictions, probabilities)


def es_nuevo_champion(nuevo_auc: float, auc_champion: float | None, minimo_auc: float) -> bool:
    if nuevo_auc < minimo_auc:
        return False
    return auc_champion is None or nuevo_auc > auc_champion
