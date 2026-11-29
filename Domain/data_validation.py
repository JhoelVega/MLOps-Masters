"""Schema and range validation for mobile-price datasets."""
from __future__ import annotations

import pandas as pd
from domain.models import BINARIAS, NUMERICAS, OBJETIVO, VARIABLES

BINARY_COLUMNS = tuple(BINARIAS)


def validate_features(data: pd.DataFrame) -> None:
    missing = [column for column in NUMERICAS if column not in data.columns]
    if missing:
        raise ValueError(f"Faltan columnas de entrada: {missing}")
    if data.empty:
        raise ValueError("El lote está vacío")
    if data[NUMERICAS].isna().any().any():
        raise ValueError("Las variables de entrada contienen valores nulos")
    non_numeric = [column for column in NUMERICAS if not pd.api.types.is_numeric_dtype(data[column])]
    if non_numeric:
        raise ValueError(f"Columnas no numéricas: {non_numeric}")
    invalid_binary = [column for column in BINARY_COLUMNS if not data[column].isin([0, 1]).all()]
    if invalid_binary:
        raise ValueError(f"Valores fuera de rango en columnas binarias: {invalid_binary}")
    if (data["battery_power"] <= 0).any() or (data["ram"] <= 0).any():
        raise ValueError("battery_power y ram deben ser positivos")
    nonnegative = ["fc", "int_memory", "mobile_wt", "n_cores", "pc", "px_height", "px_width", "sc_h", "sc_w", "talk_time"]
    if (data[nonnegative] < 0).any().any():
        raise ValueError("Las variables de conteo y dimensiones no pueden ser negativas")


def validate_labeled_data(data: pd.DataFrame) -> None:
    validate_features(data)
    if OBJETIVO not in data.columns:
        raise ValueError(f"Falta la etiqueta real requerida: {OBJETIVO}")
    if data[OBJETIVO].isna().any():
        raise ValueError(f"La etiqueta real {OBJETIVO} contiene valores nulos")
    if not data[OBJETIVO].isin([0, 1, 2, 3]).all():
        raise ValueError(f"Valores inválidos en {OBJETIVO}; se esperan clases 0, 1, 2 o 3")
