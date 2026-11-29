"""Statistical drift functions and compatibility wrappers used by flows/tests."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from domain.models import BINARIAS, CLASES, NUMERICAS, OBJETIVO, VARIABLES
from domain.data_validation import validate_features, validate_labeled_data

# Keep the eight controlled continuous features in a stable order.
DRIFT_FEATURES = ("ram", "battery_power", "px_height", "px_width", "mobile_wt", "int_memory", "talk_time", "fc")


def emulate_feature_drift(batch: pd.DataFrame, level: float, seed: int = 42) -> pd.DataFrame:
    """Shift only the configured numeric columns; retain input rows, order, and other columns."""
    level = float(level)
    if not 0.0 <= level <= 1.0:
        raise ValueError("El nivel de drift debe estar entre 0.0 y 1.0")
    result = batch.copy()
    if level == 0.0:
        return result
    count = int(round(level * len(DRIFT_FEATURES)))
    for column in DRIFT_FEATURES[:count]:
        if column not in result.columns:
            continue
        values = pd.to_numeric(result[column], errors="raise")
        reference_high = float(values.quantile(0.95))
        result[column] = values * (1.0 - level) + reference_high * level
    return result


def emulate_target_drift(labels: pd.Series, level: float, seed: int = 42) -> pd.Series:
    level = float(level)
    if not 0.0 <= level <= 1.0:
        raise ValueError("El nivel de drift debe estar entre 0.0 y 1.0")
    if level == 0.0 or labels.empty:
        return labels.copy()
    rng = np.random.default_rng(seed)
    values = labels.to_numpy(copy=True)
    mask = (values < max(CLASES)) & (rng.random(len(values)) < level)
    values[mask] = max(CLASES)
    return pd.Series(values, index=labels.index, name=labels.name)


def _psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(ref) or not len(cur):
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_hist = np.histogram(ref, bins=edges)[0].astype(float)
    cur_hist = np.histogram(cur, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_hist / ref_hist.sum(), 1e-6, None)
    cur_pct = np.clip(cur_hist / cur_hist.sum(), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def feature_drift_summary(reference: pd.DataFrame, current: pd.DataFrame, psi_threshold: float = 0.2) -> dict:
    columns = [column for column in VARIABLES if column in current.columns and column in reference.columns]
    if not columns:
        raise ValueError("No hay features comunes para comparar")
    scores = {}
    for column in columns:
        if column in BINARIAS:
            scores[column] = abs(float(current[column].mean()) - float(reference[column].mean()))
        else:
            scores[column] = _psi(reference[column], current[column])
    drifted = [column for column, score in scores.items() if score >= psi_threshold]
    # Drift fraction uses the numeric PSI population; binary rate deltas remain listed separately.
    denominator = max(1, sum(column not in BINARIAS for column in scores))
    numeric_drifted = sum(column in drifted and column not in BINARIAS for column in scores)
    return {"psi_threshold": float(psi_threshold), "feature_scores": scores,
            "drifted_features": drifted, "drifted_fraction": numeric_drifted / denominator}


def target_drift_summary(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    validate_labeled_data(reference)
    validate_labeled_data(current)
    ref_rates = reference[OBJETIVO].value_counts(normalize=True).reindex(CLASES, fill_value=0)
    cur_rates = current[OBJETIVO].value_counts(normalize=True).reindex(CLASES, fill_value=0)
    rates = {str(label): {"reference": float(ref_rates[label]), "current": float(cur_rates[label])} for label in CLASES}
    distance = 0.5 * sum(abs(rate["reference"] - rate["current"]) for rate in rates.values())
    return {"class_rates": rates, "total_variation": float(distance)}


def build_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, output_path: str) -> None:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    columns = [column for column in VARIABLES if column in current.columns and column in reference.columns]
    definition = DataDefinition(
        numerical_columns=[column for column in columns if column not in BINARIAS],
        categorical_columns=[column for column in columns if column in BINARIAS],
    )
    ref = Dataset.from_pandas(reference[columns], data_definition=definition)
    cur = Dataset.from_pandas(current[columns], data_definition=definition)
    snapshot = Report([DataDriftPreset(columns=columns)]).run(cur, ref)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(output_path)
