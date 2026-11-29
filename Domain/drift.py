"""Pure drift emulation and statistical summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from domain.Models import NUMERICAS, OBJETIVO
from domain.data_validation import validate_features, validate_labeled_data

DRIFT_FEATURES = ("ram", "battery_power", "px_height", "px_width", "mobile_wt", "int_memory", "talk_time", "fc")


def emulate_feature_drift(batch: pd.DataFrame, level: float, seed: int = 42) -> pd.DataFrame:
    """Move a controlled number of input distributions toward high quantiles."""
    if not 0.0 <= level <= 1.0:
        raise ValueError("El nivel de drift debe estar entre 0.0 y 1.0")
    validate_features(batch)
    result = batch.copy()
    count = int(round(level * len(DRIFT_FEATURES)))
    for column in DRIFT_FEATURES[:count]:
        high_reference = float(result[column].quantile(0.95))
        result[column] = result[column] * (1.0 - level) + high_reference * level
    if level >= 0.6:
        rng = np.random.default_rng(seed)
        for column in ("blue", "dual_sim", "four_g"):
            mask = rng.random(len(result)) < level
            result.loc[mask, column] = 1
    return result


def emulate_target_drift(labels: pd.Series, level: float, seed: int = 42) -> pd.Series:
    """For controlled simulation only, shift a fraction of labels into class 3."""
    if not 0.0 <= level <= 1.0:
        raise ValueError("El nivel de drift debe estar entre 0.0 y 1.0")
    result = labels.copy()
    if level == 0.0:
        return result
    rng = np.random.default_rng(seed)
    mask = (result.to_numpy() < 3) & (rng.random(len(result)) < level)
    result.iloc[np.flatnonzero(mask)] = 3
    return result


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
    validate_features(reference)
    validate_features(current)
    scores = {column: _psi(reference[column], current[column]) for column in NUMERICAS}
    drifted = [column for column, score in scores.items() if score >= psi_threshold]
    return {"psi_threshold": float(psi_threshold), "feature_scores": scores,
            "drifted_features": drifted, "drifted_fraction": len(drifted) / len(NUMERICAS)}


def target_drift_summary(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    validate_labeled_data(reference)
    validate_labeled_data(current)
    reference_rates = reference[OBJETIVO].value_counts(normalize=True).sort_index()
    current_rates = current[OBJETIVO].value_counts(normalize=True).sort_index()
    classes = sorted(set(reference_rates.index) | set(current_rates.index))
    rates = {str(label): {"reference": float(reference_rates.get(label, 0.0)),
                          "current": float(current_rates.get(label, 0.0))} for label in classes}
    distance = 0.5 * sum(abs(value["reference"] - value["current"]) for value in rates.values())
    return {"class_rates": rates, "total_variation": float(distance)}


def build_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, output_path: str) -> None:
    from evidently import Report
    from evidently.presets import DataDriftPreset
    report = Report([DataDriftPreset()])
    snapshot = report.run(reference_data=reference[NUMERICAS], current_data=current[NUMERICAS])
    snapshot.save_html(output_path)
