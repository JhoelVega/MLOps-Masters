"""Prefect adapter for configured, repeatable inference with emulated drift."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from prefect import flow, task

from domain.inference import make_labeled_holdout, score_batch
from domain.models import OBJETIVO


@task
def load_drift_config(path: str = "configs/drift.yaml") -> dict:
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@task
def create_scored_batch(model, drift_config: dict, training_data_path: str = "data/mobile_price.csv") -> tuple[pd.DataFrame, str]:
    inference_cfg = drift_config["inference"]
    source = pd.read_csv(training_data_path)
    holdout = make_labeled_holdout(source, test_size=0.2, random_state=inference_cfg["random_state"])
    holdout = holdout.head(inference_cfg["batch_size"]).copy()
    scored = score_batch(model, holdout, inference_cfg["drift_level"], inference_cfg["random_state"])
    output_dir = Path(inference_cfg["batch_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = output_dir / f"batch_drift_{inference_cfg['drift_level']:.1f}_{timestamp}.csv"
    scored.to_csv(output_path, index=False)
    metadata = {"drift_level": inference_cfg["drift_level"], "rows": len(scored), "path": str(output_path), "timestamp_utc": timestamp}
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return scored, str(output_path)


@flow(name="inference-flow")
def inference_flow(drift_config_path: str = "configs/drift.yaml") -> str:
    config = load_drift_config(drift_config_path)
    model_uri = config.get("model_uri", "models:/mobile_price_classifier@champion")
    model = mlflow.pyfunc.load_model(model_uri)
    _, batch_path = create_scored_batch(model, config)
    print(f"Batch puntuado guardado: {batch_path}")
    return batch_path


if __name__ == "__main__":
    inference_flow()
