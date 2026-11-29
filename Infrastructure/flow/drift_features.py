"""Prefect pipeline that detects and reports feature drift for one scored batch."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml
from prefect import flow, task

from domain.models import VARIABLES
from domain.drift import build_evidently_report, feature_drift_summary


@task
def compare_feature_batch(batch_path: str, config_path: str = "configs/drift.yaml") -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    batch = pd.read_csv(batch_path)
    reference = pd.read_csv("data/mobile_price.csv")
    summary = feature_drift_summary(reference, batch, cfg["detection"]["psi_threshold"])
    report_dir = Path(cfg["detection"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(batch_path).stem
    json_path = report_dir / f"{stem}_features.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_path = report_dir / f"{stem}_features.html"
    build_evidently_report(reference, batch, str(html_path))
    threshold = cfg["detection"]["alert_drifted_fraction"]
    if summary["drifted_fraction"] > threshold:
        print(f"ALERTA: drift en {summary['drifted_fraction']:.1%} de variables (umbral {threshold:.1%})")
    else:
        print(f"Sin alerta de features: {summary['drifted_fraction']:.1%} (umbral {threshold:.1%})")
    summary["json_report"] = str(json_path)
    summary["html_report"] = str(html_path)
    return summary


@flow(name="feature-drift-flow")
def feature_drift_flow(batch_path: str) -> dict:
    return compare_feature_batch(batch_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        batch_path = sys.argv[1]
    else:
        batches = sorted(Path("data/scored_batches").glob("batch_*.csv"))
        if not batches:
            raise SystemExit("No hay lotes puntuados en data/scored_batches")
        batch_path = str(batches[-1])
    feature_drift_flow(batch_path)
