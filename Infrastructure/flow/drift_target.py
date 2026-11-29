"""Prefect pipeline for delayed ground-truth (event/target) drift."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from prefect import flow, task

from domain.drift import target_drift_summary


@task
def compare_target_batch(batch_path: str, training_path: str = "data/mobile_price.csv", report_dir: str = "reports/drift") -> dict:
    current = pd.read_csv(batch_path)
    if "price_range" not in current.columns:
        raise ValueError("El lote no contiene etiquetas reales 'price_range'; el drift de target espera ground truth, que puede llegar con retraso")
    reference = pd.read_csv(training_path)
    summary = target_drift_summary(reference, current)
    output_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{Path(batch_path).stem}_target.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["report"] = str(report_path)
    print(f"Drift target total variation: {summary['total_variation']:.4f}")
    return summary


@flow(name="target-drift-flow")
def target_drift_flow(batch_path: str) -> dict:
    return compare_target_batch(batch_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        batch_path = sys.argv[1]
    else:
        batches = sorted(Path("data/scored_batches").glob("batch_*.csv"))
        if not batches:
            raise SystemExit("No hay lotes puntuados en data/scored_batches")
        batch_path = str(batches[-1])
    target_drift_flow(batch_path)
