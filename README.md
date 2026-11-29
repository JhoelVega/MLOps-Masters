# Actividad 3: monitoreo, drift y CI

## Proceso de inferencia y drift emulado

El nivel está fijado en `configs/drift.yaml` (`inference.drift_level`), no se solicita como argumento al ejecutar el flujo. La configuración predeterminada es `0.6`; se pueden repetir las pruebas cambiando ese valor a `0.0` o `0.3`. La partición de inferencia se toma de forma determinista del 20 % de `data/mobile_price.csv`, con estratificación por `price_range`. Como esa partición simulada sí conserva etiquetas, se usa exclusivamente para validar el ejercicio; un lote real sin etiqueta no debe inventar ground truth.

La emulación desplaza hacia cuantiles altos de la partición las variables `ram`, `battery_power`, `px_height`, `px_width`, `mobile_wt`, `int_memory`, `talk_time` y `fc`, en grupos controlados por el nivel. En nivel `0.6` también aumenta la proporción de `blue`, `dual_sim` y `four_g`. La misma intensidad cambia controladamente la proporción de etiquetas a la clase 3 en el conjunto de simulación. Semilla fija `42` hace la emulación reproducible. Cada CSV puntuado guarda las features, la etiqueta de referencia simulada, la predicción y `drift_level`, junto con un JSON de metadatos, en `data/scored_batches/`.

## Detección

`feature-drift-flow` compara las distribuciones de cada feature con PSI y genera resumen JSON y reporte HTML de Evidently por lote en `reports/drift/`. Alerta cuando la fracción de columnas con PSI >= `0.2` supera `0.20`. `target-drift-flow` compara las tasas de `price_range` y calcula distancia de variación total. Rechaza lotes sin `price_range`; en producción las etiquetas del evento deben llegar del sistema fuente, incluso si su disponibilidad se retrasa.

## Ejecución local

```powershell
poetry install
$env:PREFECT_API_URL="http://localhost:4200/api"
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
poetry run python -m Infrastructure.flow.inferencia
poetry run python -m Infrastructure.flow.drift_features data/scored_batches/batch_drift_0.6_<timestamp>Z.csv
poetry run python -m Infrastructure.flow.drift_target data/scored_batches/batch_drift_0.6_<timestamp>Z.csv
poetry run pytest -v
```

Para comparar niveles, cambia `inference.drift_level` en `configs/drift.yaml` a `0.0`, `0.3` y `0.6`, y repite inferencia. En la validación local, PSI marcó respectivamente 0 %, 10 % y 25 % de variables con drift; con alerta configurada en 20 %, solo `0.6` alertó. La distancia de variación total de target observada fue 0.025, 0.240 y 0.465. Los módulos bajo `domain/` contienen la lógica testeable sin servidores. La API dispone de `create_app(fake_model)` para pruebas con `TestClient` y sin MLflow. La suite local queda en `18 passed`.
