# `ensemble_runner` (`src/scale_forecasting/ensemble_runner/`)

BigQuery-backed ensemble execution, microbatch drain, and cross-run ensembling — thin facade.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["batch.py"]
    M1["cross_run.py"]
    M2["queries.py"]
    M0 --> M1
    M2 --> M0
    M2 --> M1
    M1 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | BigQuery-backed ensemble execution, microbatch drain, and cross-run ensembling — thin facade. |
| [`batch.py`](./batch.py) | Core per-batch ensemble calculation, stacking, scoring, calibration, and write loop. |
| [`cross_run.py`](./cross_run.py) | Cross-run config merging, synthetic run creation, and CLI entrypoint. |
| [`queries.py`](./queries.py) | BigQuery OOF/prediction read SQL, ready-series query, and cross-run copy SQL. |
