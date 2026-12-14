# `sdk` (`src/scale_forecasting/sdk/`)

Python SDK for scale-forecasting: ``Forecaster``, ``Registry``, and structured result types.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["contracts.py"]
    M1["forecaster_auto.py"]
    M2["forecaster_lifecycle.py"]
    M3["forecaster_results.py"]
    M4["frames.py"]
    M5["registry_client.py"]
    M0 --> M1
    M0 --> M2
    M0 --> M4
    M4 --> M2
    M4 --> M3
    M5 --> M0
    M5 --> M3
    M1 --> INIT
    M2 --> INIT
    M3 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Python SDK for scale-forecasting: ``Forecaster``, ``Registry``, and structured result types. |
| [`contracts.py`](./contracts.py) | SDK result dataclasses (DryRunResult, RunResult, ModelResult, JobTrace) and descriptors. |
| [`forecaster_auto.py`](./forecaster_auto.py) | Forecaster initialization, config loaders, Auto-Forecaster, Autofocus, and Evolve methods. |
| [`forecaster_lifecycle.py`](./forecaster_lifecycle.py) | Forecaster dry-run, run, wait, cancel, settle, retry, trace, explain, and live-run methods. |
| [`forecaster_results.py`](./forecaster_results.py) | Forecaster leaderboard, OOF, predictions, plotting, calibration, attributions, and ensemble reads. |
| [`frames.py`](./frames.py) | SDK explain, variant matrix, best-params, and job-trace frame builders. |
| [`registry_client.py`](./registry_client.py) | BigQuery Registry query, inspection, and operations client. |
