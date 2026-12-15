# `sdk` (`src/scale_forecasting/sdk/`)

This subpackage implements the primary Python SDK classes — `Forecaster` and `Registry` — along with structured result types (`DryRunResult`, `RunResult`, `ModelResult`, `JobTrace`). It wraps planning, live cloud monitoring, BigQuery registry reads, Auto-Forecaster loops, and day-2 maintenance behind a clean DataFrame-first API.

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

These seven modules divide `Forecaster` into lifecycle, auto-modeling, and result-reading mixins alongside `Registry`:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `Forecaster`, `Registry`, and typed SDK result dataclasses. |
| [`contracts.py`](./contracts.py) | Defines `DryRunResult`, `RunResult`, `ModelResult`, `JobTrace`, and shared SDK descriptors. |
| [`forecaster_auto.py`](./forecaster_auto.py) | Implements `Forecaster` config loaders (`from_file`, `from_run_id`), `build_config()`, `auto()`, and `evolve()`. |
| [`forecaster_lifecycle.py`](./forecaster_lifecycle.py) | Implements `dry_run()`, `explain()`, `run()`, `run_live()`, `wait()`, `probe()`, `cancel()`, `settle()`, and `retry()`. |
| [`forecaster_results.py`](./forecaster_results.py) | Reads leaderboards, Out-of-Fold (OOF) scores, predictions, calibration, feature attributions, and ensemble weights. |
| [`frames.py`](./frames.py) | Builds tidy DataFrames for execution plans, variant matrices, tuned hyperparameters, and job traces. |
| [`registry_client.py`](./registry_client.py) | Implements `Registry` for dataset health audits (`doctor`), run listing, maintenance verbs, and conversational Q&A. |
