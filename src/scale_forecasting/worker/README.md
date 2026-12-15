# `worker` (`src/scale_forecasting/worker/`)

This subpackage implements the single per-series (`run_cell`) and cross-series panel (`run_panel_model`) execution contract shared identically across local Python, Dataproc Spark, Ray, Vertex AI `CustomJob`, Compute Engine (GCE), and Google Kubernetes Engine (GKE). Keeping feature construction, backtesting, calibration, and error capture inside one pure unit guarantees numerical parity across every runtime.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["cell_context.py"]
    M1["cell_runner.py"]
    M2["cell_types.py"]
    M3["panel_runner.py"]
    M0 --> M1
    M0 --> M3
    M2 --> M1
    M2 --> M3
    M1 --> INIT
    M3 --> INIT
```

## Modules in This Subpackage

These five files separate immutable result types and runtime context telemetry from single-series and panel execution:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `run_cell`, `run_panel_model`, `CellResult`, and error classification helpers. |
| [`cell_context.py`](./cell_context.py) | Builds per-cell runtime context, validates GPU device assignment, and collects strict JSON telemetry. |
| [`cell_runner.py`](./cell_runner.py) | Single-series execution unit (`run_cell`) running feature prep, backtest, Hyperparameter Optimization (HPO), calibration, and prediction. |
| [`cell_types.py`](./cell_types.py) | Defines `CellResult`, structured error classification (`CONFIG_REPAIRABLE`, `MODEL_ERROR`), and metric rollups. |
| [`panel_runner.py`](./panel_runner.py) | Cross-series panel runner (`run_panel_model`) supporting `global`, `hybrid`, and `@similarity_global` training modes. |
