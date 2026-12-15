# `policy` (`src/scale_forecasting/policy/`)

This subpackage houses the pure decision-making rules behind the Glass-Box Auto-Forecaster. Given a profiled panel, it infers schemas, maps series counts to scale regimes, compiles exposure-tier model portfolios, and proposes multi-branch `autofocus` Directed Acyclic Graph (DAG) refinements.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["autofocus_dag.py"]
    M1["autofocus_rules.py"]
    M2["constants.py"]
    M3["panel_profiler.py"]
    M4["schema_inference.py"]
    M5["thresholds.py"]
    M6["tier_selection.py"]
    M1 --> M0
    M2 --> M1
    M2 --> M3
    M2 --> M6
    M3 --> M0
    M3 --> M1
    M3 --> M6
    M4 --> M3
    M5 --> M0
    M5 --> M1
    M5 --> M6
    M6 --> M1
    M0 --> INIT
```

## Modules in This Subpackage

Each module below owns one layer of panel profiling, threshold calibration, tier compilation, or closed-loop branching:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting panel profiling, exposure-tier routing, and `autofocus` decision policies. |
| [`autofocus_dag.py`](./autofocus_dag.py) | Proposes multi-branch tournament DAG refinements, synthesis joins, and early-stopping confidence scores. |
| [`autofocus_rules.py`](./autofocus_rules.py) | Evaluates single-pass diagnostic mutations for closed-loop `autofocus` iterations. |
| [`constants.py`](./constants.py) | Layer-1 leaf defining 5 scale regimes (`micro` to `hyperscale`), 4 exposure tiers, and reconciliation defaults. |
| [`panel_profiler.py`](./panel_profiler.py) | Runs single-pass statistical panel profiling into the immutable `PanelAutoProfile` value object. |
| [`schema_inference.py`](./schema_inference.py) | Infers `ts_id`, timestamp, target column, and frequency automatically for DataFrames and BigQuery tables. |
| [`thresholds.py`](./thresholds.py) | Layer-0 leaf storing calibrated Auto-Forecaster policy thresholds and canonical defaults. |
| [`tier_selection.py`](./tier_selection.py) | Compiles Pass-1 model portfolios, 4-anchor baseline ladders, lag sets, and feature flags per tier. |
