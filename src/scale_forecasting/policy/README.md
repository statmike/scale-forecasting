# `policy` (`src/scale_forecasting/policy/`)

Auto-Forecaster policy engine: constants, schema inference, profiling, tier & autofocus rules.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Auto-Forecaster policy engine: constants, schema inference, profiling, tier & autofocus rules. |
| [`autofocus_dag.py`](./autofocus_dag.py) | Multi-branch Tournament DAG branching, synthesis join, and continue confidence. |
| [`autofocus_rules.py`](./autofocus_rules.py) | Closed-loop Autofocus single-pass diagnostic mutation rules. |
| [`constants.py`](./constants.py) | Scale regime definitions, exposure tiers, and reconciliation method defaults (Layer-1 leaf). |
| [`panel_profiler.py`](./panel_profiler.py) | Single-pass panel profiling and PanelAutoProfile value object (Layer-1). |
| [`schema_inference.py`](./schema_inference.py) | Panel schema inference (ts_id, date, target, frequency) for DataFrames and BigQuery. |
| [`thresholds.py`](./thresholds.py) | Evolved Auto-Forecaster policy thresholds and canonical defaults (Layer-0 leaf). |
| [`tier_selection.py`](./tier_selection.py) | Pass 1 model portfolio, baseline anchor, lag, and feature compilation policy. |
