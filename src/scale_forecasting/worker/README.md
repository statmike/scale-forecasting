# `worker` (`src/scale_forecasting/worker/`)

Per-cell and panel execution subpackage shared identically across all runtimes.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Per-cell and panel execution subpackage shared identically across all runtimes. |
| [`cell_context.py`](./cell_context.py) | Per-cell runtime context, device validation, and strict JSON telemetry collectors. |
| [`cell_runner.py`](./cell_runner.py) | Single-cell execution unit (``run_cell``) shared across all compute engines. |
| [`cell_types.py`](./cell_types.py) | Cell execution result types, error classification, and metric rollups (Layer 3 leaf). |
| [`panel_runner.py`](./panel_runner.py) | Global, hybrid, and similarity-clustered panel execution (``run_panel``). |
