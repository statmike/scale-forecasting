# `quota` (`src/scale_forecasting/quota/`)

Quota preflight metrics, reconciliation, per-runtime demands, and operator report.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["demands.py"]
    M1["metrics.py"]
    M2["reconcile.py"]
    M3["report.py"]
    M0 --> M3
    M1 --> M0
    M1 --> M2
    M1 --> M3
    M2 --> M0
    M2 --> M3
    M3 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Quota preflight metrics, reconciliation, per-runtime demands, and operator report. |
| [`demands.py`](./demands.py) | Per-runtime quota demand builders, preflight checks, and executor clamps (Layer 2). |
| [`metrics.py`](./metrics.py) | Quota metric definitions, Service Usage v1beta1 reader, and status constants (Layer 2). |
| [`reconcile.py`](./reconcile.py) | Pure quota reconciliation, clamping advisor, and attachment region filters (Layer 2). |
| [`report.py`](./report.py) | High-level operator quota preflight report across all planned DAG nodes (Layer 5). |
