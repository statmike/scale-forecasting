# `quota` (`src/scale_forecasting/quota/`)

This subpackage inspects live regional Google Cloud CPU and GPU quotas before a run launches and advises safe worker or executor clamps. Checking quota headroom up front avoids launching Directed Acyclic Graph (DAG) nodes that would stall waiting on unavailable regional capacity.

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

These five files separate live Service Usage API readers from pure demand calculations, clamping advice, and operator reports:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting quota readers, demand calculators, clamping advisors, and preflight reports. |
| [`demands.py`](./demands.py) | Translates planned runtime shapes into concrete CPU and GPU quota demands and safe executor clamps. |
| [`metrics.py`](./metrics.py) | Defines Google Cloud quota metric descriptors, Service Usage `v1beta1` readers, and status constants. |
| [`reconcile.py`](./reconcile.py) | Pure quota reconciliation, clamping advisor, and regional network-attachment filters. |
| [`report.py`](./report.py) | Builds the high-level operator quota preflight report spanning every planned DAG node (`--quota`). |
