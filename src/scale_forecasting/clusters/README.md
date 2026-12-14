# `clusters` (`src/scale_forecasting/clusters/`)

Managed cluster lifecycle subpackage (Ray, Dataproc, shared cluster brackets).

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["ray_spec.py"]
    M0 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Managed cluster lifecycle subpackage (Ray, Dataproc, shared cluster brackets). |
| [`ray_spec.py`](./ray_spec.py) | Pure Vertex AI Ray cluster labels, naming, and value objects (Layer-1 leaf). |
