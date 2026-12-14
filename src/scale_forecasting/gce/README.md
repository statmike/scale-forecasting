# `gce` (`src/scale_forecasting/gce/`)

Compute Engine Single-VM submitter — thin facade over ``gce``.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["compute_api.py"]
    M1["plan.py"]
    M2["startup_script.py"]
    M3["submit.py"]
    M0 --> M3
    M1 --> M0
    M1 --> M2
    M1 --> M3
    M2 --> M3
    M3 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Compute Engine Single-VM submitter — thin facade over ``gce``. |
| [`compute_api.py`](./compute_api.py) | GCE Compute REST API client, operation wait, and GCS status marker polling. |
| [`plan.py`](./plan.py) | GCE instance plan, machine/accelerator mappings, and status object naming. |
| [`startup_script.py`](./startup_script.py) | COS startup script and GCE instance JSON spec rendering (P0-8 hardened). |
| [`submit.py`](./submit.py) | GCE single-VM launcher with zone failover, triple-redundant teardown, and CLI. |
