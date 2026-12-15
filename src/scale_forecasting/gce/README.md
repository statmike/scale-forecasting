# `gce` (`src/scale_forecasting/gce/`)

This subpackage submits forecasting jobs directly to ephemeral Compute Engine (GCE) Single-VMs (`runtime="gce"`). It pairs Container-Optimized OS (COS) boot metadata with zone failover and triple-redundant zero-orphan cleanup so VMs self-terminate reliably when work finishes or times out.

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

These five files separate pure VM planning and startup script rendering from Compute Engine REST submission and status polling:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exposing the GCE Single-VM planner, submitter, and cleanup helpers. |
| [`compute_api.py`](./compute_api.py) | GCE Compute REST API client handling instance creation, operation polling, and Cloud Storage status markers. |
| [`plan.py`](./plan.py) | Pure GCE instance plan builder mapping machine shapes, GPU accelerators, and deterministic status object paths. |
| [`startup_script.py`](./startup_script.py) | Renders hardened COS startup scripts (with `trap cleanup EXIT` self-delete) and GCE instance JSON payloads. |
| [`submit.py`](./submit.py) | Single-VM launcher managing multi-zone capacity failover, triple-redundant VM teardown, and the CLI entrypoint. |
