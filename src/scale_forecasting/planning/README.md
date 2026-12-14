# `planning` (`src/scale_forecasting/planning/`)

Offline run planning, feasibility analysis, and artifact staging — thin facade.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["command_assembly.py"]
    M1["feasibility.py"]
    M2["plan_types.py"]
    M3["stage_orchestrator.py"]
    M0 --> M1
    M0 --> M3
    M1 --> M3
    M2 --> M0
    M2 --> M1
    M2 --> M3
    M3 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Offline run planning, feasibility analysis, and artifact staging — thin facade. |
| [`command_assembly.py`](./command_assembly.py) | Per-runtime command assembly, plan emission, and profile source locking. |
| [`feasibility.py`](./feasibility.py) | BigQuery dry-run source byte estimation, series lengths, and short-series feasibility. |
| [`plan_types.py`](./plan_types.py) | Idempotency, LaunchPlan, infra resolution, and template URI builders. |
| [`stage_orchestrator.py`](./stage_orchestrator.py) | Artifact staging, reproducibility manifest rendering, and Settings resolution. |
