# `planning` (`src/scale_forecasting/planning/`)

This subpackage builds offline execution plans, checks source-panel feasibility, and stages configuration artifacts to Cloud Storage (GCS) before any compute job launches. Keeping planning separated from submission lets `--dry-run` and `--feasibility` inspect exact commands and data volumes without spending compute budget.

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

These five files separate immutable plan structures and CLI command rendering from BigQuery feasibility checks and staging:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `LaunchPlan`, feasibility checks, staging helpers, and command builders. |
| [`command_assembly.py`](./command_assembly.py) | Assembles per-runtime launch commands, emits human-readable execution plans, and locks profile sources. |
| [`feasibility.py`](./feasibility.py) | Estimates BigQuery dry-run source bytes, checks series lengths, and evaluates short-series backtest feasibility. |
| [`plan_types.py`](./plan_types.py) | Defines `LaunchPlan` dataclasses, idempotency checks, infrastructure resolution, and template URI builders. |
| [`stage_orchestrator.py`](./stage_orchestrator.py) | Stages configs to GCS, renders reproducibility manifests, and resolves deployment `Settings`. |
