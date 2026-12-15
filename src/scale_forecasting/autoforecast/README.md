# `autoforecast` (`src/scale_forecasting/autoforecast/`)

This subpackage implements the Glass-Box Auto-Forecaster engine that profiles a time-series panel, compiles a transparent `RunConfig` blueprint, and runs bounded closed-loop `autofocus` passes. It stays decoupled from the cloud SDK via injected runner protocols so the exact same loop works offline in memory or over Google Cloud runtimes.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["assessment.py"]
    M1["autofocus_loop.py"]
    M2["blueprint.py"]
    M3["blueprint_schema.py"]
    M4["cli.py"]
    M5["local_executor.py"]
    M6["pass_diagnostics.py"]
    M7["session_models.py"]
    M0 --> M7
    M1 --> M4
    M2 --> M1
    M2 --> M4
    M3 --> M2
    M3 --> M7
    M5 --> M1
    M6 --> M1
    M6 --> M5
    M7 --> M1
    M4 --> INIT
```

## Modules in This Subpackage

Each module below handles one stage of blueprint compilation, local execution, Out-of-Fold (OOF) diagnostics, or closed-loop Directed Acyclic Graph (DAG) branching:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade re-exporting the Glass-Box Auto-Forecaster blueprint compiler, local runner, and session helpers. |
| [`assessment.py`](./assessment.py) | Builds the 7-question practitioner trust assessment, 4-anchor baseline value ladder, and model comparison frames. |
| [`autofocus_loop.py`](./autofocus_loop.py) | Runs the bounded closed-loop `autofocus` controller (linear and multi-branch DAG) with zero SDK coupling. |
| [`blueprint.py`](./blueprint.py) | Compiles a profiled panel into a validated, transparent `RunConfig` blueprint across four exposure tiers. |
| [`blueprint_schema.py`](./blueprint_schema.py) | Defines `ConfigBlueprint` dataclasses and exposure-tier / metric normalization constants. |
| [`cli.py`](./cli.py) | Command-line entrypoint powering `python -m scale_forecasting.auto`. |
| [`local_executor.py`](./local_executor.py) | Executes Glass-Box Auto-Forecaster passes locally in memory without cloud dependencies. |
| [`pass_diagnostics.py`](./pass_diagnostics.py) | Extracts OOF econometric diagnostics and stopping signals between `autofocus` iterations. |
| [`session_models.py`](./session_models.py) | Defines `autofocus` pass records, loop preview objects, and mutable session state containers. |
