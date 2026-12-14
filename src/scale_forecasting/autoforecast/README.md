# `autoforecast` (`src/scale_forecasting/autoforecast/`)

Glass-Box Auto-Forecaster engine (pure local & protocol-injected cloud runner).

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Glass-Box Auto-Forecaster engine (pure local & protocol-injected cloud runner). |
| [`assessment.py`](./assessment.py) | Practitioner 7-question trust assessment, baseline value ladder, and model comparison. |
| [`autofocus_loop.py`](./autofocus_loop.py) | Closed-loop Autofocus controller (DAG & linear) with zero SDK coupling. |
| [`blueprint.py`](./blueprint.py) | Glass-Box RunConfig compilation from profiled panels. |
| [`blueprint_schema.py`](./blueprint_schema.py) | ConfigBlueprint dataclass and tier/metric normalization constants. |
| [`cli.py`](./cli.py) | CLI entrypoint for ``python -m scale_forecasting.auto``. |
| [`local_executor.py`](./local_executor.py) | In-memory local panel execution engine for Glass-Box Auto-Forecaster passes. |
| [`pass_diagnostics.py`](./pass_diagnostics.py) | Out-of-fold econometric diagnostics extraction for closed-loop Autofocus. |
| [`session_models.py`](./session_models.py) | Autofocus pass records, loop preview, and mutable session state containers. |
