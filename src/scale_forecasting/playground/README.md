# `playground` (`src/scale_forecasting/playground/`)

Offline local playground for rapid forecasting, bake-offs, and prescriptive prototyping.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["__main__.py"]
    M1["bakeoff.py"]
    M2["bakeoff_prescriptive.py"]
    M3["catalog.py"]
    M4["cli.py"]
    M5["single_run.py"]
    M1 --> M4
    M2 --> M1
    M3 --> M1
    M3 --> M4
    M3 --> M5
    M4 --> M0
    M5 --> M1
    M0 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Offline local playground for rapid forecasting, bake-offs, and prescriptive prototyping. |
| [`__main__.py`](./__main__.py) | CLI runner for ``python -m scale_forecasting.playground``. |
| [`bakeoff.py`](./bakeoff.py) | Multi-model offline BakeOff runner, run_model, and summary helpers. |
| [`bakeoff_prescriptive.py`](./bakeoff_prescriptive.py) | Prescriptive optimization, copula, cold-start, and report export methods for BakeOff. |
| [`catalog.py`](./catalog.py) | Playground model/metric catalog, quick RunConfig builder, and sample panel resolver. |
| [`cli.py`](./cli.py) | CLI entrypoint for ``python -m scale_forecasting.playground``. |
| [`single_run.py`](./single_run.py) | PlaygroundRun single-model offline experiment result with workbench methods. |
