# `playground` (`src/scale_forecasting/playground/`)

This subpackage provides a zero-cloud offline sandbox (`python -m scale_forecasting.playground`) for rapid prototyping across all **37 models**, **21 metrics**, and Forecaster Workbench solvers. Practitioners can run single models (`run_model`) or multi-model bake-offs (`bakeoff`) in memory on synthetic or local DataFrames before scaling to Google Cloud.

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

These seven modules separate catalog lookup and single-model runs from multi-model bake-offs and prescriptive methods:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `sample_data`, `model_catalog`, `metric_catalog`, `run_model`, and `bakeoff`. |
| [`__main__.py`](./__main__.py) | Package launcher forwarding `python -m scale_forecasting.playground` to `cli.py`. |
| [`bakeoff.py`](./bakeoff.py) | Implements the offline multi-model `BakeOff` runner, `run_model`, and leaderboard summary helpers. |
| [`bakeoff_prescriptive.py`](./bakeoff_prescriptive.py) | Binds prescriptive optimization, copula simulation, cold-start transfer, and HTML report export onto `BakeOff`. |
| [`catalog.py`](./catalog.py) | Builds offline model/metric catalog DataFrames, quick `RunConfig` helpers, and synthetic sample panels. |
| [`cli.py`](./cli.py) | Command-line parser for `python -m scale_forecasting.playground`. |
| [`single_run.py`](./single_run.py) | Defines `PlaygroundRun`, the single-model offline experiment result mixed with workbench analytics. |
