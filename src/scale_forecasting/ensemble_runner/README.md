# `ensemble_runner` (`src/scale_forecasting/ensemble_runner/`)

This subpackage executes BigQuery-backed ensembling over base-model predictions already stored in the registry. It supports full barrier blends, incremental microbatch draining as model families finish, post-run re-ensembling, and cross-run ensembling across separate `run_id`s.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["batch.py"]
    M1["cross_run.py"]
    M2["queries.py"]
    M0 --> M1
    M2 --> M0
    M2 --> M1
    M1 --> INIT
```

## Modules in This Subpackage

These four modules separate BigQuery Out-of-Fold (OOF) SQL queries from per-batch stacking and cross-run merging:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exposing barrier/microbatch ensemble execution, re-ensembling, and cross-run blending. |
| [`batch.py`](./batch.py) | Runs per-batch ensemble calculation, learned stacking, 21-metric scoring, interval calibration, and registry writes. |
| [`cross_run.py`](./cross_run.py) | Merges configurations across runs, creates synthetic ensemble `run_id` headers, and serves the CLI entrypoint. |
| [`queries.py`](./queries.py) | Renders BigQuery SQL for reading OOF and future predictions, polling ready series, and copying cross-run cells. |
