# `benchmark_bank` (`src/scale_forecasting/benchmark_bank/`)

This subpackage supplies deterministic synthetic Data-Generating Process (DGP) benchmarks and real-world public time-series datasets for reproducible model evaluation. Synthetic panels carry known ground-truth signals and oracle future actuals, while public fetchers cache open datasets atomically on disk.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["cli.py"]
    M1["public_catalog.py"]
    M2["public_fetchers.py"]
    M3["schema.py"]
    M4["synthetic_catalog.py"]
    M5["synthetic_generators.py"]
    M1 --> M2
    M3 --> M1
    M3 --> M2
    M3 --> M4
    M3 --> M5
    M4 --> M0
    M4 --> M5
    M5 --> M0
    M0 --> INIT
    M2 --> INIT
```

## Modules in This Subpackage

Each module below owns either benchmark value schemas, the 20 synthetic DGP suites, the 9 public open-data fetchers, or the CLI listing surface:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exposing `load_benchmark`, `list_benchmarks`, `fetch_public_benchmark`, and catalog views. |
| [`cli.py`](./cli.py) | CLI entrypoint for browsing and materializing synthetic DGP benchmarks (`python -m scale_forecasting.benchmarks`). |
| [`public_catalog.py`](./public_catalog.py) | Defines metadata for 9 real-world public time-series benchmarks (M5, Favorita, M4, Monash, ETT). |
| [`public_fetchers.py`](./public_fetchers.py) | Downloads, parses, and atomically caches public benchmark datasets on demand. |
| [`schema.py`](./schema.py) | Layer-1 leaf defining immutable benchmark dataset and specification value objects. |
| [`synthetic_catalog.py`](./synthetic_catalog.py) | Catalog of 20 canonical synthetic DGP benchmarks covering seasonality, hierarchies, covariates, intermittency, and white noise. |
| [`synthetic_generators.py`](./synthetic_generators.py) | Deterministic panel generators implementing each synthetic DGP with known signal and noise parameters. |
