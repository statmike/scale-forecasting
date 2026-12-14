# `benchmark_bank` (`src/scale_forecasting/benchmark_bank/`)

Synthetic DGP and real-world public time-series benchmark bank.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Synthetic DGP and real-world public time-series benchmark bank. |
| [`cli.py`](./cli.py) | CLI entrypoint for the synthetic DGP benchmark bank. |
| [`public_catalog.py`](./public_catalog.py) | Catalog of 9 real-world public time-series benchmark specifications. |
| [`public_fetchers.py`](./public_fetchers.py) | On-demand public benchmark downloaders and parsers with atomic caching. |
| [`schema.py`](./schema.py) | Benchmark dataset and specification value objects (Layer-1 leaf). |
| [`synthetic_catalog.py`](./synthetic_catalog.py) | Catalog of 20 canonical synthetic DGP benchmarks with known mathematical ground truth. |
| [`synthetic_generators.py`](./synthetic_generators.py) | Deterministic synthetic DGP benchmark panel generators. |
