# `backtest` (`src/scale_forecasting/backtest/`)

Rolling-origin walk-forward backtest subpackage (pure, zero GCP imports).

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["geometry.py"]
    M1["runner.py"]
    M0 --> M1
    M1 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Rolling-origin walk-forward backtest subpackage (pure, zero GCP imports). |
| [`geometry.py`](./geometry.py) | Pure backtest fold geometry, validation contracts, and fit tallies. |
| [`runner.py`](./runner.py) | Walk-forward backtest execution engine (expanding, sliding, frozen, stale). |
