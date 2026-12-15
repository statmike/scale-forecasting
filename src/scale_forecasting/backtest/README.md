# `backtest` (`src/scale_forecasting/backtest/`)

This subpackage implements pure-offline rolling-origin walk-forward backtesting with zero Google Cloud imports. It computes exact fold cutoffs, enforces short-series policies, and scores models consistently across local sandboxes and distributed workers.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["geometry.py"]
    M1["runner.py"]
    M0 --> M1
    M1 --> INIT
```

## Modules in This Subpackage

These modules separate pure fold-cutoff geometry from the walk-forward evaluation loop:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exposing fold geometry builders, validation contracts, and the walk-forward backtest runner. |
| [`geometry.py`](./geometry.py) | Computes rolling-origin fold boundaries, embargo gaps, short-series handling, and fit tallies. |
| [`runner.py`](./runner.py) | Executes walk-forward backtesting across `expanding`, `sliding`, `expanding_frozen`, and `expanding_stale` schemes. |
