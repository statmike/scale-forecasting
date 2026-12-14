# `elasticity` (`src/scale_forecasting/elasticity/`)

Double-ML promotional & price elasticity decomposition, halo/cannibalization, and pull-forward.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["dgp.py"]
    M1["dml.py"]
    M2["nuisance.py"]
    M3["summary_plots.py"]
    M2 --> M0
    M2 --> M1
    M0 --> INIT
    M1 --> INIT
    M3 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Double-ML promotional & price elasticity decomposition, halo/cannibalization, and pull-forward. |
| [`dgp.py`](./dgp.py) | Synthetic confounded promotional DGP generator for elasticity validation. |
| [`dml.py`](./dml.py) | Double-ML promo/price elasticity, halo, cannibalization, and pull-forward decomposition. |
| [`nuisance.py`](./nuisance.py) | Treatment detection, seasonal/holiday nuisance matrices, cross-fitting, and adstock. |
| [`summary_plots.py`](./summary_plots.py) | Elasticity executive summary table and waterfall/decomposition plotting. |
