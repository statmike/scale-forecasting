# `elasticity` (`src/scale_forecasting/elasticity/`)

This subpackage estimates causal promotional and price elasticities using Double Machine Learning (DML). By partialling out seasonal, calendar, and holiday confounders before regressing residual demand on treatment shocks, it separates true incremental lift from pull-forward dips, cannibalization, and complementary halo effects.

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

These five files separate nuisance modeling, causal DML estimation, synthetic validation data, and executive plotting:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting elasticity estimation, summary rollups, plots, and validation generators. |
| [`dgp.py`](./dgp.py) | Generates synthetic confounded promotional Data-Generating Process (DGP) panels with known causal elasticities. |
| [`dml.py`](./dml.py) | Runs cross-fitted DML estimation for baseline demand, incremental lift, pull-forward dip, halo, and cannibalization. |
| [`nuisance.py`](./nuisance.py) | Detects treatments, builds seasonal and holiday nuisance matrices, manages cross-fitting folds, and computes geometric ad-stock. |
| [`summary_plots.py`](./summary_plots.py) | Formats executive elasticity summary tables and plots decomposition waterfalls. |
