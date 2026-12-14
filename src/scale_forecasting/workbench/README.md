# `workbench` (`src/scale_forecasting/workbench/`)

Unified analytical, prescriptive, and reporting workbench mixins.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["diagnostics_mixin.py"]
    M1["optimization_mixin.py"]
    M2["playground_commercial.py"]
    M3["playground_similarity.py"]
    M4["prescriptive_mixin.py"]
    M5["reporting_mixin.py"]
    M3 --> M2
    M0 --> INIT
    M1 --> INIT
    M2 --> INIT
    M4 --> INIT
    M5 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Unified analytical, prescriptive, and reporting workbench mixins. |
| [`diagnostics_mixin.py`](./diagnostics_mixin.py) | FVA, horizon decay, bias, rollup, inventory policy, and scenario workbench methods. |
| [`optimization_mixin.py`](./optimization_mixin.py) | ACI, copula trajectories, tail risk, inventory/scenario optimization, and realized scoring. |
| [`playground_commercial.py`](./playground_commercial.py) | Commercial clearance, contract volume, assortment, prepack, and rebalancing Playground methods. |
| [`playground_similarity.py`](./playground_similarity.py) | Similarity, clustering, analog search, and substitute workbench methods for Playground. |
| [`prescriptive_mixin.py`](./prescriptive_mixin.py) | Temporal reconciliation, goal-seek, monotonicity, promo elasticity, and cold-start methods. |
| [`reporting_mixin.py`](./reporting_mixin.py) | Anomalies, change-points, exceptions, HTML report export, S&OP, and BQ Agent chat methods. |
