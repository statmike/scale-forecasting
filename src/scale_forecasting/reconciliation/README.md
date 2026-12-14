# `reconciliation` (`src/scale_forecasting/reconciliation/`)

Hierarchical spatial, temporal (THieF), and cross-temporal reconciliation subpackage.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["coherent_paths.py"]
    M1["cross_temporal.py"]
    M2["dispatch.py"]
    M3["hierarchy.py"]
    M4["shrinkage.py"]
    M5["spatial.py"]
    M6["temporal.py"]
    M7["temporal_hierarchy.py"]
    M1 --> M0
    M1 --> M2
    M3 --> M0
    M3 --> M1
    M3 --> M2
    M3 --> M5
    M4 --> M0
    M4 --> M5
    M4 --> M6
    M5 --> M1
    M5 --> M2
    M6 --> M0
    M6 --> M1
    M6 --> M2
    M7 --> M6
    M0 --> INIT
    M2 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Hierarchical spatial, temporal (THieF), and cross-temporal reconciliation subpackage. |
| [`coherent_paths.py`](./coherent_paths.py) | Jointly coherent Monte Carlo path sampling across spatial and temporal hierarchies. |
| [`cross_temporal.py`](./cross_temporal.py) | Cross-temporal reconciliation uniting spatial MinT with temporal THieF hierarchies. |
| [`dispatch.py`](./dispatch.py) | Top-level reconciliation routers: ``reconcile_forecasts``, ``reconcile_oof``, ``reconcile_cells``. |
| [`hierarchy.py`](./hierarchy.py) | Spatial hierarchy specification, summing matrix construction, and node completeness. |
| [`shrinkage.py`](./shrinkage.py) | Schafer-Strimmer covariance shrinkage, scale-invariant SPD regularization, and residual matrices. |
| [`spatial.py`](./spatial.py) | Spatial hierarchical reconciliation (Bottom-Up, Top-Down, Middle-Out, OLS, WLS, MinT). |
| [`temporal.py`](./temporal.py) | Temporal hierarchical reconciliation (THieF) matrix & series projection. |
| [`temporal_hierarchy.py`](./temporal_hierarchy.py) | Temporal hierarchy specifications, summing matrices, aggregation, and coherence checks. |
