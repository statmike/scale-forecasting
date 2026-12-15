# `reconciliation` (`src/scale_forecasting/reconciliation/`)

This subpackage enforces additive coherence across spatial business hierarchies, Temporal Hierarchies (THieF), and simultaneous cross-temporal structures. Using pure offline linear algebra with zero cloud dependencies, it supports all 9 built-in reconciliation methods plus jointly coherent Monte Carlo path sampling.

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

Each module below handles one part of summing-matrix construction, covariance shrinkage, projection, or coherent path sampling:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting spatial, temporal, cross-temporal reconciliation, and coherent path samplers. |
| [`coherent_paths.py`](./coherent_paths.py) | Draws jointly coherent Monte Carlo sample trajectories across spatial and temporal trees. |
| [`cross_temporal.py`](./cross_temporal.py) | Implements simultaneous cross-temporal reconciliation uniting spatial Minimum Trace (MinT) with temporal THieF hierarchies. |
| [`dispatch.py`](./dispatch.py) | Top-level routers (`reconcile_forecasts`, `reconcile_oof`, `reconcile_cells`) dispatching chosen reconciliation methods. |
| [`hierarchy.py`](./hierarchy.py) | Builds spatial hierarchy specifications, summing matrices ($S$), and checks node completeness. |
| [`shrinkage.py`](./shrinkage.py) | Computes Schäfer–Strimmer covariance shrinkage, Symmetric Positive Definite (SPD) regularization, and residual matrices. |
| [`spatial.py`](./spatial.py) | Implements spatial methods: `bottom_up`, `top_down`, `middle_out`, Ordinary Least Squares (`ols`), Weighted Least Squares (`wls_struct`, `wls_var`), and `mint_shrink`/`mint_nonneg`. |
| [`temporal.py`](./temporal.py) | Projects multi-frequency forecasts using THieF temporal reconciliation matrices. |
| [`temporal_hierarchy.py`](./temporal_hierarchy.py) | Constructs temporal aggregation hierarchies, summing matrices, and coherence verification checks. |
