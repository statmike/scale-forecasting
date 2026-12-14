# `diagnostics` (`src/scale_forecasting/diagnostics/`)

Econometric and operational forecast diagnostics — pure DataFrame analytics.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["anomalies.py"]
    M1["bias.py"]
    M2["change_points.py"]
    M3["fva.py"]
    M4["horizon_decay.py"]
    M5["hypothesis_tests.py"]
    M6["inventory_policy.py"]
    M7["monitoring.py"]
    M8["oof_prep.py"]
    M9["temporal_rollup.py"]
    M0 --> M2
    M1 --> M7
    M5 --> M3
    M8 --> M1
    M8 --> M3
    M8 --> M4
    M8 --> M6
    M8 --> M7
    M8 --> M9
    M2 --> INIT
    M3 --> INIT
    M4 --> INIT
    M6 --> INIT
    M7 --> INIT
    M9 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Econometric and operational forecast diagnostics — pure DataFrame analytics. |
| [`anomalies.py`](./anomalies.py) | Out-of-fold residual and raw time-series anomaly detection. |
| [`bias.py`](./bias.py) | Directional bias and cumulative tracking signal audit. |
| [`change_points.py`](./change_points.py) | Structural break and regime change-point detection. |
| [`fva.py`](./fva.py) | Forecast Value Added (FVA) waterfall computation and plotting. |
| [`horizon_decay.py`](./horizon_decay.py) | Lead-time per-step accuracy decay analytics and plotting. |
| [`hypothesis_tests.py`](./hypothesis_tests.py) | Statistical forecast-comparison tests (modified Diebold-Mariano and paired Wilcoxon). |
| [`inventory_policy.py`](./inventory_policy.py) | Operational replenishment policies (ROP, safety stock, fill rate, Newsvendor). |
| [`monitoring.py`](./monitoring.py) | Post-forecast realized accuracy, revision stability, and exception triage queue. |
| [`oof_prep.py`](./oof_prep.py) | Out-of-fold normalization, loss evaluation, baseline resolution, and within-fold AR(1) rho estimation. |
| [`temporal_rollup.py`](./temporal_rollup.py) | Autocorrelation-aware calendar and lead-time temporal rollup. |
