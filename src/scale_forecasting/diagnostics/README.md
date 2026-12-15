# `diagnostics` (`src/scale_forecasting/diagnostics/`)

This subpackage provides pure-offline econometric and operational forecast diagnostics over tidy pandas DataFrames. It turns raw Out-of-Fold (OOF) errors and forecast outputs into Forecast Value Added (FVA) waterfalls, significance tests, anomaly alerts, drift checks, and inventory replenishment policies.

```mermaid
flowchart TD
    PREP["1. oof_prep.py<br/>OOF normalization & AR(1) rho"]

    ACC["2. Accuracy & Value<br/>hypothesis_tests.py · fva.py<br/>horizon_decay.py · temporal_rollup.py"]
    REG["2. Anomalies & Regimes<br/>anomalies.py · change_points.py<br/>bias.py · monitoring.py"]
    INV["2. Operations & Stock<br/>inventory_policy.py"]

    INIT["3. __init__.py (Public Facade)"]

    PREP --> ACC & REG & INV
    ACC & REG & INV --> INIT
```

## Modules in This Subpackage

Each module below computes one diagnostic slice over standardized OOF or realized forecast frames:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exposing all econometric, monitoring, and inventory policy diagnostics. |
| [`anomalies.py`](./anomalies.py) | Detects OOF residual spikes and raw time-series anomalies. |
| [`bias.py`](./bias.py) | Audits directional forecast bias and Trigg cumulative tracking signals. |
| [`change_points.py`](./change_points.py) | Identifies structural breaks and mean/variance regime shifts. |
| [`fva.py`](./fva.py) | Computes Forecast Value Added (FVA) waterfalls against baselines and renders waterfall charts. |
| [`horizon_decay.py`](./horizon_decay.py) | Measures per-step lead-time accuracy degradation and plots decay curves. |
| [`hypothesis_tests.py`](./hypothesis_tests.py) | Runs modified Diebold–Mariano and paired Wilcoxon signed-rank significance tests. |
| [`inventory_policy.py`](./inventory_policy.py) | Translates forecast uncertainty into Reorder Point (ROP), safety stock, fill rate, and Newsvendor policies. |
| [`monitoring.py`](./monitoring.py) | Scores realized post-forecast accuracy, cross-run revision stability, and Top-$N$ exception queues. |
| [`oof_prep.py`](./oof_prep.py) | Normalizes OOF frames, resolves baselines, evaluates losses, and estimates within-fold Autoregressive Order 1 (AR(1)) $\rho$. |
| [`temporal_rollup.py`](./temporal_rollup.py) | Computes autocorrelation-aware calendar and lead-time temporal error rollups. |
