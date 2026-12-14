# `review` (`src/scale_forecasting/review/`)

Run monitoring, leaderboard evaluation, calibration, decomposition, and plotting subpackage.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["calibration.py"]
    M1["charts.py"]
    M2["decomposition.py"]
    M3["evaluation.py"]
    M4["frames.py"]
    M5["monitor.py"]
    M6["progress.py"]
    M7["records.py"]
    M0 --> M1
    M4 --> M1
    M6 --> M3
    M6 --> M5
    M7 --> M0
    M7 --> M1
    M7 --> M2
    M7 --> M3
    M7 --> M4
    M7 --> M5
    M7 --> M6
    M1 --> INIT
    M2 --> INIT
    M3 --> INIT
    M5 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Run monitoring, leaderboard evaluation, calibration, decomposition, and plotting subpackage. |
| [`calibration.py`](./calibration.py) | Interval coverage and point-forecast arm calibration reports. |
| [`charts.py`](./charts.py) | Matplotlib visualization suite for run progress, leaderboards, calibration, and forecasts. |
| [`decomposition.py`](./decomposition.py) | Trend, seasonality, and covariate forecast decomposition frame builder. |
| [`evaluation.py`](./evaluation.py) | Run review assembly, leaderboard ranking, cohort attachment, and ensemble lift. |
| [`frames.py`](./frames.py) | Tabular DataFrame builders for review leaderboards, forecasts, cohorts, and attributions. |
| [`monitor.py`](./monitor.py) | Live BigQuery progress monitoring with optional native runtime escalation. |
| [`progress.py`](./progress.py) | Pure progress assembly from registry headers, jobs, and cell counts (breaks SCC #6). |
| [`records.py`](./records.py) | Pure frozen review, progress, and calibration record dataclasses (Layer 3 leaf). |
