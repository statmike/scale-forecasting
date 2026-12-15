# `review` (`src/scale_forecasting/review/`)

This subpackage handles live run monitoring, post-run leaderboard evaluation, prediction-interval calibration reports, structural forecast decomposition, and matplotlib visualization. It powers both `review_run()` and the plotting methods on `Forecaster`.

```mermaid
flowchart TD
    REC["1. records.py<br/>Frozen review & progress records"]

    PROG["2. progress.py<br/>Pure progress assembly"]
    FRM["2. frames.py · calibration.py<br/>DataFrames & coverage reports"]
    DEC["2. decomposition.py<br/>Trend, seasonal & exog split"]

    EVAL["3. evaluation.py<br/>Leaderboard & ensemble lift"]
    MON["3. monitor.py<br/>Live BigQuery progress"]
    CHT["3. charts.py<br/>Matplotlib visualization suite"]

    INIT["4. __init__.py (Public Facade)"]

    REC --> PROG & FRM & DEC
    PROG --> EVAL & MON
    FRM --> CHT
    EVAL & MON & DEC & CHT --> INIT
```

## Modules in This Subpackage

These nine modules separate pure record dataclasses and DataFrame builders from live monitoring and matplotlib charts:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `monitor_run`, `review_run`, calibration reports, decomposition frames, and chart helpers. |
| [`calibration.py`](./calibration.py) | Computes empirical prediction-interval coverage and point-forecast arm (`mean` vs. `median`) calibration reports. |
| [`charts.py`](./charts.py) | Matplotlib plotting suite for live progress, leaderboards, metric distributions, calibration, attributions, and forecasts. |
| [`decomposition.py`](./decomposition.py) | Builds 4-panel forecast decomposition frames separating trend, level shifts, seasonality, and exogenous drivers. |
| [`evaluation.py`](./evaluation.py) | Assembles post-run `RunReview` summaries, leaderboard rankings, cohort health, and ensemble lift metrics. |
| [`frames.py`](./frames.py) | Constructs tidy pandas DataFrames for leaderboards, forecasts, backtest cohorts, and two-tier feature attributions. |
| [`monitor.py`](./monitor.py) | Polls live BigQuery run progress with optional escalation to native runtime probes. |
| [`progress.py`](./progress.py) | Pure progress-snapshot assembly from registry headers, family job rows, and cell completion counts. |
| [`records.py`](./records.py) | Pure frozen dataclasses (`RunReview`, `RunProgress`, `CalibrationReport`) shared across review modules. |
