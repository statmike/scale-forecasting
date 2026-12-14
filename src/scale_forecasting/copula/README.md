# `copula` (`src/scale_forecasting/copula/`)

Joint Gaussian/Student-t/Iman-Conover copula trajectories, proper scoring, and tail risk.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["contracts.py"]
    M1["correlation.py"]
    M2["sampling.py"]
    M3["scoring_and_risk.py"]
    M4["trajectories.py"]
    M0 --> M1
    M0 --> M2
    M0 --> M3
    M0 --> M4
    M1 --> M2
    M1 --> M4
    M2 --> M4
    M4 --> M3
    M3 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Joint Gaussian/Student-t/Iman-Conover copula trajectories, proper scoring, and tail risk. |
| [`contracts.py`](./contracts.py) | Copula constants and CopulaRiskSummary dataclass. |
| [`correlation.py`](./correlation.py) | Nearest-PSD correlation projection, PIT residuals, copula selection, and similarity shrinkage. |
| [`sampling.py`](./sampling.py) | Copula uniform sampling (Gaussian, Student-t, Iman-Conover) and marginal quantile inversion. |
| [`scoring_and_risk.py`](./scoring_and_risk.py) | Proper scoring rules (CRPS, Energy, Variogram), VaR/CVaR tail risk, and trajectory plots. |
| [`trajectories.py`](./trajectories.py) | Joint multi-series coherent trajectory sampling. |
