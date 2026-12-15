# `copula` (`src/scale_forecasting/copula/`)

This subpackage generates coherent multi-series and multi-horizon forecast trajectories using Gaussian, Student-$t$, and Iman–Conover copulas. By preserving cross-series correlation and tail dependence beyond independent marginal quantiles, it enables accurate portfolio risk scoring and probabilistic verification.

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

Each module below handles one stage of correlation estimation, copula sampling, trajectory synthesis, or proper scoring:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting copula trajectory samplers, proper scoring rules, tail-risk summaries, and plots. |
| [`contracts.py`](./contracts.py) | Shared copula configuration constants and the immutable `CopulaRiskSummary` dataclass. |
| [`correlation.py`](./correlation.py) | Computes Probability Integral Transform (PIT) residuals, nearest Positive Semi-Definite (PSD) correlation matrices, copula selection, and similarity shrinkage. |
| [`sampling.py`](./sampling.py) | Draws dependent uniform samples (Gaussian, Student-$t$, Iman–Conover) and inverts them through marginal quantiles. |
| [`scoring_and_risk.py`](./scoring_and_risk.py) | Evaluates Continuous Ranked Probability Score (CRPS), Energy, and Variogram scores, Value at Risk (VaR) / Conditional Value at Risk (CVaR), and trajectory plots. |
| [`trajectories.py`](./trajectories.py) | Assembles joint multi-series, cross-horizon coherent sample trajectories for downstream optimization. |
