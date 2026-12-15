# `cold_start` (`src/scale_forecasting/cold_start/`)

This subpackage forecasts New Product Introduction (NPI) and short-history series when historical observations are sparse or missing. It pairs parametric diffusion curves (Bass, Weibull, Arps) and predecessor Stock Keeping Unit (SKU) supersession with $k$-Nearest Neighbors ($k$-NN) analog donor transfer.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["contracts.py"]
    M1["donor_pool.py"]
    M2["parametric_curves.py"]
    M3["supersession.py"]
    M4["transfer.py"]
    M0 --> M1
    M0 --> M2
    M0 --> M4
    M1 --> M4
    M2 --> M1
    M2 --> M4
    M3 --> M1
    M3 --> M4
    M4 --> INIT
```

## Modules in This Subpackage

Each module below handles one part of cold-start donor matching, lifecycle curve fitting, or transfer forecasting:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting cold-start donor pool builders, diffusion curves, supersession, and transfer forecasts. |
| [`contracts.py`](./contracts.py) | Defines immutable `DonorProfile`, `ColdStartDonorPool`, and `ColdStartForecastResult` dataclasses. |
| [`donor_pool.py`](./donor_pool.py) | Builds hierarchical and similarity-based donor pools with Leave-One-Donor-Out Cross-Validation (LODO-CV). |
| [`parametric_curves.py`](./parametric_curves.py) | Fits Bass diffusion, Weibull lifecycle, Arps decline, and normalized seasonal index curves. |
| [`supersession.py`](./supersession.py) | Stitches predecessor-to-successor SKU history across multi-generation product transitions. |
| [`transfer.py`](./transfer.py) | Computes Empirical-Bayes shrinkage transfer forecasts, tidy summary DataFrames, and diagnostic plots. |
