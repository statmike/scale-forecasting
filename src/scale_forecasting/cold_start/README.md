# `cold_start` (`src/scale_forecasting/cold_start/`)

Cold-start NPI diffusion (Bass, Weibull, Arps), supersession, and k-NN donor transfer.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Cold-start NPI diffusion (Bass, Weibull, Arps), supersession, and k-NN donor transfer. |
| [`contracts.py`](./contracts.py) | DonorProfile, ColdStartDonorPool, and ColdStartForecastResult dataclasses. |
| [`donor_pool.py`](./donor_pool.py) | Hierarchical donor matching, launch similarity, archetype projection, and LODO-CV pool builder. |
| [`parametric_curves.py`](./parametric_curves.py) | Bass diffusion, Weibull lifecycle, Arps decline, and seasonal index curves. |
| [`supersession.py`](./supersession.py) | Predecessor-to-successor SKU supersession stitching. |
| [`transfer.py`](./transfer.py) | Cold-start shrinkage transfer forecasting, dataframe report, and diagnostic plots. |
