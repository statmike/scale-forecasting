# `features` (`src/scale_forecasting/features/`)

This subpackage builds deterministic exogenous design matrices, cleans raw target series, classifies demand regimes, and expands composable `@<tag>` model variants. All logic runs pure offline so local sandboxes and distributed workers construct identical feature matrices.

```mermaid
flowchart TD
    M4["target_hygiene.py"]

    subgraph Core["Regime & Matrix Builders"]
        direction TB
        M0["demand_regime.py"]
        M1["feature_engineering.py"]
        M0 ~~~ M1
    end

    subgraph Variants["Variants & Similarity"]
        direction TB
        M2["model_variants.py"]
        M3["similarity_features.py"]
        M2 ~~~ M3
    end

    M4 --> Core
    Core & Variants --> INIT["__init__.py (Public Facade)"]
```

## Modules in This Subpackage

These six modules separate series cleaning and regime classification from declarative feature generation and variant expansion:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting feature builders, target hygiene helpers, regime routers, and variant parsers. |
| [`demand_regime.py`](./demand_regime.py) | Syntetos–Boylan–Croston (SBC) demand-regime classification (smooth, erratic, intermittent, lumpy) and model routing. |
| [`feature_engineering.py`](./feature_engineering.py) | Builds declarative calendar, holiday, Fourier, trading-day, level-shift, and lagged exogenous design matrices. |
| [`model_variants.py`](./model_variants.py) | Parses composable `@<tag>` model variants, narrows covariate capabilities, and expands ablation grids. |
| [`similarity_features.py`](./similarity_features.py) | Computes causal similarity-cluster feature augmentations without leaking future target values. |
| [`target_hygiene.py`](./target_hygiene.py) | Regularizes time-series frequency grids, winsorizes outliers, and imputes censored stockout periods. |
