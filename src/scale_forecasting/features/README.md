# `features` (`src/scale_forecasting/features/`)

Feature engineering, target hygiene, demand-regime routing, and model variants.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["demand_regime.py"]
    M1["feature_engineering.py"]
    M2["model_variants.py"]
    M3["similarity_features.py"]
    M4["target_hygiene.py"]
    M4 --> M0
    M4 --> M1
    M0 --> INIT
    M1 --> INIT
    M2 --> INIT
    M3 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Feature engineering, target hygiene, demand-regime routing, and model variants. |
| [`demand_regime.py`](./demand_regime.py) | Syntetos-Boylan-Croston (SBC) demand regime classification and model routing. |
| [`feature_engineering.py`](./feature_engineering.py) | Declarative feature engineering (holidays, Fourier, trading days, lags, future design). |
| [`model_variants.py`](./model_variants.py) | Model variant tag parsing, capability narrowing, and ablation expansion (Layer 2). |
| [`similarity_features.py`](./similarity_features.py) | Causal similarity cluster feature augmentation for forecasting panels. |
| [`target_hygiene.py`](./target_hygiene.py) | Series grid regularization, outlier cleaning, and stockout censoring imputation. |
