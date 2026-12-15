# `ensembler` (`src/scale_forecasting/ensembler/`)

This subpackage implements pure-offline mathematical forecast combination with zero cloud dependencies. It aligns Out-of-Fold (OOF) predictions across base models, fits calculated or learned stacking weights, and calibrates post-blend prediction intervals.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["blend.py"]
    M1["calibration.py"]
    M2["selection.py"]
    M3["stacking.py"]
    M0 --> M3
    M2 --> M0
    M2 --> M3
    M1 --> INIT
    M3 --> INIT
```

## Modules in This Subpackage

These five files separate model ranking and weight fitting from OOF/future blending and post-blend calibration:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting pure mathematical blending, stacking, selection, and calibration helpers. |
| [`blend.py`](./blend.py) | Combines OOF and horizon forecasts across calculated (`mean`, `median`, `inverse_error`) and learned strategies. |
| [`calibration.py`](./calibration.py) | Computes empirical OOF error bounds and applies post-blend interval calibration and rounding. |
| [`selection.py`](./selection.py) | Ranks model simplicity, prunes redundant variants, computes inverse-error weights, and applies similarity smoothing. |
| [`stacking.py`](./stacking.py) | Pivots OOF matrices and fits Non-Negative Least Squares (NNLS), Ridge, and XGBoost meta-learners. |
