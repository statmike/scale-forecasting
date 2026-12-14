# `ensembler` (`src/scale_forecasting/ensembler/`)

Pure ensemble model selection, weighted/learned stacking, OOF blending, and calibration.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Pure ensemble model selection, weighted/learned stacking, OOF blending, and calibration. |
| [`blend.py`](./blend.py) | OOF and future-forecast blending across calculated and learned ensemble strategies. |
| [`calibration.py`](./calibration.py) | Ensemble OOF empirical bounds and post-blend prediction calibration & rounding. |
| [`selection.py`](./selection.py) | Model simplicity ranking, variant pruning, inverse-error weights, and similarity smoothing. |
| [`stacking.py`](./stacking.py) | OOF pivoting, NNLS / Ridge / XGBoost meta-learners, and calculated forecast combination. |
