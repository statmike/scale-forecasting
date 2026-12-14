# `simplex` (`src/scale_forecasting/simplex/`)

Compositional and market-share simplex transforms (``clr``, ``ilr``) and panel closure.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["closure.py"]
    M1["panel.py"]
    M2["transforms.py"]
    M0 --> M1
    M2 --> M0
    M2 --> M1
    M1 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Compositional and market-share simplex transforms (``clr``, ``ilr``) and panel closure. |
| [`closure.py`](./closure.py) | Cross-series simplex closure and coherence verification for forecast DataFrames. |
| [`panel.py`](./panel.py) | Panel-level simplex forecasting and CellResult closure helpers. |
| [`transforms.py`](./transforms.py) | Pure compositional simplex math primitives (Layer-0 leaf). |
