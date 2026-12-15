# `simplex` (`src/scale_forecasting/simplex/`)

This subpackage forecasts compositional panels such as market shares or category mixes that must stay strictly positive and sum to a fixed constant at every horizon step. It applies Aitchison Centered Log-Ratio (`clr`) and Isometric Log-Ratio (`ilr`) transforms, forecasts in unconstrained real space, and projects results cleanly back onto the simplex.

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

These four files separate pure log-ratio math from cross-series closure verification and panel orchestration:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `clr`/`ilr` transforms, panel simplex forecasting, and coherence checks. |
| [`closure.py`](./closure.py) | Applies cross-series simplex closure and verifies sum-to-constant coherence on forecast DataFrames. |
| [`panel.py`](./panel.py) | Orchestrates compositional panel forecasting (`forecast_simplex_panel`) and `CellResult` closure helpers. |
| [`transforms.py`](./transforms.py) | Layer-0 pure Aitchison `clr`/`ilr` math, multiplicative zero replacement, and Helmert contrast matrices. |
