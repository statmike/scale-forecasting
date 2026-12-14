# `scenarios` (`src/scale_forecasting/scenarios/`)

Prescriptive covariate shock simulation, monotonic clamping, and margin comparison.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["shocks.py"]
    M1["simulator.py"]
    M2["summary_plots.py"]
    M0 --> M1
    M1 --> INIT
    M2 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Prescriptive covariate shock simulation, monotonic clamping, and margin comparison. |
| [`shocks.py`](./shocks.py) | Shock specification parser, covariate shock applier, and monotonic clamping. |
| [`simulator.py`](./simulator.py) | End-to-end what-if scenario simulator across local, panel, ensemble, and reconciled models. |
| [`summary_plots.py`](./summary_plots.py) | Scenario summary aggregation, margin curve comparison, and plotting. |
