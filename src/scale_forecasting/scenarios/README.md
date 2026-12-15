# `scenarios` (`src/scale_forecasting/scenarios/`)

This subpackage runs counterfactual what-if demand simulations by applying structured shocks to future covariates (`simulate_scenarios`). It supports local, global, ensemble, and reconciled models while enforcing monotonic guardrails and propagating shocks through gross-margin and inventory impact curves.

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

These four files separate shock parsing from multi-stage simulation and margin visualization:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `simulate_scenarios`, `summarize_scenarios`, margin comparisons, and plots. |
| [`shocks.py`](./shocks.py) | Parses additive/multiplicative covariate shocks, applies perturbations to future frames, and enforces monotonic clamps. |
| [`simulator.py`](./simulator.py) | Executes end-to-end counterfactual simulations across local, panel, ensemble, and hierarchically reconciled forecasts. |
| [`summary_plots.py`](./summary_plots.py) | Aggregates scenario totals, compares gross-margin curves, and plots multi-scenario demand fans. |
