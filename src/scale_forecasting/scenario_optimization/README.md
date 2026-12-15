# `scenario_optimization` (`src/scale_forecasting/scenario_optimization/`)

This subpackage solves two-stage prescriptive promotional and pricing calendar optimization (`optimize_scenario`). Given probabilistic demand forecasts and price elasticities, Stage 1 solves a sparse Mixed-Integer Linear Program (MILP) for discrete promo timing and cadence constraints, and Stage 2 refines continuous prices with Sequential Least Squares Programming (SLSQP).

```mermaid
flowchart TD
    M0["contracts.py"]

    subgraph Surface["Surface & Assembly"]
        direction TB
        M4["response_surface.py"]
        M5["result_assembly.py"]
        M4 ~~~ M5
    end

    subgraph Solvers["Stage 1 & Stage 2 Solvers"]
        direction TB
        M1["milp_solver.py"]
        M3["price_polish.py"]
        M1 ~~~ M3
    end

    M0 --> Surface & Solvers
    M0 & Surface & Solvers --> M2["optimizer.py"] --> INIT["__init__.py (Public Facade)"]
```

## Modules in This Subpackage

These seven modules separate response-surface estimation and result schemas from Stage 1 MILP scheduling and Stage 2 price polishing:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exposing `optimize_scenario`, result schemas, and optimal-schedule plotting. |
| [`contracts.py`](./contracts.py) | Defines optimization column schemas, solver exception types, and the `ScenarioOptimizationResult` dataclass. |
| [`milp_solver.py`](./milp_solver.py) | Stage 1 HiGHS sparse MILP solver optimizing discrete promo/price calendars and checking feasibility. |
| [`optimizer.py`](./optimizer.py) | End-to-end two-stage prescriptive optimizer coordinating response estimation, MILP, and price polishing. |
| [`price_polish.py`](./price_polish.py) | Stage 2 SLSQP continuous price refinement and optimal-calendar visualization helpers. |
| [`response_surface.py`](./response_surface.py) | Resolves inputs, builds baseline demand forecasts, and estimates structural price/promo response curves. |
| [`result_assembly.py`](./result_assembly.py) | Applies hierarchical reconciliation, computes inventory deltas, and assembles final result DataFrames. |
