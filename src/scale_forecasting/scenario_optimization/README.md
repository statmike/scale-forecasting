# `scenario_optimization` (`src/scale_forecasting/scenario_optimization/`)

Prescriptive promo & pricing calendar optimizer — thin facade over ``scenario_optimization``.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["contracts.py"]
    M1["milp_solver.py"]
    M2["optimizer.py"]
    M3["price_polish.py"]
    M4["response_surface.py"]
    M5["result_assembly.py"]
    M0 --> M2
    M0 --> M3
    M0 --> M5
    M1 --> M2
    M3 --> M2
    M4 --> M2
    M5 --> M2
    M2 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Prescriptive promo & pricing calendar optimizer — thin facade over ``scenario_optimization``. |
| [`contracts.py`](./contracts.py) | Scenario optimization columns, exception, and ScenarioOptimizationResult. |
| [`milp_solver.py`](./milp_solver.py) | Phase 1 HiGHS sparse MILP promo/price calendar solver and feasibility check. |
| [`optimizer.py`](./optimizer.py) | End-to-end two-phase prescriptive scenario optimizer. |
| [`price_polish.py`](./price_polish.py) | Phase 2 SLSQP continuous price polishing and plotting. |
| [`response_surface.py`](./response_surface.py) | Input resolution, baseline forecast building, and structural elasticity estimation. |
| [`result_assembly.py`](./result_assembly.py) | Hierarchy reconciliation, inventory delta, and result assembly for scenario optimization. |
