# `goal_seek` (`src/scale_forecasting/goal_seek/`)

Top-down Goal-Seek QP allocation across spatial hierarchies and forecast horizons.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["allocator.py"]
    M1["contracts.py"]
    M2["hierarchy_inference.py"]
    M3["qp_solver.py"]
    M4["result_assembly.py"]
    M5["summary_plots.py"]
    M1 --> M0
    M1 --> M2
    M1 --> M3
    M1 --> M4
    M1 --> M5
    M2 --> M0
    M2 --> M4
    M3 --> M0
    M4 --> M0
    M5 --> M4
    M0 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Top-down Goal-Seek QP allocation across spatial hierarchies and forecast horizons. |
| [`allocator.py`](./allocator.py) | Top-down target allocation orchestrator (allocate_target). |
| [`contracts.py`](./contracts.py) | Goal-seek constants, column schemas, and GoalSeekResult dataclass. |
| [`hierarchy_inference.py`](./hierarchy_inference.py) | Hierarchy specification inference and bottom covariance matrix construction. |
| [`qp_solver.py`](./qp_solver.py) | Bounded simplex projection and constrained Mahalanobis QP solver. |
| [`result_assembly.py`](./result_assembly.py) | Hierarchy rollup, interval propagation, and GoalSeekResult DataFrame assembly. |
| [`summary_plots.py`](./summary_plots.py) | Goal-seek executive summary table and diagnostic plot helpers. |
