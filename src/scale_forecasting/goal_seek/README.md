# `goal_seek` (`src/scale_forecasting/goal_seek/`)

This subpackage disaggregates top-down executive volume or revenue targets down to bottom-level series across spatial hierarchies and forecast horizons. Using a constrained Minimum-Trace Quadratic Program (QP), it allocates targets proportionally to forecast uncertainty while honoring locked nodes, capacity bounds, and smoothness constraints.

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

Each module below handles one stage of hierarchy inference, constrained QP allocation, interval propagation, or reporting:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exposing `allocate_target`, result schemas, executive summaries, and plots. |
| [`allocator.py`](./allocator.py) | Top-level target allocation orchestrator (`allocate_target`) coordinating hierarchy, solver, and assembly. |
| [`contracts.py`](./contracts.py) | Defines Goal-Seek constants, output column schemas, and the immutable `GoalSeekResult` dataclass. |
| [`hierarchy_inference.py`](./hierarchy_inference.py) | Infers summing matrices and constructs bottom-level error covariance matrices from forecast panels. |
| [`qp_solver.py`](./qp_solver.py) | Implements bounded simplex projection and the constrained Mahalanobis QP solver. |
| [`result_assembly.py`](./result_assembly.py) | Rolls adjusted leaf forecasts back up the tree, propagates prediction intervals, and builds output DataFrames. |
| [`summary_plots.py`](./summary_plots.py) | Formats executive target-gap summary tables and diagnostic allocation plots. |
