# `inventory` (`src/scale_forecasting/inventory/`)

This subpackage turns probabilistic demand forecasts into executable multi-Stock Keeping Unit (SKU) replenishment plans, integer pre-pack allocations, and lateral store transfers. It combines closed-form Lagrangian frontiers with sparse Mixed-Integer Linear Program (MILP) solvers for discrete operational constraints.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["contracts.py"]
    M1["frontier.py"]
    M2["lot_sizing.py"]
    M3["policy_inputs.py"]
    M4["portfolio.py"]
    M5["prepacks.py"]
    M6["rebalancing.py"]
    M0 --> M3
    M0 --> M4
    M0 --> M5
    M0 --> M6
    M2 --> M4
    M3 --> M1
    M3 --> M2
    M3 --> M4
    M4 --> M1
    M5 --> M6
    M1 --> INIT
    M6 --> INIT
```

## Modules in This Subpackage

These eight modules separate shared SKU parameter schemas from portfolio optimization, lot sizing, pre-packs, and rebalancing:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting portfolio inventory, frontier plotting, pre-pack allocation, and store rebalancing solvers. |
| [`contracts.py`](./contracts.py) | Defines input/output column schemas and immutable result dataclasses for all inventory optimizers. |
| [`frontier.py`](./frontier.py) | Sweeps budget-vs.-service-level trade-offs and plots efficient replenishment frontiers. |
| [`lot_sizing.py`](./lot_sizing.py) | Sparse MILP solver enforcing discrete Minimum Order Quantity (MOQ), case-pack multiples, and fixed order costs. |
| [`policy_inputs.py`](./policy_inputs.py) | Computes normal-loss primitives, resolves SKU cost parameters, and extracts joint copula demand trajectories. |
| [`portfolio.py`](./portfolio.py) | Multi-SKU constrained Newsvendor and Conditional Value at Risk (CVaR) optimizer combining 1D Lagrange and discrete MILP. |
| [`prepacks.py`](./prepacks.py) | Estimates compositional simplex size curves, filters aggregate nodes, and solves integer pre-pack allocation MILPs. |
| [`rebalancing.py`](./rebalancing.py) | Sparse MILP optimizer recommending profitable lateral store-to-store inventory transfers. |
